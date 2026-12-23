# cnn_cifar_resnet8 — a fully binary ResNet-8 against the official MLPerf Tiny INT8 model

The reference is the **official INT8 ResNet-8 of MLPerf Tiny** (image classification, CIFAR-10), measured with the official
TensorFlow Lite Micro on the same boards. The SYMBEX network has **the same architecture** — a 3×3 stem, three stages of two
3×3 convolutions with 16-32-64 channels, a linear classifier — and only what binarization imposes changes:

| | MLPerf Tiny ResNet-8 | SYMBEX binary ResNet-8 |
|---|---|---|
| Input | 8-bit pixels | thermometer: 8 bits per color (FracBNN); optionally an int8 first layer on the pixels (below) |
| Weights and activations | 8 bits | **1 bit** |
| Shortcuts | sum | OR of bits |
| Arithmetic on the chip | 8-bit multiply-accumulate | **counting bits: no multiplication at all** |

Every SYMBEX layer is folded into one integer threshold per channel, and the chip gives **exactly** the same class as the
integer simulation on every image.

## Results, December 2026: every method on the current libraries

**The rule, fixed before any test score was read.** One architecture, the MLPerf Tiny ResNet-8, for every method. The
INT8 TFLite and ESP-DL models quantize the official MLPerf FP32 network (trained by MLPerf on all 50,000 training
images, so its validation score is optimistic: 92.46 %). INT8 / INT4 / INT2 QAT start from that FP32 network with
tools/lowbit's recipe, seeds 42, 43, 44, with distillation from it (the FP32 network was trained outside this project:
the one case where distillation is the main recipe); the labels-only recipe is shown next to it. SYMBEX appears twice: the
**fully binary** network (every layer 1-bit, the baseline; section "The fully binary network" below) and the **mixed**
one, its most accurate recipe, int8 first layer + Bop + pooled int8 classifier (`--variant int8stem_pool2`), trained
from scratch with labels only, seeds 42, 43, 44, every choice made on a validation split carved out of the training
data. Test: the 10,000 CIFAR-10 test images, scored once per model. Weights in flash on every chip; weights in RAM only
for the main comparison (SYMBEX and INT8 TFLite). INT4 / INT2 in RAM are not run: ESP-NN unpacks them to int8, so they
would take INT8's time.

Names used below: the **standard engine** counts the bits of one window at a time; the **vertical engine**
(`docs/en/vertical.md`) packs 128 windows side by side in each 128-bit register of the S3's SIMD unit (PIE);
**compact** and **prepared** are vertical modes that build lists (compact) or lists and thresholds (prepared) in RAM
at start-up, trading RAM for speed; **low RAM** builds the shifted planes a few tiles at a time
(`-DSYMBEX_BOOL_VERTICAL_LOW_RAM`).

| ESP32-S3, 240 MHz | Accuracy, test (3 seeds) | Weights | RAM | Weights in flash | Weights in RAM | Same as its PC model |
|---|---|---|---|---|---|---|
| FP32 (MLPerf, TFLite Micro) | 87.19 % (one model) | 310.7 KB | 202.9 KB | 1975.6 ms | not run (rule) | 100 % |
| **SYMBEX fully binary** (baseline), vertical prepared | 71.28 ± 0.81 % | **24.3 KB** | 237.9 KB | 6.44 ± 0.02 ms (Nov 3) | not run (rule) | 100 %, 3 seeds |
| SYMBEX fully binary, vertical | 71.28 ± 0.81 % | 24.3 KB | 62.6 KB | 10.36 ± 0.05 ms (Nov 3) | not run (rule) | 100 %, 3 seeds |
| SYMBEX fully binary, standard | 71.28 ± 0.81 % | 24.3 KB | **14.8 KB** | 39.19 ± 0.00 ms (Nov 3) | not run | 100 %, 3 seeds |
| **SYMBEX mixed** (int8 first layer + classifier), vertical prepared | 76.68 ± 0.34 % | 29.0 KB | 216.9 KB | **6.01 ± 0.01 ms** | not run (rule) | **100 %**, 3 seeds |
| SYMBEX mixed, vertical compact | 76.68 ± 0.34 % | 29.0 KB | 137.9 KB | 7.10 ± 0.02 ms | not run (rule) | 100 %, 3 seeds |
| SYMBEX mixed, vertical | 76.68 ± 0.34 % | 29.0 KB | 54.2 KB | 9.69 ± 0.02 ms | not run (rule) | 100 %, 3 seeds |
| SYMBEX mixed, vertical low RAM (Dec 15 library) | 76.68 ± 0.34 % | 29.0 KB | 45.8 KB | 10.46 ± 0.01 ms | not run (rule) | 100 %, 3 seeds |
| SYMBEX mixed, standard | 76.68 ± 0.34 % | 29.0 KB | 15.2 KB | 32.33 ± 0.00 ms | 32.32 ms (44.2 KB) | 100 %, 3 seeds |
| INT8 TFLite Micro (MLPerf model) | 86.97 % (one model) | 96.2 KB | 102.2 KB | 31.28 ms | 26.53 ms (198.4 KB) | 98.1 % (chip class vs PC interpreter) |
| ESP-DL INT8 | 86.52 % (one model) | 92.0 KB | 70.6 KB | 14.94 ms | not run (rule) | 100 % (400 images) |
| INT8 QAT (tools/lowbit), distillation / labels only | 87.13 ± 0.07 / 88.20 ± 0.11 % | 79.6 KB | — | 32.04 ms (seed 42) | not run (rule) | 100 % |
| INT4 QAT, distillation / labels only | 86.00 ± 0.15 / 87.59 ± 0.38 % | 41.8 KB | — | 30.01 ms (seed 42) | not run (rule) | 100 % |
| INT2 QAT, distillation / labels only | 10.00 / 45.74 ± 1.10 % | 22.9 KB | — | 31.67 ms (seed 42) | not run (rule) | 100 % |

| Classic ESP32, 240 MHz | Weights in flash | Weights in RAM |
|---|---|---|
| **SYMBEX fully binary** (baseline), vertical compact (lut16 counting) | **44.94 ± 0.27 ms** (214.6 KB of RAM), 100 % equal, Dec 15 | not run (rule) |
| SYMBEX fully binary, vertical | 50.47 ± 0.27 ms (126.4 KB), Dec 15 | not run (rule) |
| SYMBEX fully binary, standard | 63.25 ± 0.01 ms (78.6 KB), Nov | not run |
| **SYMBEX mixed**, vertical compact | 48.61 ± 0.10 ms (199.9 KB of RAM), 100 % equal | not run (rule) |
| SYMBEX mixed, vertical | 54.55 ± 0.09 ms (116.2 KB) | not run (rule) |
| SYMBEX mixed, standard | 62.55 ± 0.00 ms (79.0 KB) | 58.25 ms (108.0 KB) |
| SYMBEX fully binary or mixed, vertical prepared | does not fit (51 KB over the data RAM) | — |
| INT8 TFLite Micro | 120.14 ms (75.1 KB) | 98.68 ms (171.3 KB) |
| ESP-DL INT8 | 692.71 ms (70.3 KB) | not run (rule) |
| INT8 / INT4 / INT2 QAT (seed 42, distillation) | 113.00 / 109.65 / 110.16 ms | not run (rule) |
| FP32 | not measured | — |

| Raspberry Pi Pico 2, 150 MHz | SYMBEX standard, flash / RAM | SYMBEX fastest | INT8 TFLite Micro, flash / RAM | FP32 TFLite Micro, flash |
|---|---|---|---|---|
| Cortex-M33 (CMSIS-NN on the INT8 side) | 67.77 / 63.43 ms | **59.12 ± 0.14 ms** (vertical prepared, 279 KB) | 453.0 / 211.4 ms | 3692.7 ms |
| Hazard3 RISC-V (TFLite reference kernels) | **57.93** / 53.46 ms | standard | 5702 ms (100 images) / — | 9928 ms |

The Pico 2 rows have their own dates: SYMBEX measured Nov 6 (3 seeds, exact), INT8 TFLite Micro in November (TFLite
Micro built from source at a pinned commit), FP32 on Dec 14. ESP-DL and tools/lowbit's ESP-NN kernels run only on
Espressif chips.

What this shows:

- **Accuracy: SYMBEX pays 10-16 points.** Fully binary 71.28 %, mixed 76.68 %, against 86.97 % for the INT8 model everyone deploys (87.19 % FP32).
  INT8 and INT4 QAT keep the FP32 accuracy; INT2 collapses (10.00 % with distillation, 45.74 % with labels only).
- **Memory: SYMBEX is among the smallest.** 24.3 KB of weights fully binary (29.0 KB mixed), 4.0× / 3.3× less than INT8
  TFLite (96.2 KB); only INT2 QAT is smaller (22.9 KB, at 45.74 % accuracy). The standard engine needs 14.8 KB of RAM.
- **Speed on the S3: SYMBEX is the fastest.** Fully binary, the vertical prepared mode takes 6.44 ms (4.9× faster than
  INT8 TFLite, 2.32× than ESP-DL); the mixed network 6.01 ms: 5.2× faster than INT8 TFLite
  (31.28 ms) and 2.5× faster than ESP-DL (14.94 ms), for 216.9 KB of RAM. The plain vertical mode, 54.2 KB, is 3.2× /
  1.54× faster. The standard engine is now 0.97× INT8 TFLite (32.33 vs 31.28 ms): TFLite Micro with ESP-NN 1.6.0 is much
  faster than in November (52.0 ms then).
- **Speed on the classic ESP32: SYMBEX is the fastest.** Fully binary, vertical compact 44.94 ms: 2.67× faster than INT8
  TFLite (120.14 ms) and 15.4× faster than ESP-DL; mixed 48.61 ms (2.47× / 14.2×); the mixed network's standard engine 1.92× (flash) / 1.69× (both in RAM). The "12× faster" of the earlier
  results below compared with TFLite's November build (717.8 ms).
- **Pico 2:** 6.7× faster than CMSIS-NN INT8 with both in flash, 3.3× against INT8 with the model in RAM; on Hazard3 98×
  against the reference kernels.

Notes. The low-bit rungs run on the chip with seed 42 only: their time does not depend on the weight values. The QAT weights column is the chip build's
`weight_kb` field (the weight values alone are 75.5 / 37.8 / 18.9 KB, `results/studies/lowbit.json`). ESP-DL's
time is the median over 400 test images; the other times are over 1,000. The low-RAM row comes from the library of
Dec 15 (`../../experiments/chip_kernels/results/vertical_ram_fix2_xq_groups.json`), where the plain vertical mode takes
9.93 ± 0.02 ms (9.69 in the Dec 14 files above: the code layout differs between the two builds; the low-RAM mode costs +5 % over it). Libraries: ESP-NN 1.6.0, esp-tflite-micro 1.4.1, ESP-DL 3.3.17 (esp-ppq 1.3.16),
espressif32 7.1.3; esp-tflite-micro 1.4.4 changed TFLite's time by less than 1 % (`results/<board>/tflite_*_esptflm144.json`).
Files: `results/<board>/symbex_seeds_*_int8stem_pool2*_dec14.json`, `results/<board>/tflite_*_espnn160.json`,
`results/<board>/espdl_*_espdl3317.json`, `results/<board>/lowbit_esp_nn_*.json`, `results/studies/lowbit*.json`,
`results/pico2_*/`. **Download the trained SYMBEX models** from Hugging Face: see "Without training" below.

### The fully binary network: the baseline

The network above is **mixed**: its first layer and its classifier have int8 weights. The **fully binary** ResNet-8
(every layer 1-bit weights and activations, the pixels entering as a thermometer of bits; `--width 1`, no variant) is
the baseline the project reports for every architecture: the mixed one is more accurate (+5.4 points) and is the
recipe the CDT recommends, but the fully binary one shows what one bit alone gives. Same seeds (42, 43, 44, trained
from scratch with labels only, Adam), weights in flash, 1,000 validation images, 100 % equal to the integer
simulation on every board, seed and engine:

| Chip | Engine | Fully binary | RAM | vs INT8 TFLite (December) | vs ESP-DL | Measured |
|---|---|---|---|---|---|---|
| ESP32-S3 | vertical prepared | **6.44 ms** | 238.0 KB | **4.9×** (31.28 ms) | **2.32×** (14.94 ms) | Nov 3 |
| ESP32-S3 | vertical compact | 7.70 ms | 150.8 KB | 4.1× | 1.94× | Nov 3 |
| ESP32-S3 | vertical | 10.36 ms | 62.6 KB | 3.0× | 1.44× | Nov 3 |
| ESP32-S3 | standard | 39.19 ms | **14.8 KB** | 0.80× (TFLite faster) | 0.38× | Nov 3 |
| ESP32 | vertical compact | **44.94 ms** | 214.6 KB | **2.67×** (120.14 ms) | 15.4× (692.71 ms) | Dec 15 |
| ESP32 | vertical | 50.47 ms | 126.4 KB | 2.38× | 13.7× | Dec 15 |
| ESP32 | standard (lut16) | 63.25 ms | 78.6 KB | 1.90× | 11.0× | Nov |
| Pico 2 M33 | standard (lut16) | 74.49 ms | 78.9 KB | 6.1× (453.0 ms, CMSIS-NN, Nov) | — | Nov |
| Pico 2 Hazard3 | standard (lut16) | 56.08 ms | 15.0 KB | 102× (5702 ms, reference kernels) | — | Nov |

Test accuracy 71.28 ± 0.81 % (86.97 % INT8: 15.7 points), 24.3 KB of weights (3.95× less than INT8 TFLite).
Against the mixed network: 5.4 points less accurate, 4.7 KB smaller; on the S3 and the M33 slower (the int8 stem is
faster with SIMD or DSP), on the classic ESP32's vertical engines and on Hazard3 faster (44.94 vs 48.61 ms compact;
56.08 vs 57.93 ms).

**Are the November numbers still valid?** Measured again on Dec 15 with the current library (seed 42,
`results/studies/w1_dec15_check.json`): S3 standard 39.19 → 39.20 ms (+0.04 %), ESP32 standard 63.25 → 63.29 ms
(+0.07 %), S3 vertical 10.37 → 10.66 ms (+2.8 %), exact 100 % each. The vertical change matches the code layout of
the Dec 15 build (the mixed network's plain vertical mode moved 9.69 → 9.93 ms, +2.5 %, between the same two builds,
note above); the November 3-seed numbers stand. Files: `results/s3/symbex_seeds_s3_swar_w1*.json`,
`results/esp32/symbex_seeds_esp32_lut16_w1.json`, `results/esp32/symbex_seeds_esp32_lut16_w1_vertical*_dec15.json`,
`results/pico2_*/symbex_seeds_pico2_*_lut16_w1.json`.

## Earlier results (October-November 2026)

Everything from here to "Reproduce" was measured with the libraries of October-November 2026 (TFLite Micro with an
older ESP-NN: 52.0 ms on the S3, 717.8 ms on the ESP32) and, unless a section says otherwise, the first SYMBEX recipe
(thermometer input, 71.3 % test). The speed-up ratios against TFLite here are those of that build; the current ones are
in the section above.

### First recipe (3 seeds, trained from scratch, labels only)

| | **SYMBEX binary** | MLPerf Tiny INT8 | |
|---|---|---|---|
| **ESP32 (240 MHz)** | **59.7 ms** (lut16, weights in RAM) · **63.25 ms** (lut16, weights in flash) · **71.0 ms** (no table) | 717.8 ms | **12.0× / 11.3× / 10.1× faster** |
| **ESP32-S3 (240 MHz)** | **39.2 ms** | 52.0 ms | **1.33× faster** |
| Raspberry Pi Pico 2 (150 MHz), Cortex-M33 | **74.5 ms** (lut16, weights in flash) | 453.0 ms (CMSIS-NN, flash) · 211.4 ms (CMSIS-NN, model in RAM) | **6.1× / 2.8× faster** |
| Raspberry Pi Pico 2 (150 MHz), Hazard3 RISC-V | **56.1 ms** (native popcount, weights in flash) | 5702 ms (reference kernels, flash; 100 images) | **102× faster** |
| RAM | **15 KB** (79 KB with the lut16 table; 103 KB with the weights in RAM too) | 53 KB (ESP32) / 80.5 KB (S3) of arena | **3.6× / 5.4× less** (ESP32 no table / S3) |
| Flash (weights) | **24.3 KB** | 96.2 KB | **4× less** |
| Same result as the reference on the PC | **100%** (by design) | 98.1% | |
| CIFAR-10 accuracy (10,000 test images) | 71.3 ± 0.8 % | 87.0 % | |

The three seeds give the same latency to 0.01 ms (42, 43, 44: 70.60 %, 72.18 %, 71.06 %). The chip gives the same class as
the integer simulation on 100 % of the images on every board. On the Pico 2 the INT8 side is TensorFlow Lite Micro built
from source at a pinned commit: with Arm's CMSIS-NN kernels on the M33 (DSP on) and with the reference kernels on
Hazard3, the only ones TFLite Micro has for it (so that row shows the gap without vendor kernels, not a tuned INT8).
SYMBEX is 6.1× faster with both in flash, 2.8× against INT8 with the whole model in RAM. The chip gives the PC
interpreter's class on 98.1 % of the images, as on the ESP32 boards.

**Energy ([ENERGY.md](ENERGY.md), November: measured against the older TFLite build, 52.0 / 717.8 ms, so the TFLite side and the ratios are out of date):** on the ESP32-S3 one image costs 7.2 mJ with SYMBEX (int8 stem + Bop + pooled
classifier, vertical engine) against 47.7 mJ with TFLite Micro INT8, 6.6× less; on the classic ESP32 22 mJ (vertical
compact) against 296 mJ, 13× less. Measured with a USB power meter (one 10-minute run each).

### Why: what each chip does best

`tools/dev/count_bench.py` measures, on each chip, the raw arithmetic of both families on the same layer pattern: how many
**binary operations** per cycle against how many **8-bit multiply-accumulates** per cycle.

| Chip | Best binary method | Binary operations per int8 multiply-accumulate |
|---|---|---|
| **ESP32** (no SIMD) | 64 KB table, AND form | **11-17×** |
| **ESP32-S3** (8-bit SIMD, no popcount) | PIE `pie_swar`, XOR form | **~1.05-2.1×** |
| x86, i9-13950HX (POPCNT + AVX2, against AVX-VNNI) | `POPCNT` 64 / AVX2, XOR form | 1.5-3.8× |

On chips without SIMD — most low-cost microcontrollers — binary arithmetic wins by an order of magnitude
against a plain C int8 loop (October 2026); against today's ESP-NN kernels the whole network is 2.67× faster. On the S3, whose
SIMD unit multiplies 16 bytes per instruction, SYMBEX counts bits **with that same multiplier** (`pie_swar`: SWAR inside
every byte, then one multiply-accumulate adds the 16 counts), and still comes out ahead.

### Where the time goes (ESP32-S3, 39.2 ms)

One seed-42 profile of the thermometer network on the library of Oct 28 (its per-step times match the later file
`results/s3/stem_kernels_s42/w1_s42_chip_s3_swar_flash_mask.json`):

| Step | ms | % |
|---|---|---|
| thermometer + stem 24→16, 32×32 | 7.84 | 20.0 |
| block 0: conv 16→16, 32×32 | 7.73 | 19.7 |
| block 1: conv 16→16, 32×32 | 7.73 | 19.7 |
| block 2: conv 16→32, stride 2 + OR pool + 1×1 | 5.40 | 13.8 |
| block 3: conv 32→32, 16×16 | 4.28 | 10.9 |
| block 4: conv 32→64, stride 2 + OR pool + 1×1 | 3.01 | 7.7 |
| block 5: conv 64→64, 8×8 | 3.13 | 8.0 |
| classifier | 0.06 | 0.1 |

Inside the library (`tools/dev/fine_profile.py`, CPU cycle counters per function): counting bits is ~61 % of the time and runs
at exactly the speed the benchmarks measure; thresholds and output bits ~17 %; building the windows ~13 %; the rest is the
thermometer, OR pooling, OR shortcuts and the classifier.

### How it got here

The same model, the same predictions; only the library changed, each step checked by the profile and by the tests:

| | ESP32-S3 | ESP32 (lut16) |
|---|---|---|
| First version | 67.1 ms | 100.5 ms * |
| `pie_swar`: one multiply per 128 bits instead of eight; XOR form | 48.3 ms | — |
| Windows, thresholds and counts without padding | 45.9 ms * | 77.9 ms * |
| Packed windows for 16 and 24 channels | 40.7 ms | 64.8 ms |
| Current library (Oct 28; the gain is in the stem: 9.3 → 7.8 ms) | **39.2 ms** | **63.25 ms** |

\* measured with the fine profile (CPU cycle counters inside the library: about 1-2 ms more than a normal run).

### Sizing the network for binary

The ResNet-8 shape was designed for INT8. `resnet8_sizing.py` trains the same structure with other numbers of blocks and
channels per stage (150 epochs each, one seed) and predicts the latency of every variant from the chip profiles of
`tools/dev/count_bench.py`, calibrated with the measured ResNet-8.

**Blocks** (16-32-64 channels): the second block of stage 1, the most expensive one, adds nothing.

| Blocks per stage | Accuracy | S3 ms (predicted) |
|---|---|---|
| 2-2-2 (ResNet-8) | 70.60 % | 40.7 |
| **1-2-2** | **70.59 %** | **34.4** (1.18× faster) |
| 1-1-2 | 69.03 % | 29.1 |
| 2-2-1 | 69.29 % | 36.9 |

**Channels** (1-1-2 blocks, 28 variants): channels in the last stage (8×8, cheap) buy accuracy; channels in the first
stage (32×32, expensive) buy little. The interesting variants, **measured on the chip with 3 seeds**:

| Channels / blocks | Accuracy | Split | ESP32-S3 | ESP32 (weights in RAM) | RAM (S3) | Flash |
|---|---|---|---|---|---|---|
| 16-32-64 / 2-2-2 (ResNet-8) | 71.28 ± 0.81 % | test | 39.2 ms | 59.7 ms | 14.8 KB | 24.3 KB |
| 16-32-64 / 1-1-2 | 68.80 ± 0.22 % | validation | **28.7 ms** | | 20.2 KB | 21.3 KB |
| **16-32-128 / 1-1-2** | **73.10 ± 0.23 %** | test | **39.6 ms** | 60.9 ms | 15.4 KB | 46.4 KB |
| **16-64-128 / 1-1-2** | **74.45 ± 0.23 %** | validation | 46.6 ms | | 16.4 KB | 52.8 KB |

The study's files (`results/sizing/`) hold the test accuracy for two shapes and the validation accuracy for the other
two, as the Split column says: the gains below compare across the two splits and are a ranking, not a result.

**A binary network shaped for binary is more accurate at the same speed:** 16-32-128 / 1-1-2 gains 1.8 points over the
ResNet-8 shape in the same time, with less RAM; 16-64-128 / 1-1-2 gains 3.2 points and is still faster than INT8 on the S3.

- **The predictions hold:** 29.1 / 41.4 / 49.9 ms predicted, 28.7 / 39.6 / 46.6 ms measured on the S3.
- **Choosing on clean seeds:** the variants were ranked on one seed; the two seeds added afterwards were never used to
  choose: 72.97 % and 74.58 % for them, against 73.10 % and 74.45 % over all three. Ranking on a validation split carved
  out of the training data is the cleaner method, and the next version of the study uses it.
- **The best shape depends on the chip.** On the ESP32, the 128-channel last stage holds 18 KB of weights, more than the
  flash cache keeps: in flash its last block takes 43 ms, in RAM 21 ms (the whole network: 88.8 against 60.9 ms). With the
  weights in RAM, 16-32-128 runs at the speed of the ResNet-8 shape with 1.8 points more.

### An int8 first layer (optional)

The thermometer turns every pixel into 8 bits before a binary stem. lib_symbex can instead run the first layer on the
8-bit pixels themselves: int8 weights, a multiply-accumulate per pixel and one integer threshold per channel
(`symbex_bool_stem_i8`), and every layer after it stays binary. It is an option of the `boolean` method; the
thermometer stays the default. Same network otherwise, same recipe (150 epochs, labels only, seeds 42, 43, 44, the
validation split carved out of the training data):

| First layer | Validation | Test (10,000 images) | Flash |
|---|---|---|---|
| thermometer + binary stem | 71.17 ± 0.32 % | 71.34 ± 0.89 % | 24.3 KB |
| **int8 stem** | **75.63 ± 0.50 %** | **75.41 ± 0.02 %** | **24.0 KB** |

**4.1 points more accurate**, with slightly less flash and RAM (14.3 against 14.8 KB on the S3: its output map has the
size of the thermometer's). Measured on every board, 3 seeds, 1,000 images, the chip equal to the integer simulation on 100 % of them
(thermometer: seed 42, measured the same day; latency does not depend on the seed, 0.01 ms apart; the thermometer's
runs with the weights in RAM on the Pico 2 were not saved as files, so those cells are empty):

| Chip | Thermometer | int8 stem | int8 stem vs thermometer | int8 stem vs MLPerf INT8 |
|---|---|---|---|---|
| **ESP32-S3** (swar, flash or RAM) | 39.19 ms | **35.54 ms** | **1.10× faster** | **1.46× faster** (52.0 ms) |
| ESP32-S3 (lut16, flash or RAM) | 40.70 ms | 36.75 ms | 1.11× faster | |
| Pico 2 Cortex-M33 (lut16, flash / RAM) | 74.57 / — ms | 72.21 / 68.54 ms | 1.03× / — faster | 6.3× / 3.1× faster |
| ESP32 (lut16, flash / RAM) | 63.25 / 59.74 ms | 68.07 / 63.52 ms | 0.93× / 0.94× (slower) | 10.5× / 11.3× faster |
| Pico 2 Hazard3 (native popcount, flash / RAM) | 56.15 / — ms | 64.34 / 59.45 ms | 0.87× / — (slower) | 89× faster |

The stem alone explains it. On Nov 3 the int8 stem was faster than the thermometer and its binary stem only where
there is SIMD: the S3 (8-bit SIMD multiplies 16 bytes per instruction) and, a little, the M33 (2-way multiply-accumulate,
SMLAD); slower on the ESP32 and Hazard3 (no SIMD). Those per-step times were not saved as files.
`../../experiments/chip_kernels` (`int8_first_bench.py`) measures the stem alone with random weights and gives the same
picture. With the stem kernels of Nov 6 (below: PIE on the S3, windowless elsewhere; seed 42, `results/<chip>/stem_kernels_s42/`)
the int8 stem against the thermometer + binary stem takes S3 0.75 / 7.84 ms, M33 9.33 / 17.69, ESP32 11.61 / 14.00,
Hazard3 12.51 / 12.67: it is now faster on every board.

**When to use it:** always for accuracy; on the S3 and the M33 it is also faster. On the ESP32 and Hazard3 it costs
5-8 ms (7-15 %) for the 4 points (before Nov 6: the windowless stem below makes it faster). Shortcuts stay OR: added
shortcuts, tried in the same study, were less accurate (69.58 % alone, 72.34 % with the int8 stem, test) and are not
in lib_symbex. The vertical engine (`docs/en/vertical.md`) runs the int8 stem too (`../../experiments/training_gap`).

### The most accurate recipe: int8 stem + Bop + pooled int8 classifier

`../../experiments/training_gap` found that two more changes add accuracy on top of the int8 stem: Bop for the 1-bit
weights (`binary_optimizer = "bop"`) and a small int8 classifier on the ones counted per 2×2 window of the last map
(`pool2`, lib_symbex's `symbex_bool_pool_head`). The recipe now runs through the CDT
(`--variant int8stem_pool2`, class `BoolResNet8Int8StemPool2` in `model.py`), same 150 epochs, labels only, seeds
42, 43, 44:

| Trained by | Validation | Test (10,000 images) | Flash |
|---|---|---|---|
| the study (`train_gap_study.py`) | 77.48 ± 0.39 % | 77.26 ± 0.09 % | 29.0 KB |
| **the CDT** | **77.30 ± 0.45 %** | **76.68 ± 0.34 %** | **29.0 KB** |

The CDT's network is the same on validation; on test it is 0.6 points lower (its test is printed by every CDT run and
used for no choice). Every seed exact: the compiled C equal to the integer simulation on 100 % of the images, the
standard engine and the three vertical modes.

**A faster int8 stem on every board but the S3 (Nov 6).** On the Pico 2 the int8 stem was ~20 % of the network
(M33 14.6 ms, Hazard3 19.1 ms). lib_symbex now runs 3×3 stems without building a window per pixel: the image kept as 3
padded rows, the weights of one channel in registers while 16 output pixels stream past (SMLAD on the M33, plain C
elsewhere; `stem3_rows` in `symbex_bool.c`, rows up to 64 wide, the window path past that). The stem alone: M33
14.6 → 9.2 ms, Hazard3 19.1 → 12.3 ms (`../../experiments/chip_kernels`, `stem_i8_pico_bench.py`). Whole network,
3 seeds × 1,000 images, every image equal to the simulation, lut16, ms:

| Chip | weights | before (Nov 5) | **now** | |
|---|---|---|---|---|
| Pico 2 Cortex-M33 | flash | 73.57 | **67.77** | 1.09× faster |
| Pico 2 Cortex-M33 | RAM | 69.14 | **63.43** | 1.09× faster |
| Pico 2 Hazard3 | flash | 65.52 | **57.93** | 1.13× faster |
| Pico 2 Hazard3 | RAM | 60.16 | **53.46** | 1.13× faster |
| ESP32 | flash | 69.31 | **62.52** | 1.11× faster |
| ESP32 | RAM | 63.98 | **58.23** | 1.10× faster |

"Before" is the study's network on the library of Nov 5 (`../../experiments/training_gap/results/train_gap/pool_head_chip.json`);
"now" is the CDT's network (latency does not depend on the weights; the three seeds agree to 0.01 ms). With it, the
most accurate network is also faster than the thermometer network on the ESP32 (62.52 vs 63.25 ms, flash) and the M33
(67.77 vs 74.57); on Hazard3 it is 1.8 ms slower (57.93 vs 56.15) for 5.3 more points (test). The S3 keeps its PIE kernel; the CDT's
network measured there too (3 seeds × 1,000 images, every image equal to the simulation, Dec 14, `results/s3/symbex_seeds_s3_swar*_w1_int8stem_pool2*_dec14.json`): standard 32.33 ms flash / 32.32 ms RAM, vertical
9.69 ± 0.02, compact 7.10 ± 0.02, **prepared 6.01 ± 0.01 ms** (weights in flash; 15 / 44 / 54 / 138 / 217 KB of RAM).

**The vertical engine on the Pico 2 and the classic ESP32** (`docs/en/vertical.md`), same network, 3 seeds × 1,000 images,
every image equal to the simulation, weights in flash, lut16 (`results/{pico2_*,esp32}/symbex_seeds_{pico2_*,esp32_lut16}_w1_int8stem_pool2_vertical*.json`), ms (RAM):

| Core | standard | vertical | compact | prepared |
|---|---|---|---|---|
| Cortex-M33 | 67.77 (80 KB) | 66.91 ± 0.13 (117 KB) | 60.95 ± 0.14 (200 KB) | **59.12 ± 0.14** (279 KB) |
| Hazard3 | **57.93** (15 KB) | 71.92 ± 0.13 (53 KB) | 64.11 ± 0.14 (136 KB) | 62.66 ± 0.14 (215 KB) |
| ESP32 (classic) | 62.52 (79 KB) | 54.68 ± 0.09 (116 KB) | **48.57 ± 0.10** (200 KB) | does not fit (51 KB over the DRAM) |

On the M33 the prepared mode is the fastest (1.15× the standard engine with weights in flash, 1.07× with weights in
RAM, 63.43 ms), for 3.5× the RAM; the Pico 2 has 520 KB. On Hazard3, with its native popcount, the standard engine
stays the fastest and the smallest. The S3's large gain (32.33 → 9.69 ms) comes from PIE's 128-bit registers, which
the Pico 2 does not have. The classic ESP32 has no 128-bit registers either, and still gains: the compact mode is
1.29× faster than the standard engine (1.13× the default mode), for 2.5× the RAM; the prepared mode's tables do not fit
its data RAM (the linker reports 51 KB too many).

## Reproduce

**Without training:** [`reference/`](reference/README.md) holds seed 42 of the most accurate recipe, ready to
compile or measure, next to the official INT8 model.

**Download the trained models:** the 3 seeds of the most accurate recipe (int8 first layer + Bop + pooled int8
classifier) are on Hugging Face, [symbex-lab/conv2d-resnet8](https://huggingface.co/symbex-lab/conv2d-resnet8): per
seed the binarized model (`.pth`), the C header (standard engine by default; the vertical engine and its variants
with a compile flag), the configuration, the training / export summaries and the measurement on the ESP32-S3 and the
classic ESP32 for every engine (weights in flash and in RAM; equal to the simulation 100 %), each with its date and
SYMBEX-1 commit. `SHA256SUMS` checks the files.

```
pip install -U huggingface_hub
hf download symbex-lab/conv2d-resnet8 --local-dir conv2d-resnet8
cd conv2d-resnet8 && sha256sum -c SHA256SUMS
```

From this folder (environment `env_bench`, with PyTorch on CUDA and TensorFlow):

```
python resnet8_symbex.py --width 1 --seeds 3                                   # train + export (PC)
python resnet8_symbex.py --width 1 --seeds 3 --board s3 --port /dev/ttyUSB0
python resnet8_symbex.py --width 1 --seeds 3 --board esp32 --port /dev/ttyUSB0 --popcount lut16
python resnet8_symbex.py --width 1 --seeds 3 --board esp32 --port /dev/ttyUSB0 --popcount lut16 --weights ram
python resnet8_symbex.py --width 1 --seeds 3 --board esp32 --port /dev/ttyUSB0
python resnet8_symbex.py --spec 16-32-128/1-1-2 --seeds 3 --board s3 --port /dev/ttyUSB0     # a sized variant
python resnet8_symbex.py --width 1 --seeds 3 --board pico2_riscv --port /dev/ttyACM0 --popcount lut16   # Pico 2 (Hazard3)
python resnet8_symbex.py --width 1 --seeds 3 --board pico2_arm --port /dev/ttyACM0 --popcount lut16     # Pico 2 (M33)
python ../../../tools/chip_test.py runs/w1_s42 --board s3 --port /dev/ttyACM0 --usb   # a trained seed, the S3's native USB
python resnet8_symbex.py --width 1 --seeds 3 --board s3 --summary              # summary of the chip_test.py runs
python resnet8_symbex.py --variant int8stem --seeds 3                          # the int8 stem: train + export (PC)
python resnet8_symbex.py --variant int8stem --seeds 3 --board s3 --port /dev/ttyACM0   # ... on a board
python resnet8_symbex.py --variant int8stem_pool2 --seeds 3                    # the most accurate recipe (Bop + pool2)
python resnet8_symbex.py --variant int8stem_pool2 --seeds 3 --board pico2_arm --port /dev/ttyACM1 --popcount lut16
python resnet8_symbex.py --variant base --seeds 3                              # the stem / shortcut study:
python resnet8_symbex.py --variant add --seeds 3                               #   base | int8stem | add | int8stem_add
python resnet8_sizing.py --phase depth --epochs 150                            # the sizing study
python resnet8_sizing.py --phase width --blocks 1-1-2 --epochs 150
python resnet8_tflite.py                                                       # INT8: accuracy on the PC
python resnet8_tflite.py --board s3 --port /dev/ttyUSB0                         # INT8 on the chip
python resnet8_tflite.py --board esp32 --port /dev/ttyUSB0
python resnet8_tflite.py --board pico2_arm --port /dev/ttyACM1                  # Pico 2 M33: TFLite Micro + CMSIS-NN
python resnet8_tflite.py --board pico2_arm --port /dev/ttyACM1 --model-ram
python resnet8_tflite.py --board pico2_riscv --port /dev/ttyACM1 --images 100   # Hazard3: reference kernels
```

Profiles: `python ../../../tools/dev/fine_profile.py runs/w1_s44 --board s3` and `python ../../../tools/dev/count_bench.py --board s3`.

| File | What it does |
|---|---|
| `model.py` | the binary ResNet-8 with any channels and blocks per stage, the thermometer, CIFAR-10 |
| `symbex.toml` | the CDT configuration (method `boolean`, 150 epochs, labels only) |
| `resnet8_symbex.py` | the CDT per seed and per board; summary in `results/<board>/symbex_seeds_<board>_<popcount>_w1.json` (`..._w1_<variant>.json` with `--variant`) (`--summary`: from runs measured with `tools/chip_test.py`; older summaries in `results/earlier/`) |
| `resnet8_tflite.py` | the official MLPerf Tiny INT8 model, on the PC and with TFLite Micro on the boards |
| `resnet8_train.py` | evaluates a trained model on its own (`--check`) |
| `resnet8_sizing.py` | the sizing study: variants, predicted latency, Pareto front (`results/sizing/sizing.json`; every variant's quick training in `results/sizing/`) |

## Low-bit integer baselines (INT8, INT4, INT2): the plan, written before running (Dec 13, 2026)

`resnet8_lowbit.py` quantizes the **official MLPerf Tiny FP32 ResNet-8** (the model whose INT8 version TFLite runs)
with `tools/lowbit`: weights per output channel at 8, 4 and 2 bits, int8 activations, ESP-NN integer arithmetic.

- **Fixed recipe, nothing chosen afterwards:** post-training (max-abs and MSE weight scales, 1,000 calibration
  images) and quantization-aware training (QAT: Adam lr 1e-3, 15 epochs, cosine, batch 256, seeds 42 / 43 / 44), both
  recipes (distillation from the FP32 model, and labels only), as in every lowbit study.
- **Data:** validation = 5,000 of the 50,000 training images (fixed split, seed 42); QAT trains on the other 45,000.
  MLPerf trained the FP32 model on all 50,000, so the FP32 and post-training validation numbers are optimistic.
  The 10,000 test images are scored once per final model; no choice is made on them.
- **Exact:** the C (ESP-NN kernels, TFLite's int8 add) must equal the integer simulation on 100 % of the images, on
  the PC and on every board; weights in flash on every chip (INT4 / INT2 in RAM are not run: they are unpacked to int8
  and run as INT8).
- **What is reported:** validation and test, mean ± standard deviation over the 3 seeds, the weight bytes and the
  latency; INT4 / INT2 are our library on ESP-NN kernels, not an official toolchain.

## Future work

- **Accuracy:** distillation from the official floating-point MLPerf Tiny ResNet-8 as the teacher; twice the channels
  (`--width 2`, 79-80 % in earlier experiments); better thermometer levels; longer training.
- **Sizing:** rank the variants on a validation split; place each layer's weights in RAM or flash by its size,
  automatically (the flash cache effect above).
- **Speed:** counting is now the main cost, at the speed of the best method of each chip; vector popcount (ARM NEON),
  other chips (RISC-V without multiplier), and ping-pong buffering of the weights for models too large for RAM.
- **Applications:** person detection is now its own benchmark (`../fomo_voc_person`).

## References

MLPerf Tiny (Banbury et al., NeurIPS 2021) · TensorFlow Lite Micro (David et al., MLSys 2021) · Binarized Neural Networks
(Hubara et al., NeurIPS 2016) · XNOR-Net (Rastegari et al., ECCV 2016) · FINN (Umuroglu et al., FPGA 2017: BatchNorm and
sign folded into integer thresholds) · FracBNN (Zhang et al., FPGA 2021: thermometer input encoding).
