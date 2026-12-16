# fomo_voc_person — a fully binary person detector against the same detector in INT8

Person detection on microcontrollers, FOMO-style (Edge Impulse's "Faster Objects, More Objects"): the image is split
into a 12 × 12 grid and every cell answers one question — *does the center of a person fall here?* — which locates every
person in the image. The SYMBEX detector is binary end to end; the reference is **the same architecture** trained the
same way and quantized to INT8 with TensorFlow Lite, measured with TensorFlow Lite Micro on the same boards.

| | SYMBEX binary | TFLite INT8 |
|---|---|---|
| Input | 96 × 96 RGB, thermometer of 8 bits per color | 96 × 96 RGB, 8-bit pixels |
| Network | stem 3×3 stride 2 → 3 stages (48, 24, 12) → 1×1 head per cell | the same |
| Weights and activations | **1 bit** | 8 bits |
| Shortcuts | OR of bits | sum |
| Head | the integer classifier at every cell (`symbex_bool_cell_head`) | 1×1 convolution |
| Arithmetic on the chip | **counting bits: no multiplication at all** | 8-bit multiply-accumulate |

Data: Pascal VOC, class *person* — training on VOC 2007 + 2012 trainval (16,551 images, 13,256 persons), test on VOC 2007
test (4,952 images, 4,528 persons). Score: precision, recall and F1 of the detected person centers (a detection matches a
person whose center is within 1.5 cells). Each model gets its own decision threshold, calibrated on 1,000 training images
kept out of the training, chosen at random with a fixed seed (`model.SPLIT_SEED`): the same images for every model and
seed, binary and INT8. On the chip the binary threshold costs nothing (it is folded into the integer bias of the head).
Every method of the [December 2026 results](#results-december-2026-every-method-on-the-current-split) is trained
on this split; the [earlier results](#earlier-results-october-november-2026), the Pico 2 numbers and the sizing study
come from the previous one (the last 1,000 training images, all from VOC 2012).

## Results, December 2026: every method on the current split

**The rule, fixed before any test score was read.** One shape, 32-32-128 channels / 1-2-2 blocks (the binary sizing
below), for every method. Every network starts from the same recipe and seeds (42, 43, 44): person weight 40,
100 epochs. The binary detector uses `fomo_train.py`. The FP32 network uses `fomo_train.py --fp32` (PyTorch, GPU).
INT8 TFLite and ESP-DL quantize that FP32 network after training. INT8 / INT4 / INT2 QAT start from it with
tools/lowbit's recipe (15 epochs, labels only: the FP32 network is ours, so no distillation). Each model's decision
threshold is chosen on the 1,000 validation images; nothing is chosen on the test images, and each model's test F1
is scored once. Weights in flash on every chip; weights in RAM only for the main comparison (SYMBEX and INT8 TFLite).
INT4 / INT2 in RAM are not run: ESP-NN unpacks them to int8, so they would take INT8's time.

| ESP32-S3, 240 MHz | F1, test (3 seeds) | Weights | RAM | Weights in flash | Weights in RAM | Same as its PC model |
|---|---|---|---|---|---|---|
| FP32 (PyTorch) | 30.34 ± 0.45 % | — | — | not measured | — | — |
| **SYMBEX binary** (vertical engine) | **30.17 ± 0.56 %** | **41.2 KB** | 206 KB | **49.45 ± 0.09 ms** | **48.40 ± 0.09 ms** (247 KB) | **100 %**, 3 seeds |
| SYMBEX binary (standard engine) | 30.17 ± 0.56 % | 41.2 KB | **79 KB** | 126.35 ± 0.00 ms | 123.89 ± 0.00 ms (120 KB) | 100 %, 3 seeds |
| INT8 TFLite Micro | 30.22 ± 0.71 % | 237.1 KB | 229 KB (arena) | 126.58 ± 0.00 ms | does not fit | 100 % (all 288 outputs) |
| ESP-DL INT8 | 30.11 ± 0.28 % | 230 KB | 214 KB | 60.35 ± 0.23 ms | not run (rule) | 100 % (48 images) |
| INT8 QAT (tools/lowbit) | 30.27 ± 0.58 % | 219.5 KB | — | 125.44 ms (seed 42) | not run (rule) | 100 % |
| INT4 QAT | 30.04 ± 0.81 % | 113.0 KB | — | 119.71 ms (seed 42) | not run (rule) | 100 % |
| INT2 QAT | 7.34 ± 12.35 % | 59.7 KB | — | 123.43 ms (seed 42) | not run (rule) | 100 % |

| Classic ESP32, 240 MHz, no PSRAM | Weights in flash | Weights in RAM |
|---|---|---|
| **SYMBEX binary** (lut16 counting) | **226.32 ± 0.02 ms** (143 KB of RAM), 100 % equal | 210.74 ± 0.02 ms (184 KB), 100 % equal |
| SYMBEX binary, vertical engine | does not fit: the static RAM overflows by 42,600 bytes (178 KB of buffers) | does not fit |
| INT8 TFLite Micro | does not fit: the static RAM overflows by 97,224 bytes (230 KB arena) | does not fit |
| ESP-DL INT8 | does not fit: it asks for 198 KB of internal RAM, the largest free block is 120 KB | — |
| INT8 / INT4 / INT2 (tools/lowbit) | does not fit: the activation buffers (3 × 72 KB for the 48 × 48 × 32 map) fail to allocate at start | — |

What this shows:

- **Accuracy: a tie.** SYMBEX binary, FP32, INT8 TFLite, ESP-DL and INT8 / INT4 QAT all land at 30.0-30.3 % F1, within one
  seed spread of each other. Binarization costs nothing measurable on this task.
- **Memory: SYMBEX is the smallest working detector.** 5.7× less flash than INT8 TFLite and, on the standard engine, 2.9× less RAM than its arena (the vertical engine trades
  RAM for speed: 206 KB).
  On the classic ESP32 it is the only method that fits.
- **Speed on the S3: SYMBEX is the fastest.** The vertical engine (docs/en/vertical.md) now runs FOMO's map widths
  (96 → 48 → 24 → 12): 49.45 ms, 2.56× faster than TFLite Micro (126.58 ms) and 1.22× faster than ESP-DL (60.35 ms),
  exact on 1,000 images for every seed. It needs 206 KB of RAM (the standard engine 79 KB, 126.35 ms: a tie with
  TFLite); with the weights in RAM too, 48.40 ms in 247 KB. A low-RAM option (`-DSYMBEX_BOOL_VERTICAL_LOW_RAM`,
  `chip_test.py --low-ram`: the shifted planes built a few tiles at a time) needs 165 KB at 51.91 ± 0.13 ms, or 206 KB
  at 50.86 ± 0.13 ms with the weights in RAM (exact, 3 seeds;
  `../../experiments/chip_kernels/results/vertical_ram_fix2_xq_groups.json`). On the classic ESP32 the vertical engine fits only with
  one tile at a time, and is then slower than the standard engine (261.86 vs 226.32 ms). Its compact and prepared modes (410 / 642 KB) do not fit the S3's internal RAM (every method here keeps
  its buffers in internal SRAM, not in the board's 8 MB PSRAM: [why](../../../docs/en/methodology.md#internal-sram-first)). Half of its time is the
  thermometer stem at 96 × 96 (15 ms) and the last 128-channel block (11 ms). In November TFLite took 256.9 ms with
  an older model and library build; with the current libraries it takes 126.58 ms (the cause was not isolated).
- **INT2 collapses.** Seed 42 reaches 21.6 %, seeds 43 and 44 fall to 0.3 % and 0.1 % (no person detected): with tools/lowbit's
  15-epoch recipe INT2 fails on FOMO. The best INT2 without training (post-training quantization with an MSE fit):
  15.84 ± 1.40 %. Its chip time uses seed 42, the one that did not collapse.

Notes. The low-bit rungs run on the chip with seed 42 only: their time does not depend on the weight values (the same
layers and sizes for every seed). ESP-DL's time is the median over 48 test images per seed; the other times are over 1,000.
FP32 on the chips is not measured yet. Libraries: esp-tflite-micro 1.4.1, ESP-NN 1.6.0, ESP-DL 3.3.16 (esp-ppq 1.3.16),
ESP-IDF 6.1.0 through espressif32 7.1.3. The newer esp-tflite-micro 1.4.4 and ESP-DL 3.3.17, checked on
`../cnn_cifar_resnet8`, changed the time by less than 1 %. Files: `results/<board>/symbex_seeds_*_dec14.json` (vertical: `results/s3/symbex_seeds_s3_swar_vertical_*_dec14.json`; with the smaller work block of Dec 15, flash and weights in RAM: `results/s3/symbex_seeds_s3_swar*_vertical_*_ramfix.json`),
`results/<pc|s3>/tflite_*_pt.json` (INT8 from the PyTorch FP32 network), `results/<pc|s3>/espdl_*`,
`results/pc/fp32_pc_*_pt.json`, `results/studies/lowbit.json`, `results/s3/lowbit_esp_nn_s3_flash.json`.

## Earlier results (October-November 2026)

### ESP32-S3, 240 MHz

Models of the previous split; the current split, on the classic ESP32:
[below](#retrained-on-the-current-split-classic-esp32-november).

| | Original shape (32-64-128) | | **Resized for binary (32-32-128)** | |
|---|---|---|---|---|
| | **SYMBEX binary** | TFLite INT8 | **SYMBEX binary** | TFLite INT8 |
| F1 (VOC 2007 test persons) | **31.0 %** | 30.2 % | **31.2 ± 0.7 %** | 30.1 ± 0.2 % |
| Latency | **160.8 ms** | 379.1 ms | **126.3 ms** | 256.9 ms |
| Speed-up | **2.36×** | | **2.03×** | |
| Flash | **52.3 KB** | 315.7 KB | **41.2 KB** | 236.1 KB |
| RAM (with the 27 KB input image, as in the arena) | **81 KB** * | 223.3 KB (arena) | **79 KB** | 222.6 KB (arena) |
| Same result as its PC reference | **100 %** | 90 % | **100 %** | 88 % |

\* measured on the classic ESP32 with the same setting (no counting table): the buffers depend only on the shape.

**On the classic ESP32** (ESP32-D0WD-V3, 240 MHz, one core, no PSRAM) the resized binary detector runs in **226.3 ms**
(32-32-128, 3 seeds: 226.31-226.34 ms; lut16 counting, weights in flash, 143 KB of RAM), every seed 100 % equal to its
simulation on 1,000 test images; the original shape, in **296.2 ms** with the same setting. With the weights in RAM:
210.74 ± 0.02 / 275.05 ± 0.02 ms (184 / 197 KB of RAM); without the 64 KB counting table (swar): 274.50 ± 0.02 /
364.68 ± 0.02 ms (79 / 81 KB); both shapes over 3 seeds, retrained on the current split. Flash is the number to
report (a real deployment keeps the weights there); RAM is 7 % faster. Step by step (previous-split models, seed 42,
`tools/dev/fine_profile.py --plain`, 100 images; captures for
32-32-128 in [flash](results/esp32/fine_profile_esp32_lut16_flash_c32-32-128_b1-2-2_w40_e100_s42.txt) and
[RAM](results/esp32/fine_profile_esp32_lut16_ram_c32-32-128_b1-2-2_w40_e100_s42.txt), for 32-64-128 in
[flash](results/esp32/fine_profile_esp32_lut16_flash_c32-64-128_b1-2-2_w40_e100_s42.txt) and
[RAM](results/esp32/fine_profile_esp32_lut16_ram_c32-64-128_b1-2-2_w40_e100_s42.txt)), the steps with 11-21 KB
of weights gain 10-11 % in RAM and those with 1.7-6.4 KB 4.7-6.8 %. We attribute the larger gain to the flash cache,
as in `../cnn_cifar_resnet8`, but moving the weights does not isolate the cause, and the 5 % on the smallest steps is
not explained (perhaps the code sharing the same cache; not measured). The
INT8 detector does not fit: its arena overflows the chip's RAM by 97 KB (original shape); for 32-32-128, by 87.9 KB
even with the arena cut to the 223 KB it needs (94.9 KB with the default 230 KB; `fomo_tflite.py --arena-kb 223`).

The resized shape is reported over 3 training seeds on both sides (42, 43, 44); the original shape, one seed. The
floating-point version of the same network reaches 32.0 % F1: **binarization costs about one point here**, and the
binary detector is as accurate as the INT8 one, or slightly more. Person detection in VOC at 96 × 96 is hard for networks this small — the
limit is the task, the same for every precision.

**On the Raspberry Pi Pico 2** (RP2350, 150 MHz, weights in flash, 3 seeds, every seed 100 % equal to its simulation):
32-32-128 runs in **338.5 ms** on the Hazard3 RISC-V cores (native popcount, 79 KB of RAM) and **416.4 ms** on the
Cortex-M33 (64 KB counting table, 143 KB). TFLite INT8 on the Pico 2 (CMSIS-NN on the M33) is not measured yet.

### Retrained on the current split (classic ESP32, November)

Both shapes trained again from scratch with the fixed split (`model.SPLIT_SEED`), seeds 42, 43 and 44, the same recipe
(person weight 40, 100 epochs), on a CPU (PyTorch 2.14.1, 16 threads; the previous models were trained on a GPU), and
measured with `fomo_symbex.py` on 1,000 test images (`results/esp32/symbex_seeds_esp32_*`):

| | 32-32-128 / 1-2-2 | 32-64-128 / 1-2-2 |
|---|---|---|
| Test F1 (calibrated threshold) | 29.8 ± 0.8 % (29.75, 28.98, 30.55) | **31.6 ± 0.1 %** (31.72, 31.54, 31.58) |
| Validation F1 | 31.9 ± 0.6 % | 32.5 ± 1.5 % |
| lut16, weights in flash | **226.32 ± 0.02 ms** | 296.21 ± 0.02 ms |
| lut16, weights in RAM | 210.74 ± 0.02 ms | 275.05 ± 0.02 ms |
| swar, weights in flash | 274.50 ± 0.02 ms | 364.68 ± 0.02 ms |
| Flash (weights + thresholds) | 41.2 KB | 52.3 KB |
| RAM (lut16 flash / lut16 RAM / swar) | 142.8 / 184.1 / 78.8 KB | 145.1 / 197.4 / 81.1 KB |
| Same result as the simulation | 100 %, every seed and setting | 100 %, every seed and setting |
| TFLite INT8, test F1 (PC) | 28.9 ± 0.8 % (29.44, 27.92, 29.28) | 30.2 % (one seed) |
| TFLite INT8, validation F1 | 29.6 ± 1.0 % | 30.0 % |

Latency and memory are those of the previous models of the same shapes, within 0.1 ms. The F1 changed: 32-32-128 is
1.4 points below its previous-split result (31.2 ± 0.7 %), and 32-64-128 is now ahead of it on the test images by
1.9 points. On the validation images, the only ones allowed to choose the shape, the gap is 0.6 points with a seed
spread of up to 1.5: not enough by itself to change the sizing choice below, made with one seed on the previous split.
In every run 4.0-4.9 % of the 1-bit latent weights end frozen (|w| > 1, `binary_health` in `train.json`).

The INT8 reference was retrained the same way (its own recipe: person weight 20, 60 epochs; `fomo_tflite.py`, TensorFlow
2.21 on the CPU; `results/pc/tflite_pc_*`). It does not fit the classic ESP32, so only its F1 on the PC is new; its
S3 latency and agreement with the PC above are from the previous-split models (the size, 236.1 / 315.7 KB, is the same).
It lost about as much as the binary detector: 32-32-128 is 1.3 points below its previous-split result (30.2 ± 0.2 %).
On the current split the binary detector stays ahead, by 0.9 points on 32-32-128 (29.8 ± 0.8 vs 28.9 ± 0.8 %, about
one seed spread) and 1.4 on 32-64-128 (one INT8 seed); on the validation images, by 2.3 and 2.5 points.

### Why detection binarizes so well here

- **Every cell answers yes or no.** Whether certain shapes are present in a region is exactly what 1-bit features express;
  classifying ten similar classes (CIFAR-10) needs the fine detail that 1 bit loses first.
- **FOMO turns detection into classification per cell.** It never asks the network for precise numbers (box
  coordinates), the part binary networks do worst.
- **The calibrated threshold.** A binary network tends to mark too many cells; moving one integer bias fixes it.

**Energy (classic ESP32, seed 42, weights in flash):** 96 mJ per frame at 226 ms (0.43 W, whole board at USB); the
INT8 model does not fit this board ([ENERGY.md](ENERGY.md)).

## Sizing the binary detector

`fomo_sizing.py` trains the same structure with other numbers of blocks and channels per stage (single seed: differences
of 1-2 F1 points are noise) and predicts the latency from the chip profiles of `tools/dev/count_bench.py`, calibrated with the
measured detector — the prediction for 32-32-128 was 125.5 ms, the chip measured 126.3 ms.

| Channels / blocks | Validation F1 (chooses) | Test F1 (reported) | S3 ms (predicted) | |
|---|---|---|---|---|
| 32-64-128 / 1-2-2 (the benchmark detector) | 30.4 % | 31.0 % | 160.8 | |
| **32-32-128 / 1-2-2** | **31.8 %** | **31.8 %** (3 seeds: 31.2 ± 0.7 %) | **125.5** | the best on validation, and 1.28× faster |
| 32-64-64 / 1-2-2 | 29.2 % | 31.0 % | 137.5 | |
| 32-32-32 / 1-2-2 | 29.9 % | 29.8 % | 96.3 | 1.67× faster |
| 16-32-64 / 1-2-2 | 28.9 % | 28.5 % | 59.7 | 2.69× faster |
| 32-64-128 / 2-2-2 | 31.2 % | 30.8 % | 197.7 | +0.8 on validation for 1.23× the time: within the noise of one seed |
| 32-64-128 / 1-2-1 | 27.6 % | 26.8 % | 140.3 | the second block of the last stage matters |

The variants are ranked on the **validation F1**: the 1,000 training images `fomo_train.py` keeps out of the training
to calibrate the threshold. The test F1 is reported, never used to choose. Ranked that way the choice holds:
32-32-128 / 1-2-2 is also the best of the 27 width variants on validation. (An earlier version of the study ranked on
the test F1; the chosen shape was then trained with two more seeds that took no part in the choice: 30.9 % on average,
against 31.8 % for the seed that chose it.) The validation F1 is slightly optimistic, because the threshold is
calibrated on those same images; it is equally so for every variant, which is enough to rank them, but the final
measure is still the test F1.

The middle stage needs few channels, the last stage and the stem pay their cost. The best shape differs from the
classifier's (`../cnn_cifar_resnet8`): it depends on the task, which is why it is measured and not assumed.

## Where the time goes (ESP32-S3, 32-32-128, 126.3 ms)

| Step | ms | % |
|---|---|---|
| thermometer + stem 24→32, 96×96 | 29.9 | 23.7 |
| block 0: conv 32→32, 48×48 | 36.4 | 28.8 |
| block 1: conv 32→32, stride 2 + OR pool + 1×1 | 13.7 | 10.9 |
| block 2: conv 32→32, 24×24 | 9.5 | 7.5 |
| block 3: conv 32→128, stride 2 + OR pool + 1×1 | 13.6 | 10.8 |
| block 4: conv 128→128, 12×12 | 23.0 | 18.2 |
| per-cell head | 0.15 | 0.1 |

Inside the library (`tools/dev/fine_profile.py`): counting bits is ~73 % of the time, at the speed the benchmarks measure.

## Reproduce

**Without training:** [`reference/`](reference/README.md) holds seed 42 of the resized detector (32-32-128), ready to compile or
measure, next to its INT8 model.

**Download the trained models:** the 3 seeds of the binary detector (32-32-128 / 1-2-2, current split) are on
Hugging Face, [symbex-lab/conv2d-fomo](https://huggingface.co/symbex-lab/conv2d-fomo): per seed the model (`.pth`),
the C header (standard engine by default; the vertical engine and its low-RAM option with a compile flag), the
training / export summaries and the measurement on the ESP32-S3 and the classic ESP32 (weights in flash and in RAM;
equal to the simulation 100 %), each with its date and SYMBEX-1 commit. `SHA256SUMS` checks the files.

```
pip install -U huggingface_hub
hf download symbex-lab/conv2d-fomo --local-dir conv2d-fomo
cd conv2d-fomo && sha256sum -c SHA256SUMS
```

From this folder (environment `env_bench`, with PyTorch on CUDA and TensorFlow):

```
python fomo_data.py                                          # Pascal VOC -> data/fomo_*.npz (once)
python fomo_train.py --channels 32-32-128 --blocks 1-2-2 --weight 40 --epochs 100
python fomo_export.py runs/c32-32-128_b1-2-2_w40_e100_s42    # integers, header, C check (100 %)
python ../../../tools/dev/fine_profile.py runs/c32-32-128_b1-2-2_w40_e100_s42 --board s3 --port /dev/ttyUSB0 --plain
python ../../../tools/dev/fine_profile.py runs/c32-32-128_b1-2-2_w40_e100_s42 --board esp32 --port /dev/ttyUSB0 --popcount lut16 --weights ram --plain  # weights flash|ram: the captures in results/esp32/
python fomo_symbex.py --channels 32-32-128 --seeds 3 --board esp32 --port /dev/ttyUSB0                   # train (if needed) + export + chip
python fomo_symbex.py --channels 32-32-128 --seeds 3 --board esp32 --port /dev/ttyUSB0 --weights ram
python fomo_symbex.py --channels 32-32-128 --seeds 3 --board esp32 --port /dev/ttyUSB0 --popcount swar
python fomo_symbex.py --channels 32-64-128 --seeds 3 --board esp32 --port /dev/ttyUSB0   # also: --weights ram, swar
python fomo_symbex.py --channels 32-32-128 --seeds 3 --board s3 --port /dev/ttyACM0 --usb --popcount swar  # native USB
python fomo_symbex.py --channels 32-32-128 --seeds 3 --board pico2_riscv --port /dev/ttyACM0             # Pico 2 (Hazard3)
python fomo_symbex.py --channels 32-32-128 --seeds 3 --board pico2_arm --port /dev/ttyACM0               # Pico 2 (M33)
python fomo_tflite.py --channels 32-32-128 --blocks 1-2-2 --board s3 --port /dev/ttyUSB0
python fomo_train.py --fp32 --channels 32-64-128 --blocks 1-2-2    # the floating-point reference
python fomo_train.py --fp32 --channels 32-32-128 --blocks 1-2-2 --weight 40 --epochs 100 --seed 42   # Dec 2026 FP32 (and 43, 44)
python fomo_tflite.py --from-torch runs/fp32_c32-32-128_b1-2-2_w40_e100_s42 --board s3 --port /dev/ttyACM1 --usb --images 1000
python fomo_espdl.py --ppq-python <esp-ppq python> --seed 42 --board s3 --port /dev/ttyACM1 --usb --weights flash --images 48
python fomo_lowbit.py ; python fomo_lowbit.py --chip-only --board s3 --port /dev/ttyACM1 --usb --weights flash
python fomo_symbex.py --channels 32-32-128 --seeds 3 --board s3 --summary --popcount swar --tag dec14   # summary of measured runs
python fomo_symbex.py --channels 32-32-128 --seeds 3 --board s3 --port /dev/ttyACM0 --usb --popcount swar --engine vertical   # the vertical engine
python fomo_sizing.py --phase depth ; python fomo_sizing.py --phase width
```

| File | What it does |
|---|---|
| `fomo_data.py` | Pascal VOC → 96 × 96 images, 12 × 12 grids of person centers |
| `model.py` | the binary detector (the binary pieces of `../cnn_cifar_resnet8/model.py`), its float version, the F1 score |
| `fomo_train.py` | trains a detector (binary or `--fp32`) and calibrates its threshold |
| `fomo_export.py` | the binary detector into lib_symbex through the CDT exporter, checked against the simulation |
| `fomo_symbex.py` | train + export + measure on the board, per seed; summary in `results/<board>/symbex_seeds_<board>_<popcount>[_ram][_<engine>]_<name>.json` (`--engine vertical`) |
| `fomo_tflite.py` | the same architecture in Keras → INT8 → TFLite Micro on the boards (`results/<pc|board>/tflite_*`) |
| `fomo_sizing.py` | the sizing study (`results/sizing/fomo_sizing.json`) |
| `fomo_espdl.py` | the FP32 network → ESP-DL INT8 (esp-ppq) → the boards (`results/<pc|board>/espdl_*`) |
| `fomo_lowbit.py` | INT8 / INT4 / INT2 QAT from the FP32 network (tools/lowbit) and their C on ESP-NN on the boards |

## Future work

- **Higher accuracy for every precision:** a larger input (128 × 128), more training data of persons at a distance.
- **Boxes, the binary way:** box sides as thermometer outputs (yes/no questions decoded by counting bits) instead of numbers.
- **The CDT:** detection as a CDT task (today the training runs in `fomo_train.py`, the export and the chip go through the
  CDT exporter and tools).
- **Same training budget:** the INT8 reference follows the floating-point recipe (person weight 20, 60 epochs, where it had
  already plateaued); the binary detector used weight 40 and 100 epochs. Training INT8 with the binary recipe too
  closes this difference.

## References

FOMO (Edge Impulse, 2022) · The PASCAL Visual Object Classes Challenge (Everingham et al., IJCV 2010) · TensorFlow Lite
Micro (David et al., MLSys 2021) · Binarized Neural Networks (Hubara et al., NeurIPS 2016) · FINN (Umuroglu et al.,
FPGA 2017) · FracBNN (Zhang et al., FPGA 2021).
