<p align="center">
  <img src="docs/assets/symbex-1-banner.jpg" alt="SYMBEX-1, binary neural networks for microcontrollers" width="100%">
</p>

<p align="center"><b>Binary neural networks, end to end, measured on real chips.</b></p>

<p align="center">
  <a href="https://github.com/Eden-sudo/Symbex-1/releases"><img src="https://img.shields.io/github/v/release/Eden-sudo/Symbex-1?color=14b8a6&label=release" alt="release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Eden-sudo/Symbex-1?color=0d9488&label=license" alt="license"></a>
  <a href="https://symbex-1.pages.dev/"><img src="https://img.shields.io/badge/website-symbex--1.pages.dev-0f766e" alt="website"></a>
  <a href="benchmarks/"><img src="https://img.shields.io/badge/chips-ESP32%20%7C%20ESP32--S3%20%7C%20RP2350%20%7C%20AVR-115e59" alt="chips"></a>
  <a href="https://github.com/Eden-sudo/Symbex-1/pulls"><img src="https://img.shields.io/badge/PRs-welcome-f97316" alt="PRs"></a>
  <a href="README.es.md"><img src="https://img.shields.io/badge/leer-en%20espa%C3%B1ol-334155" alt="leer"></a>
</p>

**SYMBEX-1 turns a neural network into a binary one (one bit per weight and per activation) and runs it in plain C
on a microcontroller.** You give it a PyTorch model (a dense one, or a network built from SYMBEX's binary layers), your data and your
chip's limits; it trains the binary network,
converts it to integer-only C, and checks on your board that the C gives exactly the answers of its simulation. It is
built for chips with a few hundred KB of RAM and no floating point, where an INT8 model is too big or too slow.

## How you use it

1. **Describe the job** in a `symbex.toml`: the network, the data and the chip's limits
   ([`tools/configs/example.toml`](tools/configs/example.toml) has every option, commented).
2. **Run the CDT**, SYMBEX's compiler ([docs/en/cdt.md](docs/en/cdt.md)), from `tools/`: `python cdt.py symbex.toml`. It trains
   the binary network, folds scale and BatchNorm into one integer threshold per output, writes a C header, and checks
   the C against the model's integer simulation on the PC and, with a board connected, on the chip.
3. **Add it to your firmware**: copy [`lib_symbex`](Symbex1_PIO/lib/lib_symbex/) and the generated header into your
   project (PlatformIO or any C toolchain) and call the inference function. Every exported model, dense or
   convolutional, has the same single call, `symbex_mlp_infer` (the name is historical: the first models were MLPs);
   [`Symbex1_PIO/src/main.cpp`](Symbex1_PIO/src/main.cpp) is a complete example:

   ```c
   #include "model_symbex.h"   // written by the CDT: weights, thresholds, buffers; it includes lib_symbex

   int cls = symbex_mlp_infer(input);   // input: SYMBEX_MLP_N_INPUTS uint8_t values (pixels or samples)
   ```

**Supported:** dense layers, 1D and 2D convolutions, residual shortcuts, max pooling; optionally an int8 first layer
and a pooled int8 classifier. The CDT binarizes a dense PyTorch model by itself; convolutional networks are written
with SYMBEX's binary layers (see the [benchmarks](benchmarks/)). **Not yet:** depthwise convolutions, recurrent layers.
**Chips:** ESP32, ESP32-S3 (with a second engine for its SIMD unit), Raspberry Pi Pico 2 / RP2350 (Cortex-M33 and
Hazard3 RISC-V cores), AVR (Arduino Uno), and any C compiler on a PC.

## Quick start

To try it in five minutes (each block starts at the repository root):

```
# the library on your board (PlatformIO): the example must print "8/8 equal to the PC simulation"
(cd Symbex1_PIO && pio run -t upload && pio device monitor -b 115200)

# the library tests (gcc)
python Symbex1_PIO/lib/lib_symbex/tests/run_tests.py

# a model through the CDT, then on a board (both from tools/)
cd tools
python cdt.py symbex.toml
python chip_test.py <output folder> --board esp32 --port /dev/ttyUSB0
```

Requirements: Python with PyTorch; gcc; PlatformIO and pyserial for the chip; TensorFlow for the INT8 baselines.

## What's different

Binary networks are not new: they have run on FPGAs (FINN), on phones (daBNN, Larq) and on microcontrollers (eBNN,
McDanel et al. 2017; ultracompactBNN, Daghero et al. 2021; CBin-NN, Sakr et al. 2024). What SYMBEX-1 adds:

- **Checked, not trusted.** Every exported model is compared bit by bit with its integer simulation, on the PC and on
  the chip, and must agree on 100 % of the inputs checked.
- **Measured against what people deploy.** Every number below is the same network measured against TensorFlow Lite
  Micro INT8 on the same chip: four processor cores of three architectures (Xtensa, Arm Cortex-M33, RISC-V), three
  seeds, the test set used once. The Arduino Uno's AVR, where TFLite Micro does not run, is shown on its own.

## Why binary?

A microcontroller has a few hundred KB of RAM, a few MB of flash, and often no SIMD or floating-point unit. An INT8
network multiplies and adds one byte for every weight. A binary network keeps **one bit** per weight and turns each
multiplication into a bit operation and a count:

- **8× less memory for the weights than INT8** (32× less than FP32): ResNet-8 needs 24 KB of flash instead of 96 KB.
- **Counting instead of multiplying.** 32 to 128 weights at a time: XOR or AND, then a bit count. On a chip without
  SIMD, like the classic ESP32, that arithmetic is 11-17× cheaper than int8 multiply-accumulate (measured with
  `tools/dev/count_bench.py`).
- **No floating point at all.** Scale, BatchNorm and the activation fold into one integer threshold per output:
  `bit = (count >= T)`.

> [!IMPORTANT]
> **Binary networks do not replace INT8: the two optimize different things.** INT8 is the comparison that matters
> because it is what almost everyone deploys, and it keeps the accuracy of the floating-point model. One bit per weight
> gives some of it away, from nothing to more than ten points depending on the task (see the table below), in exchange
> for **8× smaller weights and bit operations instead of multiplications**. SYMBEX is for when latency, memory or a
> very small chip matter more than the last points of accuracy. The charts below show exactly how much each side
> gives up.

Between the two sit INT4, INT2 and ternary networks. [`tools/lowbit`](tools/lowbit/) trains and measures them on the
same chips with ESP-NN multiply-accumulate kernels and our own packing. Those numbers come from our own code, not from
an official toolchain, so they are exploratory baselines, not an objective comparison; they are useful to see where
each bit width sits.

| Binary is a good fit | INT8 is the better choice |
|---|---|
| The chip has no SIMD (classic ESP32, small RISC-V, AVR) | The chip has a strong int8 SIMD unit and plenty of RAM |
| The INT8 model does not fit in the chip | Every point of accuracy matters |
| Yes/no questions: detection, presence, wake-up | Many classes that differ only in fine detail (like CIFAR-10) |
| A tight latency budget, or many inferences per second | |

## What we measured

### ResNet-8: speed bought with accuracy

Each point is one network: higher is more accurate, further left is faster. The latency is measured on the chip; the
accuracy is the model's on the 10,000 test images, on the PC (on the chip, SYMBEX gives its simulation's class on 100 %
of the images, TFLite Micro the PC interpreter's on 98.1 %). The line joins the points no other point beats on both
axes; "vertical" is SYMBEX's engine for the ESP32-S3's SIMD unit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pareto_resnet8_dark.svg">
  <img alt="ResNet-8 on CIFAR-10, accuracy against latency on the ESP32-S3 and the ESP32: SYMBEX vs. INT8" src="docs/assets/pareto_resnet8.svg">
</picture>

- **INT8 is the most accurate:** the official MLPerf Tiny model reaches 87.0 % on CIFAR-10. The fully binary ResNet-8
  reaches 71.3 %, and 76.7 % with an 8-bit first layer and classifier: 10 to 16 points less.
- **Binary is much faster:** on the ESP32-S3, 9.70 ms against 52.0 ms (5.4×) with the [vertical engine](docs/en/vertical.md), and 6.02 ms (8.6×) in its
  prepared mode (217 KB of RAM);
  on the classic ESP32, 48.6 ms against 717.8 ms (14.8×) with the vertical engine's compact mode (200 KB of RAM; the
  standard engine 62.5 ms, 79 KB); on the Raspberry Pi Pico 2 (Cortex-M33), 67.8 ms against
  453 ms with CMSIS-NN (6.7×).
- **And much smaller:** 24-29 KB of flash against 96 KB.

TFLite Micro is the INT8 path almost everyone uses, not the fastest INT8 possible: Espressif's ESP-DL runs ResNet-8 in
14.8 ms on the ESP32-S3 (a quick check, not on the chart). The vertical engine is still faster there: 1.53× with the
weights in flash, and against ESP-DL with its weights in RAM (9.8 ms, 147 KB) 1.39× in the compact mode (7.07 ms, 138 KB
of working RAM, weights in flash) and 1.63× in the prepared mode (6.02 ms, 217 KB); [Results](docs/en/results.md#how-fast-could-int8-be) has the comparison and what is not measured yet.

### The MLP: one bit against INT8, INT4 and INT2

One network for every method (784-128-512-10, the same recipe, validation split, 3 seeds), Fashion-MNIST on the
ESP32-S3, December 2026 libraries: low-bit integers are 1.4-2.3 points more accurate (INT8 QAT 90.17 %, binary
87.91 %); with the weights in flash binary is 40× faster than INT8 (0.279 against 11.29-11.45 ms), with the weights in
RAM ESP-NN called directly is 1.07× faster than SYMBEX's standard engine (0.255 against 0.273 ms; TFLite Micro 0.375 ms).
Details: [mlp_fashion](benchmarks/mlp/mlp_fashion/README.md), section 0.

### Every benchmark, side by side

The same network on the same chip, binary against TFLite Micro INT8:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speedup_dark.svg">
  <img alt="SYMBEX speed-up over TensorFlow Lite Micro INT8 per benchmark and chip" src="docs/assets/speedup.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/flash_dark.svg">
  <img alt="Flash used by each model, SYMBEX vs. INT8" src="docs/assets/flash.svg">
</picture>

| Benchmark | Accuracy, SYMBEX / INT8 | Speed | Memory |
|---|---|---|---|
| [ResNet-8](benchmarks/conv2d/cnn_cifar_resnet8/), CIFAR-10 images | 76.7 / 87.0 % | 5.0-8.6× (ESP32-S3, by the RAM used) to 14.8× (ESP32) faster | 29 / 96 KB flash |
| [FOMO](benchmarks/conv2d/fomo_voc_person/), person detection | **F1 31.2 / 30.1 % (INT8 trained with a smaller budget)** | 2.0× faster (ESP32-S3); only SYMBEX fits the ESP32 | 41 / 236 KB flash |
| [MLP](benchmarks/mlp/mlp_fashion/), Fashion-MNIST | 87.5 / 89.8 % | 28× (flash) and 2.1× (RAM) on the ESP32-S3, 8.8× on the ESP32 (to re-measure: 13.4× with the current library, energy run) | 27 / 187 KB flash |
| [1D convolutions](benchmarks/conv1d/har_ultracompact/), activity recognition | INT8 9-23 points better (worst on the smallest network) | 5.3-10.4× (ESP32), 1.47-1.90× (ESP32-S3) | 7-10× less flash |
| [ECG](benchmarks/conv1d/ecg_mitbih/), arrhythmia beats (inter-patient) | balanced 67-75 / 71-72 %, tied within the spread | 6.0-13.4× (ESP32), 2.0-12.6× (Pico 2 M33, flash; 3.0× for l with both in RAM), 1.04-1.59× (ESP32-S3) | 6.6-8.6× less flash |
| [Digits](benchmarks/mlp/mlp_digits/), on an Arduino Uno | 94.5 % (FP32 on the same input 94.4 %) | 5.3 ms on a 16 MHz AVR | 3.4 KB flash, 0.21 KB RAM |

Against another binary library, ultracompactBNN (Daghero et al. 2021), in its own simulated RISC-V processor, SYMBEX
needs 1.07-1.37× fewer instructions on its four networks. Every table, chip and seed:
[docs/en/results.md](docs/en/results.md).

## What we learned

1. **Binary pays most where the chip has no SIMD.** On the classic ESP32, counting bits is an order of magnitude
   cheaper than multiplying bytes (5.3-14.8× on whole networks). On the ESP32-S3, whose SIMD unit speeds up INT8, the
   standard engine wins by 1.0-2.0× on convolutional networks, and beating Espressif's own INT8 library took a dedicated
   engine (vertical: 5.0-8.6× faster than TFLite Micro on ResNet-8, depending on its RAM).
2. **Binary does not replace INT8 on fine-grained classification.** On CIFAR-10 even the best binary recipe stays 10
   points behind. A [study](benchmarks/experiments/training_gap/) found the cause is mostly capacity, not training: the
   binary ResNet-8 fits 72 % of its training images, its full-precision twin 92 %.
3. **Detection and yes/no tasks binarize well.** The binary person detector is as accurate as the INT8 one (trained with a smaller budget), 2× faster
   on the ESP32-S3, 6× smaller, and the only one that fits the classic ESP32. On ECG beats (four AAMI classes, test
   patients never seen in training) binary and INT8 are tied within one standard deviation, with different errors.
4. **Size the network for binary.** Its best shape is not the INT8 one: a narrow first layer and wide binary layers
   (MLP 784-128-512-10), thinner early stages and a wider last one (ResNet-8 16-32-128: +1.8 points at the same speed).
5. **An 8-bit input deserves an 8-bit first layer.** For pixels (ResNet-8) and the accelerometer (1D), an int8
   first layer is more accurate, and faster wherever the chip has SIMD.
6. **Per byte, low-bit integers are more accurate.** INT2 and INT4 beat one bit at the same model size; one bit wins
   speed and the smallest chips.
7. **Exact, or it does not count.** Every model is checked bit by bit: the C on the PC and on the chip must equal the
   integer simulation, input by input.

## How it works

The engine, step by step:

1. **Every layer is binary.** Weights and activations are one bit. A convolution is a bit count (AND or XOR followed
   by popcount); a residual shortcut is an OR of bits; pooling is an OR.
2. **The input becomes bits too.** Each pixel enters as a thermometer (8 levels per color), so the first layer is binary
   like the rest. Dense networks read the uint8 input directly (8 bits × 1-bit weights). Optionally, the first layer and
   the classifier stay int8 (more accurate, see above).
3. **Everything else folds into integers.** Scale, BatchNorm and the activation collapse into one integer threshold per
   output: `bit = (count >= T)`. No floating point at inference.
4. **The counting method is chosen per chip.** A native popcount instruction where there is one, a 64 KB table or SWAR
   on the ESP32, the SIMD multiplier on the ESP32-S3. `count_bench.py` measures them; the library picks the fastest.
5. **Bit-exact, always.** The compiled C, on the PC and on the chip, must reproduce the integer simulation of the model
   100 % on every input checked (the validation set): every exported model is checked, every time.

[docs/en/how-it-works.md](docs/en/how-it-works.md) explains it with diagrams.

## Methodology

The full standard, the references and how to repeat a benchmark: [docs/en/methodology.md](docs/en/methodology.md). In short:

- **Same architecture** whenever SYMBEX is compared with INT8 (the official MLPerf model, or the same network trained
  with the same recipe); a resized binary network is compared with INT8 resized the same way.
- **Independent baseline:** INT8 through the official TensorFlow Lite converter and TensorFlow Lite Micro, in a
  separate environment that imports nothing from SYMBEX.
- **Measured on the chip:** medians over 1000 inferences, one core, at the stock clock (240 MHz on the ESP32 chips,
  150 MHz on the Pico 2); RAM measured on the chip.
- **Internal SRAM only:** the working memory of every method stays in the chip's own SRAM (a few hundred KB), never in
  external PSRAM: every chip has it, it is fast, and TFLite Micro / ESP-DL are measured the same way. "Does not fit"
  means "does not fit in the internal SRAM" ([why](docs/en/methodology.md#internal-sram-first)). A faster engine is
  always shown with the RAM it costs.
- **Three seeds for both methods** (42, 43, 44; except the published MLPerf Tiny model, a single one): accuracy as mean ±
  standard deviation.
- **Validation split:** every choice (checkpoint, threshold, variant, shape) is made on a validation split carved out
  of the training data; the test set is evaluated once. A review found places where the test set had been used for
  selection; they were fixed and the affected figures re-measured (October 2026).

## Current state and next steps

Done: fully binary 2D and 1D convolutions, dense networks, four chips and five processor cores (ESP32, ESP32-S3,
both cores of the Raspberry Pi Pico 2, the Arduino Uno's AVR), the vertical engine for the ESP32-S3, and the int8 first layer and classifier as options (November
2026).

- **Energy (Nov 14-15, 2026):** measured with a USB power meter, one 10-minute run each ([ResNet-8](benchmarks/conv2d/cnn_cifar_resnet8/ENERGY.md)):
  one image costs 6.6× less energy than TFLite Micro INT8 on the ESP32-S3 (7.2 vs 47.7 mJ) and 13× less on the classic
  ESP32 (22 vs 296 mJ). On the classic ESP32 the other benchmarks too: MLP 11×, HAR 8.7×, ECG 8.0× less energy per
  inference; FOMO 96 mJ per frame, where TFLite Micro does not fit. On the S3 every benchmark uses less energy too:
  MLP 25×, FOMO 2.0×, HAR 1.8×, ECG 1.4×, ResNet-8 with the prepared engine 10.5× (4.5 mJ)
  ([docs/en/results.md](docs/en/results.md#energy-per-inference)).

Next:

- **One library version:** re-measure every result with the current lib_symbex (some tables come from earlier
  versions, for example the MLP on the classic ESP32).
- **Energy on the Pico 2.**
- **ESP-DL** as a full INT8 baseline (3 seeds, the whole test set, every benchmark).
- **FOMO re-trained** on the new fixed validation split.

## Repository layout

```
Symbex1_PIO/               PlatformIO project
  lib/lib_symbex/          the C engine (include/, src/, hal/), and tests/run_tests.py (bit-exact tests, every HAL)
  src/main.cpp             minimal example: a demo network checked against its PC simulation on your board
tools/
  cdt.py                   the CDT: configuration (TOML) -> train -> export -> validate -> chip
  chip_test.py             runs an exported model on a board: exactness, accuracy, latency per layer, RAM
  compiler_core/           the library behind the CDT
  configs/                 example.toml: every option, commented
  lowbit/                  INT8 / INT4 / INT2 baselines (Brevitas, ESP-NN kernels) for any benchmark
  dev/                     developer tools: fine_profile.py (time per library function), count_bench.py (raw
                           arithmetic of each chip), train_bench.py
benchmarks/                reproducible comparisons against TensorFlow Lite Micro: mlp/, conv1d/, conv2d/, experiments/
tests/                     Python tests (pytest -q from the root)
docs/                      documentation: en/ (English: how-it-works, cdt, library, results, ...), es/ (Spanish),
                           assets/ (charts), preprint/
```

## Previous versions

Version 2 reported results on the scikit-learn Digits dataset with the `gated` and `bitslice` methods. During the
version 3 review, errors were found in those methods; those results are not reported until the methods are rebuilt and
re-measured. The first convolutional engine of version 3 (with a learned int8 first layer) has been replaced by the fully
binary engine above.

## Related research

These papers provide background on binary and ternary networks, embedded inference, and TinyML benchmarks. They are
not direct performance comparisons with SYMBEX; models, hardware, and measurement conditions differ.

- Daghero et al., [Ultra-compact Binary Neural Networks for Human Activity Recognition on RISC-V Processors](https://arxiv.org/abs/2205.12781) — compact binary inference and the library used in the planned HAR comparison.
- McDanel et al., [Embedded Binarized Neural Networks](https://arxiv.org/abs/1709.02260) — binary inference under embedded memory constraints.
- Daghero et al., [Human Activity Recognition on Microcontrollers with Quantized and Adaptive Deep Neural Networks](https://arxiv.org/abs/2209.00839) — quantized models for activity recognition.
- [MLPerf Tiny Benchmark](https://arxiv.org/abs/2106.07597) and [MicroNets](https://arxiv.org/abs/2010.11267) — TinyML benchmarking and microcontroller architectures.
- [XNOR-Net](https://arxiv.org/abs/1603.05279), [Bi-Real Net](https://arxiv.org/abs/1808.00278), and [ReActNet](https://arxiv.org/abs/2003.03488) — binary convolution and network design.
- [Binary Neural Networks: A Survey](https://arxiv.org/abs/2004.03333) and [daBNN](https://arxiv.org/abs/1908.05858) — binary-network background and inference on ARM.
- [Ternary Weight Networks](https://arxiv.org/abs/1605.04711) and [Unrolling Ternary Neural Networks](https://arxiv.org/abs/1909.04509) — ternary weights and specialized implementations.
- [Accelerating TinyML Inference on Microcontrollers through Approximate Kernels](https://arxiv.org/abs/2409.16815) — approximate kernels for microcontrollers.

## Citation

A preprint describing SYMBEX-1 is in preparation; the reference will be added here.

## Contributors

Carlos Duarte (Edén) -- Panama -- GitHub: [Eden-sudo](https://github.com/Eden-sudo)
Obed Gonzales -- GitHub: [Obed0101](https://github.com/Obed0101) -- test suite, low-bit baselines, validation split review
Abrahan Aparicio -- GitHub: [abrahandejesusaparicio-code](https://github.com/abrahandejesusaparicio-code) -- FOMO person
detection on the classic ESP32

Spanish version: [README.es.md](README.es.md) -- License: see [LICENSE](LICENSE).
