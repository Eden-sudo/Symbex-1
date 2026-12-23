# SYMBEX-1 documentation

*[Leer en español](../es/README.md)*

How SYMBEX-1 works, how to use it and what it measured. The [main README](../../README.md) has the summary; these pages
go into the details.

| Page | What it explains |
|---|---|
| [How it works](how-it-works.md) | Binary networks, counting bits instead of multiplying, folding everything into integer thresholds, bit-exactness |
| [CDT](cdt.md) | The compiler: from a PyTorch model to a checked C header, on the PC and on the chip |
| [Library](library.md) | lib_symbex: the layers, the hardware layer of each chip, how to add it to a project |
| [Results](results.md) | Every benchmark in one place: speed, flash, accuracy and energy against INT8, with the charts |
| [Methodology](methodology.md) | The measurement standard: what is compared against what (INT8, INT4 / INT2, another binary engine), the checklist every benchmark follows, how to repeat it |
| [The vertical engine](vertical.md) | Counting 128 windows at once: the fully binary ResNet-8 in 10.36 ms on the ESP32-S3 (7.70 / 6.44 ms with the optional compact / prepared modes), 3.0-4.9× faster than TFLite Micro INT8 and 1.44-2.32× faster than ESP-DL; the formula and the inference logic |
| [Hardware-aware CDT (design)](hardware-aware.md) | Proposal: a profile measured on any chip (or the PC / a Raspberry Pi) decides the int8 edges and the engine; the middle stays binary |

The diagrams are written in [Mermaid](https://mermaid.js.org/) inside the pages (GitHub draws them). Charts live in
[`assets/`](../assets/) and are generated from the result files of the benchmarks, so they can always be re-created.

## At a glance

SYMBEX networks against TensorFlow Lite Micro INT8 with the vendor's kernels (ESP-NN, CMSIS-NN), the deployment path
almost everyone uses, not the fastest INT8 possible (see [Results](results.md#how-fast-could-int8-be)): the same
network on the same chip. Every number is for a fully binary network (1-bit weights and activations in every layer)
unless it says *mixed* (int8 first layer and / or classifier; more accurate, shown apart as a reference).

The gap depends on the chip and on how well INT8 uses it (December 2026, current libraries, weights in flash). On the
classic ESP32, without SIMD, SYMBEX is 1.5-9.1× faster than TFLite Micro (ResNet-8 2.67×, the MLP 9.1×) and
5.2-16.9× faster than Espressif's ESP-DL, and the INT8 person detector does not fit at all. On the ESP32-S3, whose SIMD
unit speeds up INT8, SYMBEX's standard engine ties TFLite Micro on FOMO and loses on ResNet-8 (0.80×); the S3's own
[vertical engine](vertical.md) makes SYMBEX 1.9-5.2× faster than TFLite Micro and 1.1-4.9× faster than ESP-DL on every
convolutional network, 1D and 2D (ResNet-8 10.36 ms, 6.44 ms in the prepared mode). With the weights in RAM, the MLP's gap closes
to 1.37×. Energy per inference followed the speed in preliminary November 2026 runs (a USB meter read by eye), against the TFLite Micro of that month
([Results](results.md#energy-per-inference)). Accuracy is in [Results](results.md) and in each benchmark's README. The
charts use the December numbers (`python tools/dev/docs_charts.py`).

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
                           assets/ (charts)
```
