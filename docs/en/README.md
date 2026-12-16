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
| [The vertical engine](vertical.md) | Counting 128 windows at once: ResNet-8 in 9.69 ms on the ESP32-S3 (7.10 / 6.01 ms with the optional compact / prepared modes), 3.2-5.2× faster than TFLite Micro INT8 and 1.54-2.49× faster than ESP-DL; the formula and the inference logic |
| [Hardware-aware CDT (design)](hardware-aware.md) | Proposal: a profile measured on any chip (or the PC / a Raspberry Pi) decides the int8 edges and the engine; the middle stays binary |

The diagrams are written in [Mermaid](https://mermaid.js.org/) inside the pages (GitHub draws them). Charts live in
[`assets/`](../assets/) and are generated from the result files of the benchmarks, so they can always be re-created.

## At a glance

SYMBEX networks against TensorFlow Lite Micro INT8 with the vendor's kernels (ESP-NN, CMSIS-NN), the deployment path
almost everyone uses, not the fastest INT8 possible (see [Results](results.md#how-fast-could-int8-be)): the same
network on the same chip.

The gap depends on the chip and on how well INT8 uses it (December 2026, current libraries, weights in flash). On the
classic ESP32, without SIMD, SYMBEX is 1.5-9.1× faster than TFLite Micro (ResNet-8 2.47×, the MLP 9.1×) and
5.2-16.9× faster than Espressif's ESP-DL, and the INT8 person detector does not fit at all. On the ESP32-S3, whose SIMD
unit speeds up INT8, SYMBEX's standard engine only ties TFLite Micro on ResNet-8 and FOMO; the S3's own
[vertical engine](vertical.md) makes SYMBEX 2.0-5.3× faster than TFLite Micro and 1.1-5.1× faster than ESP-DL on every
convolutional network, 1D and 2D (ResNet-8 9.69 ms, 6.01 ms in the prepared mode). With the weights in RAM, the MLP's gap closes
to 1.37×. Energy per inference followed the speed in the November 2026 runs, against the TFLite Micro of that month
([Results](results.md#energy-per-inference)). Accuracy is in [Results](results.md) and in each benchmark's README. The
charts are being redrawn with the December numbers (`python tools/dev/docs_charts.py`).
