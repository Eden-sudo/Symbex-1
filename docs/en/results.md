# Results: every benchmark in one place

*[Leer en español](../es/results.md)*

Each benchmark compares a binary SYMBEX network against INT8 on the same chip and with the same architecture.

**Fully binary and mixed.** A *fully binary* network has 1-bit weights and 1-bit activations in every layer; only the
raw input keeps its bytes (a thermometer of bits for images, or the bytes read by a ±1 first layer for the dense and
1D networks), and the class scores are integers. A *mixed* network keeps int8 weights in the first layer, the
classifier or both. Mixed networks are more accurate (ResNet-8: +5.4 points) and sometimes faster, but every table
here shows the fully binary network as the baseline; a mixed network appears only in its own, labelled row.
The INT8 side is the official TensorFlow Lite Micro model or, where no official model exists, the same network trained
with the same recipe. All the rules come from the [methodology](methodology.md):

- the results are means over 3 seeds (42, 43, 44) for both methods, except the published MLPerf Tiny model (one model);
- every choice is made on a validation split, and the test set is used once;
- the weights are in flash unless the table says otherwise;
- on every board, the chip gives **the same output as the integer simulation on 100 % of the inputs checked** (the
  validation set).

**What INT8 means here.** The INT8 side is the deployment path almost everyone uses: TensorFlow Lite Micro with the
vendor's optimized kernels (Espressif's ESP-NN on the ESP32s, Arm's CMSIS-NN on the Pico 2's Cortex-M33). It is not the
fastest INT8 possible: on the ESP32-S3, Espressif's ESP-DL is faster than SYMBEX's standard engine, and SYMBEX's
vertical engine beats ESP-DL; [How fast could INT8 be?](#how-fast-could-int8-be) measures both. Energy per inference
is measured on both ESP32 boards ([Energy per inference](#energy-per-inference)).

This page gives the headline of each benchmark. The details, the commands and the raw files are in each benchmark's
README.

## Speed, flash and RAM

The numbers below were measured in December 2026 with the current libraries on both sides: `lib_symbex` and
TensorFlow Lite Micro with ESP-NN 1.6.0 (esp-tflite-micro 1.4.1; 1.4.4, tried on ResNet-8, changes the time by less than 1 %) and ESP-DL 3.3. ESP-NN 1.6.0 made INT8 much faster
on the ESP32s than the October numbers (ResNet-8 on the classic ESP32: 717.8 → 120.1 ms), so the speed-ups are smaller
than in the first versions of this page, and they are the ones that hold today.

Every run on one core, at 240 MHz on both ESP32s and 150 MHz on the Pico 2. SYMBEX and INT8 always have their weights in
the same place: flash, unless the row says RAM. On the ESP32-S3 the SYMBEX row is its fastest exact engine: the
vertical engine (the S3's own, [The vertical engine](vertical.md)) for the convolutional networks, the standard engine
for the MLP.

| Benchmark | Chip | Weights in | Latency, SYMBEX / INT8 | Speed-up | Flash, SYMBEX / INT8 | RAM, SYMBEX / INT8 |
|---|---|---|---|---|---|---|
| ResNet-8 ¹, vertical engine | ESP32-S3 | flash | 10.36 / 31.28 ms | **3.0×** | 24.3 / 96.2 KB | 62.6 / 102.2 KB |
| ResNet-8 ¹, vertical prepared ² | ESP32-S3 | flash | 6.44 / 31.28 ms | **4.9×** | 24.3 / 96.2 KB | 238.0 / 102.2 KB |
| ResNet-8 ¹, standard engine | ESP32-S3 | flash | 39.19 / 31.28 ms | 0.80× (TFLite faster) | 24.3 / 96.2 KB | 14.8 / 102.2 KB |
| ResNet-8 ¹, vertical compact ² | ESP32 | flash | 44.94 / 120.14 ms | **2.67×** | 24.3 / 96.2 KB | 214.6 / 75.1 KB ³ |
| ResNet-8 ¹, standard engine | ESP32 | flash | 63.25 / 120.14 ms | **1.90×** | 24.3 / 96.2 KB | 78.6 / 75.1 KB ³ |
| *ResNet-8, mixed ¹*, vertical engine | ESP32-S3 | flash | 9.69 / 31.28 ms | **3.2×** | 29.0 / 96.2 KB | 54.2 / 102.2 KB |
| *ResNet-8, mixed ¹*, vertical compact ² | ESP32 | flash | 48.61 / 120.14 ms | **2.47×** | 29.0 / 96.2 KB | 199.9 / 75.1 KB ³ |
| FOMO person detection (32-32-128), vertical engine | ESP32-S3 | flash | 49.45 / 126.58 ms | **2.56×** | 41.2 / 237.1 KB | 206 / 229 KB |
| FOMO person detection, standard engine | ESP32-S3 | flash | 126.35 / 126.58 ms | 1.00× (a tie) | 41.2 / 237.1 KB | 79 / 229 KB |
| FOMO person detection | ESP32 | flash | 226.32 ms / does not fit | **only SYMBEX runs** | 41.2 / 237.1 KB | 143 KB ³ / does not fit |
| MLP (Fashion-MNIST, 784-128-512-10) | ESP32-S3 | flash | 0.279 / 11.45 ms | **41×** | 27.3 / 187.0 KB | 4.7 / 6.7 KB |
| MLP (Fashion-MNIST, 784-128-512-10) | ESP32-S3 | **RAM** | 0.273 / 0.375 ms | **1.37×** | 27.3 / 187.0 KB | 32.0 / 194 KB (with the weights) |
| MLP (Fashion-MNIST, 784-128-512-10) | ESP32 | flash | 3.41 / 31.10 ms | **9.1×** | 27.3 / 187.0 KB | 4.4 / 6.7 KB |
| Activity recognition (1D), 4 networks, vertical engine | ESP32-S3 | flash | 0.34-1.69 / 0.66-7.04 ms | **1.9-4.6×** | 0.7-5.6 / 7.3-42.5 KB | 10.2-22.6 / 2.9-26.0 KB |
| Activity recognition (1D), 4 networks | ESP32 | flash | 0.55-8.43 / 1.33-18.38 ms | **1.8-2.4×** | 0.7-5.6 / 7.3-42.5 KB | 3.3-7.4 / 10.9-25.9 KB |
| Activity recognition (1D), 4 networks | Pico 2, Cortex-M33 (CMSIS-NN) | flash | 0.82-11.61 / 2.71-78.04 ms | **3.3-7.9×** | 0.7-5.6 / 7.3-42.5 KB | see the benchmark |
| ECG beats (1D), 3 networks, vertical engine | ESP32-S3 | flash | 0.88-4.09 / 3.09-21.45 ms | **3.5-5.2×** | 1.3-10.1 / 11.4-68.6 KB | 14.7-28.8 / 8.7-45.9 KB |
| ECG beats (1D), 3 networks | ESP32 | flash | 3.14-23.81 / 4.63-53.03 ms | **1.5-2.2×** | 1.3-10.1 / 11.4-68.6 KB | 6.8-10.5 / 23.2-41.2 KB |
| ECG beats (1D), 3 networks | Pico 2, Cortex-M33 (CMSIS-NN) | flash ⁴ | 5.71-30.36 / 11.66-383.44 ms | **2.0-3.0×** ⁴ | 1.3-10.1 / 11.4-68.6 KB | see the benchmark |

- **Flash** is the whole model: weights, thresholds and scales for SYMBEX, the `.tflite` file for INT8.
- **RAM** is what the model uses while it runs. For SYMBEX, that is the buffers, the input and the stack, measured on
  the chip. For INT8, it is TFLite Micro's arena, which also holds the input.
- The 1D rows are ranges from the smallest network to the largest: Daghero's four for activity recognition, the
  three (s / m / l) of the ECG benchmark. The speed-up range is per network, so its ends need not be the ratio of the
  latency ranges.
- ¹ ResNet-8 fully binary: thermometer input, every layer binary, Adam; 71.28 ± 0.81 % on the test set against
  86.97 % for the MLPerf Tiny INT8 model. Its S3 rows were measured in November 2026 (3 seeds) and checked again on
  December 15 (seed 42, within 3 %); its ESP32 rows on December 15 (3 seeds). Mixed: the current recipe, an int8 first
  layer on the pixels, Bop for the binary weights and a pooled int8 classifier (the CDT's `--variant
  int8stem_pool2`), 76.68 ± 0.34 % ([the benchmark](../../benchmarks/conv2d/cnn_cifar_resnet8/README.md)).
- ² Compact and prepared are optional modes of the vertical engine: they build lists (compact) or lists and
  thresholds (prepared) in RAM when the model loads, trading RAM for speed. On the S3 compact runs the fully binary
  ResNet-8 in 7.70 ms (150.8 KB). On the classic ESP32 the default vertical engine takes 50.47 ms (126.4 KB); prepared
  does not fit its data RAM. The mixed network: S3 compact 7.10 ms (137.9 KB), prepared 6.01 ms (216.9 KB), a low-RAM
  build (`-DSYMBEX_BOOL_VERTICAL_LOW_RAM`) 10.46 ms with 45.8 KB; ESP32 vertical 54.55 ms (116.2 KB).
- ³ On the classic ESP32, SYMBEX counts bits with a 64 KB table in RAM, the fastest method there.
- ⁴ On the Pico 2 the 68.6 KB TFLite model of the large ECG network does not fit the chip's 16 KB flash cache: in
  flash it runs in 383 ms (12.6×); with both models in RAM, 29.60 against 89.52 ms (3.0×), which is the fair number.
  On the M33 SYMBEX adds its 64 KB bit-count table. The Pico 2 INT8 side is TFLite Micro with CMSIS-NN, built in
  November 2026.
- The dense layers also have a vertical engine, still an experiment outside `lib_symbex`: it runs the MLP on the S3 in
  0.153 ms with the weights in flash or in RAM (75× / 2.45× faster than TFLite;
  [the benchmark](../../benchmarks/mlp/mlp_fashion/README.md)).

The charts (drawn by `python tools/dev/docs_charts.py` from the result files) use these December 2026 numbers; the
MLP accuracy-latency chart still plots the October 2026 low-bit study (validation split).

The gap is set by the chip and by how well INT8 uses it. On the classic ESP32, with no SIMD, counting bits is cheaper
than 8-bit multiply-accumulate, and SYMBEX is 1.5-9.1× faster. The ESP32-S3 has a SIMD unit (PIE) that speeds up INT8:
there SYMBEX's standard engine ties TFLite Micro on FOMO and loses on ResNet-8 (0.80×), and the S3's own vertical engine, which
counts 128 windows at once in PIE's 128-bit registers, is what makes SYMBEX 1.9-5.2× faster on every convolutional network, 1D and 2D (fully binary), and faster than
Espressif's ESP-DL too (see [How fast could INT8 be?](#how-fast-could-int8-be)). [How it works](how-it-works.md)
explains why counting bits is cheaper.

## How it is measured

- **Clock.** The firmware fixes the clock in its build settings: 240 MHz on the ESP32 and the ESP32-S3
  (`CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240`), 150 MHz on the Pico 2, 16 MHz on the Arduino Uno. Nobody measures the MHz;
  they are the setting both sides are built with.
- **Time.** The firmware reads the chip's microsecond timer (`esp_timer_get_time()`, `micros()` on the Uno) right
  before and right after one inference. Each input is timed separately, and the median over every input is reported
  (1,000 inputs in most runs). One core, nothing else running.
- **Same build for both sides.** The SYMBEX and TFLite firmwares use the same ESP-IDF settings: optimized for speed
  (`CONFIG_COMPILER_OPTIMIZATION_PERF`), the same clock and the same serial protocol.
- **Correctness.** Each SYMBEX output is checked against the integer simulation on the PC. Each TFLite output is
  checked against the TFLite interpreter on the PC.

## How fast could INT8 be?

The INT8 side is the official deployment path, already optimized: TensorFlow Lite Micro from Espressif
(`esp-tflite-micro`) with Espressif's ESP-NN kernels turned on (`CONFIG_NN_OPTIMIZED`). On the ESP32-S3, those kernels
use the PIE SIMD unit. The arena is sized to what each model needs.

Where INT8 could still go faster, and what was measured:

| Option | What we know |
|---|---|
| ESP-DL (Espressif's other library, tuned for the S3) | **Measured on every benchmark** (December 2026, ESP-DL 3.3, models quantized with `esp-ppq`, weights in flash; the table below). On the S3 it is the fastest INT8, faster than TFLite Micro on the convolutional networks; SYMBEX's vertical engine beats it on all of them. |
| Calling ESP-NN directly, without the TFLite interpreter | **Measured** on the MLP 784-128-512-10 on the S3 with the weights in RAM: 0.255 ms instead of TFLite's 0.375 ms. SYMBEX's standard engine takes 0.273 ms (ESP-NN 1.07× faster), the dense vertical engine (an experiment) 0.153 ms (1.67× faster than ESP-NN) ([mlp_fashion](../../benchmarks/mlp/mlp_fashion/README.md)). |
| Weights in RAM | **Measured** for the main comparison where the model fits. In flash, INT8 reads 8× more bytes through the flash cache; RAM removes that if the chip has room. ResNet-8 on the S3: TFLite 26.53 ms in RAM, SYMBEX standard 32.32 ms (mixed network). |
| CMSIS-NN on the Pico 2's Cortex-M33 | **Measured** (TFLite Micro with Arm's CMSIS-NN kernels, DSP on, November 2026). It does not catch SYMBEX: ResNet-8 453.0 ms in flash and 211.4 ms with the model in RAM, against SYMBEX's 74.49 ms fully binary (mixed: 67.77 ms, 59.12 ms with the vertical prepared mode); MLP 784-128-512-10 31.35 / 2.90 ms against 4.56 / 1.52 ms (6.9× / 1.9×). |

**SYMBEX against ESP-DL**, weights in flash, 3 seeds unless stated (ESP-DL's ResNet-8 and MLP are one model each:
they quantize one FP32 network):

| Model | Chip | ESP-DL | SYMBEX, fastest exact engine | TFLite Micro | SYMBEX vs. ESP-DL |
|---|---|---|---|---|---|
| ResNet-8, fully binary | ESP32-S3 | 14.94 ms (70.6 KB of RAM) | **10.36 ms** vertical (62.6 KB); **6.44 ms** prepared (238.0 KB); 39.19 ms standard | 31.28 ms | SYMBEX **1.44×**; **2.32×** prepared; standard: ESP-DL 2.6× faster |
| ResNet-8, fully binary | ESP32 | 692.71 ms | **44.94 ms** vertical compact | 120.14 ms | SYMBEX **15.4×** |
| *ResNet-8, mixed* | ESP32-S3 | 14.94 ms | 9.69 ms vertical; 6.01 ms prepared | 31.28 ms | SYMBEX 1.54×; 2.49× prepared |
| FOMO person | ESP32-S3 | 60.35 ms (214 KB) | **49.45 ms** vertical (206 KB) | 126.58 ms | SYMBEX **1.22×** |
| FOMO person | ESP32 | does not fit | **226.32 ms** | does not fit | only SYMBEX runs |
| MLP 784-128-512-10 | ESP32-S3 | 11.33 ms | **0.279 ms** standard | 11.45 ms | SYMBEX **41×** |
| MLP 784-128-512-10, weights in RAM | ESP32-S3 | **0.251 ms** (173 KB) | 0.273 ms standard (32 KB); 0.153 ms dense vertical (experiment) | 0.375 ms | ESP-DL 1.09× faster than standard; the experiment 1.64× faster than ESP-DL |
| MLP 784-128-512-10 | ESP32 | 26.28 ms | **3.41 ms** | 31.10 ms | SYMBEX **7.7×** |
| Activity recognition, 4 networks | ESP32-S3 | 1.69-3.13 ms | **0.34-1.69 ms** vertical | 0.66-7.04 ms | SYMBEX **1.7-4.9×** |
| Activity recognition, 4 networks | ESP32 | 2.89-113.58 ms | **0.55-8.43 ms** | 1.33-18.38 ms | SYMBEX **5.2-13.6×** |
| ECG beats, 3 networks | ESP32-S3 | 1.81-7.81 ms | **0.88-4.09 ms** vertical | 3.09-21.45 ms | SYMBEX **1.12-4.0×** |
| ECG beats, 3 networks | ESP32 | 26.67-402.17 ms | **3.14-23.81 ms** | 4.63-53.03 ms | SYMBEX **8.5-16.9×** |

ESP-DL is the fastest INT8 on the S3 (2.1× faster than TFLite Micro on ResNet-8, 2.1× on FOMO) and the slowest on the
classic ESP32, where its kernels have no SIMD to use. The accuracy of its models is that of INT8 (ResNet-8 86.52 %,
FOMO F1 30.11 ± 0.28 %). So the headline numbers compare SYMBEX with the INT8 path almost everyone deploys, and this
table with the fastest INT8 we found: on the S3 SYMBEX needs its vertical engine to beat it (its standard engine does
not), and with the MLP's weights in RAM ESP-DL is still 1.09× faster than the standard engine.

## Accuracy: where binary costs

Binary weights and activations cost accuracy. How much depends on the task (test set, 3 seeds, mean ± sample
standard deviation):

| Benchmark | SYMBEX | INT8 (same network) | Difference |
|---|---|---|---|
| FOMO person detection, F1 | 30.17 ± 0.56 % | 30.22 ± 0.71 % (TFLite); FP32 30.34 ± 0.45 % | none: a tie |
| ECG beats, balanced accuracy on unseen patients, 3 networks | 67.0-75.0 % | 70.9-72.4 % | tied within one standard deviation (4-11 points) |
| Digits on an Arduino Uno (1-bit input) | 94.5 ± 1.3 % | FP32 on the same input: 94.4 % | binarizing the network costs nothing |
| MLP, Fashion-MNIST (784-128-512-10) | 87.51 ± 0.18 % | 89.97 ± 0.04 % (QAT); 88.60 % (TFLite, post-training) | −1.1 to −2.5 points |
| ResNet-8, CIFAR-10 | 71.28 ± 0.81 % fully binary; mixed ¹ 76.68 ± 0.34 % | 86.97 % (MLPerf Tiny) | −15.7 points (mixed −10.3) |
| Activity recognition, 4 networks | 32.7-58.8 % | 56.1-67.9 % (TFLite) | about −9 points on the three large networks, −23 on the smallest |

Detection, the ECG beats and small tasks with a binary input binarize well. Classes that differ only in fine detail,
like CIFAR-10's ten, lose the most. With a byte-wide input such as an accelerometer, an int8 first layer costs about the
same time as a binary one and is more accurate on the small networks (see the 1D benchmark).

## The benchmarks

Each benchmark has a `reference/` folder with one ready model (seed 42), its INT8 model and the commands to measure
both on a board without training ([Methodology](methodology.md)). Each benchmark README starts with a December 2026
table of every method (FP32, INT8, INT4, INT2, binary, ESP-DL) on the current libraries.

### ResNet-8 on CIFAR-10: against the official MLPerf Tiny model

[`benchmarks/conv2d/cnn_cifar_resnet8`](../../benchmarks/conv2d/cnn_cifar_resnet8/README.md)

- The architecture is the same as the official INT8 ResNet-8 of MLPerf Tiny, measured with TFLite Micro on the same
  boards.
- **Accuracy:** the fully binary network reaches 71.28 ± 0.81 % against 86.97 % for MLPerf's INT8 model: 15.7
  points. The mixed network (int8 first layer + Bop + pooled int8 classifier, the rest binary; in the CDT) reaches
  76.68 ± 0.34 %, 10.3 points below.
- **ESP32-S3 (fully binary):** vertical engine 10.36 ms with 62.6 KB of RAM, 3.0× faster than TFLite Micro (31.28 ms)
  and 1.44× faster than ESP-DL (14.94 ms); prepared mode 6.44 ms (4.9× / 2.32×, 238.0 KB). The standard engine
  (39.19 ms, 14.8 KB of RAM) is slower than TFLite Micro (0.80×). Mixed: vertical 9.69 ms, prepared 6.01 ms.
- **ESP32 (fully binary):** vertical compact 44.94 ms, 2.67× faster than TFLite Micro (120.14 ms) and 15.4× faster than
  ESP-DL. Mixed: 48.61 ms.
- **Pico 2 (fully binary):** M33 74.49 ms against CMSIS-NN's 453.0 ms (6.1×); Hazard3 56.08 ms against the reference
  kernels' 5702 ms. Mixed: M33 67.77 ms, Hazard3 57.93 ms.
- **Memory:** 24.3 KB of weights fully binary (29.0 KB mixed) against 96.2 KB.
- **Exact:** 100 % equal to the integer simulation on every board, every seed and every engine.
- Ready to use in [`reference/`](../../benchmarks/conv2d/cnn_cifar_resnet8/reference/README.md).

### FOMO person detection on Pascal VOC

[`benchmarks/conv2d/fomo_voc_person`](../../benchmarks/conv2d/fomo_voc_person/README.md)

- The comparison is the same detector, trained the same way, against its INT8 version.
- **Detection: a tie.** F1 30.17 ± 0.56 % binary, 30.22 ± 0.71 % INT8 TFLite, 30.34 ± 0.45 % FP32.
- **ESP32-S3:** vertical engine 49.45 ms, 2.56× faster than TFLite Micro (126.58 ms) and 1.22× faster than ESP-DL
  (60.35 ms), with 206 KB of RAM; the standard engine (126.35 ms, 79 KB) ties TFLite Micro.
- **Flash:** 41.2 KB against 237.1 KB (5.7× less).
- **Classic ESP32:** the binary detector runs in 226.32 ms; INT8 TFLite, ESP-DL and the low-bit integers do not fit.
- **Pico 2 (earlier split):** 338.5 ms on Hazard3 and 416.4 ms on the M33.

### MLP on Fashion-MNIST: binary against INT8, INT4 and INT2

[`benchmarks/mlp/mlp_fashion`](../../benchmarks/mlp/mlp_fashion/README.md)

- **Sized for binary** (784-128-512-10): 0.279 ms on the ESP32-S3 with the weights in flash against 11.45 ms for
  TFLite INT8 of the same network (41×), 27 KB of flash and 4.7 KB of RAM. The dense vertical engine (an experiment)
  runs it in 0.153 ms (75×).
- **Accuracy:** 87.51 ± 0.18 % against 89.97 ± 0.04 % for INT8 QAT and 88.60 % for TFLite's post-training INT8.
- **Accuracy per byte:** low-bit integers win. INT2 QAT is 1.0-1.6 points more accurate than a binary model of about
  the same size.
- **Speed and memory:** SYMBEX wins. The width works best when the first layer is narrow and the binary layers are wide.

### Digits on an Arduino Uno: binary from end to end

[`benchmarks/mlp/mlp_digits`](../../benchmarks/mlp/mlp_digits/README.md)

- Input, weights and activations are all 1 bit.
- **Arduino Uno:** 94.5 % on handwritten digits in 5.34 ms, with 0.21 KB of RAM and 3.4 KB of flash.
- **The same network** runs in 0.068 ms on the ESP32-S3, 0.129 ms on the ESP32 and 0.266-0.278 ms on the Pico 2
  (December 2026 library).

### Activity recognition with 1D convolutions: against ultracompactBNN and INT8

[`benchmarks/conv1d/har_ultracompact`](../../benchmarks/conv1d/har_ultracompact/README.md)

- **Against ultracompactBNN** (Daghero et al. 2021), in its own environment: their processor (RI5CY on GVSoC), their
  four networks and their code unchanged. SYMBEX needs **1.07-1.37× fewer instructions**, and both are exact.
- **Against TFLite INT8** on the boards: 1.8-2.4× faster on the ESP32, 1.9-4.6× on the ESP32-S3 (vertical engine,
  which also beats ESP-DL), 3.3-7.9× on the Pico 2's Cortex-M33, with 6.5-10× less flash.
- **Accuracy:** INT8 is more accurate: about 9 points on the three large networks, 23 on the smallest.
- **Where fully binary stops paying (a working theory):** with an 8-bit input, an int8 first layer costs about the
  same time as the binary one and is more accurate on the two small networks.

### ECG arrhythmia beats with 1D convolutions: inter-patient MIT-BIH

[`benchmarks/conv1d/ecg_mitbih`](../../benchmarks/conv1d/ecg_mitbih/README.md)

- **Tied with INT8 on patients never seen in training** (AAMI classes N / S / V / F, de Chazal's DS1 / DS2 split, 3
  seeds): balanced accuracy 67.0 / 71.2 / 75.0 % binary against 70.9 / 71.9 / 72.4 % INT8 on the three networks,
  every gap inside one standard deviation. The binary networks find more S beats, the INT8 ones more N and V.
- **The recipe was chosen by patient-wise cross-validation** inside the training patients: three rhythm (RR) channels
  help both methods, augmentation helps INT8 and hurts binary, so neither uses it. A second operating point with
  fewer false alarms is also reported.
- **Faster and smaller on four cores, exact on all of them:** 3.5-5.2× on the ESP32-S3 (vertical engine, which also
  beats ESP-DL), 1.5-2.2× on the ESP32, 2.0-3.0× on the Pico 2's Cortex-M33 against CMSIS-NN; 1.3-10.1 KB of model
  against 11.4-68.6 KB; every chip run 100 % equal to the integer simulation.
- **Not a clinical result:** the rare classes rest on very few patients (75 % of the test S beats come from one
  record), so the positive predictive value of S and F is low for both methods.

## The charts

Flash used by each model:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/flash_dark.svg">
  <img alt="Flash used by each model, SYMBEX vs. INT8" src="../assets/flash.svg">
</picture>

ResNet-8, accuracy against latency. Higher is more accurate, further left is faster; the line joins the networks that no
other one beats on both:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/pareto_resnet8_dark.svg">
  <img alt="ResNet-8 on CIFAR-10, accuracy against latency on the ESP32-S3 and the ESP32" src="../assets/pareto_resnet8.svg">
</picture>

## The tables of each benchmark

The main tables of each benchmark, measured on the chips on one core. The full tables, every precision and every
chip, are in each benchmark README.

### Image classification: ResNet-8 ([`benchmarks/conv2d/cnn_cifar_resnet8`](../../benchmarks/conv2d/cnn_cifar_resnet8/))

CIFAR-10, against the official INT8 ResNet-8 of MLPerf Tiny, weights in flash, 3 training seeds, labels only. The
fully binary network (thermometer input, every layer binary) is the baseline; the mixed network (int8 first layer on
the pixels, Bop, pooled int8 classifier, every other layer binary) is the current recipe and has its own column.
TFLite Micro and ESP-DL: December 2026. SYMBEX fully binary: S3 and Pico 2 in November 2026 (seed 42 checked again on
December 15, within 3 %), ESP32 on December 15; mixed: December 2026.

| | **SYMBEX fully binary** | *SYMBEX mixed* | MLPerf Tiny INT8 (TFLite Micro) | ESP-DL INT8 |
|---|---|---|---|---|
| Accuracy | 71.28 ± 0.81 % | 76.68 ± 0.34 % | 86.97 % | 86.52 % |
| ESP32-S3, vertical engine | **10.36 ms (3.0× faster)**; prepared 6.44 ms (4.9×) | 9.69 ms (3.2×); prepared 6.01 ms (5.2×) | 31.28 ms | 14.94 ms |
| ESP32-S3, standard engine | 39.19 ms (0.80×, TFLite faster) | 32.33 ms (a tie) | 31.28 ms | |
| ESP32, vertical compact | **44.94 ms (2.67× faster)**; standard 63.25 ms | 48.61 ms (2.47×); standard 62.55 ms | 120.14 ms | 692.71 ms |
| Raspberry Pi Pico 2, Cortex-M33 | **74.49 ms (6.1× faster)** | 67.77 ms (6.7×); vertical prepared 59.12 ms | 453.0 ms (CMSIS-NN, Nov) | |
| Raspberry Pi Pico 2, Hazard3 RISC-V | **56.08 ms** | 57.93 ms | 5702 ms (reference kernels, the only ones TFLite Micro has for it) | |
| Weights | **24.3 KB** | 29.0 KB | 96.2 KB | 92.0 KB |
| RAM, ESP32-S3 | **14.8 KB** standard; 62.6 KB vertical | 15.2 KB standard; 54.2 KB vertical | 102.2 KB | 70.6 KB |
| Same result as its PC reference | **100 %** | **100 %** | 98.1 % | 100 % (400 images) |

The mixed network gains 5.4 points for 4.7 KB more flash, and is a little faster on the S3 and the M33 (its int8 first
layer uses PIE / DSP) and a little slower on Hazard3 and in the classic ESP32's compact mode. Shaped for binary (16-32-128, 1-1-2
blocks) the fully binary network reached 73.10 ± 0.23 % at the same speed, and 74.45 ± 0.23 % with 16-64-128; those
were measured in October-November 2026 against the earlier TFLite Micro
([the benchmark](../../benchmarks/conv2d/cnn_cifar_resnet8/README.md#earlier-results-october-november-2026)).

### Person detection: FOMO, binary against the same detector in INT8 ([`benchmarks/conv2d/fomo_voc_person`](../../benchmarks/conv2d/fomo_voc_person/))

Pascal VOC persons, 96 × 96 images, a 12 × 12 grid of person centers. The INT8 reference is **the same architecture**
trained with the same recipe. December 2026, weights in flash, 3 seeds.

| | **SYMBEX, binary** | TFLite INT8 | ESP-DL INT8 |
|---|---|---|---|
| F1 | 30.17 ± 0.56 % | 30.22 ± 0.71 % | 30.11 ± 0.28 % |
| ESP32-S3, vertical engine | **49.45 ms (2.56× faster)**, 206 KB of RAM | 126.58 ms | 60.35 ms |
| ESP32-S3, standard engine | 126.35 ms (a tie), 79 KB of RAM | 126.58 ms | |
| ESP32 | **226.32 ms** | does not fit (its arena overflows the RAM) | does not fit |
| Flash | **41.2 KB** | 237.1 KB | 230 KB |
| Same result as its PC reference | **100 %** | 100 % | 100 % (48 images) |

Detection binarizes well: every cell answers a yes/no question, and the binary detector is as accurate as the INT8 one.

### Dense networks ([`benchmarks/mlp/mlp_fashion`](../../benchmarks/mlp/mlp_fashion/), [`benchmarks/mlp/mlp_digits`](../../benchmarks/mlp/mlp_digits/))

Fashion-MNIST, sized for binary (784-128-512-10: a narrow first layer, wide binary layers), against INT8 of the same
network; 3 seeds, labels only, weights in flash unless stated, December 2026 (standard engine):

| | **SYMBEX, binary** | INT8 (same network) |
|---|---|---|
| Accuracy | 87.51 ± 0.18 % | 89.97 ± 0.04 % (QAT); 88.60 % (TFLite, post-training) |
| ESP32-S3 | **0.279 ms (41× faster)**; 0.153 ms with the dense vertical engine (experiment) | 11.45 ms (TFLite Micro) |
| ESP32-S3, weights in RAM | **0.273 ms (1.37× faster)**; 0.153 ms vertical | 0.375 ms; ESP-DL 0.251 ms |
| ESP32 | **3.41 ms (9.1× faster)** | 31.10 ms |
| Raspberry Pi Pico 2, Cortex-M33 | **4.56 ms (6.9× faster)**; 1.52 ms with the weights in RAM (1.9×) | 31.35 ms (CMSIS-NN); 2.90 ms in RAM |
| Raspberry Pi Pico 2, Hazard3 | **4.32 ms (8.7× faster)**; 1.32 ms with the weights in RAM (7.3×) | 37.53 ms; 9.61 ms in RAM (reference kernels) |
| Flash | **27 KB** | 187 KB |
| RAM | **4.7 KB** | 6.7 KB |

INT8 QAT is 2.5 points more accurate; SYMBEX wins speed and memory. The smaller Digits MLP runs in 0.068 ms on the
ESP32-S3, 0.129 ms on the ESP32, and it is the only one that runs on an Arduino Uno.

### Activity recognition: binary 1D convolutions ([`benchmarks/conv1d/har_ultracompact`](../../benchmarks/conv1d/har_ultracompact/))

UniMiB-SHAR (accelerometer, 17 activities), the four networks of the closest prior work (Daghero et al. 2021,
ultracompactBNN), 3 seeds:

- **Against their binary library, in their own simulated RISC-V environment (GVSoC):** SYMBEX needs **1.07-1.37×
  fewer instructions** on all four networks, also with their own trained weights.
- **Against INT8 TFLite Micro, same architectures, weights in flash:** **1.8-2.4× faster** on the ESP32,
  **1.9-4.6× faster** on the ESP32-S3 (vertical engine, fully binary) and **3.3-7.9× faster** on the Pico 2's Cortex-M33, with
  2-11× less RAM (standard engine) and 6.5-10× less flash. INT8 is more accurate on these small networks (about 9
  points on the large ones).
- **Where fully binary stops paying (a working theory):** with an 8-bit input like the accelerometer, a first layer
  with int8 weights takes the same time as the 1-bit one on the ESP32s (within about 2 %), is 1.05-2.34× faster than
  the bit planes on the Pico 2, and is more accurate on the two small networks (+4.5-4.8 points, equal on the large
  ones).

### ECG arrhythmia: binary 1D convolutions on unseen patients ([`benchmarks/conv1d/ecg_mitbih`](../../benchmarks/conv1d/ecg_mitbih/))

MIT-BIH Arrhythmia Database, AAMI classes N / S / V / F, inter-patient split (DS1 trains, DS2 tests), one 256-sample
window per beat plus three RR channels, three networks (s / m / l: 8-16-16, 16-32-32, 32-64-64 channels), the same
layers in both methods, 3 seeds.

Balanced accuracy on the test patients (mean ± sample standard deviation):

| Network | SYMBEX binary | TFLite INT8 |
|---|---|---|
| s | 67.0 ± 5.7 % | 70.9 ± 7.5 % |
| m | 71.2 ± 4.0 % | 71.9 ± 5.6 % |
| l | **75.0 ± 6.7 %** | 72.4 ± 10.7 % |

Latency per beat with the weights in flash (ms, mean over 3 seeds), SYMBEX (fastest exact engine) / INT8:

| Network | ESP32-S3 (vertical / ESP-NN) | ESP32 (ESP-NN) | Pico 2 Cortex-M33 (CMSIS-NN) | Pico 2 Hazard3 (reference kernels) |
|---|---|---|---|---|
| s | 0.850 / 3.092 (3.6×) | 3.136 / 4.632 (1.5×) | 5.71 / 11.66 (2.0×) | 5.75 / 225.48 (39×) |
| m | 1.620 / 6.780 (4.2×) | 7.899 / 12.224 (1.5×) | 11.74 / 35.10 (3.0×) | 10.55 / 799.95 (76×) |
| l | 4.071 / 21.449 (5.3×) | 23.813 / 53.029 (2.2×) | 30.36 / 383.44 (12.6×); both in RAM 29.60 / 89.52 (3.0×) | 23.25 / 3554.52 (153×) |

Model size 1,360 / 3,696 / 10,352 bytes against 11.4 / 23.7 / 68.6 KB; SYMBEX RAM 3.8-10.5 KB in total with the
standard engine, 14.7-28.8 KB with the S3's vertical one (TFLite arena 8.7-45.9 KB on the ESP32s). Hazard3 only has TFLite's reference kernels, so that column measures what
runs today, not the best INT8 can do. Every chip run gives 100 % the classes of the integer simulation. The test set was
scored three times, once per recipe; the benchmark README keeps all three and explains the second operating point
(fewer false alarms, macro F1 52-57 % binary against 51-60 % INT8).

### Why it is faster: counting bits against multiplying

`tools/dev/count_bench.py` measures the raw arithmetic of each chip on the same convolution pattern: binary (bit counting)
against int8 (multiply-accumulate).

| Chip | Binary against int8, raw arithmetic |
|---|---|
| ESP32 (no SIMD) | **11-17× faster** |
| ESP32-S3 (8-bit SIMD, no popcount instruction) | 1.05-2.1× faster (the SIMD multiplier counts the bits: `pie_swar`) |
| x86 (AVX2 / VNNI) | 1.5-3.8× |

These are bare loops measured in October 2026, not whole networks: on the ESP32 the int8 side is plain C, slower than
today's ESP-NN kernels. The speed-up of a real network is in [the first table](#speed-flash-and-ram).

## Energy per inference

> [!NOTE]
> **Preliminary measurements.** Energy was measured and the data are below, but they are incomplete: the only meter
> available was a USB meter read by eye in whole milliamp-hours, one run per network, no Pico 2. A proper energy
> measurement needs a meter the PC can read. These energy runs are from November 14-15, 2026, with TFLite Micro on ESP-NN before 1.6.0 and the SYMBEX engines of
> that month. TFLite Micro is much faster now (ResNet-8 on the classic ESP32: 717.8 → 120.1 ms; the 1D networks on the
> ESP32 3-8× faster), so the INT8 energy per inference is lower in about the same proportion and the "less energy"
> ratios below are larger than they would be today. They stay as the record of what was measured; a new measurement
> with the current libraries is future work.

A USB power meter between the PC and the board, read by eye in whole mAh, while the board repeats one inference for
10 minutes; one run per network and method (seed 42, weights in flash), the idle board measured the same way. Ranges:
every reading off by 1 mAh in the worst direction. INT8 is TFLite Micro (MLPerf Tiny's model for ResNet-8). Details
per benchmark: [ResNet-8](../../benchmarks/conv2d/cnn_cifar_resnet8/ENERGY.md),
[MLP](../../benchmarks/mlp/mlp_fashion/ENERGY.md), [HAR](../../benchmarks/conv1d/har_ultracompact/ENERGY.md),
[ECG](../../benchmarks/conv1d/ecg_mitbih/ENERGY.md), [FOMO](../../benchmarks/conv2d/fomo_voc_person/ENERGY.md).

| Benchmark | ESP32: SYMBEX / INT8 mJ | Less energy | Faster | ESP32-S3: SYMBEX / INT8 mJ | Less energy | Faster |
|---|---|---|---|---|---|---|
| ResNet-8, *mixed* (int8 stem + Bop + pooled classifier) | 22.2 / 296 (vertical compact) | **13.3×** (10.9-16.5) | 14.7× | 7.2 / 47.7 (vertical, Nov 14); 4.5 (prepared, 217 KB of RAM, Nov 15) | **6.6×** (6.1-7.1); **10.5×** (9.8-11.3) | 5.5×; 8.7× |
| MLP 784-128-512-10, fully binary, standard engine | 0.91 / 10.3 | **11.3×** (9.5-13.4) | 13.4× | 0.32 / 8.2 | **25.4×** (23.3-27.6) | 28.5× |
| HAR max, *mixed* (int8 first layer), standard engine | 5.5 / 47.7 | **8.7×** (7.5-10.1) | 8.7× | 3.0 / 5.4 | **1.83×** (1.69-1.98) | 1.77× |
| ECG net m, fully binary, standard engine | 5.0 / 40.1 | **8.0×** (6.9-9.2) | 8.1× | 4.7 / 6.6 | **1.42×** (1.32-1.53) | 1.08× |
| FOMO person, fully binary, standard engine | 96 / does not fit | — | — | 97 / 193 | **1.99×** (1.83-2.16) | 1.96× |

- Two rows are mixed networks, as measured in November. The fully binary ResNet-8 was not measured for energy; the
  HAR max network with an int8 first layer runs at the speed of the fully binary one on both ESP32s (within about
  2 %), so its row stands close to the fully binary network.
- "Faster" is timed during the energy run itself (seed 42), so it can differ a little from the 3-seed latency tables:
  ECG m on the S3 is 1.08× here against 1.13× over 3 seeds.
- The energy gain follows the speed gain: the board draws about the same power with either model (ESP32: 0.33-0.46 W
  in every run; S3: 0.69-0.99 W). The power differences on the S3 go both ways: TFLite drew more on ResNet-8
  (0.92 against 0.77 W) and ECG (0.99 against 0.75 W), the same on HAR and FOMO, less on the MLP (0.69 against
  0.78 W). The cause is not measured.
- On the S3, the vertical prepared engine (precomputed lists and thresholds, 217 KB of RAM) uses 1.51× less energy per
  image than the default vertical engine (1.39-1.64×) for 1.60× the speed: reading the prepared tables costs far
  less than the work they save.
- MLP on the S3 with the weights in RAM on both sides: 0.38 against 0.68 mJ, 1.79× (1.66-1.92×). Moving TFLite's
  model from flash to RAM took it from 8.18 to 0.68 mJ per inference; why (flash waits or other costs) was not measured.
- The S3 reads about 20 % more through the meter's USB-C port than through its USB-A port (the ESP32 does not); every
  S3 number uses the USB-A port.
- Whole board at the USB port (chip, regulator, USB bridge), as a battery would feed it.
- On the ESP32, weights in RAM against flash (standard engine) read the same 13 mAh: the meter cannot see the
  difference; RAM costs 5 % less per image only because it is 5 % faster.

## What we learned

1. **Without SIMD, counting bits wins by itself.** On the classic ESP32 whole networks run 1.5-9.1× faster than TFLite
   Micro. On the ESP32-S3, whose SIMD unit speeds up INT8, the standard engine ties or loses on the 2D networks, and it
   takes the vertical engine to be 1.9-5.2× faster on the convolutional ones.
2. **Binary does not replace INT8 on fine-grained classification.** On CIFAR-10 even the best binary recipe stays 10
   points behind. A [study](../../benchmarks/experiments/training_gap/) found the cause is mostly capacity, not
   training: the binary ResNet-8 fits 72 % of its training images, its full-precision twin 92 %.
3. **Detection and yes/no tasks binarize well.** The binary person detector is as accurate as the INT8 one, 2.56×
   faster on the ESP32-S3, 5.7× smaller, and the only one that fits the classic ESP32. On ECG beats both are tied
   within one standard deviation, with different errors.
4. **Size the network for binary.** Its best shape is not the INT8 one: a narrow first layer and wide binary layers
   (MLP 784-128-512-10), thinner early stages and a wider last one (ResNet-8 16-32-128: +1.8 points at the same speed,
   measured in October-November 2026).
5. **An 8-bit input deserves an 8-bit first layer** when accuracy matters: it is more accurate for pixels (ResNet-8)
   and on the small accelerometer networks, at about the same time on a chip with SIMD.
6. **Per byte, low-bit integers are more accurate.** INT2 and INT4 beat one bit at the same model size; one bit wins
   speed and the smallest chips.
7. **Exact, or it does not count.** Every model is checked bit by bit: the C on the PC and on the chip must equal the
   integer simulation, input by input.
8. **The other side improves too.** In November 2026 the mixed ResNet-8 was 14.8× faster than TFLite Micro on the classic
   ESP32 (48.6 against 717.8 ms). ESP-NN 1.6.0 took INT8 to 120.1 ms, and the same SYMBEX network is 2.47× faster today.
   A speed-up only means something with its date and its library versions.

## Future work

- Energy again with the current libraries (TFLite Micro with ESP-NN 1.6.0, the current SYMBEX engines), on the Pico 2
  too; a meter the PC can read, for finer numbers.
- The MLP accuracy-latency chart redrawn with the December 2026 low-bit numbers.
- The dense vertical engine (the MLP's 0.153 ms on the S3) moved into `lib_symbex`, so the MLP also beats ESP-DL with
  the weights in RAM.
- FP32 on the chip for FOMO (not measured yet), and TFLite Micro on the Pico 2 for FOMO and Digits.
- An int8 first-layer kernel for Hazard3: there the int8 first layer is still a little slower than the thermometer.
