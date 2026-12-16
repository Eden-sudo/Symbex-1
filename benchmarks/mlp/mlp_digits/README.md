# mlp_digits -- a fully binary network on an Arduino Uno

**A network that is binary from end to end -- input, weights and activations, all 1 bit -- classifies handwritten
digits at 94.5% on an Arduino Uno, in 5.3 ms, with 0.21 KB of RAM and 3.4 KB of flash.** That is the accuracy an FP32
network reaches on the same 1-bit input (94.4%). Every result on the chip is identical, bit for bit, to the integer
simulation on the PC.

The task: scikit-learn Digits (1,797 images of 8x8 pixels, 17 grey levels, 10 classes). The original model is an FP32
MLP 64 -> 128 -> 10 (98.33% on test, 38.0 KB of weights: it does not even fit the Uno's 32 KB of flash). SYMBEX turns
it into a binary network with the CDT (`tools/cdt.py`), trained on the same data, and runs it with `lib_symbex`.

**Data split** (fixed for every seed and every method, `model.py`): test = 20% stratified (360 images), used once, at
the end; validation = 20% of the rest (288 images), where every choice is made (width, threshold, recipe); training =
the other 1,149 images. The FP32 original is trained on the training images only.

## Main result: fully binary, labels only

Every pixel becomes one bit (its most significant bit), every weight is one bit, every activation is one bit.
Network 64 -> 256 -> 10 (x2), trained on the labels only, 3 seeds. Test accuracy 94.54 ± 1.31% (validation
92.25 ± 0.20%), the same on every chip.

| Board | Arithmetic | Latency (weights in flash) | Latency (weights in RAM) | RAM | Flash | Equal to the simulation |
|---|---|---|---|---|---|---|
| **Arduino Uno** (ATmega328P, 8-bit, 16 MHz) | XNOR | **5.34 ms** | -- | **0.21 KB** | 3.4 KB | 100% |
| **ESP32** (240 MHz) | XNOR | **0.129 ms** | 0.128 ms | 0.68 KB | 3.4 KB | 100% |
| **ESP32-S3** (240 MHz, PIE SIMD) | AND | **0.068 ms** | 0.068 ms | 2.07 KB | 5.5 KB | 100% |
| **Raspberry Pi Pico 2**, Cortex-M33 (150 MHz) | XNOR | **0.266 ms** | 0.153 ms | 0.96 KB | 3.4 KB | 100% |
| **Raspberry Pi Pico 2**, Hazard3 RISC-V (150 MHz) | XNOR | **0.278 ms** | 0.137 ms | 1.13 KB | 3.4 KB | 100% |

No lookup table in RAM (`popcount = "swar"`); the RAM column is the use with the weights in flash. Each chip runs the
arithmetic that is fastest on it, both measured: the other one takes (flash) 0.393 ms on the ESP32, 0.109 ms on the
S3, 0.394 ms on the M33 and 0.479 ms on the Hazard3. AND and XNOR are two ways to compute the same first layer: their
integer simulations are identical byte for byte, image by image, so the choice changes the speed, never a prediction.
On the S3 the SIMD multiplier does the AND count (rows padded to 16 bytes, hence the larger flash).

Measured December 13, 2026: library at commit `fe13a3e`, 3 seeds, sd <= 0.003 ms, every run 100% equal to the
simulation (`results/<chip>/*_dec13.json`). The December library added a loop for the 1-bit input (XNOR
1.4-1.9x faster than in November: ESP32 0.232 -> 0.129 ms) and a faster input total on the S3 (AND 0.109 -> 0.068 ms).

How close is that to the limit? With the input reduced to one bit per pixel, an FP32 MLP (scikit-learn, 256 hidden
neurons, same split, 3 seeds) reaches 94.35 ± 0.16% on test. **The binary network matches it**: binarizing the network
costs nothing here; what costs is binarizing the input (FP32 on grey levels: 98.33%).

## The precision ladder: FP32, INT8, INT4, INT2, binary (December 12, 2026)

One network shape for every method: 64 -> 256 -> 10, 8-bit input (the pixels scaled to 0-255), the same split, labels
only (no distillation), the same FP32 starting model (`models/digits_mlp_256.pth`, 82 KB, sha256
`7bf057f3f14309f8d90dec15f1ab73f2aca871ae93bb300f392c679b335e816a`, published). TFLite
Micro is the official post-training INT8 conversion of that FP32 model (one model); INT8 / INT4 / INT2 are trained
with quantization (QAT, `tools/lowbit`, 3 seeds) and run on ESP-NN kernels; ESP-DL is Espressif's own toolchain
(esp-ppq 1.3.16, ESP-DL 3.3.16); SYMBEX is binary weights and activations after an 8-bit first layer (3 seeds).

**Measurement rule:** every method runs with its weights in flash on every chip; the RAM variant only for the main
comparison (TFLite INT8 and SYMBEX). INT4 / INT2 in RAM are not run: their weights are unpacked to int8, so they
would take the INT8 time.

**Accuracy** (360 test images, scored once; validation 288 images):

| Method | Validation | Test | Weights |
|---|---|---|---|
| FP32 | 98.61% | 99.17% | 76.6 KB (.tflite) |
| INT8, TFLite Micro (PTQ) | -- | 99.17% | 27.5 KB (.tflite) |
| INT8, ESP-DL (PTQ) | 98.61% | 99.17% | 21.4 KB (.espdl) |
| INT8 QAT | 98.84 ± 0.20% | 98.33 ± 0.00% | 18.5 KB |
| INT4 QAT | 98.84 ± 0.20% | 98.33 ± 0.00% | 9.3 KB |
| INT2 QAT | 98.50 ± 0.20% | 97.87 ± 0.32% | 4.6 KB |
| **SYMBEX (binary hidden + output)** | 98.03 ± 0.20% | **98.43 ± 0.32%** | **5.5 KB** of flash (3.4 KB with XNOR, ESP32) |

**Latency** (ms per image, 360 test images; every chip result equal to its PC simulation or interpreter 100 %):

| Chip | FP32 TFLite (flash) | INT8 TFLite flash / RAM | ESP-DL flash / RAM | ESP-NN INT8 / INT4 / INT2 (flash) | **SYMBEX flash / RAM** |
|---|---|---|---|---|---|
| ESP32-S3 | 5.114 | 0.110 / 0.110 | 0.146 / 0.144 | 0.069 / 0.610 / 1.021 | **0.068** / 0.068 |
| ESP32 | 10.422 | 1.888 / 1.012 | 1.981 / -- | 1.348 / 1.704 / 1.992 | **0.189** / 0.186 |
| Pico 2, Cortex-M33 | 8.147 | 2.664 / 0.488 | -- | -- | **0.393** / 0.282 |
| Pico 2, Hazard3 | 20.966 | 3.560 / 1.240 | -- | -- | **0.480** / 0.286 |
| Arduino Uno | does not run (AVR) | does not run | -- | -- | **25.70** / -- |

SYMBEX: 3 seeds, sd <= 0.004 ms. ESP-NN INT8 / INT4 / INT2: seed 42 (integer accuracy 98.33 / 98.33 / 97.50%).
ESP-DL and ESP-NN run on the ESP chips only; ESP-DL in RAM on the S3 only (the main comparison is TFLite).
SYMBEX RAM use: S3 2.1 / 7.5 KB (flash / RAM weights), ESP32 0.7 / 4.1, Hazard3 2.2 / 7.7, M33 66.1 / 71.5 KB (its
`lut16` count table), Uno 0.20 KB. On the Uno only SYMBEX runs: TFLite Micro, ESP-NN and ESP-DL do not support AVR
(the same 64-256-10 network, 3.4 KB of flash with XNOR, 25.70 ± 0.05 ms, 2 KB of RAM is enough).

What it says:

- **Flash, against TFLite INT8:** SYMBEX is 1.6x faster on the S3, 10x on the ESP32, 6.8x on the M33 and 7.4x on the
  Hazard3. In RAM: 1.6x, 5.4x, 1.7x and 4.3x.
- **The S3 is a tie with plain INT8 on ESP-NN** (0.068 vs 0.069 ms): this network is small and the S3's SIMD
  multiplier runs INT8 as fast as SYMBEX counts bits. SYMBEX is still 2.1x faster than ESP-DL there.
- **On the classic ESP32** (no SIMD) SYMBEX is 7.1x faster than INT8 on ESP-NN and 10.5x faster than ESP-DL.
- **Accuracy:** INT8 is 0.7 points more accurate on test (99.17 vs 98.43%); INT2 QAT takes slightly fewer bytes
  (4.6 KB) at 97.87%, but runs 15x (S3) and 10.5x (ESP32) slower than SYMBEX.
- The vertical engine (`mlp_fashion`) does not apply here: this network has one binary hidden layer, and it is fed
  by the 8-bit first layer.

**Where SYMBEX spends the time** (weights in flash, 100 validation images, 3 seeds, `tools/dev/fine_profile.py`; the
three seeds give the same times):

| Layer | ESP32-S3 (AND) | ESP32 (XNOR) |
|---|---|---|
| 64 -> 256, 8-bit input x 1-bit weights + thresholds | 0.060 ms (91 %) | 0.166 ms (91 %) |
| 256 -> 10, 1 bit x 1 bit + argmax | 0.006 ms (9 %) | 0.017 ms (9 %) |
| total (one cycle-counter read per layer) | 0.066 ms | 0.183 ms |

The 8-bit first layer takes 91 % of the time on both chips; the binary layer costs almost nothing. The same split for
INT8 on TensorFlow Lite Micro (per operator) is future work.

The fully binary network of the main result (1-bit input, 94.5%) is the one that fits the Arduino Uno; this ladder is
the comparison at the input everyone else uses.

## Additional results

### Width of the fully binary network

1-bit input, labels only, 3 seeds. The width is chosen on validation: the three tie, so the smallest wins.

| Hidden neurons | Validation | Test | Uno latency | ESP32 latency | Flash (XNOR) |
|---|---|---|---|---|---|
| **256 (x2)** | **92.25 ± 0.20%** | **94.54 ± 1.31%** | **5.34 ms** | **0.129 ms** | **3.4 KB** |
| 512 (x4) | 92.13 ± 0.53% | 94.44 ± 0.73% | 9.93 ms | 0.444 ms | 6.7 KB |
| 1024 (x8) | 92.13 ± 0.40% | 94.54 ± 0.16% | 19.16 ms | -- | 13.4 KB |

The Uno runs the three widths with the current weights, 100% equal to the simulation. ESP32: x2 measured December 13
(XNOR, flash); x4 is the October model of that shape, measured before the December library (to be measured again).

### More bits at the input (everything else binary)

The first layer can take each pixel with k bits instead of 1 (k bit planes, still AND + count). Network x2
(64 -> 256 -> 10), trained with distillation from the FP32 original, 3 seeds:

| Bits per pixel | Validation | Test | Uno latency | Flash |
|---|---|---|---|---|
| 1 | 85.76 ± 1.39% | 88.52 ± 0.16% | 5.34 ms | 3.4 KB |
| 2 | 96.41 ± 0.40% | 96.57 ± 0.32% | 11.20 ms | 3.4 KB |
| **4** | **98.15 ± 0.53%** | **97.41 ± 0.42%** | **21.92 ms** | 3.4 KB |
| 8 | 98.03 ± 0.20% | 97.87 ± 0.42% | 25.63 ms | 3.4 KB |

4 bits reach the accuracy of 8 bits on validation: Digits has only 17 grey levels. With 1 bit, distillation hurts
(88.5% here vs 94.5% with the labels only, see below). With 4 bits both recipes tie (labels only: 98.26 ± 0.69%
validation, 97.87 ± 0.58% test).

Every Uno latency here is measured with the current weights, 3 seeds, 100% equal to the simulation.

### Earlier result: against TensorFlow Lite Micro (INT8), 4-bit input, with distillation

Superseded by the precision ladder above (8-bit input, labels only, every method on the same shape). Kept as
measured in October / December 9, 2026. Same 360 test images, weights in flash, 3 seeds for SYMBEX (x2, 4-bit input, distillation); TFLite Micro is the
official INT8 conversion of the FP32 original (98.33%), 100% equal to the PC interpreter on both boards.

| Board | INT8, TFLite Micro (October build, esp-nn before 1.6.0) | SYMBEX | Speed | Flash: INT8 / SYMBEX |
|---|---|---|---|---|
| Arduino Uno | not supported (AVR); the FP32 model does not fit | **21.92 ms**, 97.41% | only SYMBEX runs | -- / 3.4 KB |
| ESP32 | 0.763 ms, 98.33% | **0.382 ms**, 97.41% | **2.0x faster** | 14.7 / 5.5 KB |
| ESP32-S3 | 0.110 ms, 98.33% | **0.109 ms**, 97.41% | a tie (1.01x) | 14.7 / 5.5 KB |

SYMBEX runs AND on both ESP32 chips for this model (and on both cores of the Pico 2: 0.396 ms on the M33, 0.473 ms on
the Hazard3; TFLite Micro on the Pico 2 is in the ladder table above, for the 256-hidden network). The fully binary network of the main result is faster still:
0.129 ms on the ESP32 (5.9x faster than that October INT8 build of the 128-hidden network; December 13 library) at 94.5%. On the S3, where ESP-NN runs INT8 on the PIE SIMD unit,
this small network leaves SYMBEX no room: both take about 0.11 ms, and INT8 is 0.9 points more accurate.

### Where to cut the pixel (binary input)

The 1-bit input keeps a pixel when it is at least a threshold (on the original 0-16 scale). Network x4, labels only,
3 seeds:

| Threshold | Validation | Test |
|---|---|---|
| any ink (> 0) | 91.32 ± 0.69% | 90.74 ± 0.58% |
| >= 6 | **93.98 ± 0.40%** | 94.63 ± 0.85% |
| >= 8 (the most significant bit) | 92.13 ± 0.53% | 94.44 ± 0.73% |

On validation >= 6 is better (+1.9 points); on test both tie. The main result keeps the most significant bit because
it needs no step on the chip (a threshold of 6 costs one comparison per pixel before the network).

### Distillation: only with a teacher better than the student

Training the binary network to imitate the FP32 original (distillation) helps only when the original, seeing the
same input as the binary network, is clearly better than what the binary network reaches alone. Here it is not: the
original was trained on grey levels, and on binary input it drops to 71-91%. Test accuracy, 3 seeds:

| Configuration | Distillation | Labels only | The original on that input |
|---|---|---|---|
| 1-bit input (> 0), x4 | 74.44 ± 1.55% | **90.74 ± 0.58%** | 70.83% |
| 1-bit input (>= 6), x4 | 90.74 ± 1.05% | **94.63 ± 0.85%** | 91.39% |
| 1-bit input (>= 8), x4 | 88.52 ± 0.42% | **94.44 ± 0.73%** | 88.33% |
| 1-bit input (>= 8), x2 | 88.52 ± 0.16% | **94.54 ± 1.31%** | 88.33% |
| 4-bit input, x2 | 97.41 ± 0.42% | 97.87 ± 0.58% | 98.33% |

With a strong teacher the picture flips: see `cnn_cifar_resnet20`, where distillation from a published ResNet-20 adds
4.8 points. The same rule explains both.

## Reproduce

**Without training:** [`reference/`](reference/README.md) holds seed 42 of the main result (64-256-10, fully binary), ready to compile or
measure, next to its INT8 model.

**Download the trained models:** the 3 seeds of the main result are on Hugging Face,
[symbex-lab/mlp-digits](https://huggingface.co/symbex-lab/mlp-digits): per seed the binarized model
(`.pth`), the C headers for both arithmetics (AND, XNOR), the configuration, the training / export summaries and the
measurement on every board (5 chips, both arithmetics, equal to the simulation 100 %), with its date (December 9,
2026) and the SYMBEX-1 commit (`4953550`). `SHA256SUMS` checks the files.

```
pip install -U huggingface_hub
hf download symbex-lab/mlp-digits --local-dir mlp-digits
cd mlp-digits && sha256sum -c SHA256SUMS
```

From `benchmarks/mlp/mlp_digits/` (environment `env_bench`).

**Option A -- the same FP32 model (recommended).** The FP32 original is published in `models/digits_mlp.pth`
(43 KB, sha256 `9dd155035e5f9a5881b2475bd1b85aadf8eb9b3a990087ab0872deedda5bfa2b`); `model.get_fp32` uses it when
present, and every summary file records the sha256 of the model it started from (`fp32_sha256`). The data split
needs no file: `model.py` rebuilds it from scikit-learn's Digits with a fixed seed.

**Option B -- everything from scratch.** Delete `models/digits_mlp.pth`: the first run retrains it (seconds). Training
is not bit-identical across machines, so the sha256 will differ and the results are expected to move within the seed
noise.

```
sha256sum models/digits_mlp.pth                                                                           # option A
python digits_symbex.py --seeds 3 --input-bits 1 --widths 2 --no-distill                                  # main, PC
python digits_symbex.py --seeds 3 --board uno --port /dev/ttyUSB1 --input-bits 1 --widths 2 --no-distill   # Uno
python digits_symbex.py --seeds 3 --board esp32 --port /dev/ttyUSB0 --input-bits 1 --widths 2 --no-distill --compare-arithmetic
python digits_symbex.py --seeds 3 --board pico2_riscv --port /dev/ttyACM0 --input-bits 1 --widths 2 --no-distill --compare-arithmetic
python digits_symbex.py --seeds 3 --input-bits 1 --widths 4 --no-distill                                  # widths (also 8)
python digits_symbex.py --seeds 3 --input-bits 4                                                          # 4-bit input
python digits_symbex.py --seeds 3 --input-bits 1 --widths 4 --no-distill --input-threshold 6              # thresholds
python digits_tflite.py --board esp32 --port /dev/ttyUSB0                                                 # TFLite
python digits_tflite.py --board s3 --port /dev/ttyACM0 --usb
```

The precision ladder (64-256-10, 8-bit input, labels only; add `--weights ram` / `--model-ram` for the RAM variant,
`--popcount lut16` for SYMBEX on the Pico 2):

```
python digits_tflite.py --hidden 256 --board esp32 --port /dev/ttyUSB0             # INT8 TFLite (--float: FP32)
python digits_lowbit.py                                                               # INT8 / INT4 / INT2 QAT, PC
python digits_lowbit.py --chip-only --board esp32 --port /dev/ttyUSB0                # ESP-NN on the chip
python digits_espdl.py --ppq-python <esp-ppq python> --board esp32 --port /dev/ttyUSB0   # ESP-DL
python digits_symbex.py --config symbex_h256.toml --no-distill --seeds 3 --board esp32 --port /dev/ttyUSB0
python ../../../tools/dev/fine_profile.py runs/symbex_s42_h256_nd --board esp32 --port /dev/ttyUSB0 \
    --header runs/symbex_s42_h256_nd/chip_esp32/src/model_symbex.h --json <out.json>   # time per layer (--usb on the S3)
```

The first run prepares the data (`../../data/digits/`) and, if missing, trains the FP32 original. Trained models stay in `runs/` (the chip stage re-exports in seconds, without retraining). The board measurements
of October 28 were made with `tools/chip_test.py` on the exported folders (both arithmetics, `--popcount swar`;
the ESP32-S3 through its native USB port with `--usb`). Re-measured on December 9, 2026 on master (`4953550`), 3 seeds, 5 boards:
every result reproduces (latency within 0.002 ms, RAM within 0.02 KB, equal to the simulation 100 %); the new
measurements are in `results/<chip>/` and on Hugging Face.

## Future work

1. **Energy per inference** on the boards, measured like the other benchmarks (`ENERGY.md` in each of their folders).
2. **The vertical first layer for the 1-bit input on the ESP32-S3:** alone, its kernel is 5-10× faster
   (`benchmarks/experiments/chip_kernels/LOGBOOK_first_layer.md`); the whole network with it is not measured yet.
3. **The pixel threshold chosen on validation:** `>= 6` is 1.9 points better there than the most significant bit used
   by the main result, for one comparison per pixel on the chip.

## Files

| File | What it is |
|---|---|
| `models/digits_mlp.pth` | the FP32 original every result starts from (sha256 above) |
| `model.py` | the FP32 original (`DigitsMLP`) and the data (Digits, scaled to 0-255, the same split everywhere) |
| `symbex.toml` | the CDT configuration (Arduino Uno: 2 KB of RAM, 32 KB of flash, 50% budget) |
| `digits_symbex.py` | runs the CDT per seed and per board; summary tables |
| `digits_tflite.py` | the INT8 reference with TensorFlow Lite Micro (ESP32, ESP32-S3, Pico 2; `--hidden 256`, `--float`) |
| `digits_lowbit.py` | INT8 / INT4 / INT2 with quantization-aware training (`tools/lowbit`), on ESP-NN kernels |
| `digits_espdl.py` | the INT8 reference with Espressif's ESP-DL (needs esp-ppq in its own environment) |
| `symbex_h256.toml` | the CDT configuration of the precision ladder (64-256-10, 8-bit input) |
| `results/<chip>/*h256*` | the precision ladder (`results/studies/lowbit_h256*.json`: the INT8 / INT4 / INT2 training) |
| `results/<board>/symbex_s<seed>_h256_nd_steps_<board>_flash.json` | time per layer of the ladder's SYMBEX network |
| `results/<board>/symbex_seeds_<board>_b1_w2_nd.json` | main result (fully binary, x2, labels only), per board |
| `results/<board>/symbex_seeds_<board>_b4.json` | 4-bit input (x2), per board |
| `results/pc/symbex_seeds_pc_*.json` | every variant on the PC: validation and test accuracy |
| `results/<board>/tflite_<board>.json` | TensorFlow Lite Micro |
| `results/<chip>/symbex_s<seed>_*` | every seed: training, estimate and export in `pc/`, chip measurements in the board's folder |
| `results/earlier/` | the earlier results, when the test images were also the validation set |

## Earlier version

Until October 28 the test images were also the validation set, so the width (x4) and the threshold were chosen on
test. With a validation split carved from the training data, the widths tie and the smallest (x2) is chosen: the
main result is now half the flash and twice as fast, at the same accuracy. The earlier results stay in
`results/earlier/`.

Measured in October 2026 on an Arduino Uno (ATmega328P), an ESP32 dev board (PlatformIO `esp32dev`), an
ESP32-S3-DevKitC-1 and a Raspberry Pi Pico 2 (RP2350), all at their stock clocks; weights in flash, the minimum-RAM
counting mode (`popcount = "swar"`, no lookup table in RAM).
