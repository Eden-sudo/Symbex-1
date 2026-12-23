<p align="center">
  <img src="docs/assets/symbex-1-banner.jpg" alt="SYMBEX-1, binary neural networks for microcontrollers" width="100%">
</p>

<p align="center"><b>Binary neural networks, end to end, measured on real chips.</b></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Eden-sudo/Symbex-1?color=0d9488&label=license" alt="license"></a>
  <a href="https://symbex-1.pages.dev/"><img src="https://img.shields.io/badge/website-symbex--1.pages.dev-0f766e" alt="website"></a>
  <a href="benchmarks/"><img src="https://img.shields.io/badge/chips-ESP32%20%7C%20ESP32--S3%20%7C%20RP2350%20%7C%20AVR-115e59" alt="chips"></a>
  <a href="https://github.com/Eden-sudo/Symbex-1/pulls"><img src="https://img.shields.io/badge/PRs-welcome-f97316" alt="PRs"></a>
  <a href="README.es.md"><img src="https://img.shields.io/badge/leer-en%20espa%C3%B1ol-334155" alt="leer"></a>
</p>

**SYMBEX-1 shrinks a neural network to one bit per weight and runs it on a small microcontroller.** You bring a PyTorch
model and your data. SYMBEX trains the binary network, writes it as plain C with integers only, and checks on your board
that the chip gives exactly the same answers as the PC.

## The idea

A normal INT8 network stores each weight in 8 bits and multiplies. A binary network stores each weight in **1 bit**, so
multiplying becomes comparing bits and counting them:

```
input     1 0 1 1 0 1 0 0
weights   1 1 1 0 0 1 0 1
equal?    1 0 1 0 1 1 1 0   ->  5 matches  ->  5 >= threshold?  ->  output bit: 1 or 0
```

The chip compares 32 of these at once, or 128 with the ESP32-S3's SIMD unit. The model gets smaller and faster,
and the price is accuracy: sometimes none, sometimes a lot. [How it works, with diagrams](docs/en/how-it-works.md).

## What we measured

The same network on the same chip, binary against INT8 with TensorFlow Lite Micro. From the task that loses nothing to
the one that loses the most:

| Task | Accuracy, binary / INT8 | Speed on the ESP32-S3 | Speed on the ESP32 | Model size, binary / INT8 | RAM on the ESP32-S3, binary / INT8 |
|---|---|---|---|---|---|
| [Finding people](benchmarks/conv2d/fomo_voc_person/) (FOMO) | F1 30.2 / 30.2 %: **a tie** | **2.6× faster** | **only binary fits** | 41 / 237 KB | 206 / 229 KB |
| [Heartbeats](benchmarks/conv1d/ecg_mitbih/) (ECG) | 75.0 / 72.4 %: **a tie** ¹ | **5.2× faster** | **2.2× faster** | 10 / 69 KB | 29 / 46 KB |
| [Clothes](benchmarks/mlp/mlp_fashion/) (Fashion-MNIST) | 87.5 / 90.0 % | **41× faster** ² | **9.1× faster** | 27 / 187 KB | 4.7 / 6.7 KB |
| [Human activity](benchmarks/conv1d/har_ultracompact/) (HAR) | 58.8 / 67.9 % | **4.2× faster** | **2.2× faster** | 6 / 43 KB | 23 / 25 KB |
| [Small photos](benchmarks/conv2d/cnn_cifar_resnet8/) (CIFAR-10, ResNet-8) | 71.3 / 87.0 % ³ | **3.0× faster** | **2.7× faster** | 24 / 96 KB | 63 / 102 KB |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speedup_dark.svg">
  <img alt="SYMBEX speed-up over TensorFlow Lite Micro INT8 per benchmark and chip" src="docs/assets/speedup.svg">
</picture>

Fully binary networks, 3 seeds, weights in flash, current libraries (December 2026). HAR and ECG show the largest network
of each benchmark. [Every table, with dates, the Pico 2 and ESP-DL](docs/en/results.md).

- **RAM buys speed.** ResNet-8 on the ESP32-S3 can also run in 15 KB, but then it is slower than INT8 (0.80×, "standard"
  in the chart). On the classic ESP32 its 2.7× takes 215 KB, against 75 KB for INT8; with 79 KB it is 1.9× faster.
- **Why the ESP32-S3 gains more.** Our fastest engine for convolutions uses its SIMD unit to count 128 positions at once.
  The classic ESP32 has no SIMD unit.
- **Did you see 14.8× here before?** It was right in November 2026, for ResNet-8 with 8-bit ends on the classic ESP32.
  The current TensorFlow Lite Micro kernels run that INT8 network 6× faster (718 to 120 ms), so today it is 2.5×.
- ¹ Balanced accuracy on patients never seen in training; the gap is within the spread between seeds.
- ² With the weights in RAM instead of flash the gap closes to 1.37×.
- ³ Keeping the first layer and the classifier in 8 bits raises it to 76.7 %. INT8 is the official MLPerf Tiny model.

It also runs where TensorFlow Lite Micro does not: on an **Arduino Uno** it reads [handwritten digits](benchmarks/mlp/mlp_digits/)
with 94.5 % accuracy in 5.3 ms, with 3.4 KB of flash and 0.21 KB of RAM.

## Last update

**Boards last measured: December 16, 2026.** We measured again because the INT8 libraries got much faster. The numbers
above come from these versions:

| Software | Version | Boards |
|---|---|---|
| SYMBEX-1 (`lib_symbex`) | commit [`960d27e`](https://github.com/Eden-sudo/Symbex-1/commit/960d27e), December 16, 2026 | all |
| TensorFlow Lite Micro | esp-tflite-micro 1.4.1 with ESP-NN 1.6.0 | ESP32, ESP32-S3 |
| ESP-DL | 3.3.16 and 3.3.17 | ESP32, ESP32-S3 |
| ESP-IDF | 6.1.0 (PlatformIO espressif32 7.1.3) | ESP32, ESP32-S3 |

- SYMBEX-1 has no numbered version yet. That commit is the engine at the end of the December measurements; some numbers
  were taken days earlier, with earlier commits.
- We also tried esp-tflite-micro 1.4.4 on ResNet-8: the time changed by less than 1 %.
- One number above is older: SYMBEX's ResNet-8 on the ESP32-S3 is from November 2026. We checked it again on December 15
  and it was within 3 %.
- On the Pico 2, part of the INT8 side is still from November 2026; [Results](docs/en/results.md) says which.

## Should you use it?

Binary networks do not replace INT8: they trade accuracy for speed and size.

| Binary is a good fit | INT8 is the better choice |
|---|---|
| The INT8 model does not fit or is too slow | Every point of accuracy matters |
| Detection and yes/no questions: is someone there? | Many classes that differ in fine detail, like photos |
| Flash is scarce: these models are 4-8× smaller | The model already fits and is fast enough |

## Try it

**On your PC** (Python and gcc). Train a small binary network that reads handwritten digits, turn it into C and check it:

```
pip install -r requirements.txt
cd benchmarks/mlp/mlp_digits
python digits_symbex.py
```

It took about 20 seconds on a laptop with a GPU. Look for `EXACTNESS : 100.00%`: the C gives the same answers as the
simulation.

**On a board.** From the root of the repository, flash the example; it must print `8/8 equal to the PC simulation`:

```
cd Symbex1_PIO
pio run -t upload && pio device monitor -b 115200
```

To use it with your own network:

1. **Describe it** in a `symbex.toml`: the network, the data and the chip's limits
   ([example with every option](tools/configs/example.toml)).
2. **Run the compiler**, the [CDT](docs/en/cdt.md): it trains, writes the C header and checks it.
3. **Add [`lib_symbex`](Symbex1_PIO/lib/lib_symbex/) and the header** to your firmware, and call one function
   ([complete example](Symbex1_PIO/src/main.cpp)):

   ```c
   #include "model_symbex.h"   // written by the CDT

   int cls = symbex_mlp_infer(input);   // the same call for every network
   ```

**Layers:** dense, 1D and 2D convolutions, shortcuts and max pooling. Not yet: depthwise and recurrent. The CDT converts
a dense PyTorch model by itself; convolutional networks are written with SYMBEX's binary layers, as in the
[benchmarks](benchmarks/). **Chips:** ESP32, ESP32-S3, Raspberry Pi Pico 2 (both cores), Arduino Uno, and any PC with a
C compiler.

## Why trust the numbers

- **Exact:** the C on the chip must equal the PC simulation on 100 % of the inputs checked, for every exported model.
- **Fair:** same network and same chip on both sides, and INT8 comes from its official tools.
- **No peeking:** every choice is made on validation data; the test set is used once.

The full rules: [methodology](docs/en/methodology.md).

## Learn more

| I want to... | Read |
|---|---|
| understand how it works | [How it works](docs/en/how-it-works.md) |
| see every result, and what we learned | [Results](docs/en/results.md) |
| convert my own network | [The CDT](docs/en/cdt.md) |
| use the C library | [The library](docs/en/library.md) |
| know why it is fast on the ESP32-S3 | [The vertical engine](docs/en/vertical.md) |
| find my way around the folders | [Documentation](docs/en/README.md#repository-layout) |
| contribute | [CONTRIBUTING.md](CONTRIBUTING.md) |

Binary networks are not new: FINN runs them on FPGAs, daBNN and Larq on phones, and eBNN, ultracompactBNN and CBin-NN on
microcontrollers. SYMBEX-1 adds the whole path, from training to an exact check on several commercial chips.

## Citation

If you use SYMBEX-1, please cite this repository.

## Contributors

- **Carlos Duarte (Edén)**, [Eden-sudo](https://github.com/Eden-sudo): creator and lead.
- **Obed Gonzales**, [Obed0101](https://github.com/Obed0101): tests, ternary method, INT4 / INT2 baselines, language model tools.
- **Abrahan Aparicio**, [abrahandejesusaparicio-code](https://github.com/abrahandejesusaparicio-code): person detection, data split fix, kernel review.

What each person did, in detail: [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Use of AI

Claude (Anthropic) assisted with programming, testing, data analysis and documentation. Gemini (Google) helped search
for related work. MendCode gave automated code reviews. The authors direct the design and the experiments and are
responsible for the results.

## License

SYMBEX-1 is free software under the [Apache License 2.0](LICENSE). In short (the license text is what counts):

- You can use, modify and share it in any project, also commercial or closed-source, without asking.
- If you distribute it, or a product or firmware that includes it, include the license and the credits in
  [NOTICE](NOTICE), keep the copyright notices, and say which files you changed.
- If you use it in a paper or a talk, please [cite it](#citation).

Versions published before this change remain available under the GNU AGPL-3.0. The folder
[`llama2c`](benchmarks/experiments/tiny_llm/chip_l2c/llama2c/) is not ours and keeps its own MIT license.

Spanish version: [README.es.md](README.es.md)
