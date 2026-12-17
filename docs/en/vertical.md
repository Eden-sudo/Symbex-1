# The vertical engine: ResNet-8 in 6.0 ms on the ESP32-S3

*[Leer en español](../es/vertical.md)*

The vertical engine is a second way to run SYMBEX-1's binary convolutional networks (`layers/conv/symbex_bool`).
It runs **the same exported network, with the same data in flash and the same output bits**, but turns the loops
around: instead of counting the bits of one window at a time, it counts **128 windows at once**, one bit of each in a
128-bit register. On the ESP32-S3 this uses the PIE SIMD unit for what it does best (128-bit logic). With the current
ResNet-8 recipe (an int8 stem and a pooled int8 classifier, every other layer binary; 76.68 ± 0.34 % on the test set)
it runs in **9.69 ms with the weights in flash: 3.3× faster than the standard engine, 3.2× faster than TensorFlow Lite
Micro INT8 and 1.54× faster than Espressif's ESP-DL INT8**. Two optional modes build the engine's plane lists and
thresholds once into RAM at start: **compact** (7.10 ms, 137.9 KB of RAM) and **prepared** (**6.01 ms**, 216.9 KB:
5.2× faster than TFLite Micro, 2.49× faster than ESP-DL). Whoever deploys the network chooses.

> [!NOTE]
> This page uses the *mixed* network (int8 first layer and classifier). The other pages show the **fully binary**
> ResNet-8 (thermometer input, every layer binary, 71.28 ± 0.81 %) as the baseline. On the S3, with the weights in
> flash (3 seeds): vertical 10.36 ms (62.6 KB of RAM, 3.0× TFLite Micro, 1.44× ESP-DL), compact 7.70 ms (150.8 KB),
> prepared 6.44 ms (238.0 KB, 4.9× / 2.32×); standard engine 39.19 ms (0.80×, TFLite faster). On the classic ESP32:
> vertical 50.47 ms, compact 44.94 ms (2.67×). See [Results](results.md).

On the S3 the vertical engine is what makes SYMBEX faster than INT8: since ESP-NN 1.6.0, TFLite Micro runs ResNet-8 in
31.28 ms and SYMBEX's standard engine (32.33 ms) only ties it.

## Results

ResNet-8 on CIFAR-10, the MLPerf Tiny shape (16-32-64 channels), current recipe, on the ESP32-S3 at 240 MHz, weights in
flash, December 2026 (TFLite Micro with ESP-NN 1.6.0, ESP-DL 3.3), median of 1000 images, every image **100 % equal to
the integer simulation**. SYMBEX: mean ± standard deviation over the 3 seeds (42, 43, 44)
([the benchmark](../../benchmarks/conv2d/cnn_cifar_resnet8/README.md)):

| Engine / library | Weights in flash | RAM | Flash of the model |
|---|---|---|---|
| **SYMBEX vertical engine, prepared (optional)** | **6.01 ± 0.01 ms** | 216.9 KB | 29.0 KB |
| **SYMBEX vertical engine, compact (optional)** | **7.10 ± 0.02 ms** | 137.9 KB | 29.0 KB |
| **SYMBEX vertical engine** | **9.69 ± 0.02 ms** | 54.2 KB | 29.0 KB |
| SYMBEX vertical engine, low RAM (`-DSYMBEX_BOOL_VERTICAL_LOW_RAM`) | 10.46 ± 0.01 ms | 45.8 KB | 29.0 KB |
| SYMBEX standard engine | 32.33 ± 0.00 ms | 15.2 KB | 29.0 KB |
| ESP-DL INT8 | 14.94 ms | 70.6 KB | 92.0 KB |
| TFLite Micro INT8 (ESP-NN 1.6.0) | 31.28 ms (26.53 ms with the weights in RAM) | 102.2 KB | 96.2 KB |

- With the weights in flash, the deployment everyone uses, the default vertical engine is **1.54× faster than ESP-DL**
  with less RAM (54.2 against 70.6 KB), and 3.2× faster than TFLite Micro. The low-RAM build (the shifted planes built
  a few tiles at a time) keeps 1.43× over ESP-DL with 45.8 KB.
- Accuracy does not change with the engine (same bits): 76.68 ± 0.34 % against 86.97 % for MLPerf's INT8 model and
  86.52 % for ESP-DL's.
- FOMO person detection (map widths 96 → 48 → 24 → 12) runs on it too: 49.45 ms, 2.56× faster than TFLite Micro and
  1.22× faster than ESP-DL ([How to use it](#how-to-use-it)).

**November 2026, the fully binary recipe** (thermometer input, every layer binary, 71.3 % on the test set; TFLite
Micro with the ESP-NN of that month, ESP-DL from a quick check of 100 test inputs). Kept as the record of how the engine
was built; the comparisons above replace it:

| Engine / library | Weights in flash | Weights in RAM | RAM (weights in flash) | Flash of the model |
|---|---|---|---|---|
| SYMBEX vertical engine, prepared (optional) | 6.44 ± 0.02 ms | 6.44 ± 0.02 ms | 238.0 KB | 24.3 KB |
| SYMBEX vertical engine, compact (optional) | 7.70 ± 0.05 ms | 7.70 ± 0.05 ms | 150.8 KB | 24.3 KB |
| SYMBEX vertical engine | 10.36 ± 0.05 ms | 10.36 ± 0.05 ms | 62.6 KB | 24.3 KB |
| SYMBEX standard engine | 39.19 ms | — | 14.8 KB | 24.3 KB |
| ESP-DL INT8 (quick check, Nov 2) | 14.8 ms | 9.8 ms (147 KB of RAM) | not recorded | — |
| TFLite Micro INT8 (ESP-NN before 1.6.0) | 52.0 ms | — | 80.5 KB | 96.2 KB |

- SYMBEX does not get faster with its weights in RAM: its 24 KB of weights already stay in the data cache. The RAM
  column is with the weights in flash; with them in RAM add 24 KB (87.0, 175.1 and 262.4 KB).

Time per step on the chip (seed 42, weights in flash, `swar`, 1000 images; measured before the tuning below, which took
the totals from 11.09 to 10.36 ms and from 7.36 to 6.44 ms; the tuning table measures 300 images, so its "before" reads
11.02 ms):

| Step | Standard | Vertical | Speed-up | Vertical, prepared |
|---|---|---|---|---|
| thermometer + stem 24→16, 32×32 | 7.84 ms | 2.09 ms | 3.8× | 1.72 ms |
| block 0: conv 16→16, 32×32 | 7.73 ms | 1.29 ms | 6.0× | 1.01 ms |
| block 1: conv 16→16, 32×32 | 7.73 ms | 1.29 ms | 6.0× | 1.01 ms |
| block 2: conv 16→32, stride 2, + OR pool + 1×1 | 5.40 ms | 1.15 ms | 4.7× | 0.83 ms |
| block 3: conv 32→32, 16×16 | 4.28 ms | 1.23 ms | 3.5× | 0.69 ms |
| block 4: conv 32→64, stride 2, + OR pool + 1×1 | 3.01 ms | 1.71 ms | 1.8× | 1.00 ms |
| block 5: conv 64→64, 8×8 | 3.13 ms | 2.17 ms | 1.4× | 0.95 ms |
| classifier | 0.06 ms | 0.17 ms | 0.35× | 0.16 ms |
| **total** | **39.19 ms** | **11.09 ms** | **3.5×** | **7.36 ms** |

The large maps gain the most: one register holds 128 output pixels, and an 8×8 map has only 64. The classifier is
slower because the final map is converted from planes back to the standard layout first. The prepared mode saves the
time spent building each output's plane list and thresholds on the chip, most of it in the 8×8 and 16×16 blocks,
where each list is used for few tiles.

## The formula

A fully binary layer computes, for every output pixel and output channel `o`
([How it works](how-it-works.md), section 2):

$$\text{raw} = (\text{bits equal}) - (\text{bits different}) \quad\text{over the in-image part of the window}, \qquad
\text{out} = \text{raw} \ge T_o$$

With `n` the valid bits of the window, `pcx` the bits of the window that are 1, `pw` the weights that are 1 at the valid
positions, and `cnt` the positions where both are 1, the bits that differ are `d = pcx + pw − 2·cnt`, so

$$\text{raw} = n - 2d = n - 2\,\text{pcx} - 2\,\text{pw} + 4\,\text{cnt} \ge T_o
\;\Longleftrightarrow\; 2\,\text{cnt} - \text{pcx} \ge \frac{T_o + 2\,\text{pw} - n}{2}$$

The left side is an integer, so the condition is exactly

$$\boxed{\,2\,\text{cnt} - \text{pcx} \ge E, \qquad E = \left\lceil \frac{T_o + 2\,\text{pw} - n}{2} \right\rceil\,}$$

- `cnt` depends on the input and the weights: it is **the only count per output channel**.
- `pcx` depends on the input only: it is counted **once per pixel**, shared by every output channel.
- `E` depends on the weights and on which kernel pixels fall inside the image (`pw` and `n`), not on the input: it is
  computed once per output channel and **border kind** (below), when the layer starts.

`E` is clamped to `[−K, K + 1]` (`K = k·k·C_in`), which keeps every outcome: below `−K` the output is always 1, above
`K` always 0.

## The new inference logic

The standard engine works **horizontally**: for one output pixel it copies the window into a buffer, then counts its
bits against the weight row of every output channel. The vertical engine works **vertically** (bit-sliced): a 128-bit
**plane** holds one bit of 128 output pixels, and the counts are kept as planes too (plane `i` = bit `i` of the
count of all 128 pixels).

```mermaid
flowchart LR
    A["input map<br/>(one plane per channel)"] --> B["shifted planes<br/>one per kernel pixel × channel"]
    B --> C["pcx: bits of every window<br/>(once per pixel)"]
    B --> D["cnt: sum of the planes whose<br/>weight is 1 (per output channel)"]
    W["1-bit weights (flash)"] --> L["plane list<br/>(built on the chip)"] --> D
    T["thresholds + weight counts (flash)"] --> E["E per border kind"]
    C --> F["2·cnt − pcx ≥ E<br/>128 output bits at once"]
    D --> F
    E --> F
```

1. **Channel planes.** A map is stored as one plane per channel: bit `p` of plane `c` is pixel `p` (row-major) of
   channel `c`. Every plane has zero words before and after it, which act as the zero padding of the convolution.
2. **Shifted planes.** For every kernel pixel `(kh, kw)` and input channel `c`, the plane of `c` is shifted by
   `(kh − 1)·W + (kw − 1)` bits, and the pixels whose source column falls outside the image are masked out. That gives
   `K = k·k·C_in` planes per tile of 128 output pixels, in the order of the bits of a weight row (`q·C_in + c`).
   Stride 2: each input plane is first split into its 4 phases (even/odd rows × even/odd columns), and the shifts are
   then made on the output grid.
3. **Vertical counting.** Adding `N` planes bit by bit is done with **carry-save adders** (Harley-Seal): every 8 planes
   cost 7 adders of 5 logic instructions each and leave one "eights" plane, which is counted again the same way. On the
   S3 every instruction works on 128 pixels (`ee.andq`, `ee.xorq`, `ee.orq` on the `q` registers).
   - `pcx`: the sum of all `K` planes of the tile, once per layer and tile.
   - `cnt` for output channel `o`: the sum of **only the planes whose weight is 1**. Instead of AND-ing every plane with
     its weight, the engine walks a **list** of those planes (byte offsets), so an output channel with `m` weights at 1
     costs `m` plane loads, not `K`.
4. **Threshold, 128 outputs at once.** The output bit is the sign of `2·cnt − pcx − E`. The engine adds three 12-bit
   operands, bit-sliced: `V = 2·cnt + (2048 − pcx) + (2048 − E)`. Then `V = 4096 + (2·cnt − pcx − E)`, and since
   `|2·cnt − pcx − E| < 4096`, **the output bit is bit 12 of V**. A carry-save add plus a carry chain gives it for all 128
   pixels in about 110 instructions, with no comparison and no branch.
5. **Border kinds.** `E` changes where the window loses kernel pixels at the image border. The output rows are grouped
   by which kernel rows fall inside the image (top, middle, bottom) and the columns the same way, so a 3×3 layer has at
   most 3 × 3 = 9 kinds. The threshold operand of a tile is the plane of the commonest kind, corrected with the lane
   masks of the other kinds where their `E` differs; tiles with the same masks share it.

### What is computed on the chip, so the flash stays small

The exported data does not change: the same 1-bit weight rows, the same thresholds and per-pixel weight counts
(24 KB for ResNet-8). The extra data the engine needs is built on the chip, while the layer runs:

- **The plane lists**, from the 1-bit weights, one byte (8 weights) per step with a 256-entry table and no branches
  (1.5 ms for all the convs in the layer study). Precomputed lists and thresholds would take 181 KB of flash instead
  of 27 KB, and with a cold cache they ran slower (14.3 ms for all the convs, against 9.5 ms built on the chip).
- **The threshold operands** per output channel and border kind, from `T_o` and the weight counts.

## Tuning (Nov 3)

A code review proposed six changes. Each one was built as its own variant and measured on the S3 (seed 42, weights in
flash, 300 images, every run 100 % exact) before keeping or dropping it, one on top of the other:

| Change | Vertical | Prepared | Kept |
|---|---|---|---|
| before | 11.02 ms | 7.36 ms | |
| D: `count_finish` clears only the count planes the threshold reads | 10.95 ms | 7.29 ms | yes |
| C2: `shift_plane` unrolled, four 32-bit words per step | 10.48 ms | 6.83 ms | yes |
| C1: the classifier reads the final planes with `transpose32` instead of bit by bit (0.178 → 0.110 ms) | 10.41 ms | 6.78 ms | yes |
| B: the stride-2 phase planes share the work block with other buffers | 10.44 ms | 6.79 ms | yes (2.7 KB less RAM) |
| C3: tile types computed once (in init, or in the prepared block), not at every inference | **10.34 ms** | **6.40 ms** | yes |
| A: tiles in the outer loop (smaller shifted-plane buffer) | 10.41 ms | 7.09 ms | no: slower |

A saves RAM only in wider layers than ResNet-8's (its largest shifted-plane buffer is 19.5 KB) and forces the lists
and thresholds to be rebuilt for every tile, so it was dropped. The compact mode came after these changes; the final
library, with its compact branch, measures 10.36 and 6.44 ms (3 seeds, 1000 images).

## Exactness

The vertical engine is checked like the standard one:

- `Symbex1_PIO/lib/lib_symbex/tests/run_tests.py` runs whole random networks (identity, pooled 1×1 and 1×1 shortcuts, stride 2, every border,
  thresholds at the extremes) through both engines and checks **the class and the final map, bit by bit**, in the 6
  HAL configurations, also with AddressSanitizer and UBSan (`--stress`).
- The CDT export compiles the header with `-DSYMBEX_BOOL_VERTICAL` and checks it against the integer simulation
  (2000 validation images, 100 %).
- On the chip, `chip_test.py --engine vertical` (and `vertical_prepared`, `vertical_compact`) checks every image
  against the simulation (1000 images, 100 % on every seed, flash and RAM).
- The CDT computes the size of the prepared and compact blocks in Python and checks it against the library's
  `symbex_bool_vertical_prepared_bytes` / `..._compact_bytes` when it validates the header.

## How to use it

The header of every fully binary conv network exported by the CDT supports both engines. Build with
`-DSYMBEX_BOOL_VERTICAL` to use the vertical one (same `symbex_mlp_infer`), or measure it directly:

```
cd tools
python chip_test.py ../benchmarks/conv2d/cnn_cifar_resnet8/runs/w1_s42 --board s3 --port /dev/ttyACM0 --usb \
    --engine vertical --popcount swar
```

`--popcount swar` leaves out the 64 KB counting table the vertical engine does not use. In C, the engine is
`symbex_bool_vertical_init` (once, on a 16-byte aligned work block of `symbex_bool_vertical_work_bytes`) and
`symbex_bool_net_run_vertical` (`include/layers/conv/symbex_bool_vertical.h`).

**Prepared mode (optional, more RAM, faster).** Build with `-DSYMBEX_BOOL_VERTICAL -DSYMBEX_BOOL_VERTICAL_PREPARED`
(or `--engine vertical_prepared` in chip_test.py): the header reserves a second block and its init builds there, once,
every output's plane list and threshold planes from the same flash data (no extra flash). In C:
`symbex_bool_vertical_prepared_bytes` gives the size, `symbex_bool_vertical_prepare` fills a 16-byte aligned buffer
that must stay alive (it returns -1 and leaves the engine as it was if the buffer is too small). The output is the
same, bit for bit; the library tests check it on 400 random networks.

**Compact mode (optional, about half the RAM of prepared).** Build with `-DSYMBEX_BOOL_VERTICAL
-DSYMBEX_BOOL_VERTICAL_PREPARED_COMPACT` (or `--engine vertical_compact`). The block keeps the plane lists, but instead
of a threshold plane per output and tile type it keeps one 16-bit `E` per output and border kind plus the lane masks of
each kind; the threshold planes of an output channel are rebuilt from them when the layer reaches it. ResNet-8: a 90 KB
block instead of 179 KB, 7.70 ms instead of 6.44 ms. In C: `symbex_bool_vertical_prepared_compact_bytes` and
`symbex_bool_vertical_prepare_compact`, same rules as the prepared ones.

**Code in RAM (optional).** `-DSYMBEX_CODE_IN_RAM` (or `--code ram` in chip_test.py) puts the engine's inner loops in
RAM: `.time_critical` on the RP2350, IRAM on the ESP32 chips (4.9 KB of IRAM on the S3 with ResNet-8; chip_test.py adds it to the RAM total as `ram.code_in_ram`). On the S3 it changes the times
by about 3 % (int8 stem recipe: 9.73 → 9.43 ms by default, 6.03 → 5.91 ms prepared, table below); on the Pico 2 it removes the dependence on the 16 KB flash cache (see [Other chips](#other-chips-pico-2-and-the-classic-esp32)).

Shapes it runs (`symbex_bool_vertical_check` says which part of a network is not): kernels 1×1 and 3×3; stride 1, or
stride 2 with a 3×3 kernel and an input twice the output; map widths up to 127 whose column pattern repeats within 32 words
(`w / gcd(w, 32) ≤ 32`; widths that divide 32 take a faster path; the bits past `h·w` are kept at 0); output maps up to 32768 pixels (256 tiles of 128);
`k·k·C_in` a multiple of 8 and below 2048; a thermometer of at most 32 bits per pixel. ResNet-8 on CIFAR-10 fits all of
them, and so does FOMO (96 → 48 → 24 → 12 wide): on the S3, weights in flash, 3 seeds, exact 100 %, 49.45 ± 0.09 ms
against 126.35 for the standard engine (2.56×) and 60.35 for ESP-DL, with 206 KB of RAM (48.40 ± 0.09 ms with the
weights in RAM too, 247 KB; the compact and prepared modes need 410 / 642 KB and do not fit; the classic ESP32 is 42 KB
short, so FOMO stays on the standard engine there).
The int8 stem still needs an output width that divides 32. The 1D networks run on the standard engine. Other chips run the same steps in portable C (correct and exact; the large speed-up comes from the S3's 128-bit
registers, the Pico 2 is below). Separate instances share nothing (each call keeps its counting state on its own stack
and work block), so two networks can run at the same time on two cores, or in two tasks (on the S3, two tasks on one
core also need the RTOS to save the PIE registers on a task switch).

## Other chips: Pico 2 and the classic ESP32

The same portable C on the Raspberry Pi Pico 2 (RP2350, 150 MHz, 32-bit words instead of 128-bit planes), ResNet-8,
seed 42, 1000 images, every one 100 % equal to the simulation (one seed: a ranking, not a 3-seed result):

| Core | Standard engine | Vertical | Compact | Prepared |
|---|---|---|---|---|
| Cortex-M33 | 74.5 ms | 67.9 ms | 59.4 ms | **57.4 ms** |
| Hazard3 (RISC-V) | **56.1 ms** | 69.6 ms | 61.7 ms | 60.1 ms |

- On the M33 the vertical engine wins (1.30× with the prepared mode); on Hazard3 the standard engine stays faster,
  because Hazard3 counts the bits of a word in one instruction (`cpop`).
- The Pico 2 runs its code from flash through a 16 KB cache, so where the linker puts the hot loops matters: during the
  tuning, the same prepared engine on Hazard3 measured 60.0, 69.9 or 76.8 ms depending only on the code layout. With
  `-DSYMBEX_CODE_IN_RAM` (`--code ram`) it measured 60.0 ms in every layout. In this build the flash layout happens to
  be a good one, and code in RAM gives about the same times (M33 67.7 / 59.9 / 58.0 ms, Hazard3 69.0 / 61.8 /
  60.2 ms); it is there for builds where the layout is unlucky.
- The most accurate recipe (int8 stem + pooled int8 classifier, the CDT's `int8stem_pool2`; 3 seeds, weights in
  flash, exact) keeps the same order. Cortex-M33: standard 67.77, vertical 66.91, compact 60.95, prepared **59.12 ms**.
  Hazard3: standard **57.93**, vertical 71.92, compact 64.11, prepared 62.66 ms.
- **The classic ESP32** (no 128-bit registers; the most accurate recipe, lut16, weights in flash, 3 seeds, exact):
  standard 62.52 ms (79 KB of RAM), vertical 54.68 ± 0.09 ms (1.14×, 116 KB), compact **48.57 ± 0.10 ms** (1.29×,
  200 KB). December 2026 (3 seeds): compact 48.61 ± 0.10 ms, 2.47× faster than TFLite Micro with ESP-NN 1.6.0
  (120.14 ms) and 14.3× faster than ESP-DL (692.71 ms). The prepared mode does not fit its data
  RAM.

## Which engine on which chip (Dec 16, 2026)

Every network type, every core, weights in flash, 3 seeds, every run 100 % equal to the simulation. The number is the
speed-up of the vertical engine over the standard one (standard time / vertical time; below 1× the vertical engine is
slower). ResNet-8: the most accurate recipe (`int8stem_pool2`), best vertical mode that fits. MLP: Fashion
784-128-512-10, dense vertical engine. HAR / ECG: the 1D vertical engine, range over the nets (HAR min / max10 / max5 /
max, ECG s / m / l) and both first layers (1-bit or int8).

| Network | ESP32-S3 | ESP32 | Pico 2 Cortex-M33 | Pico 2 Hazard3 |
|---|---|---|---|---|
| ResNet-8 (2D) | **5.38×** (prepared) | **1.29×** (compact) | **1.15×** (prepared) | 0.92× (prepared) |
| MLP (dense) | **1.77×** | **1.23×** | **1.34×** | **1.28×** |
| HAR (1D) | **1.16-2.13×** | 0.92-1.19× | 0.92-1.11× | 0.61-0.85× |
| ECG (1D) | **1.92-2.55×** | 0.92-1.06× | 0.84-0.94× | 0.46-0.75× |

- **The ESP32-S3** (128-bit PIE registers, no popcount): the vertical engine wins on every network.
- **Hazard3** (one-instruction popcount, `cpop`): the standard engine wins on every convolution; only the dense layer
  gains, because the vertical form reads fewer weight bytes from flash.
- **The classic ESP32 and the Cortex-M33:** the vertical engine wins on ResNet-8 and the MLP; in 1D it gains at most
  1.19× (HAR max* nets) and loses on ECG and HAR min.
- Rule: vertical on the S3 and for dense layers; for convolutions off the S3, vertical on 2D nets except on Hazard3,
  standard on 1D nets. In RAM the dense gain off the S3 is only 3-6 %.
- Data: ResNet-8 above and in [Results](results.md); MLP
  `benchmarks/experiments/chip_kernels/results/dense_vertical_whole_fashion/`; HAR / ECG off the S3
  `benchmarks/experiments/chip_kernels/results/vertical1d_off_s3/` (252 runs, `summary.txt`); HAR / ECG on the S3
  `benchmarks/conv1d/*/results/s3/` (`chip_s3_swar_flash_mask_v1d.json` vs `..._vertical_v1d.json`).

## Cost

- **RAM** (fully binary ResNet-8, November): the work block is 58 KB (shifted planes, maps as planes, counters), against 14.8 KB for the
  standard engine. Total RAM measured on the chip: 62.6 KB. The current recipe needs 54.2 KB (TFLite Micro's arena:
  102.2 KB; ESP-DL: 70.6 KB).
- **RAM of the prepared mode:** a 179 KB block for ResNet-8 (the thresholds of every output and tile type, and the
  plane lists), 238 KB in total. **Compact mode:** a 90 KB block, 151 KB in total. Both fit the ESP32-S3's internal
  RAM; boards with less RAM keep the default mode.
- **Flash:** the same 24 KB of model data, plus the engine's code.
- **Energy** (USB power meter, one 10-minute run per case, seed 42, weights in flash; [Results](results.md#energy-per-inference)).
  The most accurate recipe, per image:

| Board | Engine | SYMBEX | TFLite Micro INT8 | Less energy |
|---|---|---|---|---|
| ESP32-S3 | vertical, default | 7.2 mJ | 47.7 mJ | 6.6× |
| ESP32-S3 | vertical, prepared | 4.5 mJ | 47.7 mJ | 10.5× |
| ESP32 | vertical, compact | 22.2 mJ | 296 mJ | 13.3× |

The prepared mode uses 1.51× less energy per image than the default one for 1.6× the speed: reading its precomputed
tables costs far less than the work they save. ESP-DL's energy was not measured. These runs are from November 14-15,
2026, against TFLite Micro with the ESP-NN of that month; TFLite Micro is faster now (31.28 ms on the S3, 120.14 ms on
the ESP32), so the "less energy" ratios against it would be smaller today.

## The int8 stem and the pooled int8 classifier (Nov 5)

The vertical engine also runs networks with an int8 stem (`stem_i8`: the standard engine's kernel, its output turned
into channel planes with `transpose32`) and with the pooled int8 classifier (`pool_head`: run on the final map in
HWC, its count planes after it). Same results bit by bit (run_tests.py, and the chip). ResNet-8 x1 with Bop, S3,
weights in flash, 3 seeds; these are the models of the training-gap study (details:
benchmarks/experiments/training_gap), not the benchmark's run of the same recipe through the CDT:

| Network | validation | default | compact | prepared |
|---|---|---|---|---|
| thermometer + pooled classifier | 73.72 % | 10.67 ms | 7.92 ms | 6.74 ms |
| int8 stem + pooled classifier | 77.48 % | 13.37 ms | 10.84 ms | 9.78 ms |

The int8 stem took 4.5 ms here, more than the thermometer path (1.9 ms).

**The int8 stem on PIE (Nov 6).** The S3 HAL now has `symbex_s8_stem3_planes`: the 16 lanes of a PIE register are
16 pixels of one output channel (`ee.vsmulas.s8.qacc`, the weight broadcast to every lane), and their 16 signs are
written straight into the channel plane: no HWC map, no transpose. It runs 3×3 stride-1 stems with a width that is a
multiple of 16 up to 128, and refuses the rest (return −1: the portable path runs, same bits). Same network, 3
seeds × 1000 images, exact on every image:

| int8 stem + pooled classifier | default | compact | prepared |
|---|---|---|---|
| before (standard kernel + transpose) | 13.37 ms (52 KB) | 10.84 ms (136 KB) | 9.78 ms (215 KB) |
| PIE planes, code in flash | **9.73 ms** (54 KB) | **7.09 ms** (138 KB) | **6.03 ms** (217 KB) |
| PIE planes, code in RAM (`--code ram`) | 9.43 ms (65 KB) | 6.96 ms (149 KB) | 5.91 ms (228 KB) |

The stem step is now 0.72 ms (code in RAM). The most accurate x1 network is also the fastest. In the training-gap
study (77.48 % validation, 77.26 % test) it is 1.52× faster than ESP-DL in flash, and its compact mode 1.38× faster
than ESP-DL in RAM. The benchmark's run of the same recipe through the CDT (`--variant int8stem_pool2`, other
trainings: 76.7 ± 0.3 % test) measures 9.70 / 7.07 / 6.02 ms: 1.53× faster than ESP-DL in flash, and compact 1.39×
faster than ESP-DL in RAM with less RAM (138 vs 147 KB). The other pages use the benchmark's numbers.
`chip_test.py --flash-config fast` (quad flash, largest caches) was measured too: within 0.1 % of the default, so
comparisons keep ESP-IDF's default.

## Future work

- **ESP-DL with its weights in RAM** was measured only in the November quick check (9.8 ms, 147 KB); the December
  comparison keeps both sides in flash (the measurement rule). The current recipe's compact mode (7.10 ms, 137.9 KB)
  was faster than that number with less RAM.
- **The thermometer stem** (about 2 ms): the thermometer and the transpose into planes (the int8 stem is done, above).
- **The classifier** (0.110 ms after change C1, against 0.06 ms in the standard engine): reading the final planes
  directly instead of converting them back.
- **Small maps** (blocks 4 and 5, 8×8 and 16×16): a 128-pixel register is half used or less, and every plane list is
  used once; packing several output channels per register would fill it.
- **The classic ESP32:** a mode between compact and prepared that fits its data RAM.

The layer-by-layer study that led to this engine (precomputed vs run-time lists and thresholds, cold and warm cache)
is `benchmarks/conv2d/cnn_cifar_resnet8/s3_vertical_layers.py`, with its results in `results/symbex/s3_vertical_layers*.json`.
