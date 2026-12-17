# Logbook: the uint8 first layer (pipe2 into lib_symbex)

Branch `perf/first-layer` (from bench/fashion-close f8cf86e). Newest entry last.

## Goal (December 10, 2026)

The S3 experiment `pipe2` (mlp_vertical_chip.py, commit fec45da) runs Fashion's first layer (784 -> 128, uint8 x
1-bit) in 126.0 us instead of the library's 269.0 us; the whole vertical MLP 149.7 ± 0.4 vs 292.7 us (1.96x, 3
seeds, exact). The Fashion tables compare the current Espressif kernels (esp-nn 1.6.0, ESP-DL 3.3.16) with this
older SYMBEX kernel. Before any table is final:

1. find which parts of pipe2 make it fast;
2. try those parts on the other chips (ESP32, Pico 2 M33, Pico 2 Hazard3);
3. put the winners into lib_symbex;
4. measure Fashion again with the library (both engines, every chip, 3 seeds, new files: old results stay);
5. update the Fashion tables, then Digits.

## Rule (written before measuring)

- Exact: 100 % of the images equal to the integer simulation, on the PC and on every chip.
- A chip adopts a change only if the whole network is faster by more than the larger standard deviation, 3 seeds,
  weights in flash. A change that does not win on a chip is reported too, with the numbers.
- No header format change unless it is needed; if it is, new fields last, 0 = old behavior (format rule of Nov 3).

## Step 1: why pipe2 is fast (S3, seed 42, flash, from the Dec 9 runs; no new measurement)

The --per-layer runs already split the first layer into parts (results/mlp_vertical_chip_h128_512_s42_s3_layers_first*.json):

| method | prepare + total | rows | threshold | first layer | whole net (vertical) |
|---|---|---|---|---|---|
| lib (library) | 66.86 | 191.88 | 10.19 | 268.97 | 292.62 |
| pipe (pipelined loop only) | 66.86 | 131.95 | 10.22 | 209.07 | 232.09 |
| pipe2 (all three) | 0.46 | 120.13 (+ bits) | 5.38 | 126.00 | 149.20 |

Times in us. Reading:

- (b) pipelined loop (`ee.vmulas.u8.accx.ld.ip`, loads fused into the multiplies, zero-overhead loop): rows
  191.9 -> 132.0, **-60 us**.
- (a) no input interleaving: the library's `symbex_u8_prepare` (zero the workspace byte by byte, then copy with the
  interleave, in C) plus the total (C loop) cost 66.9 us; pipe2 reads x as it is and sums it with PIE: **-66 us**.
  pipe2 gets there by permuting the weight bits at export.
- padding: the library's rows run over the padded stride (784 inputs -> 28 words = 56 groups of 16); pipe2 runs
  over 49 groups: 132 x 49 / 56 = 115.5 us expected, 120.1 measured (with the fused bits): **~-12 us**.
- (c) fused threshold: 10.2 -> 5.4 us, **-5 us** (small).

Design consequence (to check in step 3): permuting the weight bits at export would make the header chip-specific
(the other HALs read the bits in natural order). The same effect without a format change: interleave x with PIE
(`ee.vzip.8` of the low and high 8 bytes of each 16, a few instructions per 16 inputs, ESTIMATE ~1-2 us instead of
67) and sum the total with PIE in the same pass. Then the pipelined loop over ceil(n / 16) groups only.

## Step 2: the other chips

Their kernels are different (ESP32: SWAR in C; M33: usada8; Hazard3: 8 bit planes + cpop), so pipe2's PIE parts
do not carry over as they are. What can carry over: a cheaper prepare / total, no padding, the fused threshold.
First measure the library's parts on each chip (`--first lib --per-layer`): if prepare + total + threshold is a
small share, nothing to gain there.

### ESP32 (classic), seed 42, flash, library kernel (Dec 10, 2026)

`mlp_vertical_chip.py ... --board esp32 --per-layer --first lib --images 150` (200 images do not fit its DRAM:
5.5 KB over). Exact 150 / 150 both engines.

| part | us | share of the first layer |
|---|---|---|
| prepare + total | 70.8 | 3.6 % |
| rows (SWAR in C) | 1889.8 | 95.6 % |
| threshold | 15.3 | 0.8 % |
| first layer | 1976.0 | 84 % of the vertical net (2348.1) |

Reading: pipe2's non-PIE parts (cheaper prepare, fused threshold) can save at most ~4 % here: below what is worth
a change. On the classic ESP32 the time is the row arithmetic itself (~4.5 cycles per input x weight). A different
method would be needed (e.g. the bit planes + lut16 count, as Hazard3's PLANES; not measured, idea only).

## Step 3 (started Dec 10): S3 HAL, no header format change

`hal/esp32s3/symbex_hal_impl.c`:
- `symbex_u8_prepare`: PIE interleave (`ee.vld.l.64` x2 + `ee.vzip.8` + store per 16 inputs) when x is 8-byte
  aligned; the C path stays for the rest.
- `symbex_u8_sum_bits_rows`: the pipelined loop (as pipe) over ceil(n / 16) groups only, odd last group apart.
- Not done (yet): the total with PIE (it lives in ops/symbex_and.c, generic C) and the fused threshold (-5 us,
  would change the op's API).
PC tests (6 HALs) ALL OK; they do not run PIE: the chip check is the real test (needs the S3 connected).

### PC, generic library at two vector widths (Dec 10, 2026, Edén's request)

`mlp_vertical_chip.py <run> --host --host-simd none|128|256 --per-layer --first lib` (new option: none = gcc -O2 as
before; 128 = -O3 -march=x86-64-v2, SSE4.2; 256 = -O3 -march=x86-64-v3, AVX2; the compiler vectorizes the portable
C, no intrinsics). Laptop CPU, 200 validation images, one pass: times are indicative (a busy laptop, not a quiet
chip). Exact: 200 / 200 both engines in all 9 builds (3 seeds x 3 widths).

| seed | first layer -O2 | 128-bit | 256-bit | whole net vertical -O2 / 128 / 256 |
|---|---|---|---|---|
| 42 | 16.0 | 9.3 | 8.4 | 16.3 / 8.9 / 8.7 |
| 43 | 18.0 | 9.5 | 8.0 | 20.3 / 9.1 / 8.1 |
| 44 | 14.0 | 12.0 | 8.1 | 14.4 / 12.5 / 8.4 |

(us per image.) On the PC the generic C is also row-bound (rows 85-96 % of the first layer). This build does NOT
run the S3 code (PIE needs the chip): it checks the generic HAL and the exported model on two vector widths.

### Step 2-3 results (Dec 10, 2026): S3 and Hazard3 changed in lib_symbex, 3 seeds, exact

Per-part, seed 42, flash, `--per-layer --first lib` (marks add a little):

| chip | prepare + total | rows | threshold | first layer | note |
|---|---|---|---|---|---|
| S3 before | 66.9 | 191.9 | 10.2 | 269.0 | Dec 9 |
| S3 after | 12.2 | 115.6 | 10.2 | 138.0 | PIE zip + pipelined rows |
| M33 | 95 | 2249 | 84 | 2428 | rows 93 %: not changed |
| Hazard3 before | 321 | 1857 | 72 | 2250 | bit planes split ~61 cycles / input |
| Hazard3 after | 198 | 1866 | 68 | 2132 | 8 x 8 transpose (Hacker's Delight) |
| ESP32 | 70.8 | 1889.8 | 15.3 | 1976.0 | rows 96 %: not changed |

Whole network, 3 seeds (mean ± sd, us per image, median of 200 validation images; before = Dec 9 files
mlp_vertical_chip_h128_512_s4*[_nodistill]_<board>[_wram].json, after = the same names + `_firstlib`):

| chip | model | weights | standard before -> after | vertical before -> after |
|---|---|---|---|---|
| S3 | distilled | flash | 411.3 ± 0.0 -> 278.6 ± 0.1 (1.48x) | 292.5 ± 0.5 -> 174.8 ± 0.1 (1.67x) |
| S3 | labels only | flash | 409.5 ± 0.1 -> 278.7 ± 0.1 (1.47x) | 293.0 ± 0.4 -> 174.8 ± 0.0 (1.68x) |
| S3 | labels only | RAM | 409.5 ± 0.1 -> 278.7 ± 0.1 (1.47x) | 292.8 ± 0.0 -> 174.8 ± 0.0 (1.67x) |
| Hazard3 | labels only | flash | 4292.7 ± 4.2 -> 4202.3 ± 0.6 (1.02x) | 3128.7 ± 34.0 -> 3004.0 ± 36.6 (1.04x) |
| Hazard3 | labels only | RAM | 1338.7 ± 0.6 -> 1224.7 ± 0.6 (1.09x) | 1265.7 ± 3.5 -> 1158.0 ± 3.0 (1.09x) |

All 15 new runs exact 200 / 200 (both engines). Rule: every gain > the larger sd -> both changes adopted.
M33 and classic ESP32: not changed (their prepare + threshold are 4-7 % of the first layer; the rows are their own
SWAR / usada8 arithmetic). PC tests (6 HALs) ALL OK after both changes; the Hazard3 transpose also checked against
the definition on 20000 random sizes (scratch test).

Open: (1) the S3 vertical net is 174.8 us without marks but 161.1 us with them (seed 42; the Dec 9 library gave the
same time both ways): not understood, the loop addresses are the same mod 16; the reported number is the one
without marks. (2) The S3 is still ~25 us from pipe2 (149.7): the total (C loop in ops/symbex_and.c) and the
threshold not fused. (3) The old S3 RAM files for seeds 43 / 44 (distilled) do not exist: not compared.

### Open item (1) solved: the 13.6 us "marks" difference on the S3 (Dec 10, 2026, seed 42, flash)

Not the marks and not the cache. Tests on a copy of the no-marks firmware (runs/align_test, gitignored), each one
change only, vertical median of 200 images:

| firmware | vertical (cycles) | us |
|---|---|---|
| no marks (the reported file) | 41921 | 174.7 |
| + every flash weight array aligned to 64 B (was 16 mod 32, marks build 0 mod 32) | 41921 | 174.7 |
| + SYMBEX_MARK = empty `asm volatile("" ::: "memory")`, all 4 marks, no counter read | 38796 | 161.7 |
| + that barrier at mark 0 only (before the first layer) | 38796 | 161.7 |
| + at mark 1, 2 or 3 only | 41919 | 174.7 |

Cause, from the disassembly of app_main: the harness's `first_layer` (mlp_vertical_chip.py, FIRST_METHOD lib) sums
the 784 inputs in a C loop. Without the barrier GCC emits it as `l8ui / addi / add / addi / bnez` (a branch loop);
with it, as a zero-overhead `loop` of 3 instructions. ~4 cycles x 784 = 3136 cycles, the measured 3125. The standard
engine is unchanged (66.85 k cycles both ways): the library's own `symbex_and_input_u8` already gets a `loop`.
So the vertical numbers in the `_firstlib` files are real for that C, but ~13 us depend on how GCC compiles a
plain C sum: a fragile result. The fix is the open item (2): the total with PIE (asm, layout-proof). ESTIMATE: 784
bytes at 16 per instruction ~0.3 us instead of ~10-13 us, both engines; to be measured with the rule.

### Open item (2), first half: the input total with PIE in lib_symbex (Dec 10, 2026)

New HAL function `symbex_u8_total(x, n_inputs, workspace, n_words)` (hal/symbex_hal.h), called after
symbex_u8_prepare: portable C over x on every chip but the S3 (hal/generic, also built for the RP2350); on the S3,
`ee.vld.128.ip` + `ee.vmulas.u8.accx` with a vector of ones over the prepared workspace (a `loopgtz`, 2 instructions per
16 inputs; any layout works: inputs 16 g .. 16 g + 15 stay in bytes 16 g .. 16 g + 15, the rest is 0).
`symbex_and_input_u8` (ops/symbex_and.c) and the harness's `--first lib` use it. symbex_bool1d keeps its running sum
(not changed). run_tests.py checks the total in the u8 HAL test: 6 HALs ALL OK; pytest 1304 passed; PC --host exact.
mlp_vertical_chip.py: new `--tag` (results file suffix) and it refuses to overwrite an existing results file.

S3, 3 seeds, median of 200 validation images, us (before = `_firstlib`, after = `_firstlib_total`), all exact 200 / 200:

| model | weights | standard before -> after | vertical before -> after |
|---|---|---|---|
| distilled | flash | 278.6 ± 0.09 -> 270.1 ± 0.09 | 174.8 ± 0.09 -> 153.2 ± 0.08 (1.14x) |
| distilled | RAM | 278.6 ± 0.09 -> 270.1 ± 0.09 | 174.5 ± 0.48 -> 153.0 ± 0.48 |
| labels only | flash | 278.7 ± 0.11 -> 270.1 ± 0.11 | 174.8 ± 0.04 -> 153.3 ± 0.03 |
| labels only | RAM | 278.7 ± 0.10 -> 270.1 ± 0.11 | 174.8 ± 0.03 -> 153.3 ± 0.03 |

Rule passed (gain >> larger sd): adopted. The vertical gain (21.5 us) is larger than the standard one (8.5 us) because
the harness's C sum was the slow branch loop (item 1). With marks (seed 42, `_layers_firstlib_total`): 152.6 us vs
153.2 without: the marks difference is gone. Parts: prepare + total 3.1 us (was 12.2), rows 116.1, threshold 10.2.
pipe2 (149.7 us) is now 3.5 us away (the threshold not fused). Other chips: same C as before, moved into a HAL
function: not re-measured here (the Conv1D runs on Hazard3 come next).

### Conv1D check, and one group of 16 on the S3 (Dec 11, 2026)

symbex_bool1d calls `symbex_u8_prepare` + `symbex_u8_sum_bits_rows` when its first layer is binary with a uint8
input (`weights != NULL`); the int8 first layers (`weights_i8`) use other kernels (HAR max int8 s42 on the S3: 3.835 ms
with both libraries, as expected). Nets: HAR max binary (UniMiB-SHAR) and ECG m binary (MIT-BIH, 1 channel, kernel 9),
seeds 42-44, existing exports copied out of the main folder, 1000 validation inputs, weights in flash, `chip_test.py
--no-int8`; before = lib_symbex at 432d59f (`--lib-path`), after = this branch. All runs exact 100 % (1000 / 1000).
Per-run medians: results/conv1d_first_layer_check.json.

| net | chip | before (ms) | after (ms) | |
|---|---|---|---|---|
| HAR max binary | S3 (swar) | 4.825 ± 0.001 | 4.134 ± 0.002 | 1.17x |
| HAR max binary | Hazard3 (lut16) | 10.886 ± 0.007 | 10.886 ± 0.007 | same |
| ECG m binary | S3, c1c3167 | 5.565 ± 0.002 | 5.575 ± 0.001 | 0.18 % slower |
| ECG m binary | S3, one-group path | 5.565 ± 0.002 | 4.733 ± 0.001 | 1.18x |
| ECG m binary | Hazard3 (lut16) | 7.717 ± 0.005 | 7.717 ± 0.005 | same |

The ECG first layer has 9 inputs per output (one group of 16): the pipelined rows need G >= 2, so c1c3167 fell back to
`u8_pie`, which walks every group of the row stride (8 groups of 16, 7 of them padding). First guess (the PIE prepare
branch, skip it below 16 inputs) measured worse (5.593 ms), and code in RAM still showed +7 us: neither was the cause.
Fix: a G == 1 path in `symbex_u8_sum_bits_rows` (S3 HAL), one group per row. run_tests.py 6 HALs ALL OK; after it,
Fashion s42 S3 flash 269.4 / 152.6 us (standard / vertical, 200 / 200, was 270.1 / 153.2) and HAR max s42 4.132 ms:
unchanged within layout noise. Rule passed on both Conv1D nets on the S3 (gain >> larger sd); Hazard3 unchanged
(its bool1d first layer time is not in the changed part). Kernel work closed; Fashion is re-measured on the final library.

### Fashion on the final library, every chip (Dec 11, 2026)

784-128-512-10, 3 seeds x 2 recipes, flash and RAM, `mlp_vertical_chip.py` with the library's own first layer (no
`--first`): S3 `--tag final` (f3a74d6), ESP32 / Pico 2 `--tag final2` (ce41f18). All 96 runs exact (S3 / Pico 200 /
200, ESP32 100 / 100). The first ESP32 pass (`_final`, f3a74d6) was +0.7 % slower than Dec 9 (2713.6 vs 2695.0 us
flash): the generic `symbex_u8_total` byte loop compiled as a branch loop (5 instructions per byte, read from the
disassembly; the old inline sum in symbex_and.c was faster in its place). Unrolled by 4 (zero-overhead `loop`):
2699.6 us. us, mean ± sd, standard / vertical, distilled recipe (labels only within 0.3 % of it):

| chip | weights | Dec 9 (master 4953550) | final library |
|---|---|---|---|
| S3 | flash | 411.3 / 292.5 | 269.5 ± 0.1 / 152.5 ± 0.5 (1.53x / 1.92x) |
| S3 | RAM | 409.5 / 292.8 (labels only) | 269.5 ± 0.1 / 152.5 ± 0.5 |
| ESP32 | flash | 2695.0 / 2319.2 | 2699.6 ± 0.1 / 2345.3 ± 1.9 |
| ESP32 | RAM | 2045.6 / 1929.5 (labels only) | 2047.6 ± 0.1 / 1927.3 ± 4.0 |
| M33 | flash | 4464.3 / 3190.3 | 4456.0 ± 2.6 / 3210.0 ± 26.5 |
| M33 | RAM | 1523.0 / 1391.3 (labels only) | 1507.0 ± 0.0 / 1372.0 ± 3.5 |
| Hazard3 | flash | 4297.7 / 3071.0 | 4210.7 ± 2.5 / 2991.7 ± 21.0 (1.02x / 1.03x) |
| Hazard3 | RAM | 1338.7 / 1265.7 (labels only) | 1216.0 ± 0.0 / 1146.0 ± 3.6 (1.10x) |

Gains where the kernels changed (S3, Hazard3); ESP32 and M33 equal within ~1 % (ESP32 vertical flash +26 us, RAM
the same: flash-cache layout, not the arithmetic; M33 RAM 1 % faster). These `_final` / `_final2` files are the
SYMBEX rows for the mlp_fashion README tables.

## Part 2: our own first layer, not ESP-NN's (rule written Dec 12, 2026, before measuring)

Digits (64-256-10) showed that on the S3 SYMBEX's u8 x 1-bit first layer ties ESP-NN: both are a PIE u8
multiply-accumulate. Part 2 looks for kernels that use what only a binary network has (1-bit weights, few input bits,
outputs in lanes) instead of a copy of the int8 dot product.

Check done first (code only, no chip): ESP-NN issue #65 (slow unaligned dot) does NOT touch our INT8 baselines.
esp-nn 1.6.0 takes its one-pass `fc_fused` kernel when the input is 16-byte aligned, `filter_offset == 0` and rows
>= 16; tools/lowbit (aligned(16) input and activations, offset 0) and TFLite Micro (16-byte arena alignment, symmetric
weights) meet all three. The `_espnn1.4.1` Fashion folders are the deliberate version comparison.

### Hypotheses

| | Hypothesis | Chip | Prediction (estimate, to be measured) |
|---|---|---|---|
| H1 | the S3 ties ESP-NN because both run the same u8 MAC; a 1-bit input takes that same path (sent as 0/128) | S3 | a kernel built for 1-bit inputs is needed to win |
| H2 | the ESP32 k = 1 path pays for being generic (k at run time, `s[8]` counts, chunk calls), not for the counting | ESP32 | first layer ~200 -> 50-80 cycles per neuron |
| H3 | 1-bit input on the vertical engine (AND of planes, outputs in lanes) | S3 | first layer 60 -> 5-10 us |
| H4 | k-bit input as k planes on the vertical engine, summed MSB -> LSB (Horner) | S3 | k = 4 keeps 97.4 % at a fraction of the u8 time |

H2's ~200 cycles: the pure binary Digits net, seed 42, ESP32 flash, first layer 0.216 ms for 256 neurons at
240 MHz (fine_profile run of Dec 12, not saved in results/). The code path is
`symbex_dense_input_u8_planes_bits` -> generic `symbex_and_planes_rows`: weights already read a 32-bit word at a time
(`W(w, p)`), counts with the 64 KB lut16 table in internal RAM. The byte-by-byte loop (`READ_B8` + `m <<= 1`) in
`u8_positives` is the AVR / `SYMBEX_U8_BYTEWISE` build only: it is not compiled on the ESP32 and does not explain H2.

### Rule

- Exact: 100 % of the images equal to the integer simulation, on the PC and on every chip; a kernel benchmark checks
  every method against plain C on the chip before its times count.
- Where things live, declared in every table: weights in flash first, then the RAM variant; any table the kernel
  uses (lut16 64 KB, subset-sum tables, prepared planes) with its place and bytes.
- A change is adopted on a chip only if the whole network is faster by more than the larger standard deviation,
  3 seeds (42, 43, 44). Losses are reported with their numbers.
- Time split in parts: input preparation (packing / transposing u8 -> k planes, input total) apart from the kernel
  rows and the threshold, so the end-to-end cost is visible (H3, H4).
- H4 accuracy: the k-bit numbers already measured (README of mlp_digits, 3 seeds: 1 bit 88.52, 2 bits 96.57, 4 bits 97.41 %); no new test
  scoring for speed work.
- No header format change unless needed (new fields last, 0 = old behavior).
- Order: H2 (ESP32), then H1 + H3 (S3), then H4.

### H2 result (Dec 12, 2026): a k = 1 path in symbex_and_planes_rows

Kernel (dense_short_bench.py --set planes_k, random weights, best of 7, every method exact; results/
dense_short_bench_planesk_*): the library's generic form (word outer, k counts in `s[8]`) cost ~3x a loop written
for one plane. How it is counted matters less: with one plane, the 256-byte table or SWAR are 1.6-2.2x slower than
lut16 but all beat the generic form. Code layout alone moved one candidate by ~10 % on the S3 (13.3k vs 11.8k).

| ESP32, weights in flash, cycles | 64 -> 256 | 784 -> 128 |
|---|---|---|
| library count (rows1), before | 45,643 | 167,115 |
| library count, k = 1 path | 13,125 (3.5x) | 53,701 (3.1x) |
| whole layer (pack + count + threshold), before | 53,500 | 201,919 |
| whole layer, k = 1 path | 20,940 (2.6x) | 88,487 (2.3x) |

S3: whole layer 64 -> 256 46.8k -> 18.4k cycles. k > 1: a plane-outer loop won at 784 inputs (1.3-1.4x) but in the
library it lost at 64 -> 256, k = 8 (132.9k vs 125.3k): not adopted, left for H4. Weights in RAM gave the same
cycles (the 2-12 KB of weights stay in the flash cache).

Whole network, Digits fully binary (b1_w2_nd, XNOR header, 1-bit input), ESP32, `chip_test.py --popcount swar`,
360 validation images, 3 seeds, old library (HEAD 2c3a96e) vs new, same session, all runs exact 100 %:

| weights | before | k = 1 path | speed-up |
|---|---|---|---|
| flash | 0.2345 ± 0.0000 ms | 0.1292 ± 0.0003 ms | 1.82x |
| RAM | 0.2328 ± 0.0003 ms | 0.1275 ± 0.0009 ms | 1.83x |

Rule passed (difference >> sd): adopted in hal/generic and hal/esp32s3. The S3 Digits network uses the AND header
(u8 path), not this one; the Pico 2 builds hal/generic too and was not connected (to measure). New files:
mlp_digits/results/symbex/symbex_s<seed>_b1_w2_nd_chip_esp32_<flash|ram>_swar_xnor_k1path.json.
Prediction (H2: 50-80 cycles per neuron for the count): 51 measured (13,125 / 256).

### H4 result (Dec 12, 2026): the 8-bit input in the vertical kernel (kernel only)

dense_vertical_u8_bench.py: the input u8 -> 8 planes (8 x 8 bit transpose), each plane counted vertically (the
conv engine's list + Harley-Seal, 128 neurons per register), the counts added shifted by b into 20 bit-sliced
planes, one 3-operand add for the threshold. The model does not change. Real images (4 Digits validation images,
4 Fashion training images), random +-1 weights, best of 7, mean over the images, every method exact image by image
(PC, S3, ESP32; the packing checked bit by bit). Ones over the 8 planes: Digits 154 of 512, Fashion 1,700 of 6,272.

| cycles, weights in flash | S3 64 -> 256 | S3 784 -> 128 | ESP32 64 -> 256 | ESP32 784 -> 128 |
|---|---|---|---|---|
| u8 (XNOR, library) | 35,592 | 363,404 | **39,036** | 424,487 |
| and_u8 (AND, library; PIE on the S3) | **14,438** | **30,977** | 87,554 | 435,109 |
| planes8 (k = 8 planes, library) | 116,881 | 563,820 | 134,737 | 659,076 |
| vertical8 (this kernel, packing included) | 22,628 | 60,536 | 60,744 | **222,675** |
| of which packing (vpack) | 644 | 7,304 | 670 | 7,600 |

Weights in RAM: the same cycles on the S3, ESP32 -1 to -2.5 % (results/dense_vertical_u8_bench_<board>[_wram].json).

- S3: H4 FAILS. The PIE multiplier (and_u8) stays 1.6x (Digits) / 2.0x (Fashion) faster. Even with PIE adds and
  threshold the 8 plane counts alone would cost about what and_u8 costs (ESTIMATE from the 1-bit kernel: ~18
  cycles per plane one at 784 -> 128): not pursued on the S3.
- ESP32: vertical8 is 1.91x faster than the best library method on Fashion's first layer (784 -> 128), slower on
  Digits (64 -> 256: few ones per plane, the per-plane fixed cost dominates). Whole Fashion network on the ESP32:
  NOT measured (next, 3 seeds, the rule of Part 2).
- The 1-bit kernel (dense_vertical_bench.py --shapes 64x256) is the one that applies to Digits' MAIN network
  (1-bit input): S3 1.7-2.3k cycles vs and_u8 14.4k on the same layer (the S3 runs that network with the AND header,
  the u8 path). Whole network NOT measured (next).

### H4, whole Fashion network on the ESP32 (Dec 12, 2026)

mlp_vertical_chip.py `--first vert8 --min-neurons 100000`: the second function = the exported network with ONLY its
uint8 first layer replaced by the H4 kernel (the binary layers stay the library's), so the difference is the first
layer alone. Fashion 784-128-512-10 labels only (runs/sizing/h128_512_s4*_nodistill, AND header), ESP32, validation
images (150 in flash, 100 in RAM: the firmware holds them in DRAM), median per image, same firmware and session:

| weights | standard (AND header) | first layer vert8 | speed-up | equal to the simulation |
|---|---|---|---|---|
| flash | 2.668 ± 0.000 ms | 1.416 ± 0.000 ms | 1.88x | 100 % (3 seeds) |
| RAM | 2.039 ± 0.000 ms | 1.173 ± 0.000 ms | 1.74x | 100 % (3 seeds) |

Memory (counted from the code): model 27.9 -> 26.0 KB (the transposed weights take the bytes of the rows, the
threshold planes replace the int32 thresholds); static RAM 3.2 -> 14.3 KB (the conv engine's list table, 5 KB, and
784-wide list / count buffers). Not compared yet: the ESP32's XNOR header in the current library (the kernel bench
puts its first layer 2.5 % faster than AND's; the old chip_test runs of these folders, 3.41 / 2.11 ms, used an
older library). Results: results/mlp_vertical_chip_h128_512_s4*_nodistill_esp32[_wram]_firstvert8.json.

### Where the hypotheses stand (Dec 12, 2026)

| hypothesis | chip | whole network | applies to | status |
|---|---|---|---|---|
| H2 k = 1 path | ESP32 (Pico 2 not measured) | Digits 1.82x (3 seeds, exact) | 1-bit input nets | in lib_symbex |
| H4 u8 vertical | ESP32 | Fashion 1.88x flash / 1.74x RAM (3 seeds, exact), +11 KB RAM | any u8 input net | experiment |
| H4 u8 vertical | S3 | not run: the kernel loses to and_u8 (PIE) 2x | - | rejected on the S3 |
| H1 / H3 1-bit vertical | S3 | NOT measured (kernel 5-10x; ESTIMATE 0.109 -> 0.05-0.06 ms) | 1-bit input nets (Digits main) | experiment |

Next (agreed with Edén): (1) whole Digits main net (b1_w2_nd, 1-bit input) on the S3 with the 1-bit vertical first
layer, 3 seeds, flash then RAM (mlp_vertical_chip.py needs a 1-bit first-layer path); (2) then move the winner into
lib_symbex (likely H4 for the ESP32); (3) the ESP32 XNOR-header baseline with the current library for H4.

### Closed (Dec 13, 2026)

Decision (Edén): the first-layer kernel work closes here to go back to the benchmark re-measurements. Kept: H2 in
lib_symbex (`run_tests.py` 6 HALs ALL OK, `pytest` 1304 passed on 68c03f2). H1 / H3 (1-bit vertical, S3) and H4
(u8 vertical, ESP32) stay experiments in this folder with their numbers above: future work, they change no benchmark
table.

What H2 changes in the benchmarks (read from the code): only first layers with a k-bit input and k = 1
(`symbex_dense_input_u8_planes_bits`, the XNOR header of a 1-bit-input net) on 32-bit chips without their own
`symbex_and_planes_rows` (ESP32, both Pico 2 cores through hal/generic; the S3 HAL has the path too). Not affected:
the uint8 first layer (k = 8, Fashion and the Digits ladder), the AND header, the Uno (per-neuron AVR loop), conv
layers. So the main Digits table (b1_w2_nd, 1-bit input) must be re-measured on the ESP32 and both Pico 2 cores.

### H2 in the whole Digits network, measured (Dec 13, 2026)

Digits main net (b1_w2_nd, 1-bit input), library `fe13a3e`, 3 seeds, flash, every run 100 % equal to the simulation
(mlp_digits/results/symbex/*_dec13.json). ms, November library -> December library:

| chip | XNOR (H2 path) | AND |
|---|---|---|
| ESP32 | 0.232 -> **0.129** (1.80x) | 0.382 -> 0.393 |
| S3 | 0.206 -> 0.109 | 0.109 -> **0.068** (`symbex_u8_total`, PIE) |
| Pico 2 M33 | 0.475 -> **0.266** (1.79x; AND was the fastest in Nov) | 0.396 -> 0.394 |
| Pico 2 Hazard3 | 0.378 -> **0.278** (1.36x) | 0.475 -> 0.479 |

The H2 row of the table above is confirmed on the ESP32 and now measured on both Pico 2 cores; the M33 moves from AND to
XNOR. AND and XNOR give byte-identical integer simulations (checked with `cmp`, 3 seeds), so the choice is speed only.

### Step 2 of the ESP32 work: the u8 first 1D layer on MAC16 (Dec 13, 2026)

conv1d_first_mac16_bench.py, then into lib_symbex (`c64f430`: hal/esp32 assembly + C stand-in, `SymbexBool1D.work_bytes`,
classic ESP32 only). Whole HAR / ECG networks, ESP32, flash, 3 seeds, 126 runs exact 100 %
(har_ultracompact / ecg_mitbih results/symbex/*/chip_esp32_*_mac16.json): HAR 1.31-1.67x, ECG 1.28-1.75x faster than the
Dec 13 library, +1.4-5.5 KB RAM (the work buffer). Against the fastest ESP-NN 1.6.0 QAT rung (seed 42, a ranking):
1.27-2.00x faster; before, SYMBEX lost on HAR min / max10 and ECG s / m. Details in the two benchmark READMEs.

### conv2d verification: ResNet-8 and FOMO on the current libraries (Dec 14, 2026)

Not first-layer work: kept here because this logbook is the branch's record. Commit `12dd16f`, 3 seeds, every run
exact (100 % equal to its simulation / PC reference).

- **Library versions:** esp-tflite-micro 1.4.4 and ESP-DL 3.3.17 checked on ResNet-8 (resnet8_tflite.py --esp-tflm,
  resnet8_espdl.py --esp-dl, tagged JSONs): within 1 % of 1.4.1 / 3.3.16, so nothing is re-measured.
- **ResNet-8 SYMBEX summaries `_dec14`** (resnet8_symbex.py --tag), ms flash: S3 standard 32.33 / vertical 9.69 /
  compact 7.10 / prepared 6.01, RAM standard 32.32; ESP32 standard 62.55 / vertical 54.55 / compact 48.61, RAM 58.25.
  TFLite INT8 flash S3 31.28, ESP32 120.14; ESP-DL S3 14.87, ESP32 693.25. README ladder: NOT written yet.
- **FOMO 32-32-128 / 1-2-2, current split** (Abraham's split fix; binary retrained on the GPU, FP32 + INT8 TFLite +
  ESP-DL + lowbit QAT from one PyTorch FP32 network, binary recipe w40 e100). Test F1: FP32 30.33 ± 0.43, SYMBEX
  30.17 ± 0.56, TFLite 30.22 ± 0.71, ESP-DL 30.11 ± 0.28, INT8 / INT4 / INT2 QAT 30.27 / 30.04 / 7.34 (INT2 collapses on
  seeds 43, 44). S3 flash ms: SYMBEX standard 126.35, TFLite 126.58 (256.9 in November: cause not isolated), ESP-DL
  60.35, lowbit 125.4 / 119.7 / 123.4 (seed 42). ESP32: only SYMBEX fits (226.32 flash / 210.74 RAM); TFLite overflows
  by 97,224 B, ESP-DL asks 198 KB (largest block 120 KB), lowbit buffers fail at start. README section written.
- tools/lowbit/export_c.py: activation buffers on the heap above 160 KB (FOMO's 48x48x32 map); ResNet-8 headers unchanged.
- **Not measured:** FOMO FP32 on the chips (no on-board FP32 path in fomo_tflite.py).

**Next (proposed Dec 14, waiting for Edén's go):** the vertical engine for FOMO. Today `symbex_bool_vertical_check`
refuses map widths that do not divide 32 (FOMO: 96 / 48 / 24 / 12); its cell head is already supported. To generalize:
the border column mask (period 3 words for these widths), the OR pool and stride-2 phases with rows across words, a
12 x 12 map (144 px, padded to 160), vertical.py's rules and sizes, run_tests widths (6 HALs), ResNet-8 unchanged.
Rule, written first: exact 100 %, 3 seeds, flash, adopted only if >= 1.25x faster than the standard engine on the S3.
ESTIMATE (not measured): S3 126 -> ~25-40 ms, ESP32 ~175 ms if the RAM fits; ~1 day of work.

### Vertical engine for FOMO: rule (written Dec 14, 2026, before any code or measurement)

Branch perf/fomo-vertical (from perf/first-layer 293ed8a). Goal: `symbex_bool_vertical` runs maps whose width does not
divide 32 (FOMO 32-32-128 / 1-2-2: 96 -> 48 -> 24 -> 12).
Rule: (1) every existing vertical result stays byte-identical in its outputs (run_tests 6 HALs + stress, pytest);
ResNet-8 on the S3 vertical within 2 % of its _dec14 times (6.01 / 7.10 / 9.69 ms); (2) FOMO vertical exact 100 % on
1,000 test images, 3 seeds, weights in flash; (3) adopted for FOMO only if >= 1.25x faster than the standard engine
(126.35 ms) on the S3; the ESP32 is reported whatever it gives (and "does not fit" if the RAM does not).

### Vertical engine for FOMO: result (Dec 14, 2026)

Code: `symbex_bool_vertical.c` keeps the old path when the width divides 32 and adds a general one: a periodic column mask
(P = w / gcd(w, 32) words, P <= 32, widths <= 127), ceil(h·w / 32) words per plane with the bits past h·w kept at 0,
stride-2 phases and OR pool across words (get_bits / put_bits), border kinds lane by lane. The int8 stem keeps the old
limit. Python sizes (export/vertical.py) follow; fomo_export.py checks the three vertical modes; fomo_symbex.py --engine.
- (1) run_tests 6 HALs ALL OK; `--stress` found one UBSan shift (rm / om computed for widths > 32, unused): fixed
  (`>= 32`). ResNet-8 S3 flash, 3 seeds, exact 100 %: vertical 9.794 ± 0.010 / compact 7.216 ± 0.018 / prepared
  6.117 ± 0.012 ms vs _dec14 9.691 / 7.103 / 6.013 -> +1.06 / +1.58 / +1.72 %: PASSES (< 2 %), but a real cost
  (sd 0.01), cause not isolated (extra branches or code layout: unmeasured).
- (2) FOMO PC: 3 seeds x 3 modes exact 100 % on 1,000 images; the standard part of the header byte-identical.
  S3 vertical flash: 49.434 / 49.544 / 49.367 ms = 49.45 ± 0.09 ms, exact 100 % (RAM 270 KB). Re-run after the UBSan
  fix: +0.01 ms, exact. Compact (485 KB) and prepared (723 KB) do not fit the S3 (DRAM over by 219 / 457 KB); weights
  in RAM do not fit (23 KB over). Classic ESP32: does not fit (107,752 bytes over).
- (3) 126.35 / 49.45 = **2.56x >= 1.25x: ADOPTED** on the S3 (1.22x faster than ESP-DL 60.35, 2.56x TFLite 126.58).
  The ESTIMATE (25-40 ms) was optimistic: the thermometer stem at 96x96 takes 15.0 ms (30 %), block 4 (128 ch, 12x12,
  half-empty lanes: 144 px over 2 tiles) 10.9 ms.
Summary: results/s3/symbex_seeds_s3_swar_vertical_c32-32-128_b1-2-2_w40_e100_dec14.json.

### Vertical engine RAM: rule (written Dec 15, 2026, before any measurement)

Edén (Dec 14): memory efficiency is a goal too; the vertical engine's RAM was never optimized. Breakdown (computed from
export/vertical.py, FOMO s42): 4 maps x 27.4 KB = 110 KB (all sized as the thermometer input), xq 83 KB (the shifted
planes of every tile), the rest 47 KB.
- Fix 1, maps sized by their role (m[0] thermometer + even blocks, m[1] stem + odd blocks, m[2] pooled shortcut inputs,
  m[3] shortcut outputs). No change to any loop. ESTIMATE FOMO 240 -> 177 KB work block. Rule: run_tests 6 HALs +
  stress, pytest; exact 100 %, 3 seeds, S3 flash; FOMO and ResNet-8 vertical times within 1 % of the Dec 14 runs
  (no loop changes: any larger change means something else moved); adopted if so.
- Fix 2, xq by groups of tiles (only if fix 1 is not enough for the classic ESP32): the lists and thresholds rebuilt
  per group. Rule: exact 100 %, 3 seeds; adopted only if S3 FOMO and ResNet-8 vertical lose <= 3 % each, or as an
  option that only runs where the full xq does not fit.

### Vertical engine RAM: fix 1 result (Dec 15, 2026)

Maps sized by their role (086aa3a). Work block computed and checked equal in C and Python: FOMO 245,840 -> 180,688 bytes,
ResNet-8 48,320 -> 46,784 bytes. run_tests --stress (vertical) ALL OK; every re-exported header exact 100 % on the PC
(standard, vertical, prepared, compact, sanitizers). S3 flash, swar, 1,000 images, 3 seeds, exact 100 % every run:

| S3 | Dec 14 | fix 1 | change | RAM (chip, total) |
|---|---|---|---|---|
| FOMO vertical, weights in flash | 49.45 ± 0.09 ms | 49.45 ± 0.09 ms | 0.0 % | 270 -> 206 KB |
| FOMO vertical, weights in RAM | did not fit (23 KB over) | 48.40 ± 0.09 ms | fits now | 247 KB |
| ResNet-8 vertical | 9.794 ms | 9.803 ± 0.016 ms | +0.1 % | 53.9 KB |
| ResNet-8 compact | 7.216 ms | 7.208 ± 0.018 ms | -0.1 % | 139.7 KB |
| ResNet-8 prepared | 6.117 ms | 6.118 ± 0.012 ms | 0.0 % | 220.6 KB |

Rule (within 1 %, exact): ADOPTED. Classic ESP32, FOMO vertical flash: still does not fit, DRAM overflows by
42,600 bytes (was 107,752) -> fix 2.

### Vertical engine RAM: fix 2 result (Dec 15, 2026)

xq (the shifted planes) built per group of T tiles (`xq_tiles`), the lists and thresholds rebuilt per group; T = 0
(default) keeps the whole xq. `symbex_bool_vertical_init` picks the largest T that fits the bytes it is given; the
exporter writes the smaller block under `-DSYMBEX_BOOL_VERTICAL_LOW_RAM` (T = 4, `SYMBEX_BOOL_VERTICAL_LOW_RAM_TILES`)
and checks it exact on the PC (+ sanitizers); `chip_test.py --low-ram`. For FOMO the T = 4 block lets init pick T = 7
(xq = max(T x 296, 2 x 1160) words for T <= 7). run_tests --stress (vertical) ALL OK. S3 / ESP32 flash, 3 seeds, 1,000
images, exact 100 % in every run (results/vertical_ram_fix2_xq_groups.json):

| case | ms | vs fix 1 | RAM (chip, total) |
|---|---|---|---|
| ResNet-8 S3, T = 0 | 9.926 ± 0.017 | +1.3 % | 53,940 B |
| ResNet-8 S3, code in RAM, fix 1 / fix 2 library | 9.514 ± 0.017 / 9.541 ± 0.017 | +0.3 % | |
| ResNet-8 S3, low RAM (T = 4) | 10.459 ± 0.015 | +6.7 % | 46,900 B |
| FOMO S3, T = 0 | 49.35 ± 0.09 | -0.2 % | 211,012 B |
| FOMO S3, low RAM (T = 7) | 51.91 ± 0.13 | +5.0 % | 168,932 B |
| FOMO S3, weights in RAM, low RAM (T = 7) | 50.86 ± 0.13 | +5.1 % (vs 48.40) | 211,164 B (was 247 KB) |
| FOMO S3, T = 1 (hand-sized header) | 82.45 ± 0.76 | +67 % | 150,372 B |
| FOMO ESP32, low RAM (T = 7) | does not fit: DRAM 520 bytes over | | |
| FOMO ESP32, T = 1 (hand-sized header) | 261.86 ± 0.99 | standard engine 226.32: 1.16x SLOWER | 215,700 B |

ResNet-8's +1.3 % at T = 0 is mostly code layout in the flash cache (code in RAM: +0.3 %, same per-layer times
within 0.01 ms); FOMO's layers at T = 0 are unchanged. Low RAM costs only in the layers it splits (FOMO: stem +0.9,
block 0 +1.75 ms; blocks 1-4 identical); T = 1 is slow in every layer (my reading, not measured apart: the weights
are streamed once per group).
Rule: the default path (T = 0) loses <= 3 % on both -> ADOPTED. Low RAM loses 5-7 % -> kept as an OPTION only
(`-DSYMBEX_BOOL_VERTICAL_LOW_RAM`, off by default). Classic ESP32: the vertical engine fits FOMO only at T = 1 and is
then slower than the standard engine -> FOMO stays on the standard engine there; LOW_RAM_TILES stays 4 (T = 1 not
exposed). Useful case: S3 FOMO with weights in RAM in 211 KB instead of 247 KB (+5 %).

## Dense vertical engine, whole MLP on every chip (Dec 16, 2026)

What: `symbex_dense_vertical` (commit 960d27e; lanes = 128 output neurons, chosen with `-DSYMBEX_BOOL_VERTICAL`)
against the standard dense path on Fashion-MNIST 784-128-512-10, the models retrained after the threshold-init fix
(`initfix`), labels only, seeds 42 / 43 / 44, 1000 test images per run. Only the 128 -> 512 layer uses the vertical
engine (the first layer has a uint8 input, the last has 10 outputs < 128). Every run: chip = simulation 100 %.
JSONs: results/dense_vertical_whole_fashion/ (summary.txt = mean ± sd, n - 1).

| Chip | Weights | Standard (ms) | Vertical (ms) | Speed-up |
|---|---|---|---|---|
| ESP32-S3 | flash | 0.279 ± 0.000 | 0.157 ± 0.001 | 1.77x |
| ESP32-S3 | RAM | 0.272 ± 0.001 | 0.157 ± 0.001 | 1.73x |
| ESP32 | flash | 3.462 ± 0.001 | 2.824 ± 0.013 | 1.23x |
| ESP32 | RAM | 2.050 ± 0.000 | 1.982 ± 0.003 | 1.03x |
| Pico 2 M33 | flash | 4.563 ± 0.001 | 3.401 ± 0.034 | 1.34x |
| Pico 2 M33 | RAM | 1.522 ± 0.001 | 1.446 ± 0.006 | 1.05x |
| Pico 2 Hazard3 | flash | 4.320 ± 0.001 | 3.370 ± 0.033 | 1.28x |
| Pico 2 Hazard3 | RAM | 1.315 ± 0.000 | 1.237 ± 0.005 | 1.06x |

Reading: on the S3 the gain holds in flash and RAM (PIE). Off the S3 the gain is mostly in flash (the vertical layer
reads fewer weight bytes: only the planes of the input bits that are 1); in RAM it is 3-6 %.
Next: HAR / ECG (1D) vertical vs standard off the S3 (queue_1d.sh running), then the engine x network x chip table.

## Vertical 1D engine off the S3: HAR and ECG on the ESP32 and both Pico 2 cores (Dec 16, 2026)

Question: does the vertical 1D engine (`symbex_bool1d_conv_vertical`, built for the S3) also help on chips without
wide SIMD? Same exported models as the S3 study (HAR: Daghero's min / max10 / max5 / max, ECG MIT-BIH: s / m / l with
RR channels), first layer 1-bit (`binary`) or int8, weights in flash, seeds 42-44, `chip_test.py --weights flash
--engine standard|vertical --no-int8`. 252 runs, exact 100 % (chip equal to the integer simulation, every input).
Data: results/vertical1d_off_s3 (summary.py -> summary.txt / summary.json). Speed-up = standard / vertical, mean of
3 seeds (range over the two first layers).

| Net | ESP32 | Pico 2 M33 | Pico 2 Hazard3 |
|---|---|---|---|
| HAR min | 0.92-0.93x | 0.92-0.93x | 0.61-0.80x |
| HAR max10 | 1.18-1.19x | 1.09-1.11x | 0.78-0.85x |
| HAR max5 | 1.17-1.19x | 1.07-1.08x | 0.62-0.70x |
| HAR max | 1.10-1.11x | 1.02x | 0.70-0.75x |
| ECG s | 1.04-1.06x | 0.94x | 0.64-0.75x |
| ECG m | 0.99x | 0.88-0.89x | 0.55-0.65x |
| ECG l | 0.92-0.93x | 0.84-0.86x | 0.46-0.55x |

Answer: off the S3 the vertical 1D engine gains little (at most 1.19x, ESP32, HAR max10 / max5) and loses on ECG and
HAR min; Hazard3 (native popcount) always prefers the standard engine. Engine rule for 1D: vertical on the S3,
standard elsewhere (the ESP32 may take vertical on the HAR max* nets for 1.1-1.2x).
