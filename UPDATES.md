# UPDATES

A running log of what each pull request brings, what is still in progress and what comes next. One section per
pull request, newest first.

## In progress (December 1, 2026)

- **The roadmap is the paper's core: dense networks (MLP) and 1D / 2D convolutions**, which are measured and
  stable. Next: the FOMO headline on the new split (README, docs) and `docs/results.md`.
- **LLMs stay experimental** (`benchmarks/experiments/tiny_llm`): they work (exact on the S3, the classic ESP32 and
  both Pico 2 cores) and many conclusions are already in their README / LOGBOOK.md; the main limit found is memory
  size and memory speed, not computation. More experiments come after the presentation. Open: #210 (260K model on the
  classic ESP32 and the Pico 2, mine), #219 and #2 (Obed's).
- **Agent tools stay out of the repository** (decided Nov 29): each person is free to use the tools they like on their
  own machine; memory, skills and coordination files for agents are not added here.
- **#100** (damage_probe, experiment): how errors add up in binary networks; head not reviewed yet.
- **Ternary dense kernel, first layer** (branch `perf/ternary-kernel`, no PR): SWAR version exact in the 6 HAL
  configurations; chip speed not measured yet.

## PR #222: CONTRIBUTING.md (November 29, 2026)

- At most 5 open pull requests per person, one topic per PR; the description gives the whole `pytest -q`,
  `run_tests.py` when C changes, and the board run when the chip side changes.
- The experiment rules in short (seeds 42 / 43 / 44, choose on validation and score the test once, the rule written
  before measuring, exact C, binary health, estimates labelled, a LOGBOOK.md per experiment), which boards were run and
  which were not, and a pull request template (`.github/pull_request_template.md`).

## PR #218: dead units after threshold initialization (November 29, 2026)

- `init_thresholds` set every RSign threshold in one pass while all were still 0: after a ReLU the later layers got an
  all-+1 input and their units started dead (MLP 784-128-512-10: ~61 % of the 512). Now one layer at a time, with a
  test.
- mlp_fashion (validation, 3 seeds): dead units 61 -> 8 %; labels only +0.03 points (no gain), distillation +0.49
  (more than the spread). The low-bit study was refit: INT2 still beats SYMBEX x2 per byte, the gap narrows (1.05 ->
  0.66 points labels only, 1.39 -> 1.00 distilled). Convolutional networks were not affected.

## PR #216: the binary neuron's math on trained networks (November 29, 2026)

- `benchmarks/experiments/test_math`, validation only. H(0) is part of the model: about 1 % of the convolutions'
  neurons tie, and changing only those ties changes 9-26 % of the predictions (ResNet-8 -4.5 points with H(0) = 0).
  Training and the C use the same rule, which is why the chip matches the simulation 100 %.
- Fragility: at +-1 LSB the binary networks are 3-6x more fragile than INT8 on every network, ECG too (where binary
  ties INT8 in accuracy), so fragility does not explain the accuracy gap.
- With #218, deep MLPs stay alive and their damage grows like the convolutions'.

## PRs #220 / #221: FOMO retrained on the current split (November 29, 2026, Abraham)

- Binary and INT8 retrained on the fixed validation split (#10), 3 seeds, classic ESP32, exact 100 %.
- Test F1: binary 32-32-128 29.76 +- 0.79 % vs INT8 28.88 +- 0.83 %; binary 32-64-128 31.62 +- 0.09 % (INT8 30.18 %,
  one seed). Against the previous split, binary 32-32-128 dropped 1.4 points (31.2 %) and 32-64-128 rose 0.6
  (31.0 %); binary is still as accurate as INT8 or slightly more. Latency and memory unchanged (226.3 ms lut16
  flash, 41 KB of flash).

## PR #212: touch digits demo (November 29, 2026)

- `benchmarks/mlp/mlp_digits/demo/touch_digits.py`: draw a digit with the finger, the 64-256-10 fully binary network
  reads it. The C on the PC is checked 100 % equal to the simulation at start; with `--port` an Arduino Uno answers each
  drawing (5.16 ms, equal to the PC on 65 / 65 drawings).
- `--model demo`: the same recipe trained with augmented copies that look like a reduced drawing (test 93.61 %).

## PRs #214 / #215 / #217 (November 23-25, 2026)

- #214: tests restore torch's thread count (one test left torch on 1 thread and broke another one in the full suite).
- #215 (Abraham): the three FOMO README fixes from #15.
- #217 (Abraham): #210 reproduced on a second classic ESP32: every run exact, story texts equal; one folder per
  PlatformIO platform (espressif32 8.0.0 ~6 % slower).

## PRs #102 / #101 / #98 / #90 (November 17-18, 2026)

- #102: the boolean export checks the bits of every layer, plus a sanitizer (ASan / UBSan) build.
- #101: review findings fixed on master code.
- #98: every result records its provenance (date, commit, lib_symbex commit); `tools/dev/results_age.py`.
- #90: the docs charts read the same results as the README (ResNet-8 int8 stem, current engines).

## PR #83: energy per inference (November 18, 2026)

- One energy loop in both firmwares (SYMBEX and TFLite Micro), a USB meter, one 10-minute run per network.
- ResNet-8 (seed 42, flash): S3 vertical 7.2 vs TFLite 47.7 mJ (6.6x), prepared mode 4.5 mJ (10.5x); classic ESP32
  vertical compact 22.2 vs 296 mJ (13.3x).
- Classic ESP32: MLP 11.3x, HAR 8.7x, ECG 8.0x less energy, FOMO 96 mJ (TFLite does not fit). S3: MLP 25x, HAR 1.8x,
  ECG 1.4x, FOMO 2.0x.

## PRs #84 / #85 / #42 (November 17, 2026)

- #84 (experiment): the vertical engine for 1D convolutions, HAR on the S3 1.26-1.87x faster than the standard 1D
  engine, 1.72-3.51x faster than TFLite INT8 in flash, exact (3 seeds).
- #85: docs/preprint, related work review (BNNs on microcontrollers, the vertical engine's arithmetic, BNN energy).
- #42 (experiment, incomplete): how errors spread in a fully binary RNN; at most a "limits" note.

## Obed's PRs #50-#96 (November 17, 2026)

- FOMO with several classes (building blocks, no VOC multiclass result yet): per-cell class targets, synthetic data,
  per-class F1, loss weights, thresholds and `symbex_fomo_centers` on the chip, exported bit-exact.
- Tools and build: classic ESP32 PlatformIO environment, `library.json`, Arduino examples for the S3 and the classic
  ESP32, `header_info.py`, firmware build without a board, `CC` honoured by the exactness check, Mach-O host builds.
- Tests: CDT end to end on synthetic data (plain, ternary), chip profile schema, sensitivity self-test, ECG / HAR
  splits, the exporters' report, distillation, checkpoint policy, the vertical rules.

## LLM experiments (November 21-24, 2026)

- #105 / #106 (mine): KV cache below 8 bits (1.67 -> 0.60 MB, S3 exact) and PSRAM reads overlapped with the
  computation (cache autoload): 10.96 tokens/s on the S3, exact.
- #104 (mine): 1-bit weights with row x column scales (binary_rc), validation 1.5105 +- 0.0030 vs binary 1.5224.
- #103 (mine): design proposal for a hardware-aware CDT (no code).
- Obed's #107-#180 (with #213, the LittleBit factor stack): integer sampling and a chat runtime (host only),
  trainable binary factor layers, llama2.c / GGUF import, a synthetic sensor-text dataset and tokenizer, memory and
  architecture budget estimators, and tests for the tiny_llm helpers. Experimental, host only, not measured on a chip.

## PR #48: vertical engine on the classic ESP32 (November 15, 2026)

- ResNet-8 int8 stem + Bop + pool2, lut16, weights in flash, 3 seeds, exact: standard 62.52 ms (79 KB RAM),
  vertical 54.68 ± 0.09 ms (1.14x, 116 KB), compact 48.57 ± 0.10 ms (1.29x, 200 KB). Prepared mode does not fit
  (DRAM 51 KB over).
- Engine rule from the measurements: native popcount (Hazard3) -> standard; wide SIMD without popcount (S3) ->
  vertical; Cortex-M33 and classic ESP32 -> vertical, modest gain (1.15x / 1.29x).

## PR #47: frozen latent 1-bit weights (November 15, 2026)

- The straight-through sign gave no gradient past |w| > 1 and nothing clamped the latent weights: Adam-trained
  ResNet-8 had 52 % of its bits frozen (HAR 7-45 %, ECG 24-32 %, FOMO 5-17 %; Bop 0 %).
- `clip_latent`, `binary_health` (compiler_core/train/health.py), `tests/test_training_health.py` and
  `tools/dev/binary_health.py`. Exactness tests cannot see training quality; every binary recipe now records its
  health.
- ResNet-8, validation, 3 seeds: clip 70.93 ± 1.02 vs base 71.17 ± 0.32 %; int8 stem + clip 75.33 ± 0.72 vs
  75.63 ± 0.50 %. A correct fix with no accuracy gain: `clip_latent` stays off by default.

## PR #46: vertical binary dense layers (November 15, 2026)

- Lanes = output neurons (128 per PIE register). Whole MLP 784-128-512-10, flash, 3 seeds, exact: S3 411 -> 292 us
  (1.41x), Pico 2 both cores 1.40x, classic ESP32 1.16x. Layer 128 -> 512: flash 12.3 -> 9.0 KB, RAM +6.5 KB.
  Experiment in `chip_kernels`, not in lib_symbex yet.

## PRs #43 / #45: HAR review and retraining (November 15, 2026)

- #43: standard deviations now use n - 1 (the earlier ones were ~1.22x too small); notes on the FP32 column (one
  low-bit model, not TFLite's floats) and on the test subjects (validation 5-10 points above test).
- #45: every idea screened on validation with a rule written before scoring the test set once: Bop, wider networks
  (x1.5 / x2, INT8 widened alike), clipped weights, pooling before the sign, cross-validated checkpoints, distillation,
  2-bit / ternary activations (with an exact 2-bit / ternary C kernel, 1.3-2.2x the 1-bit time) and augmentation.
- Result: none closes the gap. With augmentation the chosen binary networks stay 6.8-10.4 points behind INT8. The
  binary networks fit only ~84 % of the training data and lose ~10 points from validation to test (INT8 ~6): a
  capacity / information limit, not threshold drift (checked with `har_shift.py`). HAR stays the open case; ECG,
  also 1D, ties INT8.

## PR #44: the CDT's chip stage gets chip_test.py's options (November 15, 2026)

- `[chip]` keys and flags `--engine`, `--usb`, `--code`, `--first-layer`, `--flash-config` (defaults = earlier
  behavior), validated and saved in chip.json. `chip_test.py --kernels` on the Pico 2 gives a clear error.
  `fine_profile.py` takes the clock from `BOARD_MHZ`.

## PR #41: tiny_llm, a story model with 1-bit weights (November 15, 2026)

- 15.7 M Llama-style model on TinyStories, 1-bit weights + int8 activations (W1A8), 3 seeds: validation loss fp32
  1.300, ternary 1.425, binary 1.522. Integer model and C exact (PC, 3 seeds; ESP32-S3 N16R8).
- S3: 8.48 tokens/s exact; with an int4 output head 9.52 tokens/s (+0.015 loss, 2.77 MB). W1A1 trained (best 1.81
  ± 0.01) is only slightly faster (8.88 tokens/s) for +0.26 loss: language models stay W1A8.

## PR #33: docs in en/ and es/, preprint folder, main README rewritten (November 15, 2026)

- `docs/en` and `docs/es`, `docs/preprint/`, the ResNet-8 Pareto chart, and a main README built around the
  accuracy / efficiency trade-off.

## PRs #37 / #38 / #40: updates log, library and tools review, ECG fixes (November 12, 2026)

- #37: this file brought up to date (PRs #5-#35).
- #38: library checks (`rescale_shift` when `q_mult <= q_act`, kernel > 3 refused in `symbex_bool_conv`) and tools
  clean-up (header name, docstrings, "skipped" when ESP-NN is missing, board comments). No behavior change.
- #40: ECG cross-validation no longer mixes folds trained with another `--lr`; `ecg_export.py` exits with an error
  when the C check fails. Published results unchanged.

## PR #35: ECG MIT-BIH, binary 1D vs TFLite INT8 (November 9, 2026)

- New benchmark `benchmarks/conv1d/ecg_mitbih`: AAMI classes N / S / V / F, inter-patient split (DS1 trains, DS2 is
  the test set), three networks s / m / l (8-16-16 / 16-32-32 / 32-64-64), the same network for binary and INT8.
- The recipe was chosen by 4-fold patient-wise cross-validation inside DS1: the RR-interval channels help both
  methods, augmentation helps INT8 and hurts binary, so: RR channels, no augmentation.
- **Two operating points**, both in the README:
  - balanced accuracy (inverse-frequency class weights): binary 67.0 / 71.2 / 75.0 % vs INT8 70.9 / 71.9 / 72.4 %,
    tied within the standard deviation; binary finds more S beats;
  - fewer false alarms (class weights ** 0.5, checkpoint by macro F1, chosen by cross-validation): macro F1 binary
    52.2 / 57.4 / 56.3 % vs INT8 55.8 / 59.5 / 50.8 %, 40-60 % fewer false S alarms, lower S sensitivity.
- The limit is the data: 75 % of the test S beats come from one record (232), and F is trained on one patient and
  tested on another. Clinically weak for S and F (positive predictive value of S 24-33 %).
- Speed, weights in flash: ESP32 6.0-13.4×, S3 1.04-1.59×, Pico 2 M33 2.0-3.0× faster than TFLite INT8; Hazard3
  39-153× (reference kernels only). 39 chip runs, all 100 % equal to the simulation.
- Negative result, `ecg_detectors.py`: one small binary detector per class does not beat one network of the same
  cost (4× s 53.2 ± 2.0 vs one m 52.8 ± 0.9 macro F1, cross-validation only).

## PR #34: HAR, TFLite Micro INT8 on the Pico 2 (November 9, 2026)

- `har_tflite.py --board pico2_arm | pico2_riscv`: the four UniMiB-SHAR networks, 3 seeds, every run 100 % equal to
  the PC interpreter.
- Cortex-M33 with CMSIS-NN (the fair comparison): 2.71 / 12.00 / 78.04 / 77.70 ms; SYMBEX is 3.3-7.9× faster.
- Hazard3 has reference kernels only (17.3-1160 ms): a reference, not a like-for-like comparison.

## PR #32: faster short first layers (November 7, 2026)

- Short uint8 first layers (≤ 64 inputs, ≥ 8 neurons) use subset-sum tables; the SWAR tail takes 4 inputs at a time.
- `dense_short_bench.py`, exact: 19 → 64 runs 2.2-2.5× faster on all four boards. ESP32 re-measured: HAR 1.3×, MLP
  784-128-512 3.635 → 3.546 ms. Other boards unchanged.

## PR #31: results/ split into method folders (November 7, 2026)

- 438 result files moved (content unchanged) into `results/symbex`, `tflite`, `sizing`, `ucbnn`, `earlier` for
  digits, ResNet-8, HAR and FOMO, like mlp_fashion. Writers, readers, READMEs and charts updated; tables unchanged.

## PR #30: ResNet-8 int8 stem + Bop + pool2 in the CDT; windowless int8 stem (November 7, 2026)

- `resnet8_symbex.py --variant int8stem_pool2` (`BoolResNet8Int8StemPool2`): the most accurate x1 recipe through the
  CDT. Validation 77.30 ± 0.45 %, test 76.68 ± 0.34 % (the study: 77.48 / 77.26 %), exact on every engine.
- `stem3_rows` in `symbex_bool.c` (every board but the S3, 3×3, rows up to 64 wide): the stem alone M33 14.6 → 9.2
  ms, Hazard3 19.1 → 12.3 ms. Whole network, flash / RAM: M33 67.77 / 63.43, Hazard3 57.94 / 53.46, ESP32 62.52 /
  58.23 ms (1.09-1.13×).
- Vertical engine on the Pico 2 (flash): M33 prepared 59.12 ms is 1.15× faster than standard for 3.5× the RAM; on
  Hazard3 the standard engine stays fastest.

## PR #29: int8 stem on PIE, both engines (November 6, 2026)

- S3 HAL: `symbex_s8_stem3_bits` (standard engine, 16 output channels per instruction) and `symbex_s8_stem3_planes`
  (vertical engine, 16 pixels per instruction, signs straight into the planes).
- ResNet-8 int8 stem + Bop + pool2, S3, 3 seeds, exact: standard 35.77 → 32.33 ms; vertical flash 13.37 → **9.73**,
  compact 10.84 → 7.09, prepared 9.78 → 6.03 ms. The most accurate x1 is now the fastest: 1.52× ESP-DL in flash.

## PRs #26-#28: export structure, int8 stem and pooled classifier in the vertical engine (November 5, 2026)

- #26: one gcc check for every exporter (`export/c_build.py`), boolean training in `train/boolean.py`, vertical sizes
  in `export/vertical.py`. Exported headers byte-identical; old import paths still work.
- #27: the int8 stem and the pooled int8 classifier (`--head pool2`, a quarter of the int8 classifier's weights, the
  same gain) in the vertical engine; the PIE stem experiment (`stem_i8_pie_bench.py`, stem 5.7× faster).
- #28: late review fixes (the whole-map pooled head and `--dead-fix or_grad` export again).

## PRs #23 / #24: where the binary ResNet-8 loses accuracy (November 5, 2026)

- `benchmarks/experiments/training_gap`, 3 seeds, validation. Mostly capacity, not training: the twin with real
  weights fits 92 % of the training images, binary 72 %.
- Training: Bop +2.5 (now a CDT option, `binary_optimizer = "bop"`), twostep +2.35, not additive. KD: no gain.
- Capacity: 16-48-96 / 1-3-3 reaches 77.33 %; the middle stage is worth most; width beats 2-bit activations; the
  average shortcut +1.5-1.8 and faster. On the boards (test): 1-3-3 76.82 %, 6.5× faster than INT8 on the ESP32.
- #24: the 188 result JSONs, split out so the review of #23 fits.

## PRs #22 / #25: lib_symbex v3 and docs (November 4-5, 2026)

- **Vertical engine** `symbex_bool_vertical` (bit-sliced, 128 windows per PIE register on the S3, portable C
  elsewhere). ResNet-8, S3, 3 seeds, exact: 10.36 ms (63 KB RAM, 1.43× faster than ESP-DL in flash), compact 7.70 ms,
  prepared 6.44 ms. `chip_test.py --engine`, `--code ram` (`SYMBEX_FAST_CODE`).
- **int8 stem** option of the standard engine (`stem_i8`): ResNet-8 75.41 % test, S3 35.54 ms.
- **Stable header format**: exporters write structs by field name, `SYMBEX_FORMAT` checked by `#error`, frozen
  format-1 headers in the tests.
- Pico 2 TFLite Micro baseline (M33 CMSIS-NN: ResNet-8 453 / 211 ms, SYMBEX 6.1× / 2.8× faster).
- #25: `docs/` in English and Spanish (how-it-works, cdt, library, results, vertical), charts from the result JSONs
  (`tools/dev/docs_charts.py`), ESP-DL quick check (fastest INT8 on the S3; SYMBEX still wins on the classic ESP32).

## PRs #19-#21: translations, READMEs, first docs page (November 1-2, 2026)

- #19: `validate/plain.py`, `poplut_probe.py`, `pareto.py` in English (Spanish names kept as aliases), two crashes
  fixed.
- #20: README.md / README.es.md / benchmarks/README.md with the current results.
- #21: `docs/` index and how-it-works page.

## PR #18: conv1d, where fully binary stops paying (October 31, 2026)

- `symbex_s8_dot_rows` (S3 PIE, int8 × int8, 16 products per instruction) and the int8 first layer in
  `symbex_bool1d`. HAR on the S3 vs TFLite INT8: 1.47-1.90× (was 1.09-1.47×); 48 runs exact.
- A working theory: with an 8-bit input and a chip that multiplies bytes fast, an int8 first layer beats the fully
  binary one in speed and accuracy.

## PRs #14-#17: tools, FOMO on the classic ESP32, remeasurements (October 29-31, 2026)

- #14: `chip_test.py` finds lib_symbex from its own path; `fashion_int4.py` in English; CDT label "Val".
- #15: FOMO 32-32-128 on the classic ESP32 in RAM and with swar, 3 seeds; the flash cost measured step by step.
- #16: Oct 28 remeasurements: Pico 2 rows for ResNet-8, FOMO and fashion; ResNet-8 S3 39.2 ms (1.33× TFLite); FOMO
  RAM counts the input image like the TFLite arena.
- #17: the MendCode reviewer config.

## PR #11: conv1d, UniMiB-SHAR whole networks (October 29, 2026)

- Daghero et al.'s four Table 1 networks, subject split, 3 seeds. On GVSoC, binary vs binary: SYMBEX runs 1.07-1.37×
  fewer instructions than ultracompactBNN. TFLite INT8 and lowbit on the boards. Exact on PC, GVSoC, ESP32, S3 and both
  Pico 2 cores. PULP first layer kept in the benchmark folder.

## PRs #5-#10: FOMO methodology, README header (October 28, 2026)

- #5: 22 tests for FOMO's detection score (`detections`, `f1_score`).
- #6: validation labels above 255 saved as `.u32`, so `chip_test.py` checks FOMO grids.
- #7: README banner, tagline and badges.
- #8: `fomo_symbex.py`; the binary detector on the classic ESP32 (32-32-128, 3 seeds).
- #9: sizing ranks the variants by validation F1; the test F1 is reported only.
- #10: one fixed random validation split for every FOMO model and seed.

## PR #4: conv1d/pico2 (October 2026)

### Done

**`tools/lowbit`: integer baselines below INT8 for every benchmark** (new)
- The same FP32 network at INT8, INT4 and INT2, quantized with Brevitas (an official, maintained tool) instead of our
  own quantizer: weights per channel, symmetric, narrow range; activations int8. Linear, Conv1d, Conv2d, BatchNorm,
  ReLU, MaxPool, Flatten; `fold()` checks the sequence against the model and stops on residual networks.
- **Integer arithmetic only, no SYMBEX arithmetic:** the integer simulation reproduces ESP-NN's fixed-point
  requantization (equal to its C on 200,000 random cases), and the board runs Espressif's ESP-NN kernels
  (multiply-accumulate). INT4 / INT2 codes are stored packed and unpacked to int8.
- The exported C is checked on the PC with ESP-NN's reference kernels against the simulation (100 %), with the
  weights in flash and in RAM; `tools/chip_test.py` detects these headers and adds ESP-NN to the firmware.
- The validation comes from the training split; the test set is evaluated once per final model (the earlier
  `fashion_int4.py` called the first 2,000 test images "validation").
- Each benchmark gets a short `<bench>_lowbit.py`; the first is `benchmarks/mlp/mlp_fashion/fashion_lowbit.py`.
  `tests/test_lowbit.py`: 11 tests. `brevitas==0.13.4` added to `benchmarks/requirements_bench.txt`.

**mlp_fashion with the new tool** (784-256-128-10, QAT 15 epochs, 3 seeds, test set)

| | Weights | Distillation | Labels only | S3 flash | S3 RAM |
|---|---|---|---|---|---|
| INT8 | 233.9 KB | 88.61 +- 0.06 | 89.86 +- 0.04 | 15.601 ms | 0.556 ms |
| INT4 | 119.2 KB | 88.65 +- 0.19 | 89.80 +- 0.11 | 10.306 ms | 0.556 ms |
| INT2 | 61.9 KB | 88.20 +- 0.29 | 89.23 +- 0.13 | 13.376 ms | 0.556 ms |

- Against `fashion_int4.py` (same recipe): within 0.2 points, except INT2 with distillation (0.39 below).
- Every board run equals the integer simulation (100 %). INT8 in flash matches TensorFlow Lite Micro (15.885 ms).
- **Honest result:** with weights in RAM, SYMBEX x1 (0.525 ms) is only 1.06x faster than INT on ESP-NN (0.556 ms),
  with 6x less RAM; in flash it stays 8.3x faster than the best INT (INT4). The earlier INT4 / INT2 chip numbers
  (bit planes, SYMBEX arithmetic) are kept in the README, marked as such.

**Binary weights or binary activations? (ablation, mlp_fashion, PC fake-quant, 3 seeds)**
- `fashion_lowbit.py --ablation`: weights 1 / 2 / 4 / 8 bits x activations int8 / binary, same recipe.
- The binary activations cost the accuracy: labels only, 8-bit weights lose 1.51 points with binary activations, while
  1-bit weights lose 0.56 with int8 activations. W1A1 with Brevitas (87.77 %) matches SYMBEX with the CDT (87.64 %).
- Binary weights + int8 activations (89.30 %) equal INT2 (89.22 %): a candidate for a whole network on the kernel of
  SYMBEX's first layer (uint8 x 1 bit), to be built and measured.

**The classic ESP32** (seed 42, board = simulation 100 %): SYMBEX x1 6.754 ms in flash / 3.840 ms in RAM; INT2 / INT4 /
INT8 on ESP-NN 30.35 / 34.61 / 41.38 ms in flash; none of them runs with the weights in RAM (INT8: DRAM overflowed by
74 KB; INT4 / INT2 do not start, likely no 235 KB block for the unpacked weights).

**mlp_fashion folder simplified:** the superseded INT scripts (`fashion_int4.py`, `int_export.py`, `lowbit_chip.py`,
`pareto.py`) moved to `mlp_fashion/earlier/` (they still run, so the earlier rows can be reproduced); `poplut_probe.py`
moved to `benchmarks/experiments/`. `earlier/pareto.py` already failed before the move (a file-name pattern): to
fix when the Pareto plot moves into `tools/lowbit`.

**mlp_fashion results sorted by script:** `results/symbex/`, `tflite/`, `lowbit/`, `sizing/`, and `earlier/` (83
files from before the validation fix or the current library, kept for the README's *Earlier results*). Five files
with no marker turned out old (their FP32 scored 88.17 %): regenerated with the current model (TFLite PC 89.70 %,
S3 15.90 / 0.884 ms, ESP32 41.97 ms: the README's numbers; SYMBEX x1, 3 seeds). The lowbit results record the FP32
sha256. `--fp32-epochs N` works again (`fashion_symbex.py`; new in `fashion_tflite.py`, `fashion_lowbit.py`):
`model.get_fp32(h1, h2, epochs)` trains `models/fashion_mlp[_h1_h2]_e<N>.pth`, results get `_f<N>`.

**mlp_fashion chip results completed** (board = simulation 100 % on every run):
- S3: ternary x1 / x1.5 re-measured on the current exports (14.588 / 22.400 ms in flash, 11.936 / 18.172 ms in RAM;
  the x1 numbers equal the earlier copies).
- ESP32: SYMBEX x1 / x1.5 / x2 6.754 / 12.949 / 17.788 ms in flash, 3.840 / 5.805 / 7.809 ms in RAM; ternary x1 /
  x1.5 20.0 / 31.0 ms; 784-128-512 3.635 ms in flash (TFLite INT8 of the same shape: 31.108 ms, 8.6x), 2.186 ms in RAM.

**Raspberry Pi Pico 2 (RP2350): bit counting measured on both cores, HAL chosen from it** (new)
- `tools/dev/count_bench.py --board pico2_arm | pico2_riscv`: the same layer pattern on each core, timed with the
  core's own cycle counter (DWT CYCCNT on the Cortex-M33, mcycle on Hazard3), checked against `micros()` (150 cycles
  per µs = the clock). New methods for the M33: `dsp` (SWAR + `usada8`) and `dsp_int8` (`sxtb16` + `smlad`).
  Profiles in `tools/chip_profiles/count_pico2_arm.json` and `count_pico2_riscv.json`; every method gives the same
  checksums.
- Measured (150 MHz, 64 x 64 outputs, best of 7):

  | core | fastest | bit-ops per cycle | vs `__builtin_popcount` |
  |---|---|---|---|
  | Cortex-M33 | `lut16` (XOR) | 2.1-2.6 | 2.4-2.8x (1.8x vs SWAR; `usada8` only 1.1x vs SWAR) |
  | Hazard3 RISC-V | `cpop` (Zbb) | 2.8-3.9 | 1.0x (it is the instruction) |

- lib_symbex generic HAL: `lut16` on the RP2350's M33 (it fell to SWAR before) with the XOR form (1.05-1.14x faster
  than AND there; the classic ESP32 keeps AND); Hazard3 keeps the native `cpop`; `symbex_hal_name()` no longer says
  "64-bit words" on 32-bit cores. `-DSYMBEX_POPCOUNT_NO_LUT16` gives the 64 KB back.
- The Pico 2 in the chip tools: `tools/chip_test.py --board pico2_arm | pico2_riscv` and the CDT (`[chip] board`):
  Arduino-Pico project, firmware `model_test_pico.cpp` (the protocol of `model_test.c`; it waits for the host's 0x55,
  stack painted from `__StackBottom`). `arithmetic = "auto"` gives AND there until the Pico has a kernel benchmark.
- `hal/rp2350/`: the first layer (uint8 x 1 bit) of the Pico 2, 80-90 % of the time with the generic SWAR. Cortex-M33:
  `usada8` (the DSP sums the 4 masked bytes in one instruction). Hazard3: the inputs split into 8 bit planes, the 8
  plane words of 32 inputs side by side, one `cpop` each, counts in registers. The bit counts stay in hal/generic.
  `run_tests.py` checks both (usada8 with a C stand-in on the PC). Fashion-MNIST 784-128-512-10, seed 42, 1000
  validation images, 100 % equal to the integer simulation on both cores:

  | chip | weights in RAM | weights in flash |
  |---|---|---|
  | Pico 2 M33, generic SWAR | 3.131 ms | 6.138 ms |
  | Pico 2 M33, `usada8` | **1.529 ms** (2.05x) | **4.567 ms** (1.34x) |
  | Pico 2 Hazard3, generic SWAR | 2.929 ms | 5.962 ms |
  | Pico 2 Hazard3, bit planes + `cpop` | **1.405 ms** (2.08x) | **4.413 ms** (1.35x) |
  | ESP32 (240 MHz, for reference) | 2.186 ms | 3.635 ms |
  | ESP32-S3 (240 MHz, PIE) | 0.414 ms | 0.421 ms |

  Rejected (measured): the bit planes through hal/generic's `symbex_and_planes_rows` on Hazard3 (1.13x: planes far
  apart, counts in an array); the bit planes on the M33 (no popcount instruction: 5.9 ms). With the weights in flash
  the Pico 2 waits on its flash cache (XIP, 16 KB, smaller than the 27 KB model): the binary layer 128 -> 512 takes
  1.34 ms from flash and 0.28 ms from RAM.

**Benchmarks grouped by network type:** `benchmarks/mlp/`, `conv1d/`, `conv2d/`; every relative path updated and
checked; the benchmark `.gitignore` matches `runs/` and `models/` at any depth.

**Also in this PR:** `symbex_bool1d`; mlp_fashion validation fix, sizing with measured latencies and README; the
optional native USB transport (`--usb`); the har_ultracompact README (instructions as the main measure, the Pico 2
plan).

### Next

- `har_lowbit.py` once the har networks run whole (UniMiB-SHAR, the architectures of Daghero et al.), then
  `resnet8_lowbit.py` and `fomo_lowbit.py` (ResNet-8 needs skip connections in `fold()`).
- A faster INT2 / INT4 unpacking in flash; the combined table (SYMBEX + INT + Pareto) per benchmark.
- Pico 2, in order: (1) the other mlp_fashion models (x1 / x1.5 / x2, ternary) on both cores; (2) a kernel
  benchmark for `arithmetic = "auto"`; (3) TFLite INT8 with CMSIS-NN on the M33. `dsp_int8` is not
  CMSIS-NN (3.8 cycles per MAC): until (3), no binary vs INT8 claim on this chip.

## PR: mlp_fashion validation split + v3 work in progress (October 2026)

### Done

**mlp_fashion: one fixed validation split for every seed and method**
- `benchmarks/mlp/mlp_fashion/symbex.toml`: `[data] split_seed = 0`. The CDT, the FP32 model (`model.split_indices`)
  and the INT QAT (`fashion_int4.py`) now share the same 54,000 training / 6,000 validation images, checked index
  by index for seeds 42, 43, 44. Before, the split followed the training seed and the FP32 model was trained on all
  60,000 images, so validation was inflated (90-92 % against 87.7-88.6 % on test).
- `fashion_int4.py`: the QAT per-epoch log reads the validation split, not the test set (the test set is used once).
- `lowbit_study.py`: trains the FP32 model first when it is missing (on a fresh checkout every CDT run failed with
  "Model file not found"; `fashion_sizing.py` already did this).

**Work that was waiting in the working copy (included as is)**
- lib_symbex: `symbex_bool1d` (1D binary convolution, fused OR pool), generic HAL and test updates.
- har_ultracompact: `ucbnn_gvsoc.py` and its results (layer-by-layer comparison with ultracompactBNN on GVSoC).
- mlp_fashion: `lowbit_study.py`, `fashion_sizing.py`, `int_export.py`, `lowbit_chip.py` and their earlier results.
- cnn_cifar_resnet8, fomo_voc_person: sizing scripts and READMEs.
- tools: `count_bench.py` and `fine_profile.py` moved to `tools/dev/`, new `train_bench.py`, READMEs for `tools/dev`
  and `tools/compiler_core`, CDT updates.

### In progress

- Rerunning on the fixed split, both recipes (distillation and labels only):
  - `lowbit_study.py --seeds 3`: SYMBEX 1 bit x1 / x1.5 / x2, ternary x1 / x1.5, INT8 / INT4 / INT2 QAT.
  - `fashion_sizing.py`: the 12-shape grid (seed 42), then 128-512, 256-512, 384-512, 512-256 with 3 seeds.
  - The chip latencies are reused (they depend on the shape, not on the weight values).

### Next

- Update the `results/*.json` of mlp_fashion with the new runs and record the FP32 sha256.
- Rewrite `benchmarks/mlp/mlp_fashion/README.md`: INT vs SYMBEX, both recipes, the sizing theory with its tables, and how
  to reproduce it (the published FP32 models + sha256, or everything from scratch within seed noise).
- If the new validation ranking picks other shapes than the four above, confirm those with 3 seeds too.

## Previous versions

Version 2 reported results on the scikit-learn Digits dataset with the `gated` and `bitslice` methods. During the
version 3 review, errors were found in those methods; those results are not reported until the methods are rebuilt and
re-measured. The first convolutional engine of version 3 (with a learned int8 first layer) has been replaced by the fully
binary engine above.
