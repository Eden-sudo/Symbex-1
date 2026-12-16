# SYMBEX-1 preprint: outline

Working outline. Every claim lists the file that backs it (`results/` JSON, a README section or a doc). A claim with
no source does not go into the paper. Numbers are copied from the JSON at writing time, never from memory; the final
pass re-reads every file (`tools/dev/docs_charts.py` and the bench-checker do the same).

Structure: the one the university asked for (front matter + 5 body sections). The same text serves the arXiv
version (cs.LG, cross-list eess.SP) with the section names in English. About 8 pages + appendix.

## Front matter

| Item | Content | Status |
|---|---|---|
| Title | *SYMBEX-1: exact binary neural networks on commercial microcontrollers, measured against the INT8 toolchain* / *SYMBEX-1: redes neuronales binarias exactas en microcontroladores comerciales, medidas contra la cadena INT8* | candidate; to be decided |
| Acronym | SYMBEX-1 = **Sym**bolic **B**it **Ex**pansion, 1-bit engine (the original name). *Symbolic*: Boolean conditions instead of multiplications. *Bit expansion*: inputs and activations expanded into bit planes (thermometer stem, bit-sliced vertical engine). *1*: one bit per weight and activation. | draft; to be decided whether to keep "expansion" |
| Authors, affiliation | Carlos Duarte, Obed Gonzales (Obed0101), Abrahan Aparicio (FOMO). Universidad Latina de Panamá, Licenciatura en Mecatrónica. | order and contribution lines: to be decided |
| Abstract (Spanish and English) | What: an end-to-end chain for binary networks, exact on the chip. How: trained, folded to integers, compiled to C, measured on three commercial chips against TensorFlow Lite Micro INT8 (and ESP-DL on the ESP32s), same network, 3 seeds, test once, current libraries (Dec 2026). Result: without SIMD (ESP32) whole networks 1.5-9.1x faster than INT8 (Hazard3 far more, reference kernels only); M33 2.0-7.9x; S3: standard engine ties or loses to INT8 on the convolutional networks, the vertical engine 1.9-5.2x vs TFLite and 1.1-4.9x vs ESP-DL (fully binary networks); up to 41x when the INT8 weights are read from flash (MLP, S3); accuracy cost 0 to 23 points by task; 3-10x less flash. Conclusion: where binary pays and where INT8 stays. | written last, from the body |
| Keywords (Spanish and English) | redes neuronales binarias, microcontroladores, cuantización, TinyML, inferencia en el borde / binary neural networks, microcontrollers, quantization, TinyML, edge inference | draft |

## 1. Introducción / Introduction (what was done, how, why)

| Claim | Source |
|---|---|
| Microcontrollers: a few hundred KB of RAM, often no SIMD / FPU; INT8 with TensorFlow Lite Micro is the deployment path almost everyone uses | README "Why binary?"; docs/en/how-it-works.md |
| One bit per weight: 8x smaller than INT8, bit operations + count instead of multiply-accumulate; on a chip without SIMD the count is 11-17x cheaper than int8 MAC | `tools/chip_profiles/count_*.json` (count_bench.py), README "Why binary?" |
| Contribution 1: end-to-end chain (PyTorch -> integer folding -> C header -> chip) with **exactness**: C on the PC and on the chip equals the integer simulation on 100 % of the inputs, every model | every `chip_*.json` (`exact` / equality field), `tests/test_header_format.py`, docs/en/methodology.md |
| Contribution 2: same network, same commercial chip, against TFLite Micro INT8 (ESP-NN / CMSIS-NN), 3 seeds, test set once; three ISAs (Xtensa LX6 / LX7, Cortex-M33, Hazard3 RISC-V) | docs/en/methodology.md; results folders below |
| Contribution 3: where binary pays and where it does not: accuracy cost 0 to >10 points by task; speed-up largest without SIMD | README "Every benchmark, side by side", section 5 below |
| Contribution 4: the binary ResNet-8 loses by capacity, not training (study) | `benchmarks/experiments/training_gap/README.md`, `results/train_gap/*.json` |

**The framing (agreed Nov 10):** SYMBEX-1 is, first, a tool that makes developing binary networks for commercial
microcontrollers iterable: `symbex.toml` -> train -> fold -> C header -> 100 % check on the PC and on the board, in
minutes. The measurements are what the tool produced. Claim it as "an open chain for commercial MCUs with a verified
path", never as "the first" (eBNN, 2017, had an open Chainer -> C -> Arduino 101 chain for one chip, both discontinued).

| Claim (the loop) | Source |
|---|---|
| One configuration file re-creates a run; stages can start or stop anywhere (`--from`, `--to`) | docs/en/cdt.md |
| Every export is checked against the simulation on the PC; on the chip when a board is configured and the run reaches the chip stage (every chip result in this paper did) | docs/en/how-it-works.md section 6; tools/cdt.py main(); every chip JSON |
| Iteration time: ResNet-8 training in minutes on one GPU (data on GPU + CUDA graphs); export + validate in seconds | docs/en/cdt.md, tools/README.md: ResNet-8 150 epochs in 3.0 min (8.6 without data on GPU + CUDA graphs), same accuracy and exactness |
| What the loop produced: engines (standard, vertical), stem / shortcut / head variants, training-gap study, ECG recipe by CV | the benchmark and experiment READMEs |

### 1.1 Related work (two lines, honest)

**Framework landscape (verified Nov 10 with the sources in the last column):**

| Framework | Training front end | Target | Commercial MCUs | Open | Config -> C, checked | Source |
|---|---|---|---|---|---|---|
| Larq + LCE (Plumerai) | TF / Keras | Cortex-A / ARM64 (NEON) | no: "meant more for mobile-class devices such as the Arm Cortex-A ... ESP32 family isn't the target"; for MCUs "Plumerai does offer commercial solutions" | LCE Apache-2.0; the MCU engine has no public source (evaluation on request) | yes, for phones | github.com/larq/compute-engine/discussions/775 (CNugteren, 2023-07-05); plumerai.com ("optimized for Arm Cortex-M, Cortex-A and RISC-V") |
| Brevitas + FINN (AMD) | PyTorch | FPGA (HLS / RTL) | no | yes | yes, for FPGA | FINN paper / repo |
| TensorFlow Lite Micro | TF | MCUs | yes | yes | INT8 only, no 1-bit kernels | - |
| ExecuTorch (Meta), Cortex-M backend | PyTorch | Cortex-M | yes | yes | "in beta"; "symmetric INT8 (8w8a)"; 4w8a from CMSIS-NN "not yet integrated"; validated on the Corstone-300 FVP (simulator) | docs.pytorch.org/executorch/stable/backends/arm-cortex-m |
| eBNN (McDanel 2017) | Chainer (discontinued 2019) | Intel Curie / Arduino 101 (discontinued) | one chip | yes (gitlab.com/htkung/ddnn) | "automatically converted into a standalone C header"; "validated the correctness of the C implementation by comparing the output at each stage to the Python version" (no metric, not per input on the device) | arXiv 1709.02260 |
| ultracompactBNN (Daghero 2021) | not in the repo | PULPissimo (RI5CY) in GVSoC | no (research platform) | code yes, no license file | six kernel templates (linear, maxpool, conv1d 1-bit and 8-to-1-bit) with a `main.c` each; no converter, no check | github.com/francescodaghero/ultracompactBNN (one commit, 2021-03-23) |
| CBin-NN (Sakr 2024) | Larq / Keras | STM32F746 (Cortex-M7, 216 MHz) + F091, F401, H743 (all Cortex-M) | yes, four STM32 | yes (github.com/Edge-Learning-Machine/CBin-NN) | `model_converter.py` writes the parameters and the layer calls; no check of the C output against Keras in the paper or the code | Electronics 2024 13 1624, sections 5.3 and 6 |
| SYMBEX-1 | PyTorch | Xtensa LX6 / LX7, Cortex-M33, Hazard3 RISC-V, AVR | yes, four cores of three ISA families + AVR | yes | yes, 100 % exact on PC and chip, every model | this paper |

Verified Nov 10 (arXiv pages, repositories; eBNN, Cerutti and CBin-NN read in full, ultracompactBNN read from its
repository and its paper).

| Work | Chip / platform | Task | Code | vs INT8 | Notes |
|---|---|---|---|---|---|
| BinaryConnect / BNN (Courbariaux, Hubara 2015-16), XNOR-Net 2016, Bi-Real 2018, ReActNet 2020, Bop (Helwegen 2019) | method papers | ImageNet, CIFAR | yes | - | training methods; we use Bop as an option |
| FINN (Umuroglu 2017) | FPGA | MNIST, CIFAR | yes | - | hardware line |
| daBNN (Zhang 2019), Larq Compute Engine (Bannink 2020) | ARM64 phones | ImageNet | yes | yes (TFLite) | not microcontrollers |
| **eBNN**, McDanel, Teerapittayanon, Kung, EWSN 2017, arXiv 1709.02260, `gitlab.com/htkung/ddnn` | Intel Curie (Arduino 101), 32 MHz, ~15 KB usable | MNIST (Conv-1 94.56 %, 53.7 ms; MLP-1 91.54 %, 17.4 ms, 14.7 KB), CIFAR10-Easy | yes: Chainer -> C header -> Arduino | **no** (only vs a BNN with float temporaries, 32x memory, theoretical) | **already an open end-to-end chain**: we do not claim "first end-to-end". Correctness checked "at each stage" against Python, no metric |
| Garofalo et al., PULP-NN, Phil. Trans. R. Soc. A 378 (2164), 2020, DOI 10.1098/rsta.2019.0155; XpulpNN (DATE 2020) | PULP RISC-V (GAP8); XpulpNN = ISA extension | CIFAR-10 kernels | yes | yes (CMSIS-NN) | kernels, 8-bit and sub-byte; no compiler |
| Cerutti et al., ISLPED 2020, DOI 10.1145/3370748.3406588, arXiv 2101.04446 | GAP8 (8-core RISC-V, commercial) vs STM32F469I (Cortex-M4F) | sound event detection, 28 classes (BNN 77.9 % vs 16-bit CNN 85.1 %) | no code mentioned | **no**: the only on-device baseline is the same BNN on the Cortex-M4F (10.3x faster, 51x less energy on GAP8); the 16-bit CNN does not fit | energy per inference reported (25.5 mJ); no exactness check |
| **ultracompactBNN**, Daghero et al., ACM CF 2021, DOI 10.1145/3457388.3458656, arXiv 2205.12781, `francescodaghero/ultracompactBNN` | PULPissimo (RI5CY, 1 core) on GVSoC | HAR, UniMiB-SHAR + private "Walk" | yes | **no** (vs random forest and padded PULP-NN BNN) | our HAR comparison runs their library on GVSoC |
| Sakr et al., IEEE EDGE 2022 ("Memory efficient binary CNNs on microcontrollers"); **CBin-NN**, Electronics 2024, 13, 1624, DOI 10.3390/electronics13091624 | STM32F746 (Cortex-M7, 216 MHz) + 3 more STM32, commercial | CIFAR-10 "SmallCifar": CBin-NN 77.42 % (Bop + PReLU + 8-bit first layer) vs the same network INT8 79.90 % | yes, Larq + `model_converter.py` | **yes**: 3.6x faster than TFLite Micro, 1.4x MicroTVM, 20 % less than CMSIS-NN, 15 % less than TinyEngine; 14.17 vs 87.34 KB | the closest work: commercial MCU, same network, vs INT8 toolchains. One task, one ISA, no exactness check, no seeds. Their 8-bit first layer (QQConv2D) matches our int8 stem finding |
| xTern, Rutishauser et al., IEEE ASAP 2024, arXiv 2405.19065, DOI 10.1109/ASAP61560.2024.00049 | RISC-V cluster with a custom ISA extension | CIFAR-10 ternary vs 2-bit | yes | vs 2-bit | not a commercial chip |

Gap statement (what no previous work combines), after reading the papers: eBNN (2017) had an open chain and a
correctness check, on one discontinued chip, one task, with no INT8 baseline. CBin-NN (2024) has an open engine and a
converter, on commercial Cortex-M, and compares the same network with the INT8 toolchains (TFLite Micro, CMSIS-NN),
on one task, one ISA, one seed, with no check of the C output. ultracompactBNN and xTern run on research platforms;
Cerutti on a commercial GAP8 but with no INT8 baseline; LCE and FINN do not target microcontrollers. What SYMBEX-1
adds: a chain whose output is **verified exact on every model, on the PC and on the chip**, measured on **four cores of three
commercial chips (three ISA families)** against the **official INT8 toolchain** on **five tasks** (images, detection, HAR, ECG, digits)
with a **fixed methodology** (same architecture, 3 seeds, validation for every choice, test once), plus a second engine
for SIMD and the studies the chain made possible. Say it that way; do not say "first".

Obed's PR #36 (`docs/related-research`) lists eBNN, ultracompactBNN, Daghero 2022 (arXiv 2209.00839), the BNN survey
(arXiv 2004.03333) and daBNN: reuse those links.

## 2. Materiales y métodos / Materials and methods

### 2.1 Method: the chain

| Claim | Source |
|---|---|
| Binary layer: XNOR/AND + popcount, one integer threshold per output (scale, BatchNorm, sign folded) | docs/en/how-it-works.md |
| Input: thermometer bits, or int8 first layer (`stem_i8`); OR pooling fused; pooled int8 classifier (`pool2`) | docs/en/how-it-works.md, cnn_cifar_resnet8 README |
| Engines: standard (bit planes), vertical (bit-sliced, 128 windows per PIE register) | docs/en/vertical.md, `results/symbex/s3_vertical_layers.json` |
| HAL per chip: lut16 / SWAR / PIE / Zbb cpop; count benchmark per chip | docs/en/library.md, `tools/chip_profiles/*.json` |
| Compiler (CDT): config, search of widths and bits, training (Bop option), folding, export, validate, chip | docs/en/cdt.md |
| Exactness check: fidelity (PyTorch vs integer simulation) and exactness (C vs simulation, PC and chip) | docs/en/methodology.md |

### 2.2 Materials: boards, baselines, recipe

| Item | Source |
|---|---|
| Boards: ESP32 (Xtensa LX6, no SIMD), ESP32-S3 (LX7, PIE), Raspberry Pi Pico 2 (RP2350: Cortex-M33 + Hazard3) | docs/en/methodology.md |
| Baselines: TFLite Micro INT8 (esp-tflite-micro 1.4.4, ESP-NN 1.6.0) on ESP32 / S3, CMSIS-NN (M33, Nov 2026 build), reference kernels (Hazard3); ESP-DL 3.3 on every benchmark (ESP32 / S3); ultracompactBNN on GVSoC | `results/<board>/` per benchmark (`tflite_*`, `espdl_*` JSONs; `<bench>_espdl.py`); each benchmark README's December table |
| Recipe: same architecture, same epochs / seeds 42 43 44 / split, validation carved from training, test once; mean +- sd. **Exceptions to write down:** ResNet-8 sizing variants (16-32-128 etc.) ranked on one seed; FP32 sha256 not yet in every result file. (FOMO INT8 budget and split: fixed by the Dec 2026 retraining, same recipe, current split.) | docs/en/methodology.md; fomo README "Results, December 2026"; resnet8 README |
| Low-bit baselines INT4 / INT2 / ternary: our own code (`tools/lowbit`), exploratory, not an official toolchain | `benchmarks/mlp/mlp_fashion/results/lowbit/*.json` |

## 3. Resultados y discusión / Results and discussion

### 3.1 Results (one subsection per benchmark)

| Benchmark | Accuracy binary / INT8 | Speed, memory | Source files |
|---|---|---|---|
| ResNet-8, CIFAR-10 | fully binary 71.28 ± 0.81 / 86.97 (MLPerf Tiny INT8): 15.7 points; mixed (int8 stem + Bop + pool2, separate row) 76.68 ± 0.34: 10.3 points | fully binary: S3 vertical 10.36 vs 31.28 ms (3.0x; prepared 6.44, 4.9x; standard 39.19 = 0.80x, TFLite faster); ESP-DL 14.94 (vertical 1.44x); ESP32 compact 44.94 vs 120.14 (2.67x, Dec 15), ESP-DL 692.71; M33 74.49 vs 453 CMSIS-NN (6.1x, Nov); 24.3 vs 96.2 KB flash. S3 / Pico rows Nov 2026, seed 42 checked Dec 15 (within 3 %). Mixed: S3 vertical 9.69 (3.2x), ESP32 compact 48.61, M33 67.77 | `cnn_cifar_resnet8/README.md` December table, "The fully binary network", `results/studies/w1_dec15_check.json` |
| FOMO person detection | F1 30.17 ± 0.56 / 30.22 ± 0.71 (ESP-DL 30.11, FP32 30.34): 0 points | S3 vertical 49.45 vs 126.58 ms (2.56x), ESP-DL 60.35 (1.22x), standard 126.35 = tie; only binary fits the ESP32 (226.32 ms); 41.2 vs 237.1 KB | `fomo_voc_person/README.md` December table and its `results/` |
| MLP Fashion-MNIST (784-128-512-10) | 87.51 ± 0.18 / 89.97 ± 0.04 QAT (88.60 TFLite PTQ): 1.1-2.5 points | S3 flash 0.279 vs 11.43 ms (41x), RAM 0.273 vs 0.327 (1.20x; INT8 times of the QAT model as .tflite, exact on every chip; post-training model 11.45 / 0.375; ESP-DL 0.251, 1.09x faster than standard; dense vertical experiment 0.153); ESP32 3.41 vs 31.10 (9.1x); 27 vs 187 KB | `mlp_fashion/README.md` section 0 and its `results/` |
| MLP low-bit | INT2 / INT4 1-2 points above binary per byte; binary fastest corner | `mlp_fashion/results/lowbit/lowbit_study.json`, `lowbit_chip_s3_*.json` |
| HAR 1D (4 networks of Daghero) | INT8 ~9 points better (large) to 23 (smallest) | ESP32 1.8-2.4x, S3 vertical 1.9-4.6x fully binary (beats ESP-DL 1.7-4.9x), M33 3.3-7.9x; 1.07-1.37x fewer instructions than ultracompactBNN on GVSoC | `har_ultracompact/README.md` section 2 (ladder_table.py), `results/` |
| ECG MIT-BIH (AAMI, inter-patient) | tied within sd (sample sd 4-11 points), two operating points; clinically weak (S PPV 24-33 %) | S3 vertical 3.5-5.2x fully binary (ESP-DL 1.12-4.0x slower), ESP32 1.5-2.2x, M33 2.0-3.0x, Hazard3 39-153x (reference kernels) | `ecg_mitbih/README.md` (ladder) and its `results/` |
| Energy, PRELIMINARY: one 10-minute run per network and method, USB meter (whole mAh), seed 42, flash | ResNet-8 and HAR rows are mixed networks (int8 stem + pool2; int8 first layer), the rest fully binary; engine named per row; **Nov 14-15, against the TFLite Micro / ESP-NN of that month (before 1.6.0): to be measured again** | per inference vs TFLite Micro INT8: ResNet-8 S3 6.6x (7.2 vs 47.7 mJ), ESP32 13.3x (22.2 vs 296); ESP32 MLP 11.3x, HAR max int8 first 8.7x, ECG m 8.0x, FOMO 96 mJ (INT8 does not fit); S3 MLP 25.4x, HAR 1.83x, ECG 1.42x, FOMO 1.99x, ResNet-8 prepared 10.5x (4.5 mJ; 1.51x less than default); power about the same: the gain is the speed | `*/results/energy/energy_*.json`, each benchmark's `ENERGY.md` |
| Digits on an Arduino Uno | 94.5 % | 5.3 ms on a 16 MHz AVR, 3.4 KB flash | `mlp_digits` README |

Accuracy-cost table for the paper (one row per benchmark, from the files above): 0 (FOMO, ECG), 1.1-2.5 (MLP), 9-23 (HAR),
15.7 (ResNet-8 fully binary; 10.3 mixed, separate row). Rule: every table shows the fully binary network as the
baseline; mixed networks (int8 first layer and / or classifier) only in a labelled row (draft section 2.1).

### 3.2 Discussion: where binary pays and why it loses

| Claim | Source |
|---|---|
| Binary pays most without SIMD; on the S3 the standard engine ties or loses to INT8 and the vertical engine beats TFLite Micro (1.9-5.2x) and ESP-DL (1.1-4.9x) on every convolutional network (fully binary) | README "What we learned" 1; docs/en/results.md "How fast could INT8 be" |
| Capacity, not training: twin fits 92 % of train, binary 72 %; Bop +2.5, two-step +2.35, not additive; width > 2-bit activations | `training_gap/README.md`, `results/train_gap/*.json`, `results/small_gap/` |
| Size the network for binary: 16-32-128 +1.8 points at the same speed; narrow first MLP layer | `cnn_cifar_resnet8/results/sizing/`, `mlp_fashion/results/sizing/` |
| An 8-bit input deserves an int8 first layer (accuracy, and speed with SIMD): stem alone S3 1.79x, Hazard3 0.62x | `benchmarks/experiments/chip_kernels/` (int8_first_bench), cnn_cifar_resnet8 README |
| Per-layer cost: the int8 stem dominates on the Pico | `symbex_seeds_pico2_*_int8stem_pool2*.json` (per-layer fields) |

### 3.3 Limitations (written, not hidden)

- Fine-grained classification stays about 10 points behind INT8 (CIFAR-10, current recipe); HAR up to 23 on the smallest network.
- On the S3 the standard engine only ties TFLite Micro and ESP-DL beats it; SYMBEX wins there with the vertical engine, which needs more RAM (54-217 KB on ResNet-8). With the MLP in RAM, ESP-DL is 1.09x faster than the standard engine.
- Energy follows speed: on the ESP32 both models draw the same power (0.33-0.43 W); on the S3 the differences go both
  ways (TFLite more on ResNet-8 and ECG, less on the MLP). One run per case, meter read by eye: ranges from ±1 mAh, no
  seeds. The smallest S3 gain is ECG (1.42x, where the speed gain is 1.08x).
- Low-bit baselines are ours, not an official toolchain.
- ECG: inter-patient accuracy limited by the data (few patients per rare class); not a clinical result.
- Binary RNN probe (local, not in the repo): fragile to state flips; a "limits" paragraph at most.

## 4. Conclusiones / Conclusions

| Claim | Backed by |
|---|---|
| An open chain can deliver binary networks that are exact on commercial chips of three ISAs | every chip JSON (`exact` 100 %) |
| Binary pays most without SIMD (1.5-9.1x on whole networks, ESP32, current ESP-NN); M33 2.0-7.9x; on the S3 the standard engine ties or loses to INT8 on convolutional networks (41x on the MLP only because INT8 reads its weights from flash) and beating TFLite Micro and ESP-DL took the vertical engine (1.9-5.2x / 1.1-4.9x, fully binary) | section 3.1, 3.2 |
| The accuracy cost is the task's: 0 (detection, ECG), 1.1-2.5 (MLP), 10 (CIFAR-10), 9-23 (HAR, worst on the smallest network) | accuracy-cost table |
| Energy per inference lower than TFLite Micro INT8 on the same model and board in every case: ESP32 8.0-13.3x, S3 1.42-25.4x (ResNet-8 10.5x with the prepared engine; Nov 2026, against the earlier ESP-NN: to be measured again) | `results/energy/*.json` |
| Future work: energy again against the current kernels and on the Pico 2, the dense vertical engine into the library, keyword spotting (1D + energy), more chips | CLAUDE-level plan; not claims |

## 5. Referencias / References

Every work in section 1.1, with DOI or arXiv id, plus TensorFlow Lite Micro, ESP-NN, CMSIS-NN, ESP-DL, MLPerf Tiny,
the datasets (CIFAR-10, Fashion-MNIST, PASCAL VOC, UniMiB-SHAR, MIT-BIH) and the training-method papers. BibTeX file:
`docs/preprint/references.bib` (created Nov 11; entries marked `verify` still to check).

## Appendix: reproducibility

- Repository, one script per benchmark (`*_symbex.py`, `*_tflite.py`), `tools/chip_test.py`, Docker image for GVSoC.
- Every result JSON in `benchmarks/*/results/`; `tools/dev/docs_charts.py` draws the figures from them.

## Figures (from docs_charts.py, redrawn Dec 15 with the December 2026 numbers; back in the draft Dec 16 as Figures 2-5)

1. ResNet-8 accuracy vs latency Pareto (S3 and ESP32): `docs/assets/pareto_resnet8.svg` (draft Figure 2)
2. ~~MLP accuracy vs latency~~ dropped Dec 16: `pareto_mlp.svg` put the 784-256-128 integer networks next to SYMBEX
   networks of other shapes; the same-network table (784-128-512, mlp_fashion section 0) replaces it
3. Speed-up per benchmark and chip: `docs/assets/speedup.svg` (Figure 4); flash per model: `docs/assets/flash.svg` (Figure 5)
4. Accuracy cost per benchmark (points) against speed-up: `docs/assets/cost.svg` (Figure 3; done Nov 11; activity recognition
   left out: its SYMBEX chip times are in runs/, not results/); the chain diagram: mermaid in draft.md section 2.1
   (redraw for LaTeX)

## To do before prose

- [x] Merge master into `docs/structure` (ECG results, PR #35) and regenerate the charts.
- [ ] Read the PDFs of eBNN, ultracompactBNN, CBin-NN, Cerutti: fill the "vs INT8" and "exact" columns.
- [ ] Decide the title and the author list.
- [x] Energy: `tools/energy_loop.py`, ResNet-8 on the S3 and the ESP32, MLP / HAR / ECG / FOMO on the ESP32 (Nov 14-15).
- [x] Energy: the other benchmarks on the S3, and ResNet-8 prepared against default (Nov 15).
- [ ] Energy: the Pico 2.
