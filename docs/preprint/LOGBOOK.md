# Preprint logbook

Inconsistencies found while reading `draft.md`, so none is forgotten. Each one: what, where, source of truth, status.
Newest at the bottom of each list.

## Fixed

| # | Where | What was wrong | Fix | Commit |
|---|---|---|---|---|
| 1 | Authors | "Obed" | Obed Gonzales (draft and outline) | 2c970f6 |
| 2 | Abstract, intro, §2.2, conclusions, outline | "four instruction sets" / "five cores of four ISAs": LX6 and LX7 are one ISA (Xtensa; the LX7 adds PIE) | three commercial chips, four cores, three ISA families (Xtensa, Arm, RISC-V); the Uno's AVR apart, a fourth ISA, Digits only | 2c970f6 |
| 3 | Abstract, intro, §3.2, conclusions | ESP32 "5-13×" | 5-15× (ResNet-8 vertical compact 14.8×, PR #48) | 2c970f6 |
| 4 | §3.2, conclusions | Hazard3 inside "without SIMD 5-13×" | apart: 39-153× (ECG), ~98× ResNet-8, reference kernels only | 2c970f6 |
| 5 | §3.2 | M33 "2-3×" | 2-8× (ResNet-8 6.7, HAR 3.3-7.9, MLP 1.9-6.9, ECG 2.0-3.0) | 2c970f6 |
| 6 | §3.1 ResNet-8 table | no ESP32 vertical row; TFLite "chip equal 98.1 %" hid Hazard3 | row ESP32 vertical compact 48.6 ms (14.8×); 96 % on Hazard3, 100 images | 2c970f6 |
| 7 | §3.1 text | "on the ESP32 and the Pico 2 the standard engine stays the fastest" | measured: vertical wins on ESP32 (54.7 / 48.6 vs 62.5) and M33 (66.9 / 61.0 / 59.1 vs 67.8); standard wins on Hazard3 | 2c970f6 |
| 8 | §2.2 | ESP-DL "100 test inputs" | 200 (MLP) / 100 (ResNet-8), from the ESP-DL check's input files (N_IMG) | 2c970f6 |
| 9 | §3.2 | clipping "+1.7" alone | +1.7 in the training-gap study; no gain in the benchmark recipe (PR #47, 70.9 ± 1.0 vs 71.3 ± 0.8) | 2c970f6 |
| 10 | §3.1 HAR table | population std (ddof 0), the README moved to sample std (PR #43) | sample std from har_ultracompact/README.md | this commit |
| 11 | §3.1 HAR | names min / max-10 % ... while the README uses xs / s / m / l | both names given once | this commit |
| 12 | §3.1 HAR | int8 first layer "faster on every board" | about as fast as the fastest binary first layer (-1.8 % to +2.4 %; review: min on the M33 0.84 vs 0.82), slower on max on the ESP32 (14.07 vs 12.78) | this commit |
| 13 | §3.2 | M33 "2-8×" left out ECG l in flash (12.6×, 30.36 vs 383.44 ms: the flash effect, like the MLP's 28× on the S3) | named in the flash-effect sentence | this commit |
| 14 | Abstract, intro, conclusions | the M33 inside "with SIMD or DSP 1.0-2×" (it is 2-8×) | the 1.0-2.0× is the S3 standard engine only; M33 2-8× and S3 vertical 5.0-5.4× named apart | this commit |
| 15 | Abstract, §2.2, contributions | "five benchmarks" with six in the table | five tasks against INT8, plus Digits on the Uno | this commit |
| 16 | §3.2 clip | 71.3 ± 0.8 called validation: it is the TEST accuracy of the Oct 28 model (no validation recorded); PR #47's comment had the same mix | validation of the same recipe without clip: 71.17 ± 0.32 (symbex_seeds_pc_w1_base.json) against 70.93 ± 1.02 | this commit |
| 17 | §3.1 ResNet-8 | ESP-DL ResNet-8 latency missing (only the MLP's) | row 14.8 ms flash / 9.8 ms RAM (quick check, Nov 2) + the 1.43 / 1.53× and 1.06× sentence | this commit |
| 18 | §3.1 ECG | 12.6× M33 in flash cited but the table showed the RAM row | table cell: flash 30.36 / 383.44 (12.6×), RAM 3.0× beside it | this commit |
| 19 | §3.3 energy | prepared 1.51× vs a table default of 7.2 (7.2 / 4.5 = 1.60) | the 1.51 uses the Nov 15 default (6.86 mJ); 7.24 is the Nov 14 run; both named with dates | this commit |
| 20 | §3.1 low-bit | 89.3 − 87.6 = 1.7, text 1.6 | two decimals (89.26 − 87.64 = 1.62) | this commit |
| 21 | §3.1 cost table | Digits' 94.4 % (FP32) in the "INT8" column; FOMO "none" without caveat | column "Reference (INT8 unless noted)"; FOMO "none measured" + caveat, also abstract, intro, conclusions | this commit |
| 22 | Abstract, §2.2 | "exact on 100 % of its test inputs": the check uses validation inputs (PC up to 2,000, board 1,000) | "inputs checked (validation inputs)"; title "bit-exact" defined | this commit |
| 23 | §2.2 | QAT (MLP) and PTQ (rest) mixed without a reason; SIMD use of the INT8 side not stated | one paragraph: converter PTQ everywhere, MLP accuracy from QAT (the higher, so the cost is not understated); ESP-NN uses PIE, CMSIS-NN the M33 DSP (fashion_tflite.py builds TARGET_ARCH=cortex-m33, "DSP on") | this commit |
| 24 | §3.3 | RNN bullet with no result file in the repository | reduced to "no recurrent layers in the chain" | this commit |
| 25 | §3.1 HAR table | no flash for max-10 / max-5; "ms" only in the first cells | 2.9 / 20.5 and 5.6 / 41.8 KB (README sec. on flash, INT8 Pico 2 build); units in the headers | this commit |
| 26 | §1.1 | Larq quotes without a source | GitHub discussion #775 (CNugteren, Jul 5 2023), quotes checked word for word; bib nugteren2023lce775 | this commit |
| 27 | §3.2 | "9-16 points" for fine tasks (HAR reaches 23) | 9-23 | this commit |
| 28 | Conclusions | "four cores of three commercial chips and the Arduino's AVR" (the AVR is commercial too) | "four 32-bit cores of three chips and the 8-bit AVR of the Arduino Uno" | this commit |
| 29 | Every results table | no measurement date | a "Measured" line per table (result files' commit dates, renames followed: tools/dev/results_age.py, PR #98) + one sentence in §2.2 | this commit |
| 30 | §2.2 Baselines | "the S3 comparison uses the vertical engine": only ResNet-8 does (FOMO, HAR, ECG on the S3 = standard) | "the S3 comparison of ResNet-8 also uses…", the others named | this commit |
| 31 | §3.1 ResNet-8 | ESP-DL RAM missing, so "the vertical uses less RAM" could not be checked; the 63 KB was the flash run | ESP-DL 147 KB (docs/en/results.md); vertical default 87 KB with weights in RAM, 63 KB in flash | this commit |
| 32 | §3.1 ECG | 12.6× put on "68.6 KB does not fit the cache", but m (23.7 KB) does not fit 16 KB either and gains 3.0× | "mostly"; likely reason (NOT measured): largest INT8 layer of m 9.2 KB fits the cache, l's 18.4 / 36.9 KB do not; only l measured in RAM | this commit |
| 33 | Limitations, Not written yet | re-measurements promised in the date notes were in no list | both lists: one library version, Figures 2-4, abstract ranges; MLP two-model note in Limitations | this commit |
| 34 | Abstract | ~330 words (venues ask ≤ 250) | 248 words: cores list, MLP 28×, capacity clause and the chain's steps moved to the body | this commit |
| 35 | Title | "Bit-exact" defined in a parenthesis | parenthesis removed; definition in §2.1 | this commit |
| 36 | §3.1 ResNet-8, §3.2, Limitations | only the default vertical mode was compared with ESP-DL; "faster again at a larger RAM budget" was wrong for the int8 stem recipe (compact 7.07 ms with 138 KB beats ESP-DL in RAM, 9.8 ms with 147 KB) | compact / prepared rows in the table (6.8-8.6× vs TFLite) + an ESP-DL table (flash and RAM, RAM of each); ESP-DL energy stated as not measured | this commit |
| 37 | §3.1 ESP-DL table | 14.8 / 10.4 = 1.42, table said 1.43 (from 10.36) | latency 10.36 ms in that table |  this commit |
| 38 | §3.1 ESP-DL table | last column mixed SYMBEX in RAM (one cell) and SYMBEX in flash; RAM not like for like (ESP-DL 147 KB includes its weights) | "SYMBEX in flash against ESP-DL in RAM, which favors ESP-DL, except where noted"; working RAM vs RAM with weights said | this commit |
| 39 | Abstract, intro, conclusions | vertical 5.0-5.4× only (default mode); compact / prepared reach 8.6× | "5.0-8.6×, depending on its RAM"; conclusions: beats ESP-DL in every mode in flash, compact / prepared vs ESP-DL in RAM | this commit |
| 40 | Abstract | 1.0-2.0× without "on convolutional networks" (MLP 27.8×); "(section 2.2)" cited in the abstract | both fixed; 247 words | this commit |
| 41 | Intro, §2.1 | "image by image" (also 1D signals) | "input by input" | this commit |
| 42 | §3.1 ECG, Not written yet | "the flash effect of the MLP"; blank line; "is under 250 words" read as done | "the same flash effect as the MLP's"; list joined; "keep within 250 words" | this commit |
| 43 | Abstract | "bit-" / "sliced" split across lines (Markdown renders "bit- sliced") | rewrapped without breaking at hyphens; no line in the draft ends in "-"; 247 words (hyphenated words and ranges as one) | this commit |
| 44 | §3.1 before the ESP-DL table, §3.2 | "against ESP-DL in flash and against ESP-DL in RAM, which favors ESP-DL" ambiguous; §3.2 sentence with four asides | "compared with ESP-DL in flash and with ESP-DL in RAM (the latter favors ESP-DL)"; §3.2 split into three sentences | this commit |
| 45 | §3.1 ResNet-8 table, RAM row | int8 stem column said 15 KB on every board; the JSONs (symbex_seeds_*.json, ram_kb) give 79.0 KB on the ESP32 and 79.9 KB on the M33 (lut16 table), 15.2 / 15.5 KB on the S3 / Hazard3 | per-board RAM in both columns; README's "62.5 ms, 79 KB" was right | this commit |
| 46 | §3.1 ResNet-8 table (Open A) | columns from three library versions (Oct 28, Nov 3, Nov 6) | December 2026 table, one library version per side (lib_symbex; esp-tflite-micro 1.4.4 / ESP-NN 1.6.0; ESP-DL 3.3); fully binary moved to a history paragraph; Pico 2 rows dated November | this commit |
| 47 | §3.1 MLP (Open B) | 0.420 ms standard; dense vertical missing | December: standard 0.279 ms (41×), RAM 0.273 (1.37×); dense vertical 0.153 ms named as an experiment outside lib_symbex | this commit |
| 48 | §3.1 HAR / ECG, future work (Open C) | S3 rows on the standard engine; 1D vertical listed as future work | S3 rows = vertical 1D engine (HAR 2.0-4.7×, ECG 3.6-5.3×); dropped from future work | this commit |
| 49 | Abstract, intro, §3.2, conclusions (Open F) | 5-15× / 2-8× / 1.0-2.0× / 5.0-8.6× from the pre-1.6.0 ESP-NN | ESP32 1.5-9.1×, M33 2.0-7.9×, S3 standard = tie, vertical 2.0-5.3× vs TFLite and 1.1-5.1× vs ESP-DL; ESP-NN 1.6.0 change explained in §3.2 | this commit |
| 50 | §3.1 FOMO (Open J; also the INT8 budget caveat) | no vertical FOMO; INT8 trained with a smaller budget, thresholds on an earlier split | vertical 49.45 ms (2.56×, ESP-DL 1.22×); December retraining with one recipe and the current split, caveat removed from abstract / §2.2 / §3.3 | this commit |
| 51 | §3.1 MLP ESP32 (Open K) | 3.55 ms vs 2.33 ms in the energy loop | re-measured December: 3.41 ms (9.1×) | this commit |
| 52 | All tables (Open L) | dates = commit dates, no library commit | December results carry the library versions (README tables read from the JSONs by ladder_table.py); §3 names them once | this commit |
| 53 | §3.1 ECG | ± population sd | sample sd (n − 1): 5.7 / 7.5, 4.0 / 5.6, 6.7 / 10.7; limitations "reach 11 points" | this commit |
| 54 | §3.1 energy, conclusions | November energy ratios presented as current | dated note: measured against the earlier ESP-NN, ratios expected to shrink (an expectation), to be measured again | this commit |
| 55 | §3.1 ResNet-8, all tables, §3.3 (Open D, E, P) | mixed rows (int8 first layer and / or classifier) mixed in with fully binary ones; energy rows did not name the variant; S3 HAR / ECG ranges took the int8-first-layer variant when faster | fully binary and mixed defined in §2; the fully binary network is the baseline of every table, the mixed one a separate, labelled row; energy rows name engine and variant (ResNet-8 and HAR max mixed, MLP / ECG m / FOMO fully binary, standard engine); S3 ranges fully binary only: HAR 1.9-4.6×, ECG 3.5-5.2× (ESP-DL 1.7-4.9× / 1.12-4.0× slower) | this commit |
| 56 | §3.1 ResNet-8 fully binary | November numbers only; no vertical engines on the ESP32 | Dec 15 check: S3 seed 42 within 3 % of November (no re-measurement); ESP32 3 seeds, exact: vertical 50.47 ms, compact 44.94 ms (2.67×), standard 63.25 ms (results/esp32/*_w1_vertical*_dec15.json, results/studies/w1_dec15_check.json) | this commit |
| 57 | §3.3 energy (Open N, presentation) | November energy shown like a result | labelled "preliminary measurements": measured, data shown, incomplete for lack of a proper meter (USB meter read by eye, one run per network); the re-measurement stays open (N) | this commit |
| 58 | Figures (Open O) | speed-up / flash / cost / ResNet-8 Pareto charts plotted October numbers | redrawn by docs_charts.py from the December JSONs; ResNet-8 Pareto shows fully binary and mixed points | this commit |
| 59 | Figures, README, methodology (Open Q) | the MLP accuracy-latency chart (pareto_mlp) put the 784-256-128 integer networks next to SYMBEX networks of other shapes, with October latencies (checked Dec 16 on the S3, seed 42, ESP-NN 1.6.0, exact: flash unchanged, RAM 0.556 -> 0.22 ms, results/s3/lowbit_esp_nn_s3_*_dec16.json) | chart removed (Edén, Dec 16) from README en / es and methodology en / es; methodology shows the same-network table (784-128-512, December); README paragraph updated to December | this commit |
| 60 | §3.1 MLP (Open M) | INT8 accuracy from the QAT model, latency from the PTQ model | QAT model exported to .tflite (same integers), 3 seeds, exact on S3 / ESP32 / M33: S3 11.43 / 0.327 ms, ESP32 31.10, M33 31.36 / 2.90; ratios use it (S3 RAM 1.37× -> 1.20×); PTQ re-measured Dec 16 on the S3 (same as Dec 9) | d477622 + this commit |
| 61 | Intro | ranges 2.0-5.3× / 1.1-5.1× (default and mixed) and "10 points on CIFAR-10" disagreed with the abstract; "only ties" on the S3 (ResNet-8 standard is 0.80×) | fully binary 1.9-5.2× / 1.1-4.9×; "16 points (10 with an int8 first layer and classifier)"; "ties or loses" | this commit |
| 62 | §2.2, §3.3 | MLP INT8 accuracy and latency "from two models" (outdated by #60) | one model: the QAT network written to .tflite; the §3.3 bullet removed | this commit |
| 63 | Intro, §3.1 MLP, §3.2, §4 | dense vertical "an experiment, not yet in the library", 0.153 ms; in future work | in lib_symbex (symbex_dense_vertical, 960d27e); December 16, 3 seeds, exact: S3 0.157 ms flash and RAM (1.60× ESP-DL RAM, 2.1× TFLite RAM); ESP32 / M33 / Hazard3 flash 1.23 / 1.34 / 1.28×, RAM 1.03-1.06× (chip_kernels/results/dense_vertical_whole_fashion/); dropped from future work | this commit |
| 64 | Abstract | ~268 words (limit 250, to confirm with the venue) | 247 words: shorter sentences, same numbers | this commit |
| 65 | §3.2 | engine choice shown only for the S3 (and ResNet-8 off it) | "Which engine on which chip": vertical / standard for ResNet-8, MLP, HAR, ECG on S3, ESP32, M33, Hazard3 (PR #232, 252 new 1D runs, exact) | this commit |
| 66 | §3.2 table, vertical.md (EN / ES) | ResNet-8 S3 vertical vs standard 5.36× (November prepared 6.03 ms) | 5.38× (December prepared 6.01 ms, the §3.1 table) | this commit |
| 67 | §2.1, §3.1, §3.2 | Figures 1-5 had captions but no mention in the text (the November text named Figures 2 and 4; the December rewrite dropped them) | one sentence per figure where it is discussed | this commit |
| 68 | §3.1 Figure 3, §3.2 Figures 4-5, docs/assets | activity recognition left out of the charts ("its SYMBEX chip times are not yet in a results file") | drawn: largest network `max`, 3 seeds, S3 vertical 1.69 vs 7.02 ms (4.16×), ESP32 standard 8.45 vs 18.4 ms (2.17×), cost +9.11 points, flash 5.6 vs 42.5 KB (`tools/dev/docs_charts.py`) | this commit |

## Open

| # | Where | What | Needs |
|---|---|---|---|
| G | §2.2, §3.1 Digits | Uno: TFLite Micro needs 32 bits (official docs), but AIfES (Fraunhofer) documents an INT8 (Q7) dense path on the Uno; emlearn runs float MLPs on AVR. Text reworded (this commit) | measure Digits SYMBEX vs AIfES Q7 on the Uno (same 64-256-10 net) before any claim |
| H | §3.1 Digits | the Uno runs one benchmark only; it was the first target chip | ESTIMATE (to verify): HAR min (0.7 KB weights) and ECG s (1.3 KB) may fit 32 KB flash / 2 KB RAM; MLP Fashion does not (4.6 KB RAM) |
| N | §3.1 energy, conclusions | energy measured Nov 14-15 against the pre-1.6.0 ESP-NN | measure again (same meter, one run per network) against the December kernels |

## Verified against the source (no change)

- ResNet-8 latencies, flash and accuracy (3.1); S3 vertical 9.70 / 7.07 / 6.02; FOMO 5.7×; ECG int8-first 67.9 / 65.4 / 68.8;
  76.1 % (int8 stem + Bop, 76.08); powers ESP32 0.33-0.46 W, S3 0.69-0.99 W.
- HAR speed table (flash, ±1 bytes column) and the 9 / 23 point gaps: equal to har_ultracompact/README.md.
- ECG table (accuracy, S sensitivity 74-85 vs 53-63 %, latency on 4 cores, sizes): equal to ecg_mitbih/README.md.
- Low-bit study (MLP 784-256-128-10): 87.64 / 89.95 / 90.04 %, 28.7 / 114.6 / 229.2 KB, 10.3 / 13.4 ms flash,
  0.556 / 0.525 ms RAM: equal to mlp_fashion/README.md.
