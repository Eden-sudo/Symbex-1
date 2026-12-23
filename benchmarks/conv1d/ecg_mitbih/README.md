# ecg_mitbih — binary 1D convolutions for heartbeat classification

Arrhythmia detection on the **MIT-BIH Arrhythmia Database** (PhysioNet), the standard ECG benchmark: every heartbeat
of the MLII lead is classified into the four AAMI classes **N** (normal), **S** (supraventricular ectopic), **V**
(ventricular ectopic) and **F** (fusion), with the **inter-patient split** of de Chazal et al. (2004): the network
never sees a test patient while training. SYMBEX's fully binary 1D networks (`symbex_bool1d`) are compared with
**TensorFlow Lite Micro INT8** of the same architectures, trained with the same recipe, on four cores: ESP32,
ESP32-S3 and both cores of the Raspberry Pi Pico 2.

## Results in short

- **Accuracy: binary and INT8 are tied.** Balanced accuracy on the test patients (DS2, 3 seeds): small network
  67.0 ± 5.7 % (binary) vs 70.9 ± 7.5 % (INT8), medium 71.2 ± 4.0 vs 71.9 ± 5.6, large **75.0 ± 6.7 vs 72.4 ± 10.7**.
  Every gap is inside one standard deviation. The binary networks find more **S** beats (74-85 % vs 53-63 %), the INT8
  ones more N and V beats.
- **The limit is the data, not the network.** The rare classes rest on very few patients: 75 % of the test S beats
  come from one record (232), and F is learned from one patient (208) and tested on another (213). Bigger networks
  and one detector per class do not help (section 5), and INT8 meets the same wall. Every inter-patient MIT-BIH study
  faces it; what would help is a patient-adaptive input or more patients (future work).
- **Faster on every board** (weights in flash, 3 seeds): **3.6-5.3×** on the ESP32-S3 (vertical engine; it also beats
  ESP-DL), **1.5-2.2×** on the ESP32 against ESP-NN 1.6.0, **2.0-3.0×** on the Pico 2's Cortex-M33 against CMSIS-NN
  (3.0× for the large network with both models in RAM). On the Pico 2's Hazard3 core, where TFLite Micro only has its reference kernels, 39-153×.
- **Much smaller:** 1.3-10.1 KB of weights and thresholds (TFLite model 11.4-68.6 KB), 3.8-10.5 KB of RAM in total
  with the standard engine (TFLite arena alone 8.7-45.9 KB on the ESP32s; the S3's vertical engine needs 14.7-28.8 KB; on
  the M33 SYMBEX adds its 64 KB bit-count table).
- **Exact:** on every board, every seed and every network, 1,000 beats per run, the chip gives 100 % the classes of
  the integer simulation.
- **Rhythm features help both methods.** Three constant input channels with the RR intervals (the time between
  beats, what a cardiologist reads first) add 2-5 points to both, chosen by cross-validation inside the
  training patients.
- **Two operating points.** The default recipe catches more arrhythmic beats but raises many false alarms (PPV of S
  24-33 %). A second recipe chosen by cross-validation (softer class weights, checkpoint on macro F1) cuts the false
  S alarms of the binary networks by 40-60 %: test accuracy 85-91 %, macro F1 52-57 % (binary) vs 51-60 % (INT8), at the cost of fewer S beats found.
  Both are shown (section 3b): the scores swing with very few patients (75 % of the test S beats come from one).

## 1. The task

| | |
|---|---|
| Data | MIT-BIH Arrhythmia Database (Moody & Mark 2001), 48 records, lead MLII, 360 Hz averaged to 180 Hz |
| Beats | one window per annotated beat: 256 samples (1.42 s) around the R peak, median removed, int8 (4 mV full scale) |
| Classes | AAMI EC57: N, S, V, F; class Q and the 4 paced records (102, 104, 107, 217) dropped |
| Split | inter-patient (de Chazal 2004): DS1 (22 records) trains, **DS2 (22 records) is the test set** |
| Validation | 5 DS1 records (`ecg_data.py`); for choosing the recipe, 4 patient-wise folds inside DS1 |
| Rhythm (RR) | 3 constant int8 input channels: RR before / local mean, RR after / local mean, local mean (10 beats) |
| Metric | **balanced accuracy** (mean of the four sensitivities): N is 89 % of the test beats, plain accuracy hides S and F; **macro F1** (sensitivity and false alarms together) for the second operating point |

| Split | N | S | V | F |
|---|---|---|---|---|
| train (17 DS1 records) | 35,019 | 664 | 2,644 | 399 |
| validation (5 DS1 records) | 10,813 | 280 | 1,142 | 15 |
| test (DS2) | 44,224 | 1,837 | 3,219 | 388 |

The networks (`ecg_data.ARCHS`): three binary convolutions of width 9 and two max pools, then one dense layer to the
4 classes. The same layers in both methods.

| Network | Layers (channels) |
|---|---|
| s | conv 8, conv 16, pool 4, conv 16, pool 4 |
| m | conv 16, conv 32, pool 4, conv 32, pool 4 |
| l | conv 32, conv 64, pool 4, conv 64, pool 4 |

The recipe, the same for SYMBEX (`ecg_train.py`, PyTorch) and INT8 (`ecg_tflite.py`, Keras, then full-integer
post-training quantization): Adam, learning rate 5e-3 with cosine decay, 100 epochs, batches of 128, cross-entropy
weighted by the inverse class frequency, checkpoint at the best validation balanced accuracy, seeds 42, 43, 44.

## 2. Choosing the recipe: patient-wise cross-validation

**Question.** Do augmentation or rhythm features help, and do they help both methods alike?

**What.** One validation split of 5 patients is noisy (it holds only 15 F beats), so the recipe was chosen with
4-fold patient-wise cross-validation inside DS1 (`--cv`, seed 42, whole records per fold, the test patients never
in a fold). Metric: the mean of the four folds' balanced accuracy. Three recipes: base, `--augment` (random
amplitude, baseline wander, noise and shift, a new draw every epoch) and `--rr`.

**Result** (mean of the fold balanced accuracies, %, seed 42: a ranking):

| Network | binary base | binary augment | **binary RR** | INT8 base | INT8 augment | **INT8 RR** |
|---|---|---|---|---|---|---|
| s | 58.4 | 55.6 | **60.7** | 55.8 | 59.3 | 58.1 |
| m | 60.7 | 58.3 | **63.5** | 56.4 | 58.7 | **61.5** |
| l | 61.1 | 58.1 | 63.3 | 57.2 | **60.8** | 60.5 |

Binary augment + RR: 61.0 / 60.9 / 61.8 (s / m / l), below RR alone.

**Answer.** RR helps both methods (+2-5 points). Augmentation helps INT8 (+2-4) but hurts binary (-2 to -3): the
binary networks are small and augmentation makes the task harder, not the data larger. The rule is the same recipe
for both, so the comparison uses **RR without augmentation**, the best binary recipe and the best INT8 recipe for m.
On s and l INT8 would gain 1.2 and 0.3 points with augmentation instead of RR (seed 42 only), less than the seed spread of the test.

## 3. Accuracy on the test patients

Balanced accuracy on DS2, RR recipe, 3 seeds (mean ± standard deviation); accuracy and sensitivities are means.

| Network | Method | **Test balanced %** | Accuracy % | N | S | V | F |
|---|---|---|---|---|---|---|---|
| s | SYMBEX binary | 67.0 ± 5.7 | 71.1 | 70.7 | 74.2 | 78.4 | 44.6 |
| s | TFLite INT8 | 70.9 ± 7.5 | 82.2 | 82.7 | 60.2 | 91.5 | 49.2 |
| m | SYMBEX binary | 71.2 ± 4.0 | 76.3 | 75.8 | 84.8 | 81.8 | 42.4 |
| m | TFLite INT8 | 71.9 ± 5.6 | 84.0 | 85.0 | 53.2 | 90.7 | 58.9 |
| l | SYMBEX binary | **75.0 ± 6.7** | 81.0 | 80.9 | 83.9 | 84.1 | 51.0 |
| l | TFLite INT8 | 72.4 ± 10.7 | 80.8 | 81.2 | 63.3 | 88.8 | 56.4 |

SYMBEX with an int8 first layer (`--first int8`, the option `symbex_bool1d` offers): 67.9 ± 8.9 / 65.4 ± 4.2 /
68.8 ± 4.8 %. Here it does not pay.

- **Tied within the spread.** No gap is larger than one standard deviation. The large binary network has the best
  mean.
- **Different errors.** The binary networks catch more supraventricular beats (S, the hardest class across patients);
  INT8 keeps more normal beats right (higher plain accuracy) and more V beats.
- **Validation does not predict the test.** Validation balanced accuracy (binary / INT8): s 61.4 / 51.4, m 58.2 /
  51.6, l 53.9 / 50.2; on the test the order is different. Inter-patient ECG varies a lot from patient to patient, F
  has only 15 validation beats, and the standard deviations of 4-11 points say the same.
- **The test set was scored three times**, once per recipe (the third in section 3b): first the base recipe (binary s / m / l 56.6 ± 4.9, 59.8 ±
  7.0, 60.9 ± 2.6 %; INT8 61.7 ± 15.3, 58.5 ± 7.5, 59.8 ± 9.4 %), then, after the cross-validation chose RR, this
  final one. The choice of RR was made only on the folds inside DS1; the base numbers are kept for the record.

## 3b. A second operating point: fewer false alarms

**Question.** The default recipe finds most S beats but most of its S alarms are wrong (S PPV 24-33 %, F 2-5 %). Can
a recipe with fewer false alarms be chosen without looking at the test?

**What.** Two new options in both scripts: `--weight-power p` (class weights = inverse frequency ** p, mean 1) and
`--select f1` (checkpoint at the best validation macro F1). Four recipes in the same 4-fold cross-validation (seed 42),
the criterion fixed before: the best mean fold macro F1 over the 3 networks × 2 methods.

| Recipe | default (p 1, balanced) | p 1, F1 | **p 0.5, F1** | p 0, F1 |
|---|---|---|---|---|
| mean fold macro F1 % | 47.7 | 52.2 | **53.5** | 52.9 |

**Result** on the test patients (the third and last scoring of DS2), recipe p 0.5 + F1, 3 seeds; next to it the
macro F1 of the default recipe (section 3). Sensitivity / PPV of S are means:

| Network | Method | **Macro F1 %** | (default recipe) | Balanced % | Accuracy % | S sens. | S PPV |
|---|---|---|---|---|---|---|---|
| s | SYMBEX binary | 52.2 ± 3.5 | 47.5 ± 2.7 | 64.3 ± 6.3 | 84.8 | 60.6 | 30.4 |
| s | TFLite INT8 | 55.8 ± 6.8 | 58.1 ± 6.2 | 60.3 ± 10.5 | 92.3 | 23.5 | 50.1 |
| m | SYMBEX binary | 57.4 ± 3.9 | 51.1 ± 0.7 | 62.5 ± 4.8 | 90.5 | 49.1 | 35.2 |
| m | TFLite INT8 | 59.5 ± 3.9 | 57.2 ± 4.7 | 65.8 ± 8.5 | 89.6 | 54.1 | 52.4 |
| l | SYMBEX binary | 56.3 ± 8.8 | 54.7 ± 1.6 | 60.1 ± 9.8 | 90.7 | 43.2 | 39.9 |
| l | TFLite INT8 | 50.8 ± 5.1 | 53.7 ± 10.7 | 51.2 ± 2.4 | 91.5 | 18.6 | 40.2 |

Exact as before: the 9 binary networks give 100 % in C on the PC (HAL row functions and `-mpopcnt`); the integer
simulation equals PyTorch on 99.99-100 % of the test beats.

**Why the scores swing.** The test classes rest on very few patients. Of the 1,837 S beats of DS2, 1,382 (75 %) come
from record 232; F is learned almost only from record 208 (372 of 399 training beats) and tested almost only on 213
(362 of 388). A recipe that moves how one patient is read moves the whole S column. The class weights do not teach
the network anything new: they choose a point on the same trade-off between beats found and false alarms.

**Answer.** Yes for the binary networks: +1.6 to +6.3 points of macro F1, accuracy up to 85-91 %, half the false
S alarms (mean over the 3 seeds, from the confusion matrices: 4,243 -> 1,562 on m), but fewer S beats found (43-61 % instead of 74-85 %). INT8 gains on m and loses on s and l. The two
methods stay tied within the spread. Which point is right depends on the use (screening wants sensitivity, a
wearable alarm wants few false alarms), so both are kept.

## 4. Speed and memory on the boards

**Question.** Does the binary network run faster than INT8 of the same shape on real microcontrollers, and does it
stay exact?

**What.** Each seed's binary network exported with `ecg_export.py` (CDT 1D exporter) and run with `tools/chip_test.py`
(1,000 validation beats, drawn with numpy seed 0); the TFLite model of the same seed run with `ecg_tflite.py --board`
(TFLite Micro, the firmware of har_ultracompact: ESP-NN on the ESP32 / S3, CMSIS-NN on the M33, reference kernels on
Hazard3) on the same beats. Weights in flash, median latency per beat, 3 seeds.

**Result: every rung of the precision ladder (December 2026).** Read from the result JSONs by
`../har_ultracompact/ladder_table.py --bench ecg` (never typed): median ms per beat, mean ± sample std over 3 seeds,
the RR networks (the main ones). Weights in flash on every board, then the RAM variant of the main comparison (TFLite
INT8 and SYMBEX); INT4 / INT2 are not run in RAM (the board unpacks them to int8: the INT8 time). Columns as in
har_ultracompact: **TFLite INT8** with ESP-NN 1.6.0 (ESP32 / S3), CMSIS-NN (M33) or reference kernels (Hazard3);
**ESP-DL** Espressif's library; **QAT INT8 / INT4 / INT2** `tools/lowbit` on ESP-NN (seed 42: a ranking); **SYMBEX
bits** all binary; **int8 first** SYMBEX with an int8 first layer; **vertical** the S3's vertical 1D engine.

#### ESP32, weights in flash (median ms)

| Network | FP32 | TFLite INT8 | ESP-DL | QAT INT8 (s42) | QAT INT4 (s42) | QAT INT2 (s42) | SYMBEX bits | ±1 bytes | int8 first | best SYMBEX vs TFLite INT8 |
|---|---|---|---|---|---|---|---|---|---|---|
| s | 77.087 ± 0.000 | 4.632 ± 0.000 | 26.667 ± 0.041 | 3.983 | 4.128 | 4.447 | 3.138 ± 0.002 | - | 3.136 ± 0.002 | **1.48×** |
| m | 331.047 ± 0.002 | 12.224 ± 0.001 | 86.418 ± 0.053 | 11.200 | 11.656 | 12.903 | 7.905 ± 0.001 | - | 7.899 ± 0.004 | **1.55×** |
| l | 3982.353 ± 0.002 | 53.029 ± 0.000 | 402.171 ± 1.522 | 55.279 | 45.187 | 46.986 | 23.825 ± 0.005 | - | 23.813 ± 0.008 | **2.23×** |

#### ESP32-S3, weights in flash (median ms)

| Network | FP32 | TFLite INT8 | ESP-DL | QAT INT8 (s42) | QAT INT4 (s42) | QAT INT2 (s42) | SYMBEX bits | ±1 bytes | int8 first | vertical bits | vertical int8 first | best SYMBEX vs TFLite INT8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s | 64.927 ± 0.000 | 3.092 ± 0.001 | 3.517 ± 0.005 | 2.902 | 3.062 | 3.092 | 1.684 ± 0.003 | - | 1.673 ± 0.002 | 0.876 ± 0.022 | 0.850 ± 0.008 | **3.64×** |
| m | 247.538 ± 0.000 | 6.780 ± 0.000 | 1.810 ± 0.003 | 6.555 | 7.089 | 7.318 | 4.063 ± 0.001 | - | 4.039 ± 0.004 | 1.620 ± 0.036 | 1.631 ± 0.024 | **4.19×** |
| l | 1790.893 ± 0.001 | 21.449 ± 0.001 | 7.814 ± 0.002 | 88.479 | 18.521 | 19.801 | 10.417 ± 0.003 | - | 10.356 ± 0.007 | 4.092 ± 0.015 | 4.071 ± 0.013 | **5.27×** |

#### Pico 2 M33, weights in flash (median ms)

| Network | FP32 | TFLite INT8 | SYMBEX bits | ±1 bytes | int8 first | best SYMBEX vs TFLite INT8 |
|---|---|---|---|---|---|---|
| s | 70.304 ± 0.001 | 11.658 ± 0.001 | 5.706 ± 0.011 | - | - | **2.04×** |
| m | 593.760 ± 0.007 | 35.104 ± 0.002 | 11.739 ± 0.005 | - | - | **2.99×** |
| l | 3206.569 ± 0.016 | 383.435 ± 0.008 | 30.356 ± 0.018 | - | - | **12.63×** |

#### Pico 2 Hazard3, weights in flash (median ms)

| Network | FP32 | TFLite INT8 | SYMBEX bits | ±1 bytes | int8 first | best SYMBEX vs TFLite INT8 |
|---|---|---|---|---|---|---|
| s | 289.156 ± 9.314 | 225.482 ± 0.016 | 5.745 ± 0.012 | - | - | **39.25×** |
| m | 1472.447 ± 35.737 | 799.946 ± 0.013 | 10.548 ± 0.014 | - | - | **75.84×** |
| l | 7187.396 ± 28.873 | 3554.520 ± 0.054 | 23.254 ± 0.019 | - | - | **152.86×** |

#### ESP32, weights in ram (median ms)

| Network | TFLite INT8 | SYMBEX bits | ±1 bytes | int8 first | best SYMBEX vs TFLite INT8 |
|---|---|---|---|---|---|
| s | 4.111 ± 0.000 | 2.995 ± 0.002 | - | 2.992 ± 0.002 | **1.37×** |
| m | 10.938 ± 0.000 | 6.939 ± 0.001 | - | 6.929 ± 0.004 | **1.58×** |
| l | 36.489 ± 0.000 | 19.169 ± 0.005 | - | 19.143 ± 0.009 | **1.91×** |

#### ESP32-S3, weights in ram (median ms)

| Network | TFLite INT8 | SYMBEX bits | ±1 bytes | int8 first | best SYMBEX vs TFLite INT8 |
|---|---|---|---|---|---|
| s | 3.087 ± 0.000 | 1.684 ± 0.003 | - | 1.673 ± 0.002 | **1.85×** |
| m | 6.776 ± 0.001 | 4.063 ± 0.001 | - | 4.039 ± 0.004 | **1.68×** |
| l | 16.248 ± 0.000 | 10.417 ± 0.003 | - | 10.356 ± 0.007 | **1.57×** |

The QAT INT8 `l` network on the S3 (88.5 ms) is an outlier of the flash copy path, to be measured again with the
chunked copy fix (future work). Against the older ESP-NN of November, TFLite INT8 on the classic ESP32 was 7-8× slower
(`m`: 94.48 → 12.22 ms), so SYMBEX's lead there drops from 6.0-13.4× to **1.5-2.2×**; on the S3 the vertical engine
raises it from 1.04-1.59× to **3.6-5.3×**, and it beats ESP-DL on every network (`m`: 1.62 vs 1.81 ms).

On the M33 with weights in flash the large network gives 30.36 vs 383.44 ms (12.6×): the 68.6 KB TFLite model does
not fit the Pico 2's 16 KB flash cache, so the fair number is the RAM one (29.60 vs 89.52 ms, 3.0×). Hazard3 only has
TFLite's reference kernels (no optimized RISC-V kernels for it): a measurement of what runs today, not of the best
INT8 can do.

Memory (KB, December 2026, seed 42, weights in flash; SYMBEX RAM = buffers + input + stack; TFLite RAM = its arena, with
ESP-NN 1.6.0, which needs more on the ESP32 than the older one did: 7.3 / 13.3 / 25.3 KB in November):

| Network | SYMBEX weights + thresholds | TFLite model | SYMBEX RAM, S3 vertical / S3 standard | SYMBEX RAM, ESP32 / Hazard3 | TFLite arena, S3 / ESP32 |
|---|---|---|---|---|---|
| s | 1.3 | 11.4 | 14.7 / 4.3 | 6.8 / 3.8 | 8.7 / 23.2 |
| m | 3.6 | 23.7 | 19.4 / 4.9 | 8.1 / 4.4 | 18.0 / 29.3 |
| l | 10.1 | 68.6 | 28.8 / 6.1 | 10.5 / 5.7 | 45.9 / 41.2 |

The S3's vertical engine trades RAM for speed: on s and m it uses more than TFLite, on l less.

On the M33 SYMBEX adds its 64 KB bit-count table (lut16) in RAM: 69-71 KB in total.

**Exactness.** Every SYMBEX run: 100 % equal to the integer simulation, beat by beat, on all 4 cores, 3 seeds, 3
networks, plus the M33 RAM variant of l (39 runs). On the PC the compiled C gives 100 % with the HAL row functions and with `-mpopcnt`. The integer
simulation gives the class of PyTorch for 100 % of the test beats, except m seed 44 (99.4 %) and l seed 44
(99.99 %). TFLite Micro gives the class of the PC interpreter for 100 % of the beats, except l seed 44 (99.9 %).

**The cost of the rhythm channels.** Four input channels instead of one: m goes from 5.56 to 6.06 ms on the S3, 9.43
to 11.69 on the ESP32, 9.88 to 11.74 on the M33, 7.72 to 10.55 on Hazard3.

**Answer.** Yes, on every board, and exact. With ESP-NN 1.6.0 the largest gain is on the ESP32-S3, where the vertical
engine counts many output positions per PIE register (3.6-5.3×); on the classic ESP32 it is 1.5-2.2× and grows with
the network. SYMBEX also takes much less memory: 6.6-8.6× less flash and, with the
standard engine on the ESP32s, 2.0-7.6× less RAM.

## 5. Experiment: one detector per class

**Question.** Binary networks are cheap. Is it better to split the task into one small binary detector per class (N,
S, V, F: "this class or not"), each free to specialize (S lives in the rhythm, V in the beat shape), than to train one
4-class network of about the same cost?

**What.** `ecg_detectors.py`: four detectors of size s (together about the cost of one m, ESTIMATE from the weight
count) and four of size m (about one l), recipe p 0.5 + F1 with RR, trained side by side with ONE checkpoint for the
four (the same freedom of choice as one network); the class is the detector with the largest margin, no thresholds
tuned. Cross-validation inside DS1 only, 3 seeds; the test set was not used.

**Result** (mean fold macro F1 %, 3 seeds; pooled out-of-fold sensitivities):

| Model | Macro F1 % | S sens. | F sens. |
|---|---|---|---|
| one m network | 52.8 ± 1.0 | 29.6 | 5.9 |
| **4 detectors s** (≈ m) | 53.2 ± 2.4 | 29.0 | 23.0 |
| one l network | 52.2 ± 1.5 | 33.1 | 3.6 |
| 4 detectors m (≈ l) | 51.4 ± 0.9 | 30.7 | 14.3 |
| one s network | 52.4 ± 1.3 | 31.1 | 10.7 |

**Answer.** No. Four detectors s tie with one m network (+0.4, inside the spread) and four detectors m lose to one l
(-0.9). S does not move: the limit is the patients, not the way the task is split. Only F improves, and F rests on
one training patient. The single network stays.

## Future work

- More seeds or a k-fold test protocol: with 3 seeds and inter-patient variance, accuracy differences of 1-4 points
  cannot be called.
- A fresh test set never used here (INCART, or SVDB resampled from 128 Hz): DS2 has now been scored three times.
- Scores per test patient, and inputs that adapt to the patient (the beat minus a running template of that patient).
- N / S / V without F, which is one training patient against one test patient.
- The INT8 side with augmentation (its best recipe on s and l in the cross-validation), shown next to this one.
- The vertical engine (`symbex_bool_vertical`) for 1D, and a PIE first-layer kernel for 4-channel inputs on the S3.
- Energy per beat on the other boards (classic ESP32 done: [ENERGY.md](ENERGY.md), 5.0 vs 40.1 mJ, 8.0×, measured in November against TFLite with the older esp-nn: 94 ms per beat then, 12.2 ms now, so the ratio is out of date).

## Reproduce

From `benchmarks/conv1d/ecg_mitbih/`, with `benchmarks/env_bench` (the 48 records `.hea / .dat / .atr` in
`benchmarks/data/mitbih/`; TensorFlow needs the `nvidia/cusolver/lib` folder of env_bench in `LD_LIBRARY_PATH`):

```bash
python ecg_data.py                                          # -> data/ecg_mitbih.npz
python ecg_train.py --arch m --cv --rr                      # recipe choice (also --augment, and without --rr)
python ecg_tflite.py --arch m --cv --rr --gpu-memory 6144
python ecg_train.py --arch m --rr --seed 42                 # final training, scores the test once
python ecg_tflite.py --arch m --rr --seed 42
python ecg_export.py runs/m_binary_e100_s42_rr              # integers, model_symbex.h, EXACTNESS on the PC
python ../../../tools/chip_test.py runs/m_binary_e100_s42_rr --board s3 --port /dev/ttyACM0 --popcount swar --usb
python ecg_tflite.py --arch m --rr --seed 42 --board s3 --port /dev/ttyACM0 --usb
python ecg_train.py --arch m --rr --weight-power 0.5 --select f1 --seed 42   # second operating point (also --cv)
python ecg_tflite.py --arch m --rr --weight-power 0.5 --select f1 --seed 42
python ecg_detectors.py --arch s --rr --weight-power 0.5 --select f1 --cv --seed 42   # one detector per class (CV only)
```

Boards: `--board esp32 --popcount swar`, `--board pico2_arm|pico2_riscv --popcount lut16`, `--weights ram` for the
RAM variant (both scripts).

Results, one folder per chip: `results/<board>/` (esp32, s3, pico2_arm, pico2_riscv: tflite_<board>_*, espdl_*,
lowbit_esp_nn_*, and each SYMBEX run's `results/<board>/<run>/chip_<board>_<popcount>_<weights>_mask*.json`), `results/pc/`
(tflite_pc_*, espdl_pc_*, each run's `results/pc/<run>/train.json` and `export.json`), `results/pc/cv/` (cross-validation:
SYMBEX `<run>.json`, `det_*` the detectors, TFLite `cv_*`), `results/studies/` (low-bit training), `results/energy/`.
Second operating point: the same names with `_wp0.5_self1`.
