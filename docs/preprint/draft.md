# SYMBEX-1 preprint: draft text

Prose for the sections of [outline.md](outline.md), written in English first (the repository's language); the Spanish
version follows once the text is stable. Every number comes from a file named in the outline; where a figure is still
to be copied from its JSON the text says `[JSON]`. Sections not written yet are listed at the end.

## Front matter

**Title (candidate).** SYMBEX-1: bit-exact binary neural networks on commercial microcontrollers, measured
against the INT8 toolchain.

**Authors.** Carlos Duarte, Obed Gonzales, Abrahan Aparicio. Universidad Latina de Panamá, Licenciatura en Mecatrónica.
`[order and contribution lines: to be decided]`

**Last updated.** December 17, 2026.

**Abstract.** Microcontrollers run neural networks mostly in INT8, through TensorFlow Lite Micro. Binary networks
promise eight times smaller weights and multiply-free arithmetic but are rarely measured against that toolchain on
commercial chips. We present SYMBEX-1, an open, end-to-end chain that trains a binary network in PyTorch, compiles it
to portable integer C and checks it against its integer simulation: every model reported matches its simulation on 100
% of the inputs checked, on the PC and on the board. We measured the same networks, binary and INT8, on five tasks
(CIFAR-10, person detection, Fashion-MNIST, activity recognition, ECG beats) on four processor cores of three
commercial chips, plus a digit classifier on an 8-bit Arduino Uno, with three seeds and the test set used once. On the
classic ESP32 (no SIMD) binary networks run 1.5-9.1 times faster than INT8, and the INT8 person detector does not fit;
on the Cortex-M33 (INT8 on DSP instructions) 2.0-7.9 times. On the ESP32-S3, whose SIMD unit INT8 uses, our standard
engine ties or loses to INT8 on the convolutional networks; a bit-sliced engine for that unit runs them 1.9-5.2 times
faster than INT8 and 1.1-4.9 times faster than Espressif's ESP-DL. Binary models need 3-10 times less flash. The
accuracy cost depends on the task: no measured loss for person detection and ECG beats, 1.1-2.5 points on
Fashion-MNIST, 16 on CIFAR-10 (10 with an int8 first layer and classifier) and 9-23 on activity recognition. All
figures are for fully binary networks unless labelled mixed.

**Keywords.** binary neural networks, microcontrollers, quantization, TinyML, edge inference.

**Resumen.** `[Spanish version of the abstract: written with the full translation, once the English text is final]`

**Palabras clave.** redes neuronales binarias, microcontroladores, cuantización, TinyML, inferencia en el borde.

## 1. Introduction

A microcontroller has a few hundred kilobytes of RAM, a few megabytes of flash and often no SIMD unit and no
floating-point unit. The way almost everyone runs a neural network on one is INT8: the model is trained in floating
point, quantized to 8-bit integers with the vendor's converter and executed by TensorFlow Lite Micro with the vendor's
kernels (ESP-NN on Espressif chips, CMSIS-NN on Arm Cortex-M). INT8 keeps the accuracy of the floating-point model
almost intact. It also multiplies and adds one byte per weight.

A binary network keeps one bit per weight and one bit per activation. The weights take eight times less memory than
INT8, and the multiply-accumulate becomes a bit operation and a count: XOR or AND over 32 to 128 weights at a time,
then a population count. On a chip without SIMD that arithmetic is an order of magnitude cheaper than an int8
multiply-accumulate (11-17× on the classic ESP32, measured with `tools/dev/count_bench.py`). Scale, BatchNorm and the
activation fold into one integer threshold per output, so the inference has no floating point at all. The price is
accuracy, and how much depends on the task.

Binary networks are not new: the training methods date from 2015-2016 (BinaryConnect, BNN, XNOR-Net) and have been
refined since (Bi-Real, ReActNet, the Bop optimizer). Nor is running them on small hardware new: FINN compiles them
to FPGAs, daBNN and Larq Compute Engine run them on 64-bit Arm phones, and several works have put them on
microcontrollers or on research RISC-V platforms (section 1.1). What was missing, in our reading of that work, is
a chain that a developer can actually iterate with on the chips they buy, whose output is checked rather than
trusted, and a set of measurements against the toolchain everyone deploys, on several tasks, with one methodology.

**What this paper does.** SYMBEX-1 is an open, end-to-end chain for binary networks whose first target is commercial
microcontrollers. A configuration file describes the network and the chip's limits; the compiler trains the binary
network in PyTorch, folds it into integers, writes a C header for a portable inference engine and checks that header
against the integer simulation of the model, input by input, on the PC and on the board. The check must give 100 %;
it has, for every model reported here. With that chain we measured the same networks, binary and INT8, on three
commercial chips with four processor cores (Xtensa LX6 and LX7, Arm Cortex-M33, Hazard3 RISC-V; the Pico 2's
RP2350 carries the last two) of three instruction-set families, INT8 through the
official TensorFlow Lite toolchain, three seeds, every choice made on validation and the test set used once. The
tasks go from fine-grained image classification (CIFAR-10, the MLPerf Tiny ResNet-8) through person detection, a
dense network on Fashion-MNIST, and two 1D signals (activity recognition from an accelerometer, arrhythmia from the
ECG), to a digit classifier on an 8-bit Arduino (AVR, a fourth instruction set, where TensorFlow Lite Micro does not run).

**What we found.** Binary pays most where the chip has no SIMD: on the classic ESP32 whole networks run 1.5 to 9.1
times faster than INT8 on the current vendor kernels (ESP-NN 1.6.0), with 3 to 10 times less flash, and the INT8
person detector does not fit at all. On the Cortex-M33, whose INT8 kernels use its DSP instructions, binary runs 2.0
to 7.9 times faster. Where the chip has an int8 SIMD unit that INT8 uses (the ESP32-S3) the standard engine ties or
loses to INT8 on the convolutional networks (41 times faster on the dense network with its weights in flash, where
INT8 pays for every byte read; 1.20 times with both in RAM), and the speed-up comes from a second engine that counts
128 windows at once: 1.9 to 5.2 times faster than INT8 on every fully binary convolutional network, 1D and 2D, and
1.1 to 4.9 times faster than the vendor's other INT8 library, ESP-DL; its dense form runs the MLP 2.1 times faster
than INT8 with both in RAM. The accuracy cost is the task's, not the method's: no measured loss on
person detection, on the ECG beats (tied within one standard deviation) and on the 1-bit digits, 1.1 to 2.5 points
on Fashion-MNIST, 16 points on CIFAR-10 (10 with an int8 first layer and classifier), where a study shows the binary network loses by capacity, not by training,
and 9 to 23 points on activity recognition, worst on the smallest network. An 8-bit first layer and a pooled 8-bit
classifier recover five of the CIFAR-10 points at a small cost.

**Contributions.** (1) An open chain from a PyTorch model to a C header that is verified exact on the chip, with a
configuration file that re-creates every run. (2) A portable engine with one hardware layer per chip family and a
second, bit-sliced engine for SIMD units. (3) Measurements of the same network, binary and INT8, on four processor
cores of three ISA families (three commercial chips) against the official INT8 toolchain, with one methodology across five tasks (plus Digits on the Uno). (4) An account of where one
bit pays and where it does not, including the capacity study of the binary ResNet-8. Everything, code, models and
result files, is in the repository.

### 1.1 Related work

**Training binary networks.** BinaryConnect (Courbariaux et al. 2015) and BNN (Hubara et al. 2016) train with latent
real weights and a straight-through gradient; XNOR-Net (Rastegari et al. 2016) adds scaling factors; Bi-Real
(Liu et al. 2018) and ReActNet (Liu et al. 2020) change the block to keep information through the sign; Bop
(Helwegen et al. 2019) optimizes the bits directly. SYMBEX-1 trains with the straight-through gradient and offers Bop
as an option; the training-gap study of section 3 measures what those methods are worth on the binary ResNet-8.

**Binary networks on hardware.** Three lines of work precede ours. *Programmable logic:* FINN (Umuroglu et al. 2017)
compiles binary networks to FPGAs through Brevitas and high-level synthesis; it produces hardware, not code for a
microcontroller. *Application processors:* daBNN (Zhang et al. 2019) and the Larq Compute Engine (Bannink et al.
2021) run binary networks on 64-bit Arm phones with NEON. Larq's maintainers state that the engine "is meant more for
mobile-class devices with CPUs such as the Arm Cortex-A" and that the ESP32 family "isn't the target"; for
microcontrollers Plumerai "does offer commercial solutions", with no public source (a maintainer's answer in the
engine's GitHub discussion #775, July 2023 [nugteren2023lce775]). *Research RISC-V platforms:*
Garofalo et al. (PULP-NN, 2020) wrote 8-bit and sub-byte kernels for PULP and XpulpNN extended the ISA; Daghero et
al. (ultracompactBNN, 2021) ran 1D binary networks for activity recognition on PULPissimo in the GVSoC simulator,
against a random forest and a padded PULP-NN network, not against INT8; xTern (Rutishauser et al. 2024) adds ternary
instructions to a RISC-V cluster. Cerutti et al. (2020) ran a binary sound-event detector on the commercial GAP8 and
reported energy per inference; the only on-device baseline is the same network on a Cortex-M4F.

**Binary networks on commercial microcontrollers.** eBNN (McDanel, Teerapittayanon and Kung, 2017) is the closest
ancestor: a Chainer model "automatically converted into a standalone C header file" and run on an Intel Curie at
32 MHz with about 15 KB of usable RAM, on MNIST (94.6 % at 53.7 ms with a small convolutional network). The authors
"validated the correctness of the C implementation by comparing the output at each stage to the Python version"; the
chain is open, and both the framework and the chip have since been discontinued. There is no INT8 baseline. CBin-NN
(Sakr et al. 2024) is the closest engine: a C library of binary layers for Cortex-M, fed by a Python script that
writes the parameters of a Larq model, measured on an STM32F746 on CIFAR-10 against the same network in INT8 on
TensorFlow Lite Micro, CMSIS-NN, MicroTVM and TinyEngine: 3.6× faster than TensorFlow Lite Micro and 20 % faster than
CMSIS-NN, 14 KB instead of 87 KB, 77.4 % against 79.9 %. Two of their findings agree with ours: Bop helps, and an
8-bit first layer on 8-bit input is worth its cost. Their comparison covers one task, one instruction set and one
seed, and the paper does not check the C output against the Keras model.

**The INT8 toolchains.** TensorFlow Lite Micro and, more recently, ExecuTorch's Cortex-M backend ("in beta", INT8
only, validated on a simulator) are the official paths to a microcontroller; neither has 1-bit kernels or folds a
layer into a threshold. Espressif's ESP-DL is the most optimized INT8 path we know on the ESP32-S3; we measure it
on every benchmark as a second INT8 reference. INT4 and INT2 have kernels in CMSIS-NN and ESP-NN but no end-to-end toolchain on these
chips; the low-bit baselines in this paper are our own code and are labelled as such.

**What SYMBEX-1 adds** to this picture is the combination: a chain whose output is verified exact on every model, on
the PC and on the chip; four processor cores of three instruction-set families on three commercial chips; the official INT8 toolchain as the baseline;
five tasks under one methodology (same architecture, three seeds, validation for every choice, test once); and a
second engine for SIMD units. We do not claim to be the first chain, the first engine or the first comparison; eBNN,
CBin-NN and the works above did each part before. We claim the measurements and the tool that produced them.

## 2. Materials and methods

### 2.1 The chain: from a trained model to an exact binary network on the chip

**What a developer does.** The chain exists to make one loop short: describe the network and the chip's limits in a
configuration file, train, fold into integers, generate the C header, and check it against the integer simulation on
the PC and on the board, input by input. Everything in this paper (the engines, the recipes, the studies on the stem,
the shortcuts and the training gap) was produced by running that loop many times; without it, every variant would
have meant hand-written C and a round of debugging against Python. The loop is the tool; the measurements are what
it was used for.

SYMBEX-1 has three parts. **lib_symbex** is a portable C inference engine for binary networks: bit counting instead of
multiplication, one integer threshold per output, no floating point. **The CDT** (`tools/cdt.py`) is the compiler: it
takes a PyTorch model, the data and the limits of a microcontroller, trains the binary network, folds it into integers,
writes a C header for the engine and checks that header bit by bit, on the PC and, when a board is connected, on the
chip. We call a model *bit-exact* when its C, on the PC and on the chip, gives the same output as its integer
simulation on every input checked. **benchmarks/** holds the comparisons against the official INT8 toolchain on the same chips, one folder per task,
all following the same standard (section 2.2). Figure 1 shows the chain.

*Figure 1. The chain. Each arrow is a stage of the CDT; the two checks at the bottom must give the same class as the
integer simulation on 100 % of the inputs; the CDT reports any mismatch (it does not stop the export), and every
result in this paper comes from a run that reported 100 %.*

```mermaid
flowchart LR
  A["symbex.toml<br/>network, data, chip limits"] --> B["train<br/>PyTorch, 1-bit weights<br/>and activations"]
  B --> C["fold<br/>BatchNorm + sign -> one<br/>integer threshold per output"]
  C --> D["integer simulation<br/>(Python, the reference)"]
  C --> E["export<br/>C header for lib_symbex"]
  E --> F["validate on the PC<br/>C vs simulation"]
  E --> G["chip<br/>C vs simulation + latency"]
  D -.-> F
  D -.-> G
```

**The binary layer.** Every weight and every activation is +1 or −1, stored as one bit. The product of two such values
is +1 when the bits are equal and −1 when they differ, so the dot product of two vectors of *n* values is
raw = *n* − 2·popcount(*x* ⊕ *w*). One 32-bit word holds 32 values: one XOR and one bit count replace 32 multiplications
and 32 additions. Where a chip counts faster with AND than with XOR the engine replaces the XOR term by the identity
popcount(*x* ⊕ *w*) = popcount(*x*) + popcount(*w*) − 2·popcount(*x* ∧ *w*), that is,
raw = *n* − 2·(popcount(*x*) + popcount(*w*)) + 4·popcount(*x* ∧ *w*); popcount(*w*) is a constant per weight row. After the count, the scale, the BatchNorm and the sign that a
trained network applies in floating point are folded into one integer threshold *T* per output: the layer emits bit 1
when raw ≥ *T* and 0 otherwise. During training the layer computes BatchNorm and then the sign, bit = [γ·(raw − μ)/σ + β ≥ 0], where μ and σ are
the running mean and standard deviation of raw and γ and β are the learned scale and bias. For γ > 0 this is
raw ≥ μ − βσ/γ, and since raw is an integer the threshold is *T* = ⌈μ − βσ/γ⌉; when γ < 0 the inequality flips to raw ≤ μ − βσ/γ, and the
exporter negates that output's weight row (which negates raw) and uses *T* = ⌈−(μ − βσ/γ)⌉, so the C always
evaluates the same comparison; when γ = 0 the output is constant and the threshold is set to the smallest or the
largest integer according to the sign of β.
Because raw is an integer and the threshold is rounded up, the folded layer gives the same bit as the floating-point
layer for every possible input: it is not an approximation. Dense networks fold more into the same threshold (weight
scale, bias, input normalization).

**Input and output.** A sensor gives bytes, not bits. Convolutional networks enter through a *thermometer* encoding:
each value becomes *levels* bits, bit *k* set when the value is at least (*k* + 1)·256/(*levels* + 1); the levels are per
color channel, so with 8 levels an RGB pixel becomes 3 × 8 = 24 bits, and the first layer is binary like the rest. Optionally the first convolution keeps 8-bit weights
and reads the pixels directly (`stem_i8`); its BatchNorm and sign fold into one threshold on the integer dot product, and
its output is bits, so nothing else changes. Dense networks read the `uint8` input directly: a weight of +1 adds the
value and a weight of −1 subtracts it, still without multiplications. The last layer is the only one that does not end
in a bit: it computes one score per class, scale·raw + bias, in fixed point with 64-bit products, and the largest score
wins. For convolutional networks the classifier can be pooled first (`pool2`: the number of set bits in each 2×2 window
of the last map, then an int8 linear layer), which keeps the gain of an int8 classifier with a quarter of its weights.
**Fully binary and mixed.** A *fully binary* network has 1-bit weights and 1-bit activations in every layer; only the
raw input keeps its bytes (a thermometer of bits for images; the bytes read directly by a ±1 first layer for dense and
1D networks), and the last layer's class scores are integers. A *mixed* network keeps int8 weights in its first layer,
its classifier or both. Every architecture is reported with the same rule: the fully binary network is the baseline,
the mixed one goes in a separate, labelled row. Mixed networks are more accurate (ResNet-8 +5.4 points, the two
smallest activity networks +4.5-4.8) and on chips that multiply bytes in SIMD or DSP as fast or faster, so they are
what the chain recommends for byte inputs; the fully binary network is the reference for what one bit alone gives.

**A whole network.** 2×2 max pooling is the OR of four bits (the maximum of four ±1 values is +1 when any is +1); a
residual shortcut is the OR of two maps; a change of shape is a 1×1 binary convolution after the pooling. The maps store
the channels of each pixel together, 32 channels per word, so a 3×3 window is a short run of words.

**Two engines, one export.** The *standard* engine counts the bits of one window at a time against every weight row.
The *vertical* engine runs the same exported network, with the same bits in flash and the same output bits, but turns
the loops around: it keeps one bit of each of 128 windows in a 128-bit register and counts 128 windows at once. On the
ESP32-S3 this uses the PIE SIMD unit for 128-bit logic. Two optional modes build the engine's plane lists and
thresholds once into RAM at start (*compact*, *prepared*), trading RAM for time; the deployer chooses.

**Counting bits on each chip.** The hardware abstraction layer (HAL) of lib_symbex picks the counting method per chip:
the native popcount on x86 and AArch64, the `cpop` instruction of the Zbb extension on the Pico 2's Hazard3 RISC-V
core, a 16-bit table (`lut16`) on its Cortex-M33 core and on the ESP32 (or SWAR), the SIMD multiplier of the PIE unit
on the ESP32-S3 (`pie_swar`), an 8-bit table on AVR. `tools/dev/count_bench.py` measures every method on every chip and
the profiles in `tools/chip_profiles/` record the cost per operation. Every counting function has a `*_rows` form that
computes a whole layer in one call, so the setup cost is paid once per layer.

**The compiler.** One configuration file (`symbex.toml`) describes a run, so every result can be re-created from the
file it came from. The stages are: *inspect* (layers, parameters, precision of the model), *estimate* (dense networks
only: how much each layer suffers at 1, 2, 4 and 8 bits, measured by cosine similarity on calibration samples),
*train* (dense networks: a search of width and bits per layer within the memory budget (today only 1-bit plans export), judged on validation, then the
final training; convolutional networks: training of the network as defined, labels only by default), *export* (folding
into integers and writing the header), *validate* (the C on the PC against the integer simulation) and *chip* (the
same check and the timing on a connected board). Binary weights train with latent FP32 weights and a clipped
straight-through gradient; the Bop optimizer (Helwegen et al. 2019) is an option for the 1-bit weights of
convolutional networks (`binary_optimizer = "bop"`). Distillation from the FP32 model is available and switched off in
the benchmarks ("labels only"); when a recipe favors one method, both recipes are shown.

**Exact, always.** Two checks separate what training costs from what the implementation costs. *Fidelity* compares
the trained PyTorch model with its integer simulation: the binary layers fold exactly, the fixed-point scores of the
classifier can change a few predictions, and the CDT reports the difference. *Exactness* compares the integer
simulation with the compiled C, input by input, on the PC and on the chip, and must be 100 %: anything else is a bug in
the export or in the engine. Every result file records whether the board equalled the simulation, and every number in
this paper comes from a run where it did.

### 2.2 Materials: chips, baselines, tasks and recipe

**Chips.** Three commercial microcontrollers with four processor cores of three instruction-set families (Xtensa, Arm,
RISC-V; the Pico 2's RP2350 carries two different cores, each measured on its own), at their stock clock, one core at a time:

| Board | Core | SIMD | Clock | Bit count used |
|---|---|---|---|---|
| ESP32 (Espressif) | Xtensa LX6 | none | 240 MHz | lut16 / SWAR |
| ESP32-S3 (Espressif) | Xtensa LX7 | PIE (128-bit) | 240 MHz | PIE multiplier (pie_swar) |
| Raspberry Pi Pico 2 (RP2350) | Arm Cortex-M33 | DSP (SMLAD) | 150 MHz | lut16 |
| Raspberry Pi Pico 2 (RP2350) | Hazard3 RISC-V (RV32IMAC + Zbb) | none | 150 MHz | cpop |

The Arduino Uno (ATmega328P, 8-bit AVR, 16 MHz), a fourth instruction set, appears in one benchmark only (Digits),
to show the smallest chip the chain reaches. TensorFlow Lite Micro needs a 32-bit target and does not run there; AIfES
(Fraunhofer IMS) documents an INT8 (Q7) path for dense networks on the Uno, which we have not measured yet, so the Uno
is not part of the INT8 comparison. Latency is the median over the validation images sent to the board
(1000 by default); the exactness check uses the same validation images (up to 2,000 on the PC). Weights are measured **in flash first**, the way a model is normally deployed, then in RAM; every
method compared has its weights in the same place.

**Baselines.** The main reference is **INT8 through the official toolchain**: the TensorFlow Lite converter and
TensorFlow Lite Micro with the vendor kernels, ESP-NN on the ESP32 and the ESP32-S3 and CMSIS-NN on the Cortex-M33;
on Hazard3 only the reference kernels exist. ESP-NN uses the ESP32-S3's PIE SIMD instructions (on the classic ESP32
it is plain C), and CMSIS-NN is built for the Cortex-M33 with its DSP extension (SMLAD), so on those two cores INT8
runs on the chip's own acceleration; that is why the S3 rows of the convolutional networks use SYMBEX's vertical engine, written for the same
unit (the standard engine is reported next to it). The kernels are used as shipped, with no tuning by us, in their
December 2026 versions (esp-tflite-micro 1.4.4 with ESP-NN 1.6.0); the Pico 2's TensorFlow Lite Micro with CMSIS-NN
was built in November 2026. The INT8 models are quantized after training with the
official converter (full-integer post-training quantization, representative training data), the way the toolchain is
used; ResNet-8 is the published MLPerf Tiny model. The MLP's INT8 accuracy is the higher one of quantization-aware
training (Brevitas, the best INT8 accuracy we obtained for that shape, so the binary cost is not understated); that
model is written to `.tflite` with its own integers and timed by TensorFlow Lite Micro, so accuracy and latency come
from one model (section 3.1). INT8 is the
comparison because it is what everyone deploys; it is built for accuracy, not for the smallest cost, so binary and
INT8 are expected to sit at different points of the accuracy–cost curve. Espressif's ESP-DL (3.3), the most optimized
INT8 path we know on the ESP32-S3, is the second INT8 reference on every benchmark (post-training quantization with
`esp-ppq`, weights in flash; ResNet-8 and the MLP quantize one FP32 network, so they are one model each). **INT4 and INT2** (`tools/lowbit`: Brevitas
quantization-aware training, integer simulation equal to ESP-NN, our C around ESP-NN's multiply-accumulate kernels)
answer whether counting bits beats multiplying at the same bit budget; they are fair by construction but our own
implementation, since no official toolchain runs INT2 on these chips, and are reported as exploratory baselines. The
only comparison with **another binary engine**, ultracompactBNN (Daghero et al. 2021), follows that paper's setup:
its four networks, its processor (RI5CY in GVSoC) and its own code, scored in instructions.

**Tasks.** Six benchmarks, five of them against INT8 and Digits on the Uno, chosen to cover dense, 1D and 2D convolutional networks and tasks that range from
fine-grained classification to detection and biosignals:

| Benchmark | Data | Network | Reference model |
|---|---|---|---|
| ResNet-8 | CIFAR-10 (10 classes, 32×32 RGB) | 3×3 stem, three stages of two 3×3 convolutions, 16-32-64 channels, linear classifier | the official MLPerf Tiny INT8 ResNet-8 |
| FOMO | PASCAL VOC 2007+2012, class *person*; 96×96 RGB, 12×12 grid | stem 3×3 stride 2, three stages (48, 24, 12), 1×1 head per cell | the same network trained the same way, INT8 |
| MLP Fashion | Fashion-MNIST | 784-256-128-10 (official shape) and shapes sized for binary (784-128-512-10) | INT8 QAT of the same shape; INT4, INT2 |
| HAR 1D | UniMiB-SHAR (17 activities, phone accelerometer) | the four 1D networks of Daghero et al., Table 1 | ultracompactBNN; TFLite Micro INT8 of the same networks |
| ECG | MIT-BIH arrhythmia, AAMI classes N/S/V/F, inter-patient split (DS1 trains, DS2 is the test set); one 256-sample window per beat plus three constant RR channels | 1D networks s/m/l (three convolutions of width 9, 8-16-16, 16-32-32, 32-64-64 channels, two max pools, one dense layer) | the same networks in INT8 (Keras, full-integer post-training quantization) |
| Digits | scikit-learn Digits (8×8, 17 grey levels, 10 classes) | 64-256-10, input 1 bit per pixel | the FP32 network on the same 1-bit input |

Same architecture is the rule whenever SYMBEX is compared with INT8: the official model where one exists, or the same
network trained with the same recipe; a network resized for binary is compared with INT8 resized the same way. What
binarization imposes is the only difference: the thermometer input, OR shortcuts and OR pooling instead of sums and
maxima, bits instead of bytes.

**Recipe.** The standard is: one FP32 starting model per seed, shared by every method, its sha256 recorded; the
same epochs, optimizer, seeds (42, 43, 44) and data split for every method; a validation split carved out of the
training data where every choice (checkpoint, threshold, variant, shape, recipe) is made; **the test set used once**,
on the final models, with each README saying when. ECG chose its recipe by 4-fold patient-wise cross-validation
inside the training set. Results are means ± standard deviation over the three seeds; a single seed is called a
ranking, not a result; differences smaller than the standard deviations are called a tie. Figures that are not
measured are called estimates and say where they come from. Every results table gives the dates of its result files: lib_symbex kept
changing during the study, and `tools/dev/results_age.py` lists the results measured before a library change.

Not every published measurement meets the standard yet, and section 3 says so where it applies: the ResNet-8
shapes sized for binary were ranked on one seed; the sha256 of the FP32 model is not yet in every result file. Where
a result predates the standard, the paper labels it a ranking or an exception rather than a result. (The first draft
also listed the FOMO INT8 detector, trained with a smaller budget and thresholds from an earlier split; it was
retrained in December 2026 with the binary recipe on the current split.)

**Repeating a benchmark.** Every benchmark has the same scripts (`<bench>_symbex.py`, `<bench>_tflite.py`,
`<bench>_lowbit.py`) and the same folders (`runs/`, `results/symbex/`, `results/tflite/`, `results/lowbit/`); the
figures are drawn from the result files by `tools/dev/docs_charts.py`; a `reference/` folder per benchmark holds one
ready model (seed 42) with its header, its `.tflite` and its measured card, so a board can be measured without
retraining. The 1D comparison with ultracompactBNN runs in a Docker image with GVSoC.

## 3. Results and discussion

Every number below is copied from a result file in the repository (`benchmarks/*/results/`) or from the table of a
benchmark README that is built from those files; the path is given with each table. The chip results were
measured in December 2026 with one library version on each side (lib_symbex; esp-tflite-micro 1.4.4 with ESP-NN
1.6.0; ESP-DL 3.3), except where a table gives another date: the Pico 2 rows of ResNet-8, the fully binary ResNet-8 on the ESP32-S3
(November 2026; one seed measured again in December, within 3 %) and the MLP's Pico 2 INT8 side (November 2026), and the energy runs (November 2026, against the earlier ESP-NN). Latencies are medians over the
inputs sent to the board, averaged over the three seeds; the seeds agree to 0.01-0.1 ms, so the standard deviation of
a latency is omitted. Accuracies are mean ± standard deviation over the three seeds unless the reference is a single
published model. "Exact" means that the chip gave the class of the integer simulation on every input of the run.

### 3.1 Results

**Image classification: ResNet-8 on CIFAR-10.** The reference is the official MLPerf Tiny INT8 ResNet-8 (86.97 %
on the 10,000 test images). SYMBEX runs the same graph fully binary (the thermometer input, every layer 1 bit, Adam,
labels only) and, in a separate column, mixed: an int8 first layer on the pixels, Bop for the 1-bit weights and a
pooled int8 classifier (the CDT's `--variant int8stem_pool2`), the most accurate recipe the chain produced. Weights in
flash, one core (`cnn_cifar_resnet8/README.md`, December table and "The fully binary network", and its `results/`):

| | SYMBEX fully binary | SYMBEX mixed (int8 stem + Bop + pooled int8 classifier) | MLPerf Tiny INT8 (TFLite Micro) | ESP-DL INT8 |
|---|---|---|---|---|
| Test accuracy | 71.28 ± 0.81 % | 76.68 ± 0.34 % | 86.97 % | 86.52 % |
| ESP32-S3, standard engine | 39.19 ms (0.80×) | 32.33 ms (0.97×, a tie) | 31.28 ms (ESP-NN) | |
| ESP32-S3, vertical engine | 10.36 ms (3.0×) | 9.69 ms (3.2×) | | 14.94 ms |
| ESP32-S3, vertical engine, compact mode | 7.70 ms (4.1×) | 7.10 ms (4.4×) | | |
| ESP32-S3, vertical engine, prepared mode | 6.44 ms (4.9×) | 6.01 ms (5.2×) | | |
| ESP32, standard engine | 63.25 ms (1.90×) | 62.55 ms (1.92×) | 120.14 ms (ESP-NN) | 692.71 ms |
| ESP32, vertical engine, compact mode | 44.94 ms (2.67×) | 48.61 ms (2.47×) | | |
| Pico 2, Cortex-M33 (November 2026) | 74.49 ms (6.1×) | 67.77 ms (6.7×); vertical prepared 59.12 ms | 453.0 ms (CMSIS-NN; 211.4 ms with the model in RAM) | |
| Pico 2, Hazard3 (November 2026) | 56.08 ms | 57.93 ms | 5702 ms (reference kernels, 100 images) | |
| Flash (the model) | 24.3 KB | 29.0 KB | 96.2 KB | 92.0 KB |
| RAM, ESP32-S3 | 14.8 KB standard; 62.6 KB vertical; 150.8 KB compact; 238.0 KB prepared | 15.2; 54.2; 137.9; 216.9 KB | 102.2 KB | 70.6 KB |
| RAM, ESP32 | 78.6 KB standard (64 KB count table); 214.6 KB compact | 79.0; 199.9 KB | 75.1 KB | |
| Chip equal to its PC reference | 100 % | 100 % | 98.1 % | 100 % (400 images) |

*The fully binary S3 and Pico 2 rows were measured in November 2026 (3 seeds). Measured again on December 15 with
seed 42, the S3 standard engine moved +0.04 %, the vertical engine +2.8 % (the code layout of that build, which moved
the mixed network by +2.5 % too) and the ESP32 standard engine +0.07 %, all exact
(`cnn_cifar_resnet8/results/studies/w1_dec15_check.json`). The fully binary ESP32 vertical rows are from December 15.*

On the S3 the vendor kernels now run INT8 faster than SYMBEX's standard engine on the fully binary network (31.28
against 39.19 ms), and ESP-DL 2.6× faster; the vertical engine is what wins there: 1.44× faster than ESP-DL with less
RAM (62.6 against 70.6 KB), the prepared mode 2.32× faster with more. With its weights in RAM TFLite Micro takes
26.53 ms on the S3, still 2.6× slower than the vertical engine with its weights in flash. On the classic ESP32, ESP-DL
is slower than TFLite Micro and SYMBEX's compact mode is 15.4× faster than it. Energy was not measured for ESP-DL.

The mixed network is 5.4 points more accurate for 4.7 KB more flash; its speed depends on the chip. The int8 stem is
faster where the chip multiplies bytes in SIMD or DSP (S3 1.07× vertical and 1.21× standard, M33 1.10×) and slower
without them (the classic ESP32's compact mode 48.61 against 44.94 ms, Hazard3 57.93 against 56.08 ms).

The vertical engine's modes trade RAM for time: on the S3, fully binary, default 10.36 ms with 62.6 KB, compact
7.70 ms with 150.8 KB, prepared 6.44 ms with 238.0 KB (a low-RAM build, measured on the mixed network, takes 10.46 ms
with 45.8 KB). The same engine also pays without 128-bit SIMD, by less: on the ESP32 50.47 ms default and 44.94 ms
compact against 63.25 standard (the prepared mode did not fit the mixed network in the data RAM); on the Pico 2's
Cortex-M33, measured on the mixed network, 66.9 / 61.0 / 59.1 ms (default / compact / prepared, November, against
67.8 standard); on Hazard3, which has a native bit count, the standard engine stays the fastest (57.9 against
62.7 ms prepared, mixed network).

Sizing the fully binary network for binary rather than copying the INT8 shape gave 73.10 ± 0.23 % (16-32-128
channels, 1-1-2 blocks) at the same speed and 74.45 ± 0.23 % (16-64-128); those shapes were ranked on one seed
(section 2.2), so they are reported as a ranking. They were measured on the chips in October-November 2026, against
the earlier TFLite Micro, and the benchmark README keeps them. Figure 2 puts every ResNet-8 on one
accuracy-latency plane per chip.

![ResNet-8 accuracy against latency](../assets/pareto_resnet8.svg)

*Figure 2. ResNet-8 on CIFAR-10: test accuracy against latency, weights in flash, on the ESP32-S3 and the ESP32.
Each point is one network and engine, means of 3 seeds; fully binary and mixed networks are marked apart, and the
16-32-128 point is the shape sized for binary (a ranking, see above). Source: the `results/` files named in the
table, drawn by `tools/dev/docs_charts.py`.*

**Person detection: FOMO on Pascal VOC.** The same detector (32-32-128 channels, 1-2-2 blocks) for every method,
one recipe (person weight 40, 100 epochs, seeds 42-44); INT8 TFLite and ESP-DL quantize the FP32 network after
training; each model's decision threshold is chosen on 1,000 validation images carved out of the training data
(`fomo_voc_person/README.md`, December table, and its `results/`). Weights in flash:

| | SYMBEX binary | TFLite INT8 | ESP-DL INT8 |
|---|---|---|---|
| F1, person cells (3 seeds) | 30.17 ± 0.56 % | 30.22 ± 0.71 % | 30.11 ± 0.28 % |
| ESP32-S3, vertical engine | 49.45 ms (2.56×), 206 KB of RAM | 126.58 ms, 229 KB of RAM | 60.35 ms, 214 KB of RAM |
| ESP32-S3, standard engine | 126.35 ms (1.00×, a tie), 79 KB of RAM | | |
| ESP32 | 226.32 ms, 143 KB of RAM | does not fit (the arena overflows the RAM) | does not fit |
| Flash | 41.2 KB | 237.1 KB | 230 KB |
| Chip equal to its PC reference | 100 % | 100 % | 100 % (48 images) |

The FP32 network reaches 30.34 ± 0.45 %. Detection binarizes without a measured loss: every grid cell answers a
yes/no question, and the binary detector is as accurate as the INT8 one, 2.56× faster than TFLite Micro and 1.22×
faster than ESP-DL on the S3 with the vertical engine, 5.7× smaller, and the only one that runs on the classic ESP32.

**Dense network: Fashion-MNIST.** The shape sized for binary (784-128-512-10: a narrow first layer, which is the
expensive one on the chip because it sums 8-bit pixels, and a wide binary layer), against INT8 of the same shape,
3 seeds, labels only, standard engine (`mlp_fashion/README.md`, section 0, and its `results/`):

| 784-128-512-10 | SYMBEX binary | INT8 (same shape) |
|---|---|---|
| Test accuracy | 87.51 ± 0.18 % | 89.97 ± 0.04 % (quantization-aware training, QAT); 88.60 % (TFLite, post-training) |
| ESP32-S3, weights in flash | 0.279 ms (41×) | 11.43 ms (TFLite Micro, QAT model); 11.45 ms (post-training model); 11.33 ms (ESP-DL) |
| ESP32-S3, weights in RAM | 0.273 ms (1.20×) | 0.327 ms (TFLite Micro, QAT model); 0.375 ms (post-training model); 0.251 ms (ESP-DL) |
| ESP32, weights in flash | 3.41 ms (9.1×) | 31.10 ms (TFLite Micro, QAT and post-training models alike); 26.28 ms (ESP-DL) |
| Pico 2, Cortex-M33, flash / RAM | 4.56 / 1.52 ms (6.9× / 1.9×) | 31.36 / 2.90 ms (CMSIS-NN, QAT model; the post-training model the same) |
| Pico 2, Hazard3, flash / RAM | 4.32 / 1.32 ms (8.7× / 7.3×) | 37.53 / 9.61 ms (reference kernels, post-training model) |
| Flash | 27.3 KB | 187.0 KB |
| RAM | 4.7 KB | 6.7 KB (arena), plus the weights when in RAM |

Accuracy and latency of INT8 come from one model: the QAT network is written to `.tflite` with its own integers
(`tools/lowbit/export_tflite.py`: weights, biases, zero points and multipliers equal, checked) and, run by TFLite
Micro, equals its integer simulation class by class on every chip (3 seeds, 1,000 images; `mlp_fashion/results/*/
tflite_*_int8_qat_*.json`). Its latency matches the post-training model everywhere except the S3 in RAM, where it is
13 % faster (0.327 against 0.375 ms, both measured on December 16); its input zero point is 0 instead of −128, a
likely cause, not measured. The ratios use the QAT model.

The 41× is a flash effect, not an arithmetic one: the INT8 model reads 8× more bytes through the flash cache. With
both models in RAM the gap is 1.20×, and ESP-DL is 1.09× faster than SYMBEX's standard engine. The dense form of the
vertical engine (`symbex_dense_vertical` in lib_symbex: one lane per output neuron, used for the 128 -> 512 layer; same
export, chosen at build time) runs the MLP in 0.157 ms with the weights in flash or in RAM (3 seeds, exact), 1.60×
faster than ESP-DL in RAM, 1.62× faster than ESP-NN called directly (0.255 ms) and 2.1× faster than TFLite Micro
(QAT model, 0.327 ms). Off the S3 it helps mostly in flash, where it reads only the weight planes of the input bits
that are 1: ESP32 3.46 -> 2.82 ms (1.23×), Cortex-M33 4.56 -> 3.40 ms (1.34×), Hazard3 4.32 -> 3.37 ms (1.28×); with
the weights in RAM 1.03-1.06× (`experiments/chip_kernels/results/dense_vertical_whole_fashion/`, December 16).

The low-bit study on the official shape (784-256-128-10, `mlp_fashion/results/lowbit/`) answers the question of
section 2.2, bits for bits: per byte, the low-bit integers are more accurate. INT2 QAT (57.3 KB) reaches
89.26 ± 0.10 %, one point above a binary network widened to a similar size (SYMBEX x2, 65.3 KB, 88.31 ± 0.20 %) and
1.6 above the x1 binary network (28.7 KB, 87.64 ± 0.36 %); INT4 (114.6 KB) 89.95 %, INT8 QAT (229.2 KB) 90.04 %
(measured Oct 27, 2026; refit on validation after the November 25 fix of the threshold initialization, INT2 still
leads, by 0.66-1.00 points: section 3c of the benchmark). On the S3, with the weights in flash and the October
ESP-NN, the x1 binary network runs in 1.24 ms against 13.4 ms for INT2 and 10.3 ms for INT4 on
ESP-NN's kernels (the sub-byte weights are unpacked to int8 and multiplied); in RAM INT4 / INT2 / INT8 all run in
0.556 ms against 0.525 ms for binary. Binary keeps the smallest and fastest corner; INT2 and INT4 keep accuracy per byte.

**Activity recognition: 1D convolutions on UniMiB-SHAR.** The four networks of Daghero et al. (min, max-10 %,
max-5 %, max; `xs`, `s`, `m`, `l` in the benchmark's README), 17 activities, 3 seeds (`har_ultracompact/results/symbex/`, `results/ucbnn/`, `results/tflite/`).
Against their library, in their environment (RI5CY core in GVSoC, their code unchanged), SYMBEX needs 1.07× (min),
1.37× (max-10 %), 1.23× (max-5 %) and 1.23× (max) fewer instructions for the whole network, and 1.06-1.37× when it
runs their own trained network (int8 first layer, same weights); both are exact. Against TFLite Micro INT8 on the
boards, weights in flash, December 2026 (the fastest exact fully binary form in each cell, first-layer weights stored
as bits or as ±1 bytes; on the S3 the vertical 1D engine):

| Network | Test accuracy, binary / INT8 (%) | ESP32-S3 (ESP-NN), ms | ESP32 (ESP-NN), ms | Pico 2 M33 (CMSIS-NN), ms | Flash, binary / INT8 (KB) |
|---|---|---|---|---|---|
| min | 32.7 ± 3.3 / 56.1 ± 5.2 | 0.34 / 0.66 (1.9×) | 0.55 / 1.33 (2.4×) | 0.82 / 2.71 (3.3×) | 0.7 / 7.3 |
| max-10 % | 53.4 ± 2.4 / 62.4 ± 2.5 | 0.77 / 2.89 (3.7×) | 2.70 / 4.88 (1.8×) | 3.62 / 12.00 (3.3×) | 2.9 / 20.5 |
| max-5 % | 56.8 ± 0.9 / 66.2 ± 3.2 | 1.53 / 7.04 (4.6×) | 8.37 / 18.38 (2.2×) | 9.85 / 78.04 (7.9×) | 5.6 / 41.8 |
| max | 58.8 ± 1.1 / 67.9 ± 1.1 | 1.69 / 7.02 (4.2×) | 8.43 / 18.36 (2.2×) | 11.61 / 77.71 (6.7×) | 5.6 / 42.5 |

*`har_ultracompact/README.md`, section 2, read from the result files by `ladder_table.py`. ESP-DL on the S3: 1.69 /
3.13 / 2.63 / 3.12 ms, 1.7-4.9× slower than the vertical engine.*

Here INT8 is clearly more accurate: about 9 points on the three large networks and 23 on the smallest. The
accelerometer is an 8-bit input, and the benchmark's experiment with an int8 first layer (the option `symbex_bool1d`
offers) is more accurate on the two small networks (+4.5-4.8 points, equal on the large ones) and as fast or
faster: on the ESP32 and the S3 the library runs the 1-bit first layer on the same multiply kernel (MAC16, PIE), so
both take the same time (within about 2 %; 5 % with the vertical engine), and on the Pico 2 the int8 first layer is
1.05-2.34× faster than the bit planes, because a byte-wide input costs about one operation per sample whether the
weights have 1 bit or 8. The table keeps the fully binary network, the baseline (section 2.1); the mixed one, with
the int8 first layer, is the recipe the chain recommends for byte inputs.

**ECG arrhythmia: 1D convolutions on MIT-BIH, unseen patients.** AAMI classes N / S / V / F, the inter-patient split
of de Chazal (DS1 trains, DS2 is the test set), three networks, the recipe (three RR channels, no augmentation) chosen
by 4-fold patient-wise cross-validation inside DS1 for both methods (`ecg_mitbih/results/symbex/*_rr/`,
`results/tflite/tflite_<board>_<net>_s<seed>_rr.json`). Balanced accuracy (mean of the four sensitivities; N is 89 %
of the test beats) and latency per beat, fully binary, weights in flash:

| Network | Balanced accuracy, binary / INT8 | ESP32-S3 (vertical / ESP-NN) | ESP32 | Pico 2 M33 | Pico 2 Hazard3 (reference kernels) | Model size |
|---|---|---|---|---|---|---|
| s (8-16-16) | 67.0 ± 5.7 / 70.9 ± 7.5 % | 0.876 / 3.092 ms (3.5×) | 3.138 / 4.632 (1.5×) | 5.71 / 11.66 (2.0×) | 5.75 / 225.5 (39×) | 1.33 / 11.4 KB |
| m (16-32-32) | 71.2 ± 4.0 / 71.9 ± 5.6 % | 1.620 / 6.780 (4.2×) | 7.905 / 12.224 (1.5×) | 11.74 / 35.10 (3.0×) | 10.55 / 800.0 (76×) | 3.61 / 23.7 KB |
| l (32-64-64) | 75.0 ± 6.7 / 72.4 ± 10.7 % | 4.092 / 21.449 (5.2×) | 23.825 / 53.029 (2.2×) | 30.36 / 383.44 (12.6×; both in RAM 29.60 / 89.52, 3.0×) | 23.25 / 3554.5 (153×) | 10.11 / 68.6 KB |

*December 2026 (`ecg_mitbih/README.md`, read from the result files). The ± is the sample standard deviation (n − 1);
the first draft gave the population one, about 1.22× smaller. ESP-DL on the S3: 3.52 / 1.81 / 7.81 ms (SYMBEX
1.12-4.0× faster).*

The two methods are tied: no gap is larger than one standard deviation, and they err differently (the binary networks
find more S beats, 74-85 % against 53-63 %; the INT8 ones more N and V). The spread is the data's: the rare classes
rest on very few patients (75 % of the test S beats come from one record, and F is learned from one patient and
tested on another), so neither method is a clinical result, and the positive predictive value of S is 24-33 % for
both at this operating point. A second recipe chosen by the same cross-validation (class weights raised to 0.5,
checkpoint on macro F1) cuts the binary networks' false S alarms by 40-60 % at the cost of sensitivity; the benchmark
reports both operating points and the three scorings of the test set. The Hazard3 column measures TFLite Micro's
reference kernels, the only ones it has for that core, not a tuned INT8. All 39 chip runs (4 cores × 3 networks × 3
seeds, plus the M33 RAM variant) are exact. The 12.6× of the large network on the M33 in flash is mostly the same flash effect as
the MLP's (section 3.2): with both models in RAM it falls to 3.0×. Model size alone does not explain it, since the m
network's INT8 model (23.7 KB) is also larger than the Pico 2's 16 KB flash cache and gains only 3.0× in flash. A likely
reason, not measured: a convolution re-reads one layer's weights at every time step, and the largest INT8 layer of m
(32 × 32 × 9 = 9.2 KB) fits the cache while those of l (18.4 and 36.9 KB) do not. Only l was measured in RAM.

**Digits on an Arduino Uno.** The smallest chip of the study, where TensorFlow Lite Micro does not run (an AIfES Q7 comparison is future work): scikit-learn Digits
(8×8, 10 classes), input 1 bit per pixel, network 64-256-10 binary from end to end (`mlp_digits/README.md`,
`results/`). 94.5 ± 1.3 % on the test images, the accuracy an FP32 network reaches on the same 1-bit input (94.4 %);
5.3 ms per image at 16 MHz, 3.4 KB of flash and 0.21 KB of RAM, exact. The FP32 original (64-128-10, 98.3 %) needs
38.9 KB of weights and does not fit the Uno's flash (measured Oct 24-28, 2026).

**The cost of going binary, task by task.** The accuracy gap against INT8 of the same network, from the tables above:

| Task | Binary | Reference (INT8 unless noted) | Cost |
|---|---|---|---|
| Person detection (FOMO), F1 | 30.17 ± 0.56 % | 30.22 ± 0.71 % | none (tied) |
| ECG beats, balanced accuracy, 3 networks | 67.0-75.0 % | 70.9-72.4 % | none (tied within one standard deviation) |
| Digits, 1-bit input (reference: FP32 on the same input) | 94.5 ± 1.3 % | 94.4 % | none |
| Fashion-MNIST MLP, same shape | 87.51 ± 0.18 % | 89.97 ± 0.04 % (QAT); 88.60 % (TFLite) | 1.1-2.5 points |
| CIFAR-10 ResNet-8 (reference: the MLPerf Tiny model) | 71.28 ± 0.81 % (mixed: 76.68 ± 0.34 %) | 86.97 % | 15.7 points (10.3 mixed) |
| Activity recognition, 4 networks | 32.7-58.8 % | 56.1-67.9 % | 9.0-23.4 points |

Figure 3 puts this cost next to the speed-up on each chip.

![Accuracy cost against speed-up](../assets/cost.svg)

*Figure 3. The accuracy cost of going binary (INT8 minus binary, test, fully binary networks) against the speed-up
over TensorFlow Lite Micro on each chip, weights in flash: MLP +2.46 points (ESP32 9.1×, ESP32-S3 41×), ResNet-8
+15.69 (2.7×, 3.0×), FOMO +0.05 F1 points (ESP32-S3 2.6×; INT8 does not fit the ESP32), ECG large network -2.56
balanced-accuracy points (2.2×, 5.2×), activity recognition largest network (Daghero's max) +9.11 (2.2×, 4.2×). The 1D
networks run on each chip's faster engine: vertical on the ESP32-S3, standard on the ESP32.*

**Energy per inference: preliminary measurements.** Energy was measured, and the data are reported, but they are
incomplete: the only meter at hand is a USB power meter between the PC and the board, read by eye in whole mAh, while
the board repeats one inference for 10 minutes; one run per network and method (seed 42, weights in flash), the idle
board measured the same way. The ranges move every reading by 1 mAh in the worst direction. These runs date from
November 14-15, 2026, against the TensorFlow Lite Micro of that month (an ESP-NN older than 1.6.0, which has since
made INT8 up to 8× faster on the classic ESP32's convolutional networks): the INT8 side would draw less energy today,
and the ratios below are expected to shrink with the speed ratios (an expectation, not a measurement). A proper
measurement (a meter the PC reads, the current kernels, the Pico 2) is future work. Each row names the network
(fully binary or mixed) and the engine; two rows are mixed networks, chosen in November as each benchmark's best
model: ResNet-8 (int8 stem + pooled classifier) and activity recognition (int8 first layer, which runs at the speed of
the fully binary one on both ESP32s, within 2 %).

| Benchmark | ESP32: binary / INT8 mJ | Less energy | ESP32-S3: binary / INT8 mJ | Less energy |
|---|---|---|---|---|
| CIFAR-10 ResNet-8, mixed | 22.2 / 296 (vertical compact) | 13.3× (10.9-16.5) | 7.24 / 47.7 (vertical, Nov 14); 4.54 (prepared, Nov 15) | 6.6× (6.1-7.1); 10.5× (9.8-11.3) |
| Fashion-MNIST MLP, fully binary, standard engine | 0.91 / 10.3 | 11.3× (9.5-13.4) | 0.32 / 8.2 | 25.4× (23.3-27.6) |
| Activity recognition, max, mixed (int8 first layer), standard engine | 5.5 / 47.7 | 8.7× (7.5-10.1) | 3.0 / 5.4 | 1.83× (1.69-1.98) |
| ECG beats, network m, fully binary, standard engine | 5.0 / 40.1 | 8.0× (6.9-9.2) | 4.7 / 6.6 | 1.42× (1.32-1.53) |
| Person detection (FOMO), fully binary, standard engine | 96 / does not fit | — | 97 / 193 | 1.99× (1.83-2.16) |

The energy gain follows the speed gain: both models draw about the same power on the ESP32 (0.33-0.46 W), and on the
S3 the differences go both ways (0.69-0.99 W; INT8 drew more on ResNet-8 and ECG, less on the MLP). On the S3, the
prepared vertical engine spends 1.51 times less energy per image than the default one (1.39-1.64) for 1.60 times the
speed (4.54 against 6.86 mJ, both measured on Nov 15; the Nov 14 default run gave 7.24 mJ, the same within the
meter's ±1 mAh): the precomputed tables it reads cost far less than the work they save. With the MLP's weights in RAM on both
sides the binary model still uses 1.79 times less energy (1.66-1.92), so INT8's cost is not only waiting on flash.
Every number is in the benchmarks' `results/energy/` files.

### 3.2 Discussion: where binary pays, and why it loses where it loses

**The chip decides the speed-up.** Without SIMD (the classic ESP32) whole networks run 1.5-9.1× faster than INT8,
because counting bits is cheaper than 8-bit multiply-accumulate there (the raw kernel measurement of section 1:
11-17×; whole networks gain less than the kernel). ESP-NN 1.6.0 made INT8 up to 8× faster there than the version of
our first measurements on the convolutional networks (ResNet-8 717.8 → 120.1 ms; the MLP did not change), which is
why the first draft's 5-15× is now 1.5-9.1×. On Hazard3 the gap is far larger (39-153× on the ECG, 30-194× on
activity recognition, 102× on the fully binary ResNet-8), but only TensorFlow Lite Micro's reference kernels run there, so that column
measures what exists today, not a tuned INT8. With DSP instructions (Cortex-M33) binary wins by 2.0-7.9×. With an
8-bit SIMD unit (ESP32-S3) INT8 gets the arithmetic back: the standard engine is slower than TFLite Micro on ResNet-8
(39.19 against 31.28 ms; 0.97×, a tie, for the mixed network) and ties it on FOMO, and ESP-DL is 2.6× faster than it on the fully binary ResNet-8. Beating both took a second engine written for
that unit, the vertical engine: 1.9-5.2× faster than TFLite Micro on every fully binary convolutional network, 1D and
2D, and 1.1-4.9× faster than ESP-DL, its default mode with less RAM than ESP-DL on ResNet-8 (62.6 against 70.6 KB). The exception is the MLP
in flash (41× on the S3, 6.9× on the M33), which is a memory effect: the binary weights fit the flash cache and the
INT8 ones do not. With both in RAM the S3 gap is 1.20× and ESP-DL is 1.09× faster than the standard engine (the dense
vertical engine is 1.60× faster than ESP-DL); the large ECG network shows the same effect on the M33 (12.6× in
flash, 3.0× with both in RAM). A sub-byte INT4 / INT2 model does not recover that, because the kernels unpack it to
int8 before multiplying. Figure 4 shows the speed-up per benchmark.

![Speed-up per benchmark](../assets/speedup.svg)

*Figure 4. Speed-up of SYMBEX over TensorFlow Lite Micro INT8 (its ms divided by ours), fully binary networks,
weights in flash unless noted, means of 3 seeds. On the ESP32-S3 the convolutional networks run on the vertical
engine; the ResNet-8 standard-engine bar (0.80×) shows what the S3's 8-bit SIMD does to INT8 without it. FOMO's INT8
model does not fit the classic ESP32. The two 1D rows are each benchmark's largest network (the others are in their
READMEs).*

**Which engine on which chip.** The vertical engine was written for the S3's 128-bit registers; every network type was
also measured with it on the other cores (weights in flash, 3 seeds, every run exact; speed-up = standard engine time
/ vertical engine time, ranges over the networks and both first layers):

| Network | ESP32-S3 | ESP32 | Pico 2 Cortex-M33 | Pico 2 Hazard3 |
|---|---|---|---|---|
| ResNet-8 (2D) | 5.38× (prepared) | 1.29× (compact) | 1.15× (prepared) | 0.92× (prepared) |
| MLP (dense) | 1.77× | 1.23× | 1.34× | 1.28× |
| HAR (1D) | 1.16-2.13× | 0.92-1.19× | 0.92-1.11× | 0.61-0.85× |
| ECG (1D) | 1.92-2.55× | 0.92-1.06× | 0.84-0.94× | 0.46-0.75× |

*Vertical against standard engine (`docs/en/vertical.md`, `experiments/chip_kernels/results/
vertical1d_off_s3/`, 252 runs for the 1D networks off the S3). ResNet-8: the most accurate recipe, the fastest
vertical mode that fits.*

The S3 takes the vertical engine on every network. Hazard3, which counts the bits of a word in one instruction, keeps
the standard engine on every convolution. The classic ESP32 and the M33 gain on ResNet-8 and the MLP but not on the
small 1D networks (at most 1.19×). The dense form gains on every core because it reads fewer weight bytes from flash;
with the weights in RAM its gain off the S3 is 3-6 %. The engine is therefore a per-chip choice, like the first layer.

**Flash and RAM pay everywhere.** 3-10× less flash on every benchmark (the model itself), and less RAM with the
standard engine: ResNet-8 14.8 KB against 102.2 KB on the S3, FOMO 79 against 229 KB, the 1D networks 2-11× less.
The exceptions are the optional 64 KB bit-count table, which the classic ESP32 and the Cortex-M33 use for speed
(ResNet-8 79 KB there, against TFLite's 75.1 KB on the ESP32), and the vertical engine, which trades RAM for speed
(62.6-238.0 KB on the fully binary ResNet-8, 206 KB on FOMO). FOMO is the clearest case: the INT8 detector's arena does not fit the
classic ESP32 and the binary one runs there. Figure 5 compares the flash of each model.

![Flash per model](../assets/flash.svg)

*Figure 5. Flash taken by the model, SYMBEX fully binary against INT8 (TensorFlow Lite Micro), same network: ResNet-8
24.3 against 96.2 KB (4.0×), FOMO 41.2 against 237.1 KB (5.7×), ECG large network 10.1 against 68.6 KB (6.8×), activity recognition largest network 5.6 against 42.5 KB (7.6×).*

**Capacity, not training, sets the accuracy cost.** The training-gap study (`experiments/training_gap/`) trains three
networks of one graph with one recipe: the binary ResNet-8 reaches 70.0 ± 1.1 % on validation and fits 72 % of its
training images; its "twin" (the real-valued network the straight-through estimator pretends to train) reaches
83.6 % and fits 92 %; a ReLU network 85.4 % / 95 %. No training change closes that: Bop +2.5 points, the two-step
schedule +2.35, clipping the latent weights +1.7 (in this study; in the benchmark's own recipe the same clip gave no
gain: 70.9 ± 1.0 against 71.2 ± 0.3 % on validation, the same recipe without the clip), longer training and distillation less, and they do not add up. Twice the channels adds
+10.8 points (80.8 %) with 3.3× the weights; an int8 first layer +5.4 (75.4 %, 76.1 % with Bop). Half of the
binary network's activation inputs sit where the estimator passes no gradient (46 % against 21 % in the twin). The
practical reading is the one the benchmarks show: tasks that need fine detail (CIFAR-10's ten classes, 17 activities
from an accelerometer) pay 9-23 points, and the smallest networks pay most; detection, beat classification and a
binary input pay nothing.

**Size the network for binary, and give byte inputs a byte layer.** The best binary shape is not the INT8 one: a
narrow first layer and wide binary layers in the MLP (784-128-512-10 runs 13× faster than the wider 784-512-256-10 for
1.2 points), thinner early stages and a wider last one in the ResNet (+1.8 points at the same speed). Where the input
is 8-bit (pixels, accelerometer, ECG samples), the first layer with int8 weights is more accurate on the image and
activity tasks (+5.4 and +4.5-4.8 points) and faster wherever the chip has SIMD (S3 stem 1.79×, M33 1.13×,
`experiments/chip_kernels/`); on plain
RISC-V and the classic ESP32 it is slower (0.62× and 0.86× for the stem alone) and the chain keeps the binary first
layer there. On the ECG it did not pay (67.9 / 65.4 / 68.8 % against 67.0 / 71.2 / 75.0), so the rule is measured per
task, which the chain makes cheap.

**What the loop produced.** Everything above that is not the first fully binary network came out of iterations of
the chain, each a configuration change, a training run, an export and a 100 % check: the int8 stem (a study of four
stem / shortcut variants), Bop as an option, the pooled int8 classifier, the vertical engine and its modes, the
sizing studies, the ECG recipe chosen by cross-validation. The exactness check is what made this safe: an export that
disagreed with its simulation was a bug to fix, never a result to report.

### 3.3 Limitations

- **Fine-grained classification stays behind INT8.** About 16 points on CIFAR-10 fully binary (10 with the mixed
  recipe), 9-23 on activity recognition; the
  training-gap study says the cause is capacity, so closing it costs width (and speed), not a better optimizer.
- **On the ESP32-S3 the standard engine does not beat INT8.** TFLite Micro with ESP-NN 1.6.0 is faster on the fully
  binary ResNet-8 (31.28 against 39.19 ms) and ties on FOMO, and ESP-DL is faster than it; SYMBEX wins there only with
  the vertical engine, which needs more RAM than the standard one (62.6-238.0 KB on ResNet-8). With the MLP's weights in RAM, ESP-DL is 1.09× faster than the
  standard engine. ESP-DL's ResNet-8 and MLP are one model each (one FP32 network quantized).
- **The INT8 side is the official path, not the fastest possible.** The vendor kernels are used as shipped; on
  Hazard3 only reference kernels exist, so its INT8 column measures what runs today.
- **Energy is preliminary.** It comes from one run per case, read by eye, against the November kernels, and two of
  its five networks are mixed. A USB meter with whole-mAh resolution gives ranges, not
  standard deviations; it measures the whole board (regulator and USB bridge included) and cannot separate RAM from
  flash. On the S3 the meter's two ports read about 20 % apart; the lower one is used throughout.
- **INT4 / INT2 / ternary are our own implementation**, fair by construction but not an official toolchain; they are
  reported as exploratory.
- **Some published measurements fall short of the recipe standard** (section 2.2): the one-seed ranking of the
  sized ResNet-8 shapes.
- **ECG accuracy is bounded by the data**, not the method: few patients per rare class, so the standard deviations
  reach 11 points and the positive predictive value of S and F is low for both methods. It is not a clinical result.
- **Recurrent networks are out of scope**: the chain has no recurrent layers.
- **Some parts are older than the December libraries.** The Pico 2 INT8 side of ResNet-8 and the MLP (TFLite
  Micro with CMSIS-NN, November 2026), the fully binary ResNet-8 on the S3 and the Pico 2 (November 2026, one seed
  checked in December) and the energy runs (November 2026, against the earlier ESP-NN); the dates are
  under each table.

## 4. Conclusions

**An open chain can deliver binary networks that are exact on commercial chips.** SYMBEX-1 takes a network from a
PyTorch model to a C header and checks it against its integer simulation on the PC and on the board. Every model in
this paper, on the four 32-bit cores of three chips and on the 8-bit AVR of the Arduino Uno, matched its simulation on
100 % of the inputs checked. That check
turned each new idea (an int8 first layer, a pooled classifier, a second engine, a new task) into a configuration
change and a measurement, not a debugging session.

**The chip decides how much one bit pays.** Without SIMD (the classic ESP32) whole binary networks run 1.5-9.1
times faster than INT8 on the official toolchain with its current kernels (far more on Hazard3, where only reference
kernels exist), and the INT8 person detector does not fit. On the Cortex-M33, whose INT8 kernels use its DSP
instructions, they run 2.0-7.9 times faster. On the ESP32-S3, whose INT8 kernels use its SIMD unit, the standard
engine ties or loses to INT8 on convolutional networks (the 41 times of the dense network is a memory effect, INT8
reading its weights from flash), and a second, bit-sliced engine for that unit runs every fully binary convolutional
network 1.9-5.2 times faster than TFLite Micro and 1.1-4.9 times faster than the vendor's other INT8 library, ESP-DL. On every chip the
binary model needs 3-10 times less flash and, with the standard engine, in most cases less RAM; that is what lets the
binary person detector run on the classic ESP32, where the INT8 one does not fit. Energy per inference followed the
speed in the preliminary November runs (8-13 times less than INT8 on the classic ESP32, 1.4-25 times on the S3, against the
earlier ESP-NN); it is to be measured again against the current kernels.

**The accuracy cost is the task's.** No loss was measured for person detection, ECG beats and 1-bit digits; the
cost is 1.1-2.5 points on Fashion-MNIST, about 16 points on CIFAR-10 (10 with an int8 first layer and classifier)
and 9-23 points on activity recognition, worst on the smallest networks. The
training-gap study places the CIFAR-10 loss in capacity, not in training: better optimizers recover two or three
points, width and an 8-bit first layer recover more, at a cost in speed or memory. Binary is the right choice where
the task tolerates it and the chip lacks SIMD, or where memory decides; INT8 stays where accuracy on a fine-grained
task decides.

**Future work.** Energy measured again against the current INT8 kernels, on the Pico 2 too, with a meter the PC
can read; keyword spotting, which needs binary depthwise layers; more
chips; and the open items of section 3.3.

## 5. References

The BibTeX entries are in [references.bib](references.bib) (key in brackets). Entries marked `verify` there are
written from the citations in the repository and must be checked against the publisher before submission.

*Training binary networks.* Courbariaux et al. 2015, BinaryConnect [courbariaux2015binaryconnect]. Hubara et al.
2016, Binarized Neural Networks [hubara2016bnn]. Rastegari et al. 2016, XNOR-Net [rastegari2016xnor]. Liu et al.
2018, Bi-Real Net [liu2018bireal]. Liu et al. 2020, ReActNet [liu2020reactnet]. Helwegen et al. 2019, Bop
[helwegen2019bop]. Liu et al. 2021, two-step training [liu2021adambnn]. Zhang et al. 2021, FracBNN, thermometer
input [zhang2021fracbnn]. Qin et al. 2020, survey [qin2020bnnsurvey].

*Binary networks on hardware.* Umuroglu et al. 2017, FINN [umuroglu2017finn]. Zhang et al. 2019, daBNN
[zhang2019dabnn]. Bannink et al. 2021, Larq Compute Engine [bannink2021lce]. Nugteren 2023, the engine's target, GitHub discussion #775 [nugteren2023lce775]. Garofalo et al. 2020, PULP-NN
[garofalo2020pulpnn] and XpulpNN [garofalo2020xpulpnn]. Daghero et al. 2021, ultracompactBNN
[daghero2021ultracompact]. Rutishauser et al. 2024, xTern [rutishauser2024xtern]. Cerutti et al. 2020, binary sound
event detection on GAP8 [cerutti2020sed]. McDanel et al. 2017, eBNN [mcdanel2017ebnn]. Sakr et al. 2024, CBin-NN
[sakr2024cbinnn].

*Toolchains and tools.* TensorFlow Lite Micro [david2021tflm]. CMSIS-NN [lai2018cmsisnn]. ESP-NN [espnn]. ESP-DL
[espdl]. ExecuTorch Cortex-M backend [executorch]. TVM / MicroTVM [chen2018tvm]. MCUNet / TinyEngine
[lin2020mcunet]. Brevitas [pappalardo2023brevitas]. GVSoC [bruschi2021gvsoc]. PyTorch [paszke2019pytorch].
TensorFlow and Keras [abadi2016tensorflow].

*Benchmarks and datasets.* MLPerf Tiny [banbury2021mlperftiny]. CIFAR-10 [krizhevsky2009cifar]. Fashion-MNIST
[xiao2017fashion]. PASCAL VOC [everingham2010voc]. FOMO [edgeimpulse2022fomo]. UniMiB-SHAR [micucci2017unimib].
MIT-BIH [moody2001mitbih], the inter-patient split [dechazal2004ecg] and the AAMI classes [aami2012ec57].
scikit-learn and its Digits set [pedregosa2011sklearn].

## Not written yet

- Energy against the current kernels (the November runs used the earlier ESP-NN).
- Final version: keep the abstract within 250 words (the venue's limit, to check).
- Spanish version of the whole text (the abstract first), then LaTeX with `references.bib`.
- Check the `verify` entries of `references.bib`; decide the title and the author order.
