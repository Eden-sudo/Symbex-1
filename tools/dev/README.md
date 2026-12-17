# Development tools

Tools that measure the chips, the library and the training, to decide with numbers: which way of counting bits a chip
should use, where the time of a network goes, how fast the CDT trains and whether its bits stay free. Run them from this
folder.

## count_bench.py — the raw arithmetic of a chip

Every way of counting bits that the chip has (native popcount, 8- or 16-bit tables, SWAR, the ESP32-S3's SIMD unit...)
against int8 multiply-accumulate, on the same convolution pattern and several window sizes.

```
python count_bench.py                                   # this PC (x86)
python count_bench.py --board s3 --port /dev/ttyUSB0    # a board: esp32 or s3
```

Prints the cycles per output of every method and the "binary / int8" comparison, and saves the fastest method per window
size in `../chip_profiles/count_<chip>.json`: the HAL's choice per chip, and the latency predictor of the sizing studies
in `benchmarks/`, read these profiles.

## fine_profile.py — where the time of a network goes, on the chip

Runs an exported model (a run folder of the CDT or of a benchmark: an MLP, a 1D or a 2D convolution) on the board
and times every step (layer) with the CPU cycle counter. For 2D convolutions it also builds lib_symbex with cycle
counters inside its layers and times every library function.

```
python fine_profile.py <export folder> --board s3 --port /dev/ttyUSB0 --plain     # latency per layer, no counters
python fine_profile.py <export folder> --board s3 --port /dev/ttyUSB0             # + time per library function
python fine_profile.py <export folder> --board esp32 --port /dev/ttyUSB0 --popcount lut16 --weights ram
python fine_profile.py <export folder> --board s3 --port /dev/ttyACM0 --usb --header <chip run>/src/model_symbex.h \
    --json <out.json>                                                              # S3 native USB; save the steps
```

`--plain` gives the latency to report (the normal library). Without it, every part of the library (thermometer, window
copy, bit count, thresholds, OR pool, OR shortcut, classifier) with its ms per image, % of the time, calls and cycles per
call; the counters' own cost is subtracted. `--header` profiles another header than the export's (e.g. the one a chip
run measured), `--json` writes the steps (and functions) to a new file (never overwrites).

What depends on the architecture lives in `profile_arch/`, one module per architecture (`mlp`, `conv1d`, `conv2d`):
how to recognize its header (`matches`), its name, and whether the library has counters inside its layers (`FINE`,
only `conv2d` today). A new architecture is a new module there.

## train_bench.py — how fast the CDT trains, and what it uses

Trains the binary ResNet-8 of `benchmarks/conv2d/cnn_cifar_resnet8` with the training step of the CDT's boolean method for a
few hundred steps, in several configurations, and measures images per second, GPU utilization and memory, CPU (the whole
process tree, data loader workers included), threads, processes, RAM, start-up time and total time.

```
python train_bench.py                                   # cpu loader, data on the GPU, batch 512, CUDA graphs, ...
python train_bench.py --parallel 1 2 3                  # several trainings at once
TORCHINDUCTOR_COMPILE_THREADS=4 python train_bench.py --parallel-config gpu+graphs --parallel 1 2 3
```

It measures speed only: before a configuration goes into the CDT, its final accuracy is checked with a full training.
What it found on the RTX 4000 Ada: data on the GPU 1.23×, CUDA graphs 2.45×; bf16, `channels_last` and batches of 512 do
not help a network this small; with CUDA graphs, several trainings at once add nothing (one already gets what the GPU
gives).

Results of all three: `runs/` (not published).

## The library tests

Not here, next to the library: `python ../../Symbex1_PIO/lib/lib_symbex/tests/run_tests.py` (every function of
lib_symbex against numpy, with four hardware layers; `--stress` adds sanitizers and boundary sizes), and `pytest` from the
repository root (the Python export and the C engine against numpy references).

## docs_charts.py — the charts of docs/

Reads the result files of the benchmarks (`benchmarks/*/results/`) and draws the charts of [`docs/`](../../docs/) as SVG
(light and dark), with plain Python: no plotting library needed.

```
python docs_charts.py      # writes docs/assets/*.svg and prints every number with the file it came from
```

Run it again after a benchmark is re-measured.

## binary_health.py — are the trained bits still free to flip?

The straight-through sign gives no gradient to a latent 1-bit weight beyond |w| > 1: once Adam pushes it past 1, its bit
is frozen for the rest of the training (52 % of the binary ResNet-8's weights, November 2026). This reads the
checkpoints already in `runs/` and prints, per file, the % of weights beyond 1 and the largest |w|. New trainings write
the same numbers (`binary_health`) into their `train.json`; `[training] clip_latent = true` (CDT) or `--clip`
(ECG, FOMO, `resnet8_symbex.py`) clamps the latent weights to [-1, 1] after every step. `tests/test_training_health.py`
trains every benchmark's model a few steps and checks it.

```
python binary_health.py                                          # every runs/**/*.pth under benchmarks/
python binary_health.py ../../benchmarks/conv1d --limit 5 --tensors   # files above 5 %, one line per tensor
```

An int8 layer is counted too (the checkpoint does not say which tensors are 1-bit): read it with `--tensors`.

## results_age.py — how current is every result?

A SYMBEX number measured before a change of lib_symbex may not be what the library gives today. For every result JSON
under `benchmarks/`, the day it was measured and how many lib_symbex commits came after it. Files that record
`provenance` (date, repository commit, lib_symbex commit: `compiler_core/chip/provenance.py`) are dated by their own run;
older files by their last commit, which is when the number reached the repository (the measurement may be some days
older). TFLite, low-bit (also the earlier `int4_` / `int8_` files), random forest and ultracompactBNN files do not run lib_symbex and are not counted as SYMBEX.

```
python results_age.py                          # one line per benchmark folder
python results_age.py --files --stale          # every SYMBEX file with library commits after it
python results_age.py --files --match resnet8  # one benchmark, one line per file
```

A library commit after a result does not mean the number changed (most commits add code another network uses): it says
which results to re-measure before a table calls them current.
