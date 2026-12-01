# experiments -- ideas measured before they reach the CDT

New ideas start here: a study on the PC, a small firmware on the chips. They go into the CDT or `lib_symbex` only
once the experiments show they really work. One folder per question, each with its own README, scripts and
`results/`:

| Folder | Question | What we found |
|---|---|---|
| [`pair_bits/`](pair_bits/) | does a *pair* of bits per neuron help a fully binary network learn? | yes, on the activations: +2 to +3 points at the same memory (MLP and ResNet-8) |
| [`training_gap/`](training_gap/) | how much of the binary ResNet-8's loss is training, and how much capacity? | mostly capacity; Bop +2.5, twostep +2.35; width, depth (1-3-3: 77.3 %), shortcuts (addpool +1.5, the 1×1 costs ~3.2 ms on the chip), int8 classifier +2.8; padding, BatchNorm, block order: nothing |
| [`chip_kernels/`](chip_kernels/) | which counting and int8 kernels are fastest on each chip? | `pie_swar`, AND + PIE, the vertical count, the int8 stem (faster only with SIMD) |
| [`vertical1d/`](vertical1d/) | does the vertical engine speed up the binary 1D convolutions on the ESP32-S3? | yes on long layers: HAR 1.26-1.87× faster whole network, exact, 1.85-3.52× vs TFLite INT8 (was 1.47-1.90×), for 7-19 KB more RAM |
| [`tiny_llm/`](tiny_llm/) | does a small language model still write stories with 1-bit weights (int8 activations), integers only, exact in C? | yes on the PC: 15.7 M parameters, 90 % of them 1-bit, perplexity 4.58 (fp32 3.67), integer model = float, C exact on every score; 3.55 MB; ESP32-S3: exact, 8.28 tokens/s on lib_symbex's 8-bit x 1-bit kernel (seed 42) |
| [`rnn_probe/`](rnn_probe/) | in a fully binary recurrent network, does a flipped bit grow step after step? | no explosion: the damage settles at ~9 % of the state; but 1 % of the state flipped changes 28 % of the predictions (int8 0.07 %) at the same accuracy; a margin loss brings it to 9 %. Binary RNNs stay out of the CDT |
| [`damage_probe/`](damage_probe/) | does a cheap measure on a trained model (one-shot damage per layer) tell where extra bits help after training? | not in general (8 parts, 3 seeds, rules written before measuring): no cheap measure ranks tiny_llm's changes like training (CDT cosine Spearman 0.24; a short fine-tune ranks right but costs 11-17 % of a run); in ResNet-8 the sum of single-layer drops ranks configurations with the same number of binary layers (0.67-0.84, ceiling 0.86-0.92) and finds the stem; additivity depends on the statistic (accuracy 0.45, mean loss 0.92-0.98, median 2.1-3.1); block 0's one-shot damage comes from a weak residual, but fixing it does not improve the trained model; same bytes elsewhere: tiny_llm "bytes, not where", ResNet-8 mixed (stem yes, middle layers tie). The CDT's `estimate` stays as is |
| [`test_math/`](test_math/) | does the step function's value at zero, H(0), matter in a trained binary network? | yes in convolutions: ~1 % of neurons tie, and H(0) = 0 instead of 1 changes 9-26 % of the predictions (ResNet-8 −4.5 points); the MLP barely moves (0.05 % ties) |
| [`other_probes/`](other_probes/) | single questions: PopLUT weight codebooks, arithmetics on the GPU | |

Every study follows the rules of the benchmarks: seeds 42, 43 and 44, choices made on a validation split of the
training data (the test set is never read here), means ± standard deviation; single-seed numbers are rankings. Chip
measurements check every method against plain C on the chip.

Run each script from its own folder, in `benchmarks/env_bench` (or the main `.venv`), for example:

```
cd training_gap && python train_gap_study.py --model binary --seeds 42 43 44
cd chip_kernels && python int8_first_bench.py --port /dev/ttyACM0
```
