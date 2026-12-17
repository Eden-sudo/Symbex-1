# Reproduction check, December 9, 2026

784-128-512-10 retrained on master `4953550` with the same recipe (15 epochs, seeds 42-44, FP32 sha256 86a2c405...),
both recipes, then measured on four cores (labels-only exports; weights in flash and in RAM; 1,000 test images).

- `sizing_128_512_nodistill.json` / `sizing_128_512_distill.json`: validation and test, 3 seeds.
- `h128_512_s<seed>_nodistill_<board>_<popcount>_<weights>_mask.json`: chip results (AND arithmetic), every one equal to
  the integer simulation 100 %.
- `h128_512_s<seed>_nodistill_export.json`: export (C exactness 100 %).

Same as before except two numbers, updated in the benchmark README: ESP32 weights in flash 3.546 -> 3.404 ms, and the
distillation test 86.83 +- 0.14 -> 86.99 +- 0.09 (the earlier one used the threshold start fixed in PR #218).
The same models are on Hugging Face: https://huggingface.co/symbex-lab/symbex-mlp-fashion
