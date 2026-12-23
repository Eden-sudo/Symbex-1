# Contributors

- **Carlos Duarte (Edén)**, Panama, [Eden-sudo](https://github.com/Eden-sudo): creator and lead. Design of the method,
  the C engine and its vertical engine, the compiler (CDT), the benchmarks and the chip measurements.
- **Obed Gonzales**, [Obed0101](https://github.com/Obed0101): the Python test suite; the ternary method, from the compiler
  to its C kernel; the first INT4 / INT2 baselines and the accuracy-against-bytes Pareto; the fix of a validation / test
  leak in the compiler; building blocks for multiclass FOMO; for the small language model, its tests, factored
  binary layers and host tools (sampling, chat, sensor data, checkpoint import, memory budgets, energy per token); host
  tests on macOS; automated code review with MendCode.
- **Abrahan Aparicio**, [abrahandejesusaparicio-code](https://github.com/abrahandejesusaparicio-code): person detection
  (FOMO) on the classic ESP32: measurements over 3 seeds, detection-score tests, the fixed validation split that
  removed a data leak, and the binary and INT8 retraining on it; the export fix that lets the board check FOMO grids;
  review of the 1D convolution kernels (found an integer overflow); the 260K language model reproduced on a second
  ESP32.

To contribute, see [CONTRIBUTING.md](CONTRIBUTING.md). Spanish version: [CONTRIBUTORS.es.md](CONTRIBUTORS.es.md)
