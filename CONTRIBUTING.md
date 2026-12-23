# Contributing to SYMBEX-1

Thank you for helping. These rules keep master working and keep reviews possible for a small team.

## Setting up

- To run the tests (CPU): `python3 -m venv .venv && .venv/bin/pip install -r tests/requirements.txt`. The C tests also
  need gcc (or clang as gcc) on the PATH.
- To run the benchmarks (both sides, SYMBEX and TensorFlow Lite INT8): the `env_bench` environment, see
  [benchmarks/README.md](benchmarks/README.md).
- Python code keeps **Python 3.11** syntax (no features from 3.12 or later).

## Pull requests

- **At most 5 open pull requests per person.** Finish or close one before opening the next.
- **One topic per pull request.** Several small changes on the same topic go together in one PR, not in a stack of
  PRs that depend on each other.
- **The description says what you ran on your machine**, with the result lines:
  - `pytest -q` from the root: the **whole** suite, not only your new tests (a test that passes alone can break
    another one, as in #214);
  - `python Symbex1_PIO/lib/lib_symbex/tests/run_tests.py` when the PR touches C;
  - the board run (`tools/chip_test.py`) when the PR changes what runs on a chip: exact 100 % against the integer
    simulation.
- "Merge-ready" is written by a person who ran the checks above, not by an automatic tool.
- **Large data goes in its own PR**: when result files (JSON, logs) make the diff larger than ~4 MiB, put them in a
  separate data PR after the code PR (as #23 -> #24); very large diffs break the review.
- Tests leave the process as they found it: restore global state they change (torch threads, seeds, environment
  variables, the working directory).

## Boards

The same chip from another maker or board (and another PlatformIO platform version) can give a different speed. So:

- **Say which boards you ran it on** (chip, board model, platform version) and **which boards it should run on but
  you could not test** (for example: "not tested on the Pico 2, I do not have one").
- The reviewers run it again on their own boards to see the variation between boards and confirm the result. A
  board nobody on the team has is reported as "not tested" in the README, not left out.

## Before a merge

The maintainer merges the PR into an up-to-date copy of master and runs the whole `pytest -q` (and `run_tests.py`
for C) there. A PR whose checks fail on that merge waits until they pass.

## Experiments and results

The full rules are in [docs/en/methodology.md](docs/en/methodology.md). The short version:

- **Seeds 42, 43, 44**: a result is the mean ± standard deviation over the 3 seeds. One seed is a ranking, not a
  result.
- **Same architecture and same recipe** (epochs, seeds, data split, FP32 starting model) for every method compared.
- **Choose on validation, test once.** Every choice (checkpoint, threshold, variant) is made on a validation split
  carved out of the training data. The test set is scored once, at the end.
- **Write the rule before measuring**: in the README or the logbook, say what result counts as a gain (for example
  "beats the baseline by more than the larger standard deviation") before you run it. A rule that fails is reported
  as a negative result, not dropped.
- **Exact**: the compiled C (PC and chip) gives the same output as the integer simulation on 100 % of the inputs.
  A chip run that lost serial lines is never saved as a result.
- **Binary training health**: every binary recipe records `binary_health` and passes
  `tests/test_training_health.py`.
- **Estimates are labelled** "estimate" until a measurement confirms them.
- **Keep a logbook**: an experiment folder has a `LOGBOOK.md` (date, what was run, the command, the result, what was
  decided), as in `benchmarks/experiments/tiny_llm/LOGBOOK.md`. Results reach git as JSON files in `results/`; `runs/`
  stays out of git.

Code, comments and commit messages are in English.

## License

SYMBEX-1 is under the [Apache License 2.0](LICENSE). By opening a pull request you agree that your contribution is released
under the same license.
