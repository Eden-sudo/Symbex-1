# Contributing to SYMBEX-1

Thank you for helping. These rules keep master working and keep reviews possible for a small team.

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
- Tests leave the process as they found it: restore global state they change (torch threads, seeds, environment
  variables, the working directory).

## Before a merge

The maintainer merges the PR into an up-to-date copy of master and runs the whole `pytest -q` (and `run_tests.py`
for C) there. A PR whose checks fail on that merge waits until they pass.

## Code and results

The rules every benchmark follows (same architecture, the test set used once, same recipe, exact C, means ± standard
deviation over seeds 42, 43, 44) are in [docs/en/methodology.md](docs/en/methodology.md). Code, comments and commit
messages are in English.
