"""
reorganize_results.py -- move a benchmark's result files from method folders (results/tflite/, results/symbex/ ...)
to chip folders (results/<chip>/), with git mv, keeping every file name.

    python tools/dev/reorganize_results.py benchmarks/mlp/mlp_fashion/results            # table only, nothing moved
    python tools/dev/reorganize_results.py benchmarks/mlp/mlp_fashion/results --apply    # git mv every file

The chip folder comes from the file name (tools/compiler_core/results_layout.py: chip_of). Only the files directly
inside the method folders move (--from, default tflite symbex lowbit espdl); sub-folders (one per training run) and
other folders (energy/, sizing/, earlier/ ...) are left as they are. Untracked files are refused (commit or move them
first); an existing destination is refused: nothing is ever overwritten.
"""
import argparse
import collections
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from compiler_core.results_layout import chip_of   # noqa: E402


def plan(results, folders):
    moves, untracked = [], []
    for folder in folders:
        src_dir = os.path.join(results, folder)
        if not os.path.isdir(src_dir):
            continue
        tracked = set(subprocess.run(["git", "ls-files", "."], cwd=src_dir, capture_output=True, text=True,
                                     check=True).stdout.split())
        for name in sorted(os.listdir(src_dir)):
            src = os.path.join(src_dir, name)
            if not os.path.isfile(src):
                continue
            (moves if name in tracked else untracked).append((src, os.path.join(results, chip_of(name), name)))
    return moves, untracked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="a benchmark's results folder")
    ap.add_argument("--from", dest="folders", nargs="+", default=["tflite", "symbex", "lowbit", "espdl"],
                    help="method folders whose files move (default: tflite symbex lowbit espdl)")
    ap.add_argument("--apply", action="store_true", help="git mv the files (default: only print the table)")
    args = ap.parse_args()

    moves, untracked = plan(args.results, args.folders)
    clash = [d for _, d in moves if os.path.exists(d)]
    dests = collections.Counter(d for _, d in moves)
    clash += [d for d, n in dests.items() if n > 1]
    rel = lambda p: os.path.relpath(p, args.results)   # noqa: E731
    for src, dst in moves:
        print(f"{rel(src):<70} -> {rel(dst)}")
    print("\nfiles per folder:", dict(sorted(collections.Counter(rel(d).split(os.sep)[0] for _, d in moves).items())))
    if untracked:
        print(f"\n[X] {len(untracked)} untracked file(s) (commit or move them first):")
        for src, _ in untracked:
            print("   ", rel(src))
    if clash:
        print(f"\n[X] {len(clash)} destination(s) already exist or repeat: nothing moved")
        for d in sorted(set(clash)):
            print("   ", rel(d))
    if untracked or clash:
        sys.exit(1)
    if not args.apply:
        print(f"\n{len(moves)} file(s) would move; --apply to git mv them")
        return
    for src, dst in moves:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        subprocess.run(["git", "mv", src, dst], check=True)
    for folder in args.folders:   # an emptied method folder goes away (git mv leaves it only if it held nothing else)
        d = os.path.join(args.results, folder)
        if os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
    print(f"\n{len(moves)} file(s) moved with git mv")


if __name__ == "__main__":
    main()
