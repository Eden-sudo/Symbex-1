"""
reorganize_results.py -- move a benchmark's result files from method folders (results/tflite/, results/symbex/ ...)
to chip folders (results/<chip>/), with git mv, keeping every file name.

    python tools/dev/reorganize_results.py benchmarks/mlp/mlp_fashion/results            # table only, nothing moved
    python tools/dev/reorganize_results.py benchmarks/mlp/mlp_fashion/results --apply    # git mv every file
    python tools/dev/reorganize_results.py benchmarks/conv1d/har_ultracompact/results --subfolders --apply

The chip folder comes from the file name (tools/compiler_core/results_layout.py: chip_of). Only the files directly
inside the method folders move (--from, default tflite symbex lowbit espdl); other folders (energy/, sizing/,
earlier/ ...) are left as they are. Sub-folders of a method folder (one per training run: train.json, export.json,
chip_<board>_*.json) stay where they are, or with --subfolders are split by chip, keeping the folder name: a chip file to
results/<chip>/<run>/, every other file (training, export) to results/pc/<run>/. Untracked files are refused (commit or move them
first); an existing destination is refused: nothing is ever overwritten.
"""
import argparse
import collections
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from compiler_core.results_layout import STUDY, chip_of   # noqa: E402


def run_files(results, folder, sub):
    """(source, destination) of every file in a run sub-folder: chip files to <chip>/<sub>/, the rest to pc/<sub>/."""
    out = []
    for name in sorted(os.listdir(os.path.join(results, folder, sub))):
        src = os.path.join(results, folder, sub, name)
        if os.path.isfile(src):
            chip = chip_of(name)
            out.append((src, os.path.join(results, "pc" if chip == STUDY else chip, sub, name)))
    return out


def plan(results, folders, subfolders=False):
    moves, untracked = [], []
    for folder in folders:
        src_dir = os.path.join(results, folder)
        if not os.path.isdir(src_dir):
            continue
        tracked = set(subprocess.run(["git", "ls-files", "."], cwd=src_dir, capture_output=True, text=True,
                                     check=True).stdout.split())
        for name in sorted(os.listdir(src_dir)):
            src = os.path.join(src_dir, name)
            if os.path.isdir(src) and subfolders:
                for s, d in run_files(results, folder, name):
                    (moves if os.path.relpath(s, src_dir) in tracked else untracked).append((s, d))
                continue
            if not os.path.isfile(src):
                continue
            (moves if name in tracked else untracked).append((src, os.path.join(results, chip_of(name), name)))
    return moves, untracked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="a benchmark's results folder")
    ap.add_argument("--from", dest="folders", nargs="+", default=["tflite", "symbex", "lowbit", "espdl"],
                    help="method folders whose files move (default: tflite symbex lowbit espdl)")
    ap.add_argument("--subfolders", action="store_true",
                    help="also split the run sub-folders by chip: results/<chip>/<run>/ and results/pc/<run>/")
    ap.add_argument("--apply", action="store_true", help="git mv the files (default: only print the table)")
    args = ap.parse_args()

    moves, untracked = plan(args.results, args.folders, args.subfolders)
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
        for sub in (sorted(os.listdir(d)) if os.path.isdir(d) else []):
            if os.path.isdir(os.path.join(d, sub)) and not os.listdir(os.path.join(d, sub)):
                os.rmdir(os.path.join(d, sub))
        if os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
    print(f"\n{len(moves)} file(s) moved with git mv")


if __name__ == "__main__":
    main()
