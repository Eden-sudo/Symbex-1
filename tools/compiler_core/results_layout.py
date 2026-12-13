"""results_layout.py -- where a benchmark result file lives: results/<chip>/<name>.

One rule for every benchmark: the chip folder comes from the file name itself, so writers and readers agree without
passing the board around. The name keeps the method, network, seed and chip (tflite_s3_h128_512_ram.json); the folder
only groups the files of one chip, so boards can be measured in parallel without sharing a folder.

    pc/           results of the integer simulation / training on the PC (train, estimate, export, *_pc*)
    esp32/ s3/ pico2_arm/ pico2_riscv/ uno/   results measured on that board
    studies/      tables built from several chips or several runs (lowbit_study.json, lowbit_ablation.json, ...)

Folders that are not per-chip (energy/, sizing/, earlier/, cv/ ...) are left as they are.

Writers call results_file(base, name) (always the new place); readers call find_result(base, name), which also finds
an older copy in a method folder (results/tflite/<name>, the layout before December 2026), so they work with both.
"""
import glob
import json
import os
import re

CHIPS = ("pc", "pico2_arm", "pico2_riscv", "esp32", "s3", "uno")   # "pc" first: espdl_pc_<shape>_esp32.json is a PC
                                                                  # simulation for the ESP32, a PC result
PC_SUFFIXES = re.compile(r"_(train|estimate|export)(_[^/]*)?\.json$|(^|_)valsplit(_|\.json$)")
STUDY = "studies"
OLD_FOLDERS = ("tflite", "symbex", "lowbit", "espdl")   # the layout before Dec 2026: one folder per method


def chip_of(name):
    """Folder for a result file name: a chip in CHIPS, or "studies" when the name names no chip (several-chip tables)."""
    stem = os.path.basename(name)
    stem = stem[:-5] if stem.endswith(".json") else stem
    for chip in CHIPS:
        if re.search(rf"(^|_){chip}(_|$)", stem):
            return chip
    if PC_SUFFIXES.search(os.path.basename(name)):
        return "pc"
    return STUDY


def results_file(base, name, folder=None):
    """Path where result `name` is WRITTEN under the results folder `base` (folder: force one). Always the new layout;
    the folder is created."""
    path = os.path.join(base, folder or chip_of(name), os.path.basename(name))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def find_result(base, name, folder=None):
    """Path of result `name` to READ: the new layout, or else an older copy in a method folder (results/tflite/<name>,
    the layout before December 2026). Returns the new path when neither exists (the caller reports it missing)."""
    new = os.path.join(base, folder or chip_of(name), os.path.basename(name))
    if os.path.exists(new):
        return new
    old = [p for p in (os.path.join(base, f, os.path.basename(name)) for f in OLD_FOLDERS) if os.path.exists(p)]
    return old[0] if old else new


def results_glob(base, pattern):
    """Every result file matching `pattern` (a file-name pattern), new and old layout, sorted, no duplicates.
    Only the chip folders, studies/ and the old method folders: earlier/, energy/, sizing/... are other results."""
    found = []
    for folder in CHIPS + (STUDY,) + OLD_FOLDERS:
        found += glob.glob(os.path.join(base, folder, pattern))
    return sorted(set(found))


def write_json(path, obj, indent=1):
    """Write a result JSON atomically (a temporary file, then rename): two boards measured in parallel that write the
    same PC result never leave a half-written file, and a reader never sees one."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)
    return path
