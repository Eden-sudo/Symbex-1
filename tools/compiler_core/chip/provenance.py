"""
Where a measurement came from, written into every result file so a table can say how current it is.

    provenance(**extra) -> dict(date, commit, lib_commit, lib_dirty, **extra)

date        the day of the run (ISO, local time)
commit      the repository's HEAD when it ran
lib_commit  the last commit that changed lib_symbex (the engine the chip ran)
lib_dirty   True when lib_symbex had uncommitted changes: the commit alone does not describe that build

Each field is None when git is not available (a copy of the repository without .git).

    platformio_packages(project_dir) -> ["espressif32 @ 7.1.3", "framework-espidf @ 4.60100.0", ...,
                                         "espressif/esp-nn @ 1.6.0"]

the platform, frameworks and compilers PlatformIO resolved for a firmware project (None without pio), plus the
ESP-IDF managed components of its dependencies.lock (idf_components below): pass it as
provenance(platform=...) so a speed change between two runs can be traced to a toolchain change.

    idf_components(project_dir) -> {"espressif/esp-nn": "1.6.0", "espressif/esp-tflite-micro": "1.4.1", ...}

the ESP-IDF managed components the build resolved, read from the project's dependencies.lock (None if missing).
A loose version ("*", or a dependency of a dependency) is replaced by the newest one at build time: esp-nn 1.4.1
-> 1.6.0 came in this way between Oct 27 and Dec 9, 2026 (TFLite Micro INT8 on the ESP32-S3, weights in RAM:
0.887 -> 0.375 ms), so record it with every ESP result.
"""
import datetime
import os
import subprocess

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
LIB = os.path.join("Symbex1_PIO", "lib", "lib_symbex")


def _git(*args):
    try:
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance(**extra):
    dirty = _git("status", "--porcelain", "--", LIB)
    return dict(date=datetime.date.today().isoformat(),
                commit=_git("rev-parse", "--short=12", "HEAD"),
                lib_commit=_git("log", "-1", "--format=%h", "--abbrev=12", "--", LIB),
                lib_dirty=None if dirty is None else bool(dirty),
                **extra)


def platformio_packages(project_dir):
    try:
        out = subprocess.run(["pio", "pkg", "list", "-d", project_dir], capture_output=True, text=True, check=True,
                             timeout=120).stdout
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    keep = []
    for name, version in (idf_components(project_dir) or {}).items():
        if name != "idf":                              # ESP-IDF itself is framework-espidf above
            keep.append(f"{name} @ {version}")
    for line in out.splitlines():
        name = line.lstrip("├└─│ ").split(" (required")[0].strip()
        if line.startswith("Platform "):
            keep.append(name[len("Platform "):])
        elif name.startswith(("framework-", "toolchain-")):
            keep.append(name)
    return keep or None


def idf_components(project_dir):
    path = os.path.join(project_dir, "dependencies.lock")
    if not os.path.exists(path):
        return None
    found, name = {}, None
    for line in open(path):                            # plain reading: "  espressif/esp-nn:" ... "    version: 1.6.0"
        if line.startswith("  ") and not line.startswith("   ") and line.rstrip().endswith(":"):
            name = line.strip()[:-1].strip("'\"")
        elif name and line.startswith("    version:"):
            found[name] = line.split(":", 1)[1].strip().strip("'\"")
        elif not line.startswith(" "):
            name = None
    return found or None
