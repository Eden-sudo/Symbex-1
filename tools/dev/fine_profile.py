"""
fine_profile.py -- where the time goes on the chip, step by step (every network) and function by function of
lib_symbex (the networks whose layers have counters).

    python fine_profile.py ../benchmarks/conv2d/cnn_cifar_resnet8/runs/w1_s44 --board s3 --port /dev/ttyUSB0
    python fine_profile.py <export folder> --board esp32 --popcount lut16 --weights ram
    python fine_profile.py <export folder> --board s3 --plain      # no counters: the latency to report, per step
    python fine_profile.py ../benchmarks/mlp/mlp_digits/runs/symbex_s42_h256_nd --board s3 --port /dev/ttyACM0 --usb \
        --header ../benchmarks/mlp/mlp_digits/runs/symbex_s42_h256_nd/chip_s3/src/model_symbex.h --json out.json

Takes an export made by the CDT (the folder with model_symbex.h and validation_x.u8): an MLP, a 1D or a 2D
convolution. What depends on the architecture (how to recognize its header, whether the library has counters inside
its layers) is in profile_arch/, one module per architecture. Builds the firmware chip/firmware/fine_profile.c, sends
--images validation images and prints:
    STEPS       the time of every step of the network (CPU cycle counter at the header's SYMBEX_MARK points)
    FUNCTIONS   (2D convolutions: the library built with -DSYMBEX_FINE_PROFILE) one block per part of the library:
                ms per image, share of the time, calls per image, cycles per call (thermometer, window copies,
                popcount of the window, the HAL's count of a whole layer, thresholds, OR pool, OR shortcut,
                classifier), and what is not inside any of them (loops, calls, the counters)
The counters cost a few cycles each (measured on the chip and subtracted): this latency is not the one to report;
the shares are. Normal measurements (cdt.py, chip_test.py) never include the counters. The step marks cost a few
cycles too (one counter read per step), even with --plain.
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))           # tools/: compiler_core
from compiler_core.chip.core import BOARD_MHZ, BOARDS, flash, lib_sources, open_port, read_line, wait_ready, write_project  # noqa
from compiler_core.chip.measure import USB_BOARDS, _build_flags                                                      # noqa
from profile_arch import detect                                                                                       # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export", help="export folder of a boolean network (model_symbex.h, validation_x.u8)")
    ap.add_argument("--board", choices=["esp32", "s3"], required=True)
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--images", type=int, default=100, help="validation images (default 100: the shares do not change)")
    ap.add_argument("--popcount", choices=["swar", "lut16"], default="swar")
    ap.add_argument("--weights", choices=["flash", "ram"], default="flash")
    ap.add_argument("--lib", default=os.path.normpath(os.path.join(HERE, "..", "..", "Symbex1_PIO", "lib", "lib_symbex")))
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--plain", action="store_true", help="the normal library (no counters): the latency to report")
    ap.add_argument("--usb", action="store_true", help="the ESP32-S3's native USB-Serial-JTAG port, not its UART")
    ap.add_argument("--header", default="",
                    help="the header to profile (default: <export>/model_symbex.h), e.g. the one a chip run measured")
    ap.add_argument("--json", default="", help="also write the steps (and functions) to this JSON file")
    args = ap.parse_args()
    header = args.header or os.path.join(args.export, "model_symbex.h")
    xs = os.path.join(args.export, "validation_x.u8")
    for p in (header, xs):
        if not os.path.exists(p):
            sys.exit(f"[X] {p} not found: give the folder of an export")
    if args.usb and args.board not in USB_BOARDS:
        sys.exit(f"[X] --usb: boards with a native USB-Serial-JTAG port only ({sorted(USB_BOARDS)})")
    if args.json and os.path.exists(args.json):
        sys.exit(f"[X] {args.json} exists: results are never overwritten")
    text = open(header).read()
    arch = detect(text)
    if arch is None:
        sys.exit("[X] unknown header: not an MLP, 1D or 2D convolution exported by the CDT (tools/dev/profile_arch)")
    fine = arch.FINE and not args.plain             # counters inside the library's layers (2D convolutions only)
    mhz = BOARD_MHZ[args.board]
    n_in = int(re.search(r"#define SYMBEX_MLP_N_INPUTS (\d+)", text).group(1))
    data = open(xs, "rb").read()
    n = min(args.images, len(data) // n_in)

    proj = os.path.join(args.export, f"{'fine' if fine else 'plain'}_profile_{args.board}")
    if not args.no_upload:
        defines = {"BAUD_RATE": args.baud}
        if args.usb:
            defines["SYMBEX_USB_SERIAL_JTAG"] = 1
        write_project(proj, args.board, args.port, lib_sources(args.lib), "fine_profile.c",
                      defines=defines, extra_files={"model_symbex.h": header},
                      build_flags=list(_build_flags(args.popcount, args.weights, "mask"))
                      + (["-DSYMBEX_FINE_PROFILE"] if fine else []),
                      sdkconfig_extra="CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y\n" if args.usb else "",
                      lib_path=args.lib)
        flash(proj, what=f"the fine profile to the {args.board}")
    s = open_port(args.port, args.baud, "usb" if args.usb else "rts")
    if args.usb:                                     # the board prints its ready lines after the host's 0x55
        t0 = time.time()
        while True:
            line = read_line(s)
            if "PROFILE ready" in line:
                ready = line
                break
            if not line:
                s.write(b"\x55")
            if time.time() - t0 > 60:
                sys.exit("[X] the board did not start (no 'PROFILE ready')")
    else:
        ready = wait_ready(s, "PROFILE ready")
    steps = {}
    while True:
        line = read_line(s)
        if line.startswith("STEP:"):
            i, name = line[5:].split("|", 1)
            steps[int(i)] = name
        elif line.startswith("STEPS:"):
            continue
        if line == "" and steps:
            break
    print(f"    board ready | {ready.split('|', 1)[1].strip() if '|' in ready else ''} | {arch.NAME}")
    totals = []
    for i in range(n):
        s.write(b"\xA5" + data[i * n_in:(i + 1) * n_in])
        t0 = time.time()
        while True:
            line = read_line(s)
            if line.startswith("R:"):
                totals.append(int(line[2:].split(",")[1]))
                break
            if time.time() - t0 > 30:
                sys.exit("[X] the board stopped answering")
        if (i + 1) % 25 == 0:
            print(f"      {i + 1}/{n} images")
    s.write(b"\x77")
    pf, st, imgs, cost = [], {}, 0, 0
    while True:
        line = read_line(s)
        if line.startswith("PF_IMG:"):
            imgs = int(line[7:])
        elif line.startswith("PF_COST:"):
            cost = int(line[8:])
        elif line.startswith("PF:"):
            name, cyc, calls = line[3:].rsplit("|", 2)
            pf.append((name, int(cyc), int(calls)))
        elif line.startswith("ST:"):
            i, us = line[3:].split("|")
            st[int(i)] = int(us)                    # CPU cycles, summed over the images
        elif line == "PF_END":
            break
    s.close()
    imgs = max(imgs, 1)
    step_ms = {i: st.get(i, 0) / imgs / (mhz * 1e3) for i in steps}
    total_ms = sum(step_ms.values())

    totals_ms = sorted(totals)[len(totals) // 2] / (mhz * 1e3) if totals else 0.0
    if args.plain:
        print(f"\n    LATENCY  ({args.board}, {mhz} MHz, {imgs} images, popcount {args.popcount}, weights in {args.weights}; "
              f"normal library, no counters): median {totals_ms:.3f} ms")
    elif not fine:
        print(f"\n    STEP PROFILE  ({args.board}, {mhz} MHz, {imgs} images, popcount {args.popcount}, weights in {args.weights};"
              f" normal library: {arch.NAME} has no counters inside its layers): median {totals_ms:.3f} ms")
    else:
        print(f"\n    FINE PROFILE  ({args.board}, {mhz} MHz, {imgs} images, popcount {args.popcount}, weights in {args.weights};"
              f" counters cost {cost} cycles each, subtracted)")
    print(f"\n    STEPS{'':45}{'ms/img':>9}{'%':>7}")
    print("    " + "-" * 62)
    for i in sorted(steps):
        ms = step_ms[i]
        print(f"    {steps[i][:48]:<50}{ms:>9.3f}{100 * ms / total_ms:>6.1f}%  " + "#" * int(round(25 * ms / total_ms)))
    print("    " + "-" * 62)
    print(f"    {'total' + (' (with the counters)' if fine else ''):<50}{total_ms:>9.3f}")
    root = os.path.normpath(os.path.join(HERE, "..", ".."))       # paths in the JSON relative to the repository
    out = {"export": os.path.relpath(os.path.abspath(args.export), root),
           "header": os.path.relpath(os.path.abspath(header), root), "arch": arch.NAME,
           "board": args.board, "mhz": mhz, "popcount": args.popcount, "weights": args.weights, "images": imgs,
           "counters": fine, "median_ms": round(totals_ms, 4),
           "steps": [{"step": steps[i], "ms": round(step_ms[i], 5)} for i in sorted(steps)], "functions": []}
    if fine:
        for name, cyc, calls in pf:
            if calls:
                net = max(cyc - calls * cost, 0)
                out["functions"].append({"function": name, "ms": round(net / imgs / (mhz * 1e3), 5),
                                         "calls_per_image": calls / imgs})
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"    -> {args.json}")
    if not fine:
        return

    print(f"\n    FUNCTIONS OF THE LIBRARY")
    measured = 0.0
    for name, cyc, calls in pf:
        if not calls:
            continue
        net = max(cyc - calls * cost, 0)
        ms = net / imgs / (mhz * 1e3)
        measured += ms
        print(f"\n    {name}")
        print(f"      ms per image     : {ms:9.3f}   ({100 * ms / total_ms:.1f}% of the time)  " + "#" * int(round(25 * ms / total_ms)))
        print(f"      calls per image  : {calls / imgs:9.0f}")
        print(f"      cycles per call  : {net / calls:9.1f}")
    rest = max(total_ms - measured, 0.0)
    print(f"\n    not inside any of them (loops, calls, the counters themselves)")
    print(f"      ms per image     : {rest:9.3f}   ({100 * rest / total_ms:.1f}% of the time)")


if __name__ == "__main__":
    main()
