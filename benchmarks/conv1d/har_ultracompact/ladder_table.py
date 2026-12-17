"""
ladder_table.py -- the latency tables of the HAR and ECG READMEs (section "Binary vs INT8 on real boards"), read from
the result JSONs, never typed: every rung of the precision ladder per chip, weights in flash, then the RAM variant of
the main comparison (TFLite INT8 and SYMBEX).

    python ladder_table.py --bench har            # har_ultracompact/results
    python ladder_table.py --bench ecg            # ecg_mitbih/results, the RR networks (the README's main ones)

Rungs (median ms, mean ± sample std over the seeds found; "-" when not measured):
    FP32        TFLite Micro float (har_tflite.py / ecg_tflite.py --float)
    INT8        TFLite Micro INT8: ESP-NN 1.6.0 on the ESP32 / S3 (files *_espnn160), CMSIS-NN on the M33, reference
                kernels on the Hazard3
    ESP-DL      ESP-DL 3.x (har_espdl.py / ecg_espdl.py), ESP32 and S3 only
    QAT 8/4/2   tools/lowbit INT8 / INT4 / INT2 QAT on ESP-NN (labels only, seed 42: a ranking, not a 3-seed result)
    bits        SYMBEX, all binary, first layer as bit planes
    ±1 bytes    SYMBEX, all binary, first-layer weights as +1 / -1 bytes (only measured on the December library for HAR)
    int8 first  SYMBEX with an int8 first layer
    vertical    SYMBEX vertical 1D engine (S3 only, weights in flash, *_vertical_v1d.json): bits / int8 first
SYMBEX results are the December library: chip_*_v1d.json (library with the vertical 1D engine, Dec 13), else *_pie1d.json
(S3 PIE 1D int8 first layer), else *_mac16.json (ESP32 MAC16 first layer), else *_dec13.json.
Every SYMBEX run must be 100 % equal to the simulation and every TFLite run equal to the PC interpreter; others are
flagged with [X].
"""
import argparse
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = {
    "har": dict(results=os.path.join(HERE, "results"), nets=["min", "max10", "max5", "max"],
                names=dict(min="xs", max10="s", max5="m", max="l"), sfx=""),
    "ecg": dict(results=os.path.join(HERE, "..", "ecg_mitbih", "results"), nets=["s", "m", "l"],
                names=dict(s="s", m="m", l="l"), sfx="_rr"),
}
CHIPS = dict(esp32="ESP32", s3="ESP32-S3", pico2_arm="Pico 2 M33", pico2_riscv="Pico 2 Hazard3")
POPCOUNT = dict(esp32=dict(flash="swar", ram="lut16"), s3=dict(flash="swar", ram="swar"),
                pico2_arm=dict(flash="lut16", ram="lut16"), pico2_riscv=dict(flash="lut16", ram="lut16"))
SEEDS = (42, 43, 44)
FLAGS = []


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def stat(values):
    """'mean ± sd' (n - 1) or the single value; '-' when nothing was measured"""
    if not values:
        return "-", None
    m = statistics.mean(values)
    if len(values) == 1:
        return f"{m:.3f} (1 seed)", m
    s = statistics.stdev(values)
    return f"{m:.3f} ± {s:.3f}" + ("" if len(values) == 3 else f" ({len(values)} seeds)"), m


def tflite(res, chip, net, sfx, weights, precision):
    """TFLite Micro medians over the seeds (INT8: ESP-NN 1.6.0 files on the ESP chips)"""
    out = []
    for seed in SEEDS:
        tag = f"_s{seed}" if seed != 42 else ""
        ram = "_ram" if weights == "ram" else ""
        if precision == "fp32":
            names = [f"tflite_{chip}_{net}_s{seed}{sfx}{ram}_fp32.json", f"tflite_{chip}_{net}{tag}{sfx}{ram}_fp32.json"]
        elif chip in ("esp32", "s3"):
            names = [f"tflite_{chip}_{net}_s{seed}{sfx}{ram}_espnn160.json"]
        else:
            names = [f"tflite_{chip}_{net}_s{seed}{sfx}{ram}.json", f"tflite_{chip}_{net}{tag}{sfx}{ram}.json"]
        for n in names:
            d = load(os.path.join(res, chip, n))
            if d:
                if d.get("equal_to_pc", 100.0) < 100.0:
                    FLAGS.append(f"{chip}/{n}: equal to the PC interpreter {d['equal_to_pc']} %")
                out.append(d.get("median_ms", d.get("latency_ms")))
                break
    return out


def espdl(res, chip, net, sfx):
    out = []
    for seed in SEEDS:
        for n in (f"espdl_{chip}_{net}_s{seed}{sfx}_flash.json", f"espdl_{chip}_{net}{sfx}_s{seed}_flash.json"):
            d = load(os.path.join(res, chip, n))
            if d:
                f = d["flash"]
                if f.get("equal_classes", f.get("equal_outputs")) != d.get("windows", 1000):
                    FLAGS.append(f"{chip}/{n}: ESP-DL chip classes differ from its simulation")
                out.append(f["median_ms"])
                break
    return out


def qat(res, chip, net, sfx):
    """{bits: latency} of the seed-42 low-bit QAT rungs"""
    d = load(os.path.join(res, chip, f"lowbit_esp_nn_{net}{sfx}_{chip}_flash_nodistill.json")) or []
    out = {}
    for r in d:
        if r.get("equal", 100.0) < 100.0 or r.get("c_exact", 100.0) < 100.0:
            FLAGS.append(f"{chip} {net} {r['model']}: not exact")
        out[r["bits"]] = r["latency_ms"]
    return out


def symbex(res, chip, net, sfx, kind, weights, engine=""):
    """SYMBEX medians over the seeds, December library only; engine "_vertical" reads the vertical 1D engine"""
    out = []
    for seed in SEEDS:
        folder = {"bits": f"{net}_binary_e100_s{seed}{sfx}", "bytes": f"{net}_binary_e100_s{seed}_bytes",
                  "int8": f"{net}_int8_e100_s{seed}{sfx}"}[kind]
        base = os.path.join(res, chip, folder, f"chip_{chip}_{POPCOUNT[chip][weights]}_{weights}_mask{engine}")
        for tag in (("_v1d",) if engine else ("_v1d", "_pie1d", "_mac16", "_dec13")):
            d = load(base + tag + ".json")
            if d:
                if d["equal_simulation"] < 100.0:
                    FLAGS.append(f"{base}{tag}: equal to the simulation {d['equal_simulation']} %")
                out.append(d["median_ms"])
                break
    return out


def table(bench, weights):
    b = BENCH[bench]
    res = b["results"]
    for chip, label in CHIPS.items():
        esp = chip in ("esp32", "s3")
        if weights == "ram" and not esp:
            continue
        cols = ["Network"] + (["FP32"] if weights == "flash" else []) + ["TFLite INT8"]
        if weights == "flash" and esp:
            cols += ["ESP-DL", "QAT INT8 (s42)", "QAT INT4 (s42)", "QAT INT2 (s42)"]
        vert = chip == "s3" and weights == "flash"
        cols += ["SYMBEX bits", "±1 bytes", "int8 first"] + (["vertical bits", "vertical int8 first"] if vert else [])
        cols += ["best SYMBEX vs TFLite INT8"]
        print(f"\n### {label}, weights in {weights} (median ms)\n")
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for net in b["nets"]:
            row = [b["names"][net] + (f" ({net})" if b["names"][net] != net else "")]
            if weights == "flash":
                row.append(stat(tflite(res, chip, net, b["sfx"], weights, "fp32"))[0])
            t, tm = stat(tflite(res, chip, net, b["sfx"], weights, "int8"))
            row.append(t)
            if weights == "flash" and esp:
                row.append(stat(espdl(res, chip, net, b["sfx"]))[0])
                q = qat(res, chip, net, b["sfx"])
                row += [f"{q[k]:.3f}" if k in q else "-" for k in (8, 4, 2)]
            best = []
            for kind in ("bits", "bytes", "int8"):
                s, m = stat(symbex(res, chip, net, b["sfx"], kind, weights))
                row.append(s)
                if m is not None:
                    best.append(m)
            for kind in (("bits", "int8") if vert else ()):
                s, m = stat(symbex(res, chip, net, b["sfx"], kind, weights, "_vertical"))
                row.append(s)
                if m is not None:
                    best.append(m)
            row.append(f"**{tm / min(best):.2f}×**" if best and tm else "-")
            print("| " + " | ".join(row) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bench", choices=sorted(BENCH), required=True)
    args = ap.parse_args()
    table(args.bench, "flash")
    table(args.bench, "ram")
    print("\nChecks: " + ("every run exact" if not FLAGS else "\n  [X] " + "\n  [X] ".join(FLAGS)))


if __name__ == "__main__":
    main()
