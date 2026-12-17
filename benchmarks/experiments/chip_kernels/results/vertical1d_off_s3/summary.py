"""Vertical 1D engine off the S3 (Dec 16, 2026). HAR / ECG off the S3: standard vs vertical 1D engine, weights in flash, mean +- sd (n - 1) over seeds, exactness.
first = 'binary' (fully binary, 1-bit first layer) or 'int8' (mixed: int8 first layer)."""
import glob, json, os, re, statistics as st, sys
BOARDS = ("esp32", "pico2_arm", "pico2_riscv")
rows = {}
for p in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*_flash_mask*.json")):
    # file name: <bench>_<net>_<first>_e100_s<seed>[_rr]_<board>_lut16_flash_mask[_vertical].json
    m = re.match(r"(har|ecg)_(\w+?)_(binary|int8)_e100_s(4[234])(?:_rr)?_(.+)\.json$", os.path.basename(p))
    if not m:
        continue
    bench, name = m.group(1), m.group(5)
    board = next((b for b in BOARDS if name.startswith(b + "_")), None)
    if board is None or not (name.endswith("_flash_mask") or name.endswith("_flash_mask_vertical")):
        continue
    d = json.load(open(p))
    eng = "vertical" if name.endswith("_vertical") else "standard"
    ms = d.get("median_ms") or d.get("latency_ms", {}).get("median") or d.get("ms")
    rows.setdefault((bench, m.group(2), m.group(3), board), {}).setdefault(eng, []).append((ms, d.get("equal_simulation")))
out = []
print(f"{'bench':5} {'net':6} {'first':6} {'board':12} {'n':>3} {'standard ms':>18} {'vertical ms':>18} {'speed-up':>8}  exact")
for k in sorted(rows):
    r = rows[k]; s = [x for x, _ in r.get("standard", []) if x]; v = [x for x, _ in r.get("vertical", []) if x]
    ex = all(e in (100.0, 100, True) for _, e in r.get("standard", []) + r.get("vertical", []))
    f = lambda t: f"{st.mean(t):.3f} ± {st.stdev(t) if len(t) > 1 else 0:.3f}" if t else "-"
    sp = st.mean(s) / st.mean(v) if s and v else None
    print(f"{k[0]:5} {k[1]:6} {k[2]:6} {k[3]:12} {min(len(s), len(v)):>3} {f(s):>18} {f(v):>18} {(f'{sp:.2f}x' if sp else '-'):>8}  {ex}")
    out.append(dict(bench=k[0], net=k[1], first_layer=k[2], board=k[3], seeds=min(len(s), len(v)),
                    standard_ms=s, vertical_ms=v, speedup=sp, exact_all=ex))
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
