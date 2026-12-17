"""
measure.py -- tests an exported model on the board (the CDT chip stage and tools/chip_test.py).

    generate_project(...)   ESP-IDF project with model_symbex.h, the lib_symbex sources and firmware/model_test.c
    measure_on_chip(...)    flashes it, streams the validation images over serial and reports what the chip
                            measured: equality with the integer simulation (must be 100%), accuracy, latency
                            (total and per layer) and RAM; with an INT8 reference, the same for it on the same images
"""
import numpy as np

from .core import AVR_BOARDS, BOARD_MHZ, BOARDS, PICO_BOARDS, flash, lib_sources, open_port, write_project

AVR_BAUD = 115200                          # an ATmega328P at 16 MHz is reliable at this speed, not at 921600


VERTICAL_ENGINES = ("vertical", "vertical_prepared", "vertical_compact")   # chip_test.py --engine, besides standard
AUTO_VERTICAL_BOARDS = {"s3"}              # engine "auto": the vertical engine where it is the fastest (the S3's PIE)
# a header carries the vertical engine: 2D networks (export/boolean.py), 1D layers (export/bool1d.py), dense layers
# (export/dense.py)
VERTICAL_MARKS = ("symbex_bool_net_run_vertical", "symbex_bool1d_conv_vertical", "symbex_dense_vertical")


def resolve_engine(engine, board, header_path):
    """engine "auto" -> "vertical" on the ESP32-S3 when the header carries the vertical engine (fully binary conv
    networks it can run, 2D or 1D), else "standard"; any other engine is returned as it is."""
    if engine != "auto":
        return engine
    with open(header_path) as f:
        text = f.read()                   # read once: a second f.read() would return '' and miss the 1D mark
    vertical = any(v in text for v in VERTICAL_MARKS)
    return "vertical" if board in AUTO_VERTICAL_BOARDS and vertical else "standard"
RAM_CODE_SECTIONS = (".iram1.symbex", ".time_critical.symbex")   # SYMBEX_FAST_CODE with -DSYMBEX_CODE_IN_RAM


def _elf32_sections_and_symbols(path):
    """an ELF32 little-endian file -> ({section index: name}, [(symbol name, section index, size)]). Read here, so no
    toolchain tool is needed; None for anything else"""
    import struct
    data = open(path, "rb").read()
    if data[:4] != b"\x7fELF" or data[4] != 1 or data[5] != 1:
        return None
    shoff, = struct.unpack_from("<I", data, 0x20)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x2E)
    secs = [struct.unpack_from("<IIIIIIIIII", data, shoff + i * shentsize) for i in range(shnum)]

    def text(table, at):
        return data[table + at:data.index(b"\0", table + at)].decode(errors="replace")
    names = {i: text(secs[shstrndx][4], sec[0]) for i, sec in enumerate(secs)}
    symbols = []
    for sec in secs:
        if sec[1] != 2:                                                # SHT_SYMTAB
            continue
        strtab = secs[sec[6]][4]                                       # sh_link: its string table
        for off in range(sec[4], sec[4] + sec[5], 16):
            st_name, _, st_size, _, _, st_shndx = struct.unpack_from("<IIIBBH", data, off)
            if st_name and st_size:
                symbols.append((text(strtab, st_name), st_shndx, st_size))
    return names, symbols


def ram_code_bytes(project_dir):
    """bytes of lib_symbex code the firmware runs from RAM (SYMBEX_FAST_CODE, hal/symbex_hal.h): the functions the
    object files put in those sections, at their size in the linked firmware.elf (functions the linker dropped do not
    count; alignment padding and literal pools do not either: ResNet-8 vertical on the S3, 4955 B counted against 5016 B
    of .iram0.text growth). None if the project was not built."""
    import glob
    import os
    build = glob.glob(os.path.join(project_dir, ".pio", "build", "*", "firmware.elf"))
    if not build:
        return None
    marked = set()
    for o in glob.glob(os.path.join(os.path.dirname(build[0]), "src", "**", "*.o"), recursive=True):
        r = _elf32_sections_and_symbols(o)
        if r:
            names, symbols = r
            marked |= {n for n, shndx, _ in symbols if names.get(shndx, "").startswith(RAM_CODE_SECTIONS)}
    r = _elf32_sections_and_symbols(build[0])
    if not r:
        return None
    return sum(size for n, size in {n: size for n, _, size in r[1] if n in marked}.items())


def _build_flags(popcount, weights, first_layer, engine="standard", code="flash", low_ram=False):
    """Compiler flags of the model test: popcount method, where the weights live, first-layer kernel (XNOR
    headers only; the AND arithmetic has a single one), engine of the fully binary conv headers (vertical:
    symbex_bool_vertical.h; vertical_prepared: the same with its lists and thresholds prepared in RAM;
    vertical_compact: the lists prepared, the thresholds compact), where the
    engine's inner loops run (code="ram": -DSYMBEX_CODE_IN_RAM, see SYMBEX_FAST_CODE in hal/symbex_hal.h);
    low_ram=True (vertical engines): -DSYMBEX_BOOL_VERTICAL_LOW_RAM, the low-RAM work block (tiles in groups)."""
    return ((["-DSYMBEX_POPCOUNT_NO_LUT16"] if popcount == "swar" else [])
            + (["-DSYMBEX_CODE_IN_RAM"] if code == "ram" else [])
            + (["-DSYMBEX_BOOL_VERTICAL"] if engine in VERTICAL_ENGINES else [])
            + (["-DSYMBEX_BOOL_VERTICAL_LOW_RAM"] if low_ram and engine in VERTICAL_ENGINES else [])
            + (["-DSYMBEX_BOOL_VERTICAL_PREPARED"] if engine == "vertical_prepared" else [])
            + (["-DSYMBEX_BOOL_VERTICAL_PREPARED_COMPACT"] if engine == "vertical_compact" else [])
            + (["-DSYMBEX_ROM="] if weights == "ram" else [])
            + (["-DSYMBEX_U8_SIMPLE"] if first_layer == "simple" else [])
            # planes: also the RP2350's bit-plane first-layer kernel (hal/rp2350; for AND headers too; no effect elsewhere)
            + (["-DSYMBEX_U8_PLANES", "-DSYMBEX_RP2350_U8_PLANES"] if first_layer == "planes" else []))


USB_BOARDS = {"s3"}                        # boards with a native USB-Serial-JTAG port (usb=True)
# flash_config="fast": the flash read in quad mode (QIO, the ESP-IDF default is DIO) and, on the ESP32-S3, the largest
# caches (32 KB instructions, 64 KB data; defaults 16 / 32 KB). Same code and results; flash-bound layers may run faster
FAST_FLASH_SDKCONFIG = {"esp32": "CONFIG_ESPTOOLPY_FLASHMODE_QIO=y\n",
                        "s3": "CONFIG_ESPTOOLPY_FLASHMODE_QIO=y\nCONFIG_ESP32S3_INSTRUCTION_CACHE_32KB=y\n"
                              "CONFIG_ESP32S3_DATA_CACHE_64KB=y\n"}


def generate_project(project_dir, header_path, lib_path, board, port, baud, popcount="lut16",
                     weights="flash", first_layer="mask", int8_path=None, usb=False, engine="standard", code="flash",
                     flash_config="default", low_ram=False):
    """PlatformIO project: the exported header, the lib_symbex sources it needs, and the firmware (ESP-IDF on the
    ESP32 boards; Arduino on AVR boards, with the weights in flash: PROGMEM, read by the library; Arduino-Pico on the
    Pico 2, firmware/model_test_pico.cpp, the generic HAL: lut16 on the Cortex-M33, cpop on Hazard3).
    usb=True: the firmware talks over the chip's native USB-Serial-JTAG port instead of UART0 (the ESP32-S3)."""
    if usb and board not in USB_BOARDS:
        raise ValueError(f"chip: --usb needs a board with a native USB-Serial-JTAG port ({sorted(USB_BOARDS)})")
    if flash_config not in ("default", "fast"):
        raise ValueError("chip: flash_config must be default or fast")
    if flash_config == "fast" and board not in FAST_FLASH_SDKCONFIG:
        raise ValueError(f"chip: --flash-config fast is for the ESP-IDF boards ({sorted(FAST_FLASH_SDKCONFIG)})")
    if low_ram and engine not in VERTICAL_ENGINES:
        raise ValueError("chip: --low-ram is an option of the vertical engines (--engine vertical / ...)")
    if engine in VERTICAL_ENGINES:
        with open(header_path) as f:
            text = f.read()
            if engine == "vertical_prepared" and "SYMBEX_BOOL_VERTICAL_PREPARED" not in text:
                raise ValueError("chip: --engine vertical_prepared needs a header exported with the prepared option "
                                 "(export again with the current CDT)")
            if engine == "vertical_compact" and "SYMBEX_BOOL_VERTICAL_PREPARED_COMPACT" not in text:
                raise ValueError("chip: --engine vertical_compact needs a header exported with the compact option "
                                 "(export again with the current CDT)")
            if not any(v in text for v in VERTICAL_MARKS):
                raise ValueError("chip: --engine vertical needs a fully binary conv header exported with vertical support "
                                 "(export again with the current CDT; the header's #error says why a network has none; "
                                 "a 1D network has it when a binary layer has enough steps, export/bool1d.py)")
            if engine != "vertical" and "symbex_bool_net_run_vertical" not in text:
                raise ValueError(f"chip: --engine {engine} is for 2D networks; a 1D header runs --engine vertical")
        if low_ram and "SYMBEX_BOOL_VERTICAL_LOW_RAM" not in text:
            raise ValueError("chip: --low-ram needs a header with a smaller low-RAM block (export again with the "
                             "current CDT; a network whose block is already as small has no such option)")
        if board in AVR_BOARDS:
            raise ValueError("chip: the vertical engine is for 32-bit boards")
    extra = {"model_symbex.h": header_path}
    if board in AVR_BOARDS:
        write_project(project_dir, board, port, lib_sources(lib_path, ("symbex_dense.c", "symbex_hal_generic.c")),
                      "model_test_avr.cpp", {"BAUD_RATE": AVR_BAUD}, extra, lib_path=lib_path)
        return
    if board in PICO_BOARDS:
        if int8_path:
            raise ValueError("chip: the INT8 reference runs on ESP-NN kernels (ESP32 boards only): use --no-int8")
        with open(header_path) as f:
            if "SYMBEX_NEEDS_ESP_NN" in f.read(2048):
                raise ValueError("chip: this integer model runs on ESP-NN kernels (ESP32 boards only)")
        names = tuple(n for n in lib_sources(lib_path) if n not in ("symbex_hal_esp32s3.c", "symbex_hal_esp32.S"))
        write_project(project_dir, board, port, lib_sources(lib_path, names), "model_test_pico.cpp",
                      {"BAUD_RATE": baud}, extra, _build_flags(popcount, weights, first_layer, engine, code, low_ram),
                      lib_path=lib_path)
        return
    defines = {"BAUD_RATE": baud}
    if int8_path:
        extra["model_int8.h"] = int8_path
        defines.update(SYMBEX_WITH_INT8=1, SYMBEX_WITH_ESP_NN=1)
    with open(header_path) as f:                  # an integer model of tools/lowbit runs on ESP-NN kernels
        needs_esp_nn = "SYMBEX_NEEDS_ESP_NN" in f.read(2048)
    if usb:
        defines.update(SYMBEX_USB_SERIAL_JTAG=1)
    write_project(project_dir, board, port, lib_sources(lib_path), "model_test.c", defines, extra,
                  _build_flags(popcount, weights, first_layer, engine, code, low_ram),
                  ["espressif/esp-nn"] if (int8_path or needs_esp_nn) else (),
                  ("CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y\n" if usb else "")
                  + (FAST_FLASH_SDKCONFIG[board] if flash_config == "fast" else ""), lib_path=lib_path)


def _meter_reading(prompt):
    """a number the person reads on the USB meter, or None when left empty"""
    while True:
        t = input(prompt).strip().replace(",", ".")
        if not t:
            return None
        try:
            return float(t)
        except ValueError:
            print("      a number (e.g. 16), or Enter to skip")


def energy_phases(s, seconds, with_int8, verbose=True):
    """Energy with a USB meter between the PC and the board: idle, then SYMBEX (and INT8) running the last image in a
    loop for `seconds` each. The person types the meter's voltage once and its accumulated mAh before and after every
    phase (mAh: the finest counter of the usual USB meters, 1 mAh ~ 5 mWh at 5 V; their Wh counter steps by 10 mWh).
    Returns a dict per phase: runs, seconds, mAh, mWh, mW, and per inference: uJ in total and uJ above idle (the
    board, USB and regulator removed)."""
    import time
    phases = [("idle", None), ("symbex", 0xE5)] + ([("int8", 0xE6)] if with_int8 else [])
    out = {}
    print(f"\n    ENERGY  ({seconds:g} s per phase; read the meter's accumulated mAh before and after each phase)")
    volts = _meter_reading("    voltage on the meter (V, e.g. 5.13): ")
    for name, mark in phases:
        e0 = _meter_reading(f"    [{name}] mAh on the meter now, then Enter to start: ")
        t0 = time.time()
        if mark is None:
            time.sleep(seconds)
            runs, elapsed = 0, time.time() - t0
        else:
            s.write(bytes([mark]) + int(1000 * seconds).to_bytes(4, "little"))
            deadline, line = time.time() + seconds + 30, ""
            while time.time() < deadline:
                line = s.readline().decode(errors="replace").strip()
                if line.startswith("L:"):
                    break
            if not line.startswith("L:"):
                raise RuntimeError(f"chip: no answer to the energy loop ({name})")
            runs, us, _ = (int(v) for v in line[2:].split(","))
            if runs == 0 or us == 0:
                raise RuntimeError(f"chip: the energy loop ran no inference ({name}): {line}")
            elapsed = us / 1e6
        e1 = _meter_reading(f"    [{name}] done ({runs} runs in {elapsed:.1f} s): mAh on the meter now: ")
        mah = None if e0 is None or e1 is None else e1 - e0
        mwh = None if mah is None or volts is None else mah * volts
        out[name] = dict(runs=runs, seconds=elapsed, volts=volts, mAh=mah, mWh=mwh,
                         mW=None if mwh is None else 3600 * mwh / elapsed)
    idle_mw = out["idle"]["mW"]
    for name in out:
        r = out[name]
        if r["runs"] and r["mWh"] is not None:
            r["uJ_per_run"] = 3.6e6 * r["mWh"] / r["runs"]
            r["uJ_per_run_above_idle"] = (None if idle_mw is None
                                          else 3.6e6 * (r["mWh"] - idle_mw * r["seconds"] / 3600) / r["runs"])
    if verbose:
        def f(v, w, d):
            return f"{v:>{w}.{d}f}" if v is not None else f"{'-':>{w}}"
        print(f"\n    {'phase':<8}{'runs':>9}{'s':>7}{'mWh':>8}{'mW':>8}{'uJ / run':>10}{'above idle':>12}")
        for name, r in out.items():
            print(f"    {name:<8}{r['runs']:>9}{r['seconds']:>7.1f}{f(r['mWh'], 8, 2)}{f(r['mW'], 8, 0)}"
                  f"{f(r.get('uJ_per_run'), 10, 1)}{f(r.get('uJ_per_run_above_idle'), 12, 1)}")
    return out


def measure_on_chip(header_path, x, y, expected, project_dir, lib_path, board="esp32", port="/dev/ttyUSB0",
                  baud=921600, n=1000, upload=True, popcount="lut16", model_flash=None, verbose=True,
                  weights="flash", first_layer="mask", int8=None, usb=False, engine="standard", code="flash",
                    flash_config="default", energy=0, low_ram=False):
    """Flashes the exported model and measures it on the board: equality with the integer simulation (must be
    100%), accuracy, latency (total and per layer) and RAM. x / y / expected: validation images (uint8), labels
    and the classes of the integer simulation. Returns a dict, or raises RuntimeError with what went wrong.
    int8 (optional): dict(header=..., expected=classes of its integer simulation, flash=bytes) to run the INT8
    reference of the original model on the same chip and the same images (Espressif's ESP-NN kernel).
    usb=True: through the board's native USB-Serial-JTAG port (port is then e.g. /dev/ttyACM0), not its UART.
    flash_config="fast": quad-mode flash and the largest caches (FAST_FLASH_SDKCONFIG).
    energy > 0 (ESP32 boards): after the images, the phases of energy_phases (seconds each), in out["energy"]."""


    import time
    if engine == "auto" and not upload:
        raise ValueError("chip: engine \"auto\" without upload: the board keeps the firmware flashed before, whose engine "
                         "this run cannot see; say which one it runs (--engine standard / vertical / ...)")
    engine = resolve_engine(engine, board, header_path)
    if energy and board in PICO_BOARDS | AVR_BOARDS:
        raise ValueError("chip: the energy loop is in the ESP32 boards' firmware (model_test.c) only")
    if board in PICO_BOARDS and int8:
        if verbose:
            print("    [!] Pico 2: the INT8 reference runs on ESP-NN (ESP32 boards only): not measured here")
        int8 = None
    generate_project(project_dir, header_path, lib_path, board, port, baud, popcount, weights, first_layer,
                     int8["header"] if int8 else None, usb, engine, code, flash_config, low_ram)
    if upload:
        flash(project_dir, verbose, f"{BOARDS[board]} on {port} (popcount {popcount}, weights in {weights}, "
                                    f"first layer {first_layer}" + (", native USB" if usb else "")
                                    + (", vertical engine" if engine == "vertical" else "")
                                    + (", vertical engine, prepared" if engine == "vertical_prepared" else "")
                                    + (", vertical engine, compact" if engine == "vertical_compact" else "")
                                    + (", low-RAM work block" if low_ram else "")
                                    + (", engine code in RAM" if code == "ram" else "")
                                    + (", fast flash and caches" if flash_config == "fast" else "") + ")")
    n = min(n, len(x))
    pred, totals, per_step, names, ram, stack = [], [], [], {}, None, None
    pred8, totals8, per_step8, info8 = [], [], [], None
    if board in AVR_BOARDS:
        baud = AVR_BAUD
        if verbose and weights == "ram":
            print("    [!] AVR: the weights always stay in flash (2 KB of RAM); --weights ram is ignored")
        weights, int8 = "flash", None
    reset = "dtr" if board in AVR_BOARDS else "pico" if board in PICO_BOARDS else "usb" if usb else "rts"
    with open_port(port, baud, reset) as s:
        t0, warned, hal = time.time(), False, "?"
        while True:
            l = s.readline().decode(errors="replace").strip()
            if (usb or reset == "pico") and not l and hal == "?":
                s.write(b"\x55")                       # native USB: ask again for the ready lines
            if "SYMBEX ready" in l:
                hal = l.split("|")[1].strip() if "|" in l else "?"
            elif l.startswith("STEP:"):
                i, label = l[5:].split("|", 1)
                names[int(i)] = label
            elif l.startswith("RAM:"):
                ram = [int(v) for v in l[4:].split(",")]
                if not int8:
                    break
            elif l.startswith("INT8:"):
                info8 = [int(v) for v in l[5:].split(",")]
                break
            if not warned and time.time() - t0 > 8:
                print("    >>> the board did not answer the reset: press EN/RST once")
                warned = True
            if time.time() - t0 > 60:
                raise RuntimeError("chip: the board did not start (no 'SYMBEX ready')")
        if ram is None:
            raise RuntimeError("chip: the board sent 'INT8:' without its 'RAM:' line (garbled serial?): retry")
        if verbose:
            print(f"    board ready | popcount: {hal}")
        for i in range(n):
            s.write(bytes([0xA5]) + np.ascontiguousarray(x[i], dtype=np.uint8).tobytes())
            deadline = time.time() + 10
            while True:
                l = s.readline().decode(errors="replace").strip()
                if l.startswith("R:"):
                    v = [int(t) for t in l[2:].split(",")]
                    pred.append(v[0])
                    totals.append(v[1])
                    per_step.append(v[2:])
                    if not int8:
                        break
                elif l.startswith("Q:"):
                    v = [int(t) for t in l[2:].split(",")]
                    pred8.append(v[0])
                    totals8.append(v[1])
                    per_step8.append(v[2:])
                    break
                if time.time() > deadline:
                    raise RuntimeError(f"chip: no answer for image {i}")
            if verbose and (i + 1) % max(1, n // 5) == 0:
                print(f"      {i + 1}/{n} | equal to the simulation {100 * np.mean(np.array(pred) == expected[:len(pred)]):.2f}%"
                      f" | median {np.median(totals) / 1000:.3f} ms")
        s.write(bytes([0x5A]))
        deadline = time.time() + 5
        while time.time() < deadline:
            l = s.readline().decode(errors="replace").strip()
            if l.startswith("STACK:"):
                stack = int(l.split(":", 1)[1])
                break
        energy_out = energy_phases(s, energy, bool(int8), verbose) if energy else None
    pred, per_step = np.array(pred), np.array(per_step)
    medians = np.median(per_step, axis=0) / 1000
    buffers, input_bytes, table, stack_total = ram
    stack_used = None if stack is None else stack_total - stack
    code_ram = 0
    if code == "ram":   # only the build this run flashed says what runs from RAM (--no-upload: unknown, not zero)
        code_ram = ram_code_bytes(project_dir) if upload else None
        if code_ram is None and verbose:
            print("    [!] --code ram: the engine code in RAM is unknown (no build flashed by this run): "
                  "ram.code_in_ram = null, not in ram.total")
    out = dict(board=board, hal=hal, popcount=popcount, weights=weights, first_layer=first_layer, engine=engine, n=n,
               equal_simulation=100 * float((pred == expected[:n]).mean()),
               accuracy=100 * float((pred == y[:n]).mean()), median_ms=float(np.median(totals)) / 1000,
               min_ms=float(np.min(totals)) / 1000,
               layers=[dict(step=names.get(i, f"step {i}"), median_ms=float(m)) for i, m in enumerate(medians)],
               ram=dict(buffers=buffers, input_bytes=input_bytes, popcount_table=table, stack_used=stack_used,
                        weights_in_ram=(model_flash or 0) if weights == "ram" else 0, code_in_ram=code_ram,
                        total=buffers + input_bytes + table + (stack_used or 0)
                        + ((model_flash or 0) if weights == "ram" else 0) + (code_ram or 0)),
               model_flash=model_flash)
    if energy_out:
        out["energy"] = energy_out
    if int8:
        p8 = np.array(pred8)
        out["int8"] = dict(equal_simulation=100 * float((p8 == int8["expected"][:n]).mean()),
                           accuracy=100 * float((p8 == y[:n]).mean()), median_ms=float(np.median(totals8)) / 1000,
                           layers_ms=[float(m) for m in np.median(np.array(per_step8), axis=0) / 1000],
                           ram_buffers=info8[1] if info8 else None, flash=int8.get("flash"))
    if verbose:
        status = "OK" if out["equal_simulation"] == 100 else "[X] MISMATCH between the chip and the simulation"
        mhz = BOARD_MHZ[board]
        print(f"\n    ON THE CHIP  ({BOARDS[board]}, {mhz} MHz, one core, {hal}, weights in {weights}, first layer {first_layer})")
        print(f"    images        : {n} | equal to the integer simulation {out['equal_simulation']:.2f}% {status}")
        print(f"    accuracy      : {out['accuracy']:.2f}%")
        print(f"    latency       : median {out['median_ms']:.3f} ms | min {out['min_ms']:.3f} ms")
        print(f"\n    {'step':<52}{'ms':>9}{'%':>7}")
        print("    " + "-" * 68)
        total_sum = float(medians.sum()) or 1.0
        for c in out["layers"]:
            bar = "#" * int(round(20 * c["median_ms"] / total_sum))
            print(f"    {c['step']:<52}{c['median_ms']:>9.3f}{100 * c['median_ms'] / total_sum:>6.1f}%  {bar}")
        print("    " + "-" * 68)
        print(f"    {'total (sum of the steps)':<52}{total_sum:>9.3f}")
        r = out["ram"]
        print(f"\n    RAM (measured on the chip)")
        print(f"    model buffers (static)    : {r['buffers'] / 1024:7.2f} KB")
        print(f"    input image (static)      : {r['input_bytes'] / 1024:7.2f} KB")
        print(f"    popcount table (heap)     : {r['popcount_table'] / 1024:7.2f} KB")
        if weights == "ram":
            print(f"    weights + thresholds (RAM): {r['weights_in_ram'] / 1024:7.2f} KB")
        print(f"    stack used by inference   : " + ("   n/a" if stack_used is None else f"{stack_used / 1024:7.2f} KB")
              + f"  (of {stack_total / 1024:.0f} KB reserved)")
        print(f"    TOTAL                     : {r['total'] / 1024:7.2f} KB")
        if model_flash:
            print(f"    flash (weights+thresholds): {model_flash / 1024:7.2f} KB")
        if int8:
            r8 = out["int8"]
            status8 = "OK" if r8["equal_simulation"] == 100 else "[X] MISMATCH"
            print(f"\n    INT8 REFERENCE ON THE SAME CHIP  (original model, ESP-NN esp_nn_fully_connected_s8, weights in flash"
                  + (": --weights ram moves only the SYMBEX weights" if weights == "ram" else "") + ")")
            print(f"    equal to its integer simulation {r8['equal_simulation']:.2f}% {status8}")
            print("    " + "  ".join(f"layer {i}: {m:.3f} ms" for i, m in enumerate(r8["layers_ms"])))
            print(f"\n    {'model':<26}{'accuracy':>9}{'latency ms':>12}{'speed vs INT8':>15}{'flash KB':>10}{'RAM KB':>9}")
            print("    " + "-" * 81)
            ram8 = (r8["ram_buffers"] or 0) + out["ram"]["input_bytes"]
            print(f"    {'INT8 (ESP-NN)':<26}{r8['accuracy']:>8.2f}%{r8['median_ms']:>12.3f}{1.0:>14.2f}x"
                  f"{(r8['flash'] or 0) / 1024:>10.1f}{ram8 / 1024:>9.2f}")
            print(f"    {'SYMBEX':<26}{out['accuracy']:>8.2f}%{out['median_ms']:>12.3f}"
                  f"{r8['median_ms'] / out['median_ms']:>14.2f}x{(model_flash or 0) / 1024:>10.1f}{out['ram']['total'] / 1024:>9.2f}")
            print("    (speed vs INT8 > 1: SYMBEX is faster. RAM: model buffers + input (+ table, stack, weights for SYMBEX))")
    return out
