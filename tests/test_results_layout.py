"""results/<chip>/ layout (tools/compiler_core/results_layout.py): the folder comes from the file name, writers always
use the new place, readers also find a file still in an old method folder, JSON writes are atomic."""
import json
import os

from compiler_core.results_layout import chip_of, find_result, results_file, results_glob, write_json


def test_chip_of_names():
    cases = {
        "tflite_esp32_h128_512.json": "esp32",
        "tflite_s3_h128_512_ram.json": "s3",
        "tflite_pico2_arm_ram.json": "pico2_arm",
        "symbex_h128_512_s42_chip_pico2_riscv_lut16_flash.json": "pico2_riscv",
        "tflite_pc_h128_512.json": "pc",
        "espdl_pc_h128_512_esp32.json": "pc",          # a PC simulation for the ESP32 is a PC result
        "int8_e15_nodistill_pc.json": "pc",
        "int2_e15_valsplit.json": "pc",
        "symbex_s42_train.json": "pc",
        "symbex_s42_b1_w1.5_nd_export.json": "pc",
        "lowbit_study.json": "studies",
        "lowbit_ablation_nodistill.json": "studies",
        "symbex_s43_chip_uno_flash_swar.json": "uno",
        "tflite_esp32_max_s42_espnn160.json": "esp32",
    }
    for name, chip in cases.items():
        assert chip_of(name) == chip, (name, chip_of(name), chip)


def test_s3_is_a_whole_token():
    assert chip_of("symbex_s30_train.json") == "pc"     # seed 30, not the S3
    assert chip_of("tflite_esp32s3_x.json") == "studies"


def test_write_new_read_old_and_new(tmp_path):
    base = str(tmp_path)
    os.makedirs(os.path.join(base, "tflite"))
    old = os.path.join(base, "tflite", "tflite_s3.json")
    json.dump({"v": 1}, open(old, "w"))
    assert find_result(base, "tflite_s3.json") == old                     # still in the old method folder
    os.makedirs(os.path.join(base, "earlier"))
    open(os.path.join(base, "earlier", "tflite_esp32.json"), "w").write("{}")
    assert find_result(base, "tflite_esp32.json") == os.path.join(base, "esp32", "tflite_esp32.json")   # never earlier/
    new = results_file(base, "tflite_s3.json")
    assert new == os.path.join(base, "s3", "tflite_s3.json") and os.path.isdir(os.path.dirname(new))
    write_json(new, {"v": 2})
    assert find_result(base, "tflite_s3.json") == new                     # the new place wins
    assert json.load(open(new)) == {"v": 2}
    assert not [f for f in os.listdir(os.path.dirname(new)) if ".tmp" in f]
    assert results_glob(base, "tflite_s3*.json") == sorted([old, new])
    earlier = os.path.join(base, "earlier", "tflite_s3_old.json")   # other results: never mixed in
    open(earlier, "w").write("{}")
    assert results_glob(base, "tflite_s3*.json") == sorted([old, new])
    assert results_file(base, "x_train.json", "esp32") == os.path.join(base, "esp32", "x_train.json")
