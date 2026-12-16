"""
export_tflite.py -- a tools/lowbit INT8 model (Linear layers) as a TensorFlow Lite flatbuffer with the SAME integers:
int8 weights, int32 biases, per-channel weight scales and per-tensor activation scales / zero points are copied from
the integer model, not re-chosen by the converter. So the latency TFLite Micro measures belongs to the model whose
accuracy the integer simulation (quantize.run_integer) reports.

    python export_tflite.py runs/lowbit/int8_qat_s42.npy out.tflite

How: TensorFlow's converter builds the graph (one FULLY_CONNECTED per Linear, int8 input and output) from a float
Keras copy; then every tensor's buffer and quantization is overwritten with the integer model's.

Checks (nothing is written unless the first passes):
  1. the integers, read back from the flatbuffer: weights, biases and zero points equal to the integer model's, and
     the requantization multiplier and shift TFLite derives for every output channel (from the float32 scales, in
     double, QuantizeMultiplier) equal to the ones run_integer uses: 100 % of the channels;
  2. the TFLite interpreter on the PC against run_integer on random int8 inputs, int8 outputs and classes: reported
     only. TFLite's x86 kernels round a few near-ties (|fraction| within ~1e-4 of 0.5) differently from ESP-NN's
     fixed-point requantization, which run_integer reproduces (measured on mlp_fashion 784-128-512-10: 99.3-99.7 %
     of the int8 outputs equal, all differences +-1 in the last layer). On the board the check is the chip against
     run_integer (fashion_tflite.py --sim).

Input: the .tflite takes the integer model's own input (its scale and zero point), e.g. the NORMALIZED pixel
(x - mean) / std, not pixels / 255: the firmware normalizes before quantizing (fashion_tflite.py --normalize).
Folding the normalization into the input scale is not possible exactly: a scale moved from the input into the
weights changes the float32 scales TFLite derives the first layer's multipliers from (measured: 93.75 % of the
outputs equal).

Only Linear (+ fused ReLU) networks: convolutions and residual adds are refused.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lowbit.quantize import quantize_multiplier, run_integer   # noqa: E402


def _linear_layers(layers):
    lin = [c for c in layers if c["op"] == "linear"]
    other = [c["op"] for c in layers if c["op"] not in ("input", "flatten", "linear")]
    if other or not lin:
        raise SystemExit(f"[X] export_tflite: only Linear networks (found {sorted(set(other)) or 'no Linear layer'})")
    if any(c.get("bits", 8) != 8 for c in lin):
        raise SystemExit("[X] export_tflite: INT8 models only (TFLite Micro has no INT4 / INT2 fully connected)")
    if layers[0].get("zero", 0) != 0:
        raise SystemExit("[X] export_tflite: an input zero point != 0 is not handled")
    return lin


def _keras_graph(lin):
    """float Keras copy (dequantized weights): it only gives the converter the graph"""
    import tensorflow as tf
    inp = tf.keras.Input(shape=(lin[0]["W"].shape[1],), name="input")
    x = inp
    for i, c in enumerate(lin):
        x = tf.keras.layers.Dense(c["W"].shape[0], activation="relu" if c["relu"] else None, name=f"fc{i}")(x)
    m = tf.keras.Model(inp, x)
    for i, c in enumerate(lin):
        w = (c["W"] * c["s_w"][:, None]).T.astype(np.float32)
        b = (c["bias"] * c["s_in"] * c["s_w"]).astype(np.float32)
        m.get_layer(f"fc{i}").set_weights([w, b])
    return m


def _convert(m, n_in, seed=0):
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    rng = np.random.default_rng(seed)

    def representative():
        for _ in range(32):
            yield [rng.standard_normal((1, n_in)).astype(np.float32)]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    conv._experimental_disable_per_channel_quantization_for_dense_layers = False   # per-channel weights, as ours
    return conv.convert()


def _quant(scale, zero, dim=0):
    from tensorflow.lite.python import schema_py_generated as schema
    q = schema.QuantizationParametersT()
    q.scale = [float(v) for v in np.atleast_1d(scale)]
    q.zeroPoint = [int(v) for v in np.broadcast_to(np.atleast_1d(zero), (len(q.scale),))]
    q.quantizedDimension = dim
    return q


def _fc_tensors(model):
    """(input, weights, bias, output) tensors of every FULLY_CONNECTED op of a flatbuffer object (None: other ops)"""
    from tensorflow.lite.python import schema_py_generated as schema
    sg = model.subgraphs[0]
    out = []
    for op in sg.operators:
        code = model.operatorCodes[op.opcodeIndex]
        if max(code.builtinCode, code.deprecatedBuiltinCode) != schema.BuiltinOperator.FULLY_CONNECTED:
            return None
        out.append(tuple(sg.tensors[i] for i in op.inputs[:3]) + (sg.tensors[op.outputs[0]],))
    return out


def build(layers):
    """the flatbuffer bytes of a Linear integer model"""
    from tensorflow.lite.python import schema_py_generated as schema
    from tensorflow.lite.tools import flatbuffer_utils as fbu
    lin = _linear_layers(layers)
    model = fbu.convert_bytearray_to_object(bytearray(_convert(_keras_graph(lin), lin[0]["W"].shape[1])))
    fcs = _fc_tensors(model)
    if fcs is None or len(fcs) != len(lin):
        raise SystemExit(f"[X] export_tflite: the converter's graph is not {len(lin)} FULLY_CONNECTED ops")
    for k, ((x_t, w_t, b_t, y_t), c) in enumerate(zip(fcs, lin)):
        if tuple(w_t.shape) != c["W"].shape or b_t.type != schema.TensorType.INT32:
            raise SystemExit(f"[X] export_tflite: layer {k}: unexpected weights {tuple(w_t.shape)} / bias type")
        x_t.quantization = _quant(c["s_in"], c["zero_in"])
        w_t.quantization = _quant(c["s_w"], 0, dim=0)
        b_t.quantization = _quant(c["s_in"] * c["s_w"], 0, dim=0)
        y_t.quantization = _quant(c["s_out"], c["zero_out"])
        model.buffers[w_t.buffer].data = np.ascontiguousarray(c["W"].astype(np.int8)).view(np.uint8).ravel()
        model.buffers[b_t.buffer].data = np.ascontiguousarray(c["bias"].astype(np.int32)).view(np.uint8).ravel()
    return bytes(fbu.convert_object_to_bytearray(model))


def check_integers(tflite, layers):
    """check 1: (channels equal, channels) over every layer: weights, bias, zero points and the multiplier / shift
    TFLite derives (double(float32 input scale) * double(float32 weight scale) / double(float32 output scale))"""
    from tensorflow.lite.tools import flatbuffer_utils as fbu
    model = fbu.convert_bytearray_to_object(bytearray(tflite))
    fcs, lin = _fc_tensors(model), _linear_layers(layers)
    same = total = 0
    for (x_t, w_t, b_t, y_t), c in zip(fcs, lin):
        W = np.frombuffer(bytes(model.buffers[w_t.buffer].data), dtype=np.int8).reshape(c["W"].shape)
        b = np.frombuffer(bytes(model.buffers[b_t.buffer].data), dtype=np.int32)
        s_in, s_out = float(np.float32(x_t.quantization.scale[0])), float(np.float32(y_t.quantization.scale[0]))
        zeros_ok = (x_t.quantization.zeroPoint[0] == c["zero_in"] and y_t.quantization.zeroPoint[0] == c["zero_out"])
        for j in range(len(b)):
            q = quantize_multiplier(s_in * float(np.float32(w_t.quantization.scale[j])) / s_out)
            same += bool(zeros_ok and b[j] == c["bias"][j] and np.array_equal(W[j], c["W"][j])
                         and q == (int(c["mult"][j]), int(c["shift"][j])))
            total += 1
    return same, total


def PC_KERNELS():
    """TFLite's optimized kernels without the XNNPACK delegate: the closest to ESP-NN measured (XNNPACK and the
    reference kernels round ~7 % of the inputs differently on mlp_fashion, these ~0.5 %)"""
    import tensorflow as tf
    return tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES


def check_interpreter(tflite, layers, x_q):
    """check 2: (% int8 outputs equal, % classes equal) of the PC interpreter against run_integer"""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_content=tflite, experimental_op_resolver_type=PC_KERNELS())
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    want = run_integer(layers, x_q)
    same = cls = 0
    for x, w in zip(x_q, want):
        it.set_tensor(inp["index"], x.astype(np.int8)[None, :])
        it.invoke()
        got = it.get_tensor(out["index"])[0].astype(np.int64)
        same += bool(np.array_equal(got, w))
        cls += int(np.argmax(got)) == int(np.argmax(w))
    return 100.0 * same / len(x_q), 100.0 * cls / len(x_q)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", help="integer model saved by lowbit.study (.npy, a list of layer dicts)")
    ap.add_argument("out", help="the .tflite to write")
    ap.add_argument("--check", type=int, default=2000, help="random int8 inputs for the interpreter check")
    args = ap.parse_args()
    layers = list(np.load(args.model, allow_pickle=True))
    tfl = build(layers)
    same, total = check_integers(tfl, layers)
    print(f"    1. integers in the .tflite (weights, bias, zero points, TFLite's multiplier / shift): {same} / {total} "
          f"output channels equal to the integer model")
    if same != total:
        raise SystemExit("[X] export_tflite: not the integer model's integers, nothing written")
    rng = np.random.default_rng(0)
    x_q = rng.integers(-128, 128, size=(args.check, _linear_layers(layers)[0]["W"].shape[1])).astype(np.int64)
    eq, cls = check_interpreter(tfl, layers, x_q)
    print(f"    2. PC interpreter vs integer simulation, {args.check} random int8 inputs: int8 outputs {eq:.2f} %, "
          f"classes {cls:.2f} % (x86 kernels round near-ties apart from ESP-NN; the board is checked against the "
          f"simulation)")
    open(args.out, "wb").write(tfl)
    print(f"    -> {args.out} ({len(tfl) / 1024:.1f} KB; input scale {layers[0]['scale']:.6g}, zero point 0)")


if __name__ == "__main__":
    main()
