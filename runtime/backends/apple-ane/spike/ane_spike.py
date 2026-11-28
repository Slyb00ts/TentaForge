# =============================================================================
# File: ane_spike.py
# Description: Diagnostic TF-P02-075 spike: builds Core ML linear models and measures them per compute unit.
# Example: python ane_spike.py build --out models && python ane_spike.py run --out models --raw raw.jsonl
# =============================================================================
"""Core ML / Apple Neural Engine spike for the Qwen 3.8 27B linear projections.

Diagnostic only: nothing here is a gate result, and the models it writes are not committed.

`build` writes one ML Program (fp16 compute) per (projection, sequence length, weight encoding,
layout) and, next to it, the dequantized weight the model actually holds, so the numerical
reference measures execution error rather than quantization error. `run` measures every model under
every compute unit, each cell in a fresh process so load times and crashes stay isolated, and
appends one JSON line per cell. `probe` runs the limit probes (flexible shapes, larger graphs).

Requires: coremltools 9.0 and numpy 2.0.2 (exact pins and wheel hashes in the TF-P02-075 evidence).
"""
import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np

SEED = 75
WARMUP = 3
SAMPLES = 30

PROJECTIONS = {
    # name: (input features, output features)
    "tiny_256x256": (256, 256),
    "attn_5120x5120": (5120, 5120),
    "ffn_up_5120x17408": (5120, 17408),
    "ffn_down_17408x5120": (17408, 5120),
}
SEQUENCES = (1, 128, 512)
ENCODINGS = ("fp16", "int8", "int4b32", "lut4")
COMPUTE_UNITS = ("CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL")


def log(message):
    print(message, file=sys.stderr, flush=True)


def weight_matrix(fan_in, fan_out):
    rng = np.random.default_rng(SEED + fan_in * 7 + fan_out)
    return (rng.standard_normal((fan_out, fan_in), dtype=np.float32) / np.sqrt(fan_in)).astype(
        np.float32
    )


def input_matrix(sequence, fan_in):
    rng = np.random.default_rng(SEED + sequence * 13 + fan_in)
    return rng.standard_normal((sequence, fan_in), dtype=np.float32).astype(np.float16)


def model_name(projection, sequence, encoding, layout):
    return f"{projection}_s{sequence}_{encoding}_{layout}"


def directory_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total


def weight_file_bytes(package):
    path = os.path.join(package, "Data", "com.apple.CoreML", "weights", "weight.bin")
    return os.path.getsize(path)


def build_program(weight16, sequence, layout, flexible=None):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    fan_out, fan_in = weight16.shape
    if layout == "linear":
        shape = (sequence, fan_in)
    else:
        shape = (1, fan_in, 1, sequence)
    if flexible is not None:
        shape = flexible

    @mb.program(input_specs=[mb.TensorSpec(shape=shape, dtype=types.fp16)],
                opset_version=ct.target.iOS18)
    def program(x):
        if layout == "linear":
            return mb.linear(x=x, weight=weight16, name="y")
        return mb.conv(x=x, weight=weight16.reshape(fan_out, fan_in, 1, 1), name="y")

    return program


def convert(program, inputs=None):
    import coremltools as ct

    kwargs = dict(convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                  compute_precision=ct.precision.FLOAT16)
    if inputs is not None:
        kwargs["inputs"] = inputs
    return ct.convert(program, **kwargs)


def compress(model, encoding):
    import coremltools.optimize.coreml as oc

    if encoding == "fp16":
        return model
    if encoding == "int8":
        op = oc.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8",
                                        granularity="per_channel", weight_threshold=0)
        return oc.linear_quantize_weights(model, oc.OptimizationConfig(global_config=op))
    if encoding == "int4b32":
        op = oc.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int4",
                                        granularity="per_block", block_size=32,
                                        weight_threshold=0)
        return oc.linear_quantize_weights(model, oc.OptimizationConfig(global_config=op))
    if encoding == "lut4":
        op = oc.OpPalettizerConfig(mode="uniform", nbits=4, granularity="per_grouped_channel",
                                   group_size=16, weight_threshold=0)
        return oc.palettize_weights(model, oc.OptimizationConfig(global_config=op))
    raise ValueError(encoding)


def held_weight(model):
    """The weight matrix the model computes with, decompressed to fp16 by coremltools."""
    import coremltools.optimize.coreml as oc

    dense = oc.decompress_weights(model)
    metadata = oc.get_weights_metadata(dense, weight_threshold=0)
    values = [meta.val for meta in metadata.values() if meta.val.ndim >= 2]
    if len(values) != 1:
        raise RuntimeError(f"expected one weight tensor, found {len(values)}")
    value = values[0]
    return value.reshape(value.shape[0], value.shape[1])


def compile_package(package, compiled):
    import coremltools as ct

    if os.path.exists(compiled):
        shutil.rmtree(compiled)
    started = time.perf_counter()
    ct.models.utils.compile_model(package, compiled)
    return time.perf_counter() - started


def build(arguments):
    import coremltools as ct

    os.makedirs(arguments.out, exist_ok=True)
    manifest_path = os.path.join(arguments.out, "manifest.jsonl")
    done = set()
    if os.path.exists(manifest_path):
        with open(manifest_path) as handle:
            done = {json.loads(line)["model"] for line in handle}
    for projection, (fan_in, fan_out) in PROJECTIONS.items():
        if arguments.projection and projection not in arguments.projection:
            continue
        weight = weight_matrix(fan_in, fan_out)
        weight16 = weight.astype(np.float16)
        sequences = (1,) if projection.startswith("tiny") else SEQUENCES
        for encoding in ENCODINGS:
            held_path = os.path.join(arguments.out, f"{projection}_{encoding}_weight.npy")
            for sequence in sequences:
                layouts = ("linear", "conv") if encoding == "fp16" else ("linear",)
                for layout in layouts:
                    name = model_name(projection, sequence, encoding, layout)
                    if name in done:
                        continue
                    log(f"build {name}")
                    started = time.perf_counter()
                    model = convert(build_program(weight16, sequence, layout))
                    converted = time.perf_counter() - started
                    started = time.perf_counter()
                    model = compress(model, encoding)
                    compressed = time.perf_counter() - started
                    quantization = None
                    if not os.path.exists(held_path):
                        held = held_weight(model)
                        np.save(held_path, held)
                        held32 = held.astype(np.float32)
                        quantization = {
                            "relative_frobenius_error":
                                float(np.linalg.norm(held32 - weight) / np.linalg.norm(weight)),
                            "max_abs_weight_error": float(np.abs(held32 - weight).max()),
                        }
                    package = os.path.join(arguments.out, name + ".mlpackage")
                    if os.path.exists(package):
                        shutil.rmtree(package)
                    model.save(package)
                    compile_seconds = compile_package(
                        package, os.path.join(arguments.out, name + ".mlmodelc"))
                    record = {
                        "model": name, "projection": projection, "fan_in": fan_in,
                        "fan_out": fan_out, "sequence": sequence, "encoding": encoding,
                        "layout": layout, "convert_seconds": converted,
                        "compress_seconds": compressed, "compile_seconds": compile_seconds,
                        "weight_bin_bytes": weight_file_bytes(package),
                        "package_bytes": directory_bytes(package),
                        "compiled_bytes": directory_bytes(
                            os.path.join(arguments.out, name + ".mlmodelc")),
                        "held_weight": os.path.basename(held_path),
                        "coremltools": ct.__version__,
                    }
                    if quantization is not None:
                        record["quantization"] = quantization
                    with open(manifest_path, "a") as handle:
                        handle.write(json.dumps(record) + "\n")
                    del model


def device_name(device):
    if device is None:
        return None
    return type(device).__name__.replace("ML", "").replace("ComputeDevice", "")


def compute_plan(compiled, unit):
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    started = time.perf_counter()
    plan = MLComputePlan.load_from_path(compiled, compute_units=getattr(ct.ComputeUnit, unit))
    seconds = time.perf_counter() - started
    operations = []
    for operation in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
        if usage is None:
            continue
        cost = plan.get_estimated_cost_for_mlprogram_operation(operation)
        operations.append({
            "operator": operation.operator_name,
            "preferred": device_name(usage.preferred_compute_device),
            "supported": [device_name(d) for d in usage.supported_compute_devices],
            "cost_weight": None if cost is None else cost.weight,
        })
    return seconds, operations


def reference_output(arguments, record, x):
    """The fp32 NumPy result of the record's graph on `x`, and its operand bound when linear."""
    x32 = x.astype(np.float32)
    if record.get("kind", "linear") == "linear":
        held = np.load(os.path.join(arguments.out, record["held_weight"])).astype(np.float32)
        return x32 @ held.T, np.abs(x32) @ np.abs(held).T
    value = x32
    for block in range(record["depth"]):
        gate, up, down = (np.load(os.path.join(arguments.out, f"{record['package']}_{block}_{part}.npy"))
                          .astype(np.float32) for part in ("gate", "up", "down"))
        g = value @ gate.T
        value = ((g / (1.0 + np.exp(-g))) * (value @ up.T)) @ down.T
    return value, None


def cell(arguments):
    """One (model, compute unit) measurement in this fresh process; prints one JSON object."""
    import coremltools as ct

    with open(os.path.join(arguments.out, arguments.manifest)) as handle:
        built = {r["model"]: r for r in map(json.loads, handle)}
    record = dict(built[arguments.model])
    unit = arguments.unit
    compiled = os.path.join(arguments.out, record.get("package", arguments.model) + ".mlmodelc")
    result = {"model": arguments.model, "unit": unit}
    # The plan is built first, and building it prepares the model for `unit` in this process, so
    # `load_first_seconds` below is not a cold load: `plan_seconds` is the first preparation. The
    # Neural Engine's compiled-program cache is also system-wide, so earlier cells of the same model
    # can warm it. The TF-P02-075 run of record used exactly this order.
    result["plan_seconds"], result["plan"] = compute_plan(compiled, unit)

    started = time.perf_counter()
    model = ct.models.CompiledMLModel(compiled, getattr(ct.ComputeUnit, unit))
    result["load_first_seconds"] = time.perf_counter() - started
    del model
    started = time.perf_counter()
    model = ct.models.CompiledMLModel(compiled, getattr(ct.ComputeUnit, unit))
    result["load_second_seconds"] = time.perf_counter() - started

    sequence, fan_in = record["sequence"], record["fan_in"]
    fan_out = record["fan_out"]
    x = input_matrix(sequence, fan_in)
    feed = x if record["layout"] == "linear" else np.ascontiguousarray(x.T).reshape(
        1, fan_in, 1, sequence)
    # Every timing below is end to end in Python: it includes coremltools' NumPy <-> MLMultiArray
    # conversion and the output copy.
    started = time.perf_counter()
    output = model.predict({"x": feed})["y"]
    result["first_predict_seconds"] = time.perf_counter() - started
    for _ in range(WARMUP):
        model.predict({"x": feed})
    samples = []
    for _ in range(arguments.samples):
        started = time.perf_counter()
        model.predict({"x": feed})
        samples.append(time.perf_counter() - started)
    samples.sort()
    median = statistics.median(samples)
    result.update({
        "samples": len(samples), "median_seconds": median, "min_seconds": samples[0],
        "p10_seconds": samples[len(samples) // 10],
        "p90_seconds": samples[(len(samples) * 9) // 10],
    })
    flops = record.get("flops_per_token", 2.0 * fan_in * fan_out) * sequence
    result["tflops"] = flops / median / 1e12
    result["weight_gbps"] = record["weight_bin_bytes"] / median / 1e9

    reference, bound = reference_output(arguments, record, x)
    got = np.asarray(output, dtype=np.float32)
    if record["layout"] == "conv":
        got = got.reshape(fan_out, sequence).T
    got = got.reshape(reference.shape)
    error = np.abs(got - reference)
    result.update({
        "output_dtype": str(np.asarray(output).dtype),
        "output_shape": list(np.asarray(output).shape),
        "max_abs_error": float(error.max()),
        "max_rel_error_to_max_ref": float(error.max() / np.abs(reference).max()),
        "nonfinite_outputs": int((~np.isfinite(got)).sum()),
    })
    if bound is not None:
        result["max_error_over_operand_bound"] = float((error / bound).max())
    print(json.dumps(result))


def ffn_program(weights, sequence, layout):
    """`depth` chained SwiGLU feed-forward blocks: down(silu(gate x) * up x)."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    fan_in = weights[0][0].shape[1]
    shape = (sequence, fan_in) if layout == "linear" else (1, fan_in, 1, sequence)

    def project(value, weight, name):
        if layout == "linear":
            return mb.linear(x=value, weight=weight, name=name)
        rows, columns = weight.shape
        return mb.conv(x=value, weight=weight.reshape(rows, columns, 1, 1), name=name)

    @mb.program(input_specs=[mb.TensorSpec(shape=shape, dtype=types.fp16)],
                opset_version=ct.target.iOS18)
    def program(x):
        value = x
        for block, (gate, up, down) in enumerate(weights):
            last = block == len(weights) - 1
            g = mb.silu(x=project(value, gate, f"gate{block}"))
            u = project(value, up, f"up{block}")
            value = project(mb.mul(x=g, y=u), down, "y" if last else f"down{block}")
        return value

    return program


def build_probes(arguments):
    """Limit probes: flexible sequence length, a 2048-token chunk, chained FFN blocks."""
    import coremltools as ct
    from coremltools.converters.mil.mil import get_new_symbol

    manifest_path = os.path.join(arguments.out, "probe_manifest.jsonl")
    records = []

    def finish(package, model, extra_records):
        path = os.path.join(arguments.out, package + ".mlpackage")
        if os.path.exists(path):
            shutil.rmtree(path)
        model.save(path)
        seconds = compile_package(path, os.path.join(arguments.out, package + ".mlmodelc"))
        for record in extra_records:
            record.update({"package": package, "compile_seconds": seconds,
                           "weight_bin_bytes": weight_file_bytes(path),
                           "compiled_bytes": directory_bytes(
                               os.path.join(arguments.out, package + ".mlmodelc"))})
            records.append(record)

    fan_in, fan_out = PROJECTIONS["attn_5120x5120"]
    weight16 = weight_matrix(fan_in, fan_out).astype(np.float16)
    held = "attn_5120x5120_fp16_weight.npy"
    lengths = (1, 128, 512, 2048)
    for layout in ("linear", "conv"):
        if "flex" in arguments.probes:
            symbol = get_new_symbol()
            flexible = (symbol, fan_in) if layout == "linear" else (1, fan_in, 1, symbol)
            for flexibility in ("range", "enumerated"):
                log(f"probe flex {flexibility} {layout}")
                if flexibility == "range":
                    dimension = ct.RangeDim(lower_bound=1, upper_bound=2048, default=1)
                    shape = (dimension, fan_in) if layout == "linear" else (
                        1, fan_in, 1, dimension)
                else:
                    shape = ct.EnumeratedShapes(shapes=[
                        (n, fan_in) if layout == "linear" else (1, fan_in, 1, n)
                        for n in lengths], default=(1, fan_in) if layout == "linear" else (
                        1, fan_in, 1, 1))
                model = convert(build_program(weight16, 1, layout, flexible=flexible),
                                inputs=[ct.TensorType(name="x", shape=shape, dtype=np.float16)])
                package = f"probe_flex_{flexibility}_{layout}"
                finish(package, model, [
                    {"model": f"{package}_s{n}", "fan_in": fan_in, "fan_out": fan_out,
                     "sequence": n, "layout": layout, "held_weight": held}
                    for n in lengths])
        if "s2048" in arguments.probes:
            log(f"probe s2048 {layout}")
            package = f"probe_attn_s2048_{layout}"
            finish(package, convert(build_program(weight16, 2048, layout)), [
                {"model": package, "fan_in": fan_in, "fan_out": fan_out, "sequence": 2048,
                 "layout": layout, "held_weight": held}])
    if "ffn" in arguments.probes:
        hidden, inner = PROJECTIONS["ffn_up_5120x17408"]
        for depth in arguments.depths:
            weights = []
            for block in range(depth):
                parts = []
                for index, (rows, columns) in enumerate(
                        ((inner, hidden), (inner, hidden), (hidden, inner))):
                    rng = np.random.default_rng(SEED + 1000 * block + index)
                    parts.append((rng.standard_normal((rows, columns), dtype=np.float32)
                                  / np.sqrt(columns)).astype(np.float16))
                weights.append(tuple(parts))
            for sequence in (1, 128):
                package = f"probe_ffn_d{depth}_s{sequence}_{arguments.ffn_layout}"
                log(f"probe {package}")
                for block, parts in enumerate(weights):
                    for part, value in zip(("gate", "up", "down"), parts):
                        np.save(os.path.join(arguments.out, f"{package}_{block}_{part}.npy"),
                                value)
                finish(package, convert(ffn_program(weights, sequence, arguments.ffn_layout)), [
                    {"model": package, "kind": "ffn", "depth": depth, "fan_in": hidden,
                     "fan_out": hidden, "sequence": sequence, "layout": arguments.ffn_layout,
                     "flops_per_token": 2.0 * 3 * hidden * inner * depth}])
            del weights
    with open(manifest_path, "a") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def run(arguments):
    with open(os.path.join(arguments.out, arguments.manifest)) as handle:
        models = [json.loads(line)["model"] for line in handle]
    done = set()
    if os.path.exists(arguments.raw):
        with open(arguments.raw) as handle:
            done = {(r["model"], r["unit"]) for r in map(json.loads, handle)}
    for name in models:
        if arguments.match and not any(m in name for m in arguments.match):
            continue
        for unit in arguments.units:
            if (name, unit) in done:
                continue
            log(f"cell {name} {unit}")
            started = time.perf_counter()
            try:
                completed = subprocess.run(
                    [sys.executable, __file__, "cell", "--out", arguments.out, "--model", name,
                     "--unit", unit, "--manifest", arguments.manifest,
                     "--samples", str(arguments.samples)], capture_output=True, text=True, timeout=900)
                if completed.returncode == 0:
                    result = json.loads(completed.stdout.strip().splitlines()[-1])
                else:
                    result = {"model": name, "unit": unit, "failed": completed.returncode,
                              "stderr_tail": completed.stderr[-2000:]}
            except subprocess.TimeoutExpired:
                result = {"model": name, "unit": unit, "failed": "timeout"}
            result["cell_wall_seconds"] = time.perf_counter() - started
            result["load_average"] = os.getloadavg()
            with open(arguments.raw, "a") as handle:
                handle.write(json.dumps(result) + "\n")
            time.sleep(arguments.pause)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build")
    build_parser.add_argument("--out", required=True)
    build_parser.add_argument("--projection", nargs="*")
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--out", required=True)
    run_parser.add_argument("--raw", required=True)
    run_parser.add_argument("--match", nargs="*")
    run_parser.add_argument("--pause", type=float, default=1.0)
    run_parser.add_argument("--manifest", default="manifest.jsonl")
    run_parser.add_argument("--samples", type=int, default=SAMPLES)
    run_parser.add_argument("--units", nargs="*", default=list(COMPUTE_UNITS),
                            choices=COMPUTE_UNITS)
    probe_parser = commands.add_parser("probe")
    probe_parser.add_argument("--out", required=True)
    probe_parser.add_argument("--probes", nargs="*", default=["flex", "s2048", "ffn"])
    probe_parser.add_argument("--depths", nargs="*", type=int, default=[1, 2, 3])
    probe_parser.add_argument("--ffn-layout", default="conv", choices=("linear", "conv"))
    cell_parser = commands.add_parser("cell")
    cell_parser.add_argument("--out", required=True)
    cell_parser.add_argument("--model", required=True)
    cell_parser.add_argument("--unit", required=True, choices=COMPUTE_UNITS)
    cell_parser.add_argument("--manifest", default="manifest.jsonl")
    cell_parser.add_argument("--samples", type=int, default=SAMPLES)
    arguments = parser.parse_args()
    {"build": build, "run": run, "cell": cell, "probe": build_probes}[arguments.command](
        arguments)


if __name__ == "__main__":
    log(f"python {platform.python_version()} on {platform.platform()}")
    main()
