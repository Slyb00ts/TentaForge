# =============================================================================
# File: inline_vs_blob_load.py
# Description: Diagnostic TF-P02-075: load time of one ML Program with inline weights versus a blob file.
# Example: python inline_vs_blob_load.py attn_5120x5120_s1_fp16_linear attn_5120x5120_fp16_weight.npy
# =============================================================================
"""Run from the directory holding `models/` written by `ane_spike.py build`. Diagnostic only.

Rewrites the blob-file constants of one compiled linear model as inline (protobuf immediate)
values, compiles that with `coremlcompiler`, and times loading both forms. The blob form has been
loaded before by the measurement run and may be cached; the TF-P02-075 evidence therefore also
relies on the Rust probe, which reloads inline models repeatedly in one process. The run of record
used an earlier form of this script that wrote to a fixed `/tmp` path and did not check the constant
types; for the measured model, whose two constants are both FLOAT16, the rewrite is the same.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import coremltools as ct
import numpy as np

FLOAT16 = 10  # MILSpec.DataType.FLOAT16


def main():
    result = {}
    name = sys.argv[1]
    weight = np.load(f"models/{sys.argv[2]}")
    spec = ct.utils.load_spec(f"models/{name}.mlpackage")
    function = spec.mlProgram.functions["main"]
    block = function.block_specializations[function.opset]
    for operation in block.operations:
        if operation.type != "const":
            continue
        value = operation.attributes["val"]
        tensor_type = value.type.tensorType
        if tensor_type.dataType != FLOAT16:
            raise SystemExit(f"a constant of data type {tensor_type.dataType} is not rewritten")
        shape = [dimension.constant.size for dimension in tensor_type.dimensions]
        if len(shape) >= 2:
            data = weight.reshape(shape)
        else:
            data = np.zeros(shape, np.float16)  # the linear's bias, zero in every spike model
        value.ClearField("blobFileValue")
        value.immediateValue.tensor.bytes.values = data.astype("<f2").tobytes()
    scratch = tempfile.mkdtemp(prefix="tf-ane-inline-")
    try:
        source = os.path.join(scratch, "inline.mlmodel")
        with open(source, "wb") as handle:
            handle.write(spec.SerializeToString())
        started = time.perf_counter()
        subprocess.run(["xcrun", "coremlcompiler", "compile", source, scratch], check=True,
                       capture_output=True)
        result["inline_compile_s"] = time.perf_counter() - started
        compiled = {"inline": os.path.join(scratch, "inline.mlmodelc"),
                    "blob": f"models/{name}.mlmodelc"}
        for label, path in compiled.items():
            result[f"{label}_compiled_files"] = {
                os.path.relpath(os.path.join(root, file), os.path.dirname(path)):
                    os.path.getsize(os.path.join(root, file))
                for root, _, files in os.walk(path) for file in files}
        for label, path in compiled.items():
            for unit in ["CPU_ONLY", "CPU_AND_NE"]:
                started = time.perf_counter()
                model = ct.models.CompiledMLModel(path, getattr(ct.ComputeUnit, unit))
                result[f"{label}_{unit}_load_s"] = time.perf_counter() - started
                del model
        print(json.dumps({"model": name, **result}))
    finally:
        shutil.rmtree(scratch)


if __name__ == "__main__":
    main()
