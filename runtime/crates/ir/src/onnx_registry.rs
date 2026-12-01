// =============================================================================
// File: onnx_registry.rs
// Description: The ten ONNX entries of the onnx-graph v1 schema table registered as Core
//              operations in the one IrRegistry, with the realizations each backend claims
//              (TF-P02-080 S3, contract section 2; the two GPU claims from S6-A).
// Example: let ids = register_onnx_entries(&mut registry)?;
// =============================================================================

//! **One registry, the same identities S1 spelled.** An entry's identity is
//! `onnx/<op_type in lower case>/<since>` with the schema hash of its canonical text, exactly the
//! identity S1's control C7 resolved and found unregistered. S3 registers them, so that a head's
//! operation can be asked "does the backend you are about to load me on realize me?" before any
//! plugin call.
//!
//! **Realizations are content-addressed rule texts.** A native region is a claim by a backend; its
//! rule hash is the SHA-256 of a short canonical text naming the entry, its schema digest, the
//! numerical contract's version and the dtypes the backend computes. Changing any of them changes
//! the hash, so a registry can never keep an old claim under a new contract.
//!
//! **Constant and Identity have a portable realization: B3 removes them.** The registry documents
//! `CoreDecomposition` as a rule into Core IR. A B3 elimination pass is filed there deliberately:
//! it removes the node before any backend sees it, which is what makes these two entries
//! executable everywhere. Identity also carries the CPU's copy, for heads from another producer;
//! Constant has no native realization, because a head cannot carry its tensor attribute.

use crate::check::CheckClass;
use crate::identity::DialectLevel;
use crate::onnx_schema::{ONNX_SCHEMA_TABLE, OnnxSchemaEntry, schema_table};
use crate::refusal::{Location, Refusal, RefusalKind};
use crate::registry::{
    ElementConstraint, IrRegistry, OperandConstraint, OperationDeclaration, OperationRealization,
    OperationSignature, RealizationTarget, ShapeRelation,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_quant::{
    BackendId, EffectDeclaration, RegisteredSemanticId, SemanticName, SemanticNamespace,
    SemanticVersion,
};

/// The namespace every ONNX entry is registered under.
pub const ONNX_NAMESPACE: &str = "onnx";

/// The backend id of the portable CPU backend (contract 2.3; `Backend::realization_id`).
pub const CPU_BACKEND_ID: &str = "cpu";
/// The backend id of the AMD `gfx1201` backend's graph realizations (TF-P02-080 S6 packet §7).
pub const AMD_BACKEND_ID: &str = "amd-gfx1201";
/// The backend id of the Apple Metal backend's graph realizations (TF-P02-080 S6 packet §7).
pub const APPLE_GPU_BACKEND_ID: &str = "apple-gpu";
/// The backend id of the NVIDIA CUDA backend's graph realizations (TF-P02-080 NV-2).
pub const NVIDIA_BACKEND_ID: &str = "nvidia-cuda";

/// Tensor dtype codes (ADR-0045) the realization texts name.
const FP32: u32 = 66;
const INT32: u32 = 80;
const INT64: u32 = 98;
const UINT8: u32 = 100;

/// What one entry is realized by: the semantic name of its numerical contract, the dtypes the CPU
/// computes (contract 2.2), and the B3 pass that removes it, when one does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnnxRealization {
    pub op_type: &'static str,
    pub since: u64,
    /// The numerical contract's semantic name (contract 3.2), versioned in the rule text.
    pub semantics: &'static str,
    /// The numerical contract's revision: the `vN` of `semantics <name>-<since>-s3-vN`. 1 for every
    /// entry but Sigmoid, which is 2 since its `exp` is `tenta-exp` v1 (TF-P02-080 decision S6-14).
    pub revision: u32,
    /// The tensor dtypes the CPU realizes, ascending; empty when the CPU realizes nothing.
    pub cpu_dtypes: &'static [u32],
    /// The `onnx-graph` pass that eliminates the entry: `(pass id, pass name)`.
    pub eliminated_by: Option<(u32, &'static str)>,
}

/// The CPU realization table (contract 2.2), in schema-table order: one row for each entry of [`crate::onnx_schema::ONNX_SCHEMA_TABLE`].
/// Mul is f32 only (the CPU oracle computes no integer product); Concat and Slice copy bytes, so they take every width; the
/// later groups are f32 only, and Cast and the comparison results also the bool byte (the uint8 code).
pub const ONNX_REALIZATIONS: [OnnxRealization; 53] = [
    realization("Add", 7, "add", &[FP32, INT32, INT64], None),
    realization(
        "Constant",
        11,
        "constant",
        &[],
        Some((2, "constant-elimination")),
    ),
    realization("Conv", 11, "conv", &[FP32], None),
    realization(
        "Identity",
        1,
        "identity",
        &[FP32, INT32, INT64, UINT8],
        Some((1, "identity-elimination")),
    ),
    realization("MaxPool", 11, "maxpool", &[FP32], None),
    realization("Relu", 6, "relu", &[FP32], None),
    realization("Reshape", 5, "reshape", &[FP32, INT32, INT64, UINT8], None),
    realization("Resize", 11, "resize", &[FP32, INT32, INT64, UINT8], None),
    OnnxRealization {
        revision: 2,
        ..realization("Sigmoid", 6, "sigmoid", &[FP32], None)
    },
    realization(
        "Transpose",
        1,
        "transpose",
        &[FP32, INT32, INT64, UINT8],
        None,
    ),
    realization("Concat", 11, "concat", &[FP32, INT32, INT64, UINT8], None),
    realization("Mul", 7, "mul", &[FP32], None),
    realization("Slice", 11, "slice", &[FP32, INT32, INT64, UINT8], None),
    realization("BatchNormalization", 9, "batchnormalization", &[FP32], None),
    realization("ConvTranspose", 11, "convtranspose", &[FP32], None),
    realization("GlobalAveragePool", 1, "globalaveragepool", &[FP32], None),
    realization("HardSigmoid", 6, "hardsigmoid", &[FP32], None),
    realization("AveragePool", 11, "averagepool", &[FP32], None),
    realization("Div", 7, "div", &[FP32], None),
    realization("MatMul", 9, "matmul", &[FP32], None),
    realization("Pow", 7, "pow", &[FP32], None),
    realization("ReduceMean", 11, "reducemean", &[FP32], None),
    realization("Softmax", 11, "softmax", &[FP32], None),
    realization("Sqrt", 6, "sqrt", &[FP32], None),
    realization("Squeeze", 11, "squeeze", &[FP32], None),
    realization("Sub", 7, "sub", &[FP32], None),
    realization("Unsqueeze", 11, "unsqueeze", &[FP32], None),
    realization("Softmax", 13, "softmax", &[FP32], None),
    realization("Split", 13, "split", &[FP32], None),
    realization("Split", 18, "split", &[FP32], None),
    realization("Conv", 11, "conv", &[FP32], None),
    // revision 2: `tenta-erf` v2 (binary32 polynomials; ADR-0045 amendment of 2026-11-02), the entry's own text unchanged
    OnnxRealization {
        revision: 2,
        ..realization("Erf", 13, "erf", &[FP32], None)
    },
    realization("Tanh", 13, "tanh", &[FP32], None),
    realization("Sin", 7, "sin", &[FP32], None),
    realization("Cos", 7, "cos", &[FP32], None),
    realization("Exp", 13, "exp", &[FP32], None),
    realization("Reciprocal", 13, "reciprocal", &[FP32], None),
    realization("Softplus", 1, "softplus", &[FP32], None),
    realization("Clip", 13, "clip", &[FP32], None),
    realization("PRelu", 16, "prelu", &[FP32], None),
    realization("Equal", 19, "equal", &[FP32], None),
    realization("Where", 16, "where", &[FP32], None),
    realization("Cast", 19, "cast", &[FP32, UINT8], None),
    realization("ArgMax", 11, "argmax", &[FP32], None),
    realization("ConstantOfShape", 9, "constantofshape", &[FP32], None),
    realization("Expand", 13, "expand", &[FP32], None),
    realization("Gather", 11, "gather", &[FP32], None),
    realization("Gemm", 13, "gemm", &[FP32], None),
    realization(
        "LayerNormalization",
        17,
        "layernormalization",
        &[FP32],
        None,
    ),
    realization("Pad", 19, "pad", &[FP32], None),
    realization("ReduceMax", 11, "reducemax", &[FP32], None),
    realization("ReduceSum", 13, "reducesum", &[FP32], None),
    realization("Tile", 13, "tile", &[FP32], None),
];

const fn realization(
    op_type: &'static str,
    since: u64,
    semantics: &'static str,
    cpu_dtypes: &'static [u32],
    eliminated_by: Option<(u32, &'static str)>,
) -> OnnxRealization {
    OnnxRealization {
        op_type,
        since,
        semantics,
        revision: 1,
        cpu_dtypes,
        eliminated_by,
    }
}

/// **A GPU backend's claim on the executable entries** (TF-P02-080 S6 packet §6, §7; decisions
/// S6-5, S6-8): fp32 only, one numerical class per entry against the CPU reference. Declared here
/// so the host can resolve a GPU graph load's operations; a backend still refuses group 21 until
/// its capability is flipped by its own slice, so a claim alone runs nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuRealization {
    /// The backend id the claim is registered under.
    pub backend: &'static str,
    /// The rule text's schema: `onnx-amd-realization` or `onnx-apple-realization`, version 1.
    pub schema: &'static str,
    /// The word the semantics line names the backend by: `<entry>-<since>-<word>-v1`.
    pub word: &'static str,
    /// Per executable entry `(op_type, since, class)`, in schema-table order; empty for an entry the backend does not run yet.
    pub classes: &'static [(&'static str, u64, &'static str)],
}

/// **The two GPU realizations** (packet §7). AMD keeps IEEE denormals in every graph kernel, so its
/// rows are the S3 §9 classes as fixed (decision S6-8(a)). The M4 flushes f32 subnormal operands in
/// add, multiply, fma and compare (S6-MTL-1's C20), so Apple declares the flush variants before any
/// comparison: `dot-bound-flush` (`2⁻¹²⁶` floor) for Conv and `exact-or-flush` for Add, MaxPool and
/// Relu; the copies stay `exact`. Sigmoid is `ulp4-or-flush` on both (C2's `sigmoid03_sweep`
/// passed on each: AMD in S6-AMD-1, the M4 in S6-MTL-1).
pub const ONNX_GPU_REALIZATIONS: [GpuRealization; 3] = [
    GpuRealization {
        backend: AMD_BACKEND_ID,
        schema: "onnx-amd-realization",
        word: "amd",
        classes: &[
            ("Add", 7, "exact"),
            ("Conv", 11, "dot-bound"),
            ("Identity", 1, "exact"),
            ("MaxPool", 11, "exact"),
            ("Relu", 6, "exact"),
            ("Reshape", 5, "exact"),
            ("Resize", 11, "exact"),
            ("Sigmoid", 6, "ulp4-or-flush"),
            ("Transpose", 1, "exact"),
            // the three entries of version 2 (Mul through the Add program's multiply flag, Slice and Concat through the
            // strided copy), checked bit for bit against the CPU oracle on the R9700
            // (`emitter::graph_device_tests::version_two_programs_are_bit_equal_to_the_cpu_oracle`)
            ("Concat", 11, "exact"),
            ("Mul", 7, "exact"),
            ("Slice", 11, "exact"),
            // the four entries of version 3 (HardSigmoid through the unary program's third operation, BatchNormalization,
            // GlobalAveragePool and ConvTranspose through programs of their own), checked bit for bit against the CPU oracle
            // on the R9700 (`emitter::graph_device_tests::version_three_programs_are_bit_equal_to_the_cpu_oracle`)
            ("BatchNormalization", 9, "exact"),
            ("ConvTranspose", 11, "exact"),
            ("GlobalAveragePool", 1, "exact"),
            ("HardSigmoid", 6, "exact"),
            // the ten entries of version 4 (Sub and Div through the Add program's flags, Sqrt and Pow through the unary
            // program, ReduceMean through the GlobalAveragePool program over rows, AveragePool through the MaxPool program's
            // divisor word, Squeeze and Unsqueeze as copies, Softmax with `tenta-exp` v1 in binary64 and MatMul through programs
            // of their own), checked bit for bit against the CPU oracle on the R9700
            // (`emitter::graph_device_tests::version_four_programs_are_bit_equal_to_the_cpu_oracle`)
            ("AveragePool", 11, "exact"),
            ("Div", 7, "exact"),
            ("MatMul", 9, "exact"),
            ("Pow", 7, "exact"),
            ("ReduceMean", 11, "exact"),
            ("Softmax", 11, "exact"),
            ("Sqrt", 6, "exact"),
            ("Squeeze", 11, "exact"),
            ("Sub", 7, "exact"),
            ("Unsqueeze", 11, "exact"),
            // the three entries of version 5, which the shared compile expands into Transpose, Slice and the last-axis
            // Softmax (versions 1, 2 and 4): no program of their own
            ("Softmax", 13, "exact"),
            ("Split", 13, "exact"),
            ("Split", 18, "exact"),
            // the twelve entries of version 6 and the wider Conv-11 (Reciprocal, Clip and Cast through the unary program, PRelu
            // and Equal through the Add program's flags, Where through a three-operand gather, Erf, Tanh, Sin, Cos, Exp and
            // Softplus through the transcendental program in `tenta_numerics`' operation order, the dilated and depthwise Conv
            // through the direct and depthwise programs), checked bit for bit against the CPU oracle on the R9700
            // (`emitter::graph_device_tests::version_six_programs_are_bit_equal_to_the_cpu_oracle`)
            ("Cast", 19, "exact"),
            ("Clip", 13, "exact"),
            ("Conv", 11, "dot-bound"),
            ("Cos", 7, "exact"),
            ("Equal", 19, "exact"),
            ("Erf", 13, "exact"),
            ("Exp", 13, "exact"),
            ("PRelu", 16, "exact"),
            ("Reciprocal", 13, "exact"),
            ("Sin", 7, "exact"),
            ("Softplus", 1, "exact"),
            ("Tanh", 13, "exact"),
            ("Where", 16, "exact"),
            // the ten entries of version 7 (Expand, Tile, Pad and the constant list through the strided copy, the float fill through
            // the unary program, Gather through the embedding program, ReduceSum through the average pool's row sums divided by one,
            // LayerNormalization through a program of its own in the reference's order, Gemm as the shared Transpose, MatMul and
            // Add, and the two picks ArgMax and ReduceMax through the row-pick program: ordered comparisons, one element copied),
            // checked bit for bit against the CPU oracle on the R9700
            // (`emitter::graph_device_tests::version_seven_programs_are_bit_equal_to_the_cpu_oracle`,
            // `emitter::graph_device_tests::the_row_pick_follows_the_rule_on_the_card`)
            ("ArgMax", 11, "exact"),
            ("ConstantOfShape", 9, "exact"),
            ("Expand", 13, "exact"),
            ("Gather", 11, "exact"),
            ("Gemm", 13, "exact"),
            ("LayerNormalization", 17, "exact"),
            ("Pad", 19, "exact"),
            ("ReduceMax", 11, "exact"),
            ("ReduceSum", 13, "exact"),
            ("Tile", 13, "exact"),
        ],
    },
    GpuRealization {
        backend: APPLE_GPU_BACKEND_ID,
        schema: "onnx-apple-realization",
        word: "apple",
        classes: &[
            ("Add", 7, "exact-or-flush"),
            ("Conv", 11, "dot-bound-flush"),
            ("Identity", 1, "exact"),
            ("MaxPool", 11, "exact-or-flush"),
            ("Relu", 6, "exact-or-flush"),
            ("Reshape", 5, "exact"),
            ("Resize", 11, "exact"),
            ("Sigmoid", 6, "ulp4-or-flush"),
            ("Transpose", 1, "exact"),
            // the three entries of version 2 (Mul through the map program's multiply operation, Slice and Concat through its
            // offset and scatter words), checked against the CPU plugin on the M5 Max
            // (`graph_ops_tests::the_operations_beyond_version_one_match_the_cpu_plugin`); Mul flushes subnormal operands
            ("Concat", 11, "exact"),
            ("Mul", 7, "exact-or-flush"),
            ("Slice", 11, "exact"),
            // the four entries of version 3 (HardSigmoid through the unary program's fourth operation, BatchNormalization,
            // GlobalAveragePool and ConvTranspose through programs of their own, every sum in the reference's order with
            // contraction off), checked against the CPU plugin on the M5 Max
            ("BatchNormalization", 9, "exact-or-flush"),
            ("ConvTranspose", 11, "exact-or-flush"),
            ("GlobalAveragePool", 1, "exact-or-flush"),
            ("HardSigmoid", 6, "exact-or-flush"),
            // the ten entries of version 4 (Sub and Div through the map program, Sqrt and Pow through the unary program,
            // Squeeze and Unsqueeze as copies, ReduceMean, AveragePool and MatMul in the reference's order with contraction
            // off, Softmax with the f32 exponential: the GPU has no binary64, so it is held to the ulp class below),
            // checked against the CPU plugin on the M5 Max
            ("AveragePool", 11, "exact-or-flush"),
            ("Div", 7, "exact-or-flush"),
            ("MatMul", 9, "exact-or-flush"),
            ("Pow", 7, "exact-or-flush"),
            ("ReduceMean", 11, "exact-or-flush"),
            ("Softmax", 11, "ulp4-or-flush"),
            ("Sqrt", 6, "exact-or-flush"),
            ("Squeeze", 11, "exact"),
            ("Sub", 7, "exact-or-flush"),
            ("Unsqueeze", 11, "exact"),
            // the three entries of version 5, which the shared compile expands into Transpose, Slice and the last-axis Softmax
            ("Softmax", 13, "ulp4-or-flush"),
            ("Split", 13, "exact"),
            ("Split", 18, "exact"),
            // the twelve entries of version 6 and the wider Conv-11: Erf is the pinned binary32 algorithm transcribed step by step,
            // the other transcendentals run in binary32 on the GPU (it has no binary64) and are held to the ulp class below
            ("Cast", 19, "exact"),
            ("Clip", 13, "exact"),
            ("Conv", 11, "dot-bound-flush"),
            ("Cos", 7, "ulp8-or-flush"),
            ("Equal", 19, "exact-or-flush"),
            ("Erf", 13, "exact-or-flush"),
            ("Exp", 13, "ulp8-or-flush"),
            ("PRelu", 16, "exact-or-flush"),
            ("Reciprocal", 13, "exact-or-flush"),
            ("Sin", 7, "ulp8-or-flush"),
            ("Softplus", 1, "ulp8-or-flush"),
            ("Tanh", 13, "ulp8-or-flush"),
            ("Where", 16, "exact"),
            // the ten entries of version 7: Expand, Gather, Pad, Tile, the fill and the picks (ArgMax, ReduceMax: integer comparisons of the bits, one element copied) are copies and stores; Gemm, LayerNormalization and ReduceSum add
            // in the reference's order with every operation rounded and so flush subnormals as the other arithmetic does
            ("ArgMax", 11, "exact"),
            ("ConstantOfShape", 9, "exact"),
            ("Expand", 13, "exact"),
            ("Gather", 11, "exact"),
            ("Gemm", 13, "exact-or-flush"),
            ("LayerNormalization", 17, "exact-or-flush"),
            ("Pad", 19, "exact"),
            ("ReduceMax", 11, "exact"),
            ("ReduceSum", 13, "exact-or-flush"),
            ("Tile", 13, "exact"),
        ],
    },
    // NVIDIA keeps IEEE denormals in every graph kernel (no `.ftz`) and its Conv sums separate products and sums, so its rows
    // are AMD's: in the reference's order the CPU's bits (the NV-1 corpus), and a pointwise Conv whose sum its target's table
    // splits into parts (`kernels::pointwise_split`) within the `dot-bound` class (`tests/graph_conv_split.rs`).
    GpuRealization {
        backend: NVIDIA_BACKEND_ID,
        schema: "onnx-nvidia-realization",
        word: "nvidia",
        classes: &[
            ("Add", 7, "exact"),
            ("Conv", 11, "dot-bound"),
            ("Identity", 1, "exact"),
            ("MaxPool", 11, "exact"),
            ("Relu", 6, "exact"),
            ("Reshape", 5, "exact"),
            ("Resize", 11, "exact"),
            ("Sigmoid", 6, "ulp4-or-flush"),
            ("Transpose", 1, "exact"),
            // the three entries of version 2, checked bit for bit against the CPU oracle on the card (`graph_kernel_check`)
            ("Concat", 11, "exact"),
            ("Mul", 7, "exact"),
            ("Slice", 11, "exact"),
            // the four entries of version 3, checked bit for bit against the CPU oracle on the card
            ("BatchNormalization", 9, "exact"),
            ("ConvTranspose", 11, "exact"),
            ("GlobalAveragePool", 1, "exact"),
            ("HardSigmoid", 6, "exact"),
            // the nine entries of version 4, checked bit for bit against the CPU oracle on the card
            ("AveragePool", 11, "exact"),
            ("Div", 7, "exact"),
            ("MatMul", 9, "exact"),
            ("Pow", 7, "exact"),
            ("ReduceMean", 11, "exact"),
            ("Softmax", 11, "exact"),
            ("Sqrt", 6, "exact"),
            ("Squeeze", 11, "exact"),
            ("Sub", 7, "exact"),
            ("Unsqueeze", 11, "exact"),
            // the three entries of version 5 (Split runs as slices of the input, the other is the softmax over any one axis)
            ("Softmax", 13, "exact"),
            ("Split", 13, "exact"),
            ("Split", 18, "exact"),
            // the twelve entries of version 6 and the wider Conv-11 (ADR-0045 amendments of 2026-11-01)
            ("Cast", 19, "exact"),
            ("Clip", 13, "exact"),
            ("Conv", 11, "dot-bound"),
            ("Cos", 7, "exact"),
            ("Equal", 19, "exact"),
            ("Erf", 13, "exact"),
            ("Exp", 13, "exact"),
            ("PRelu", 16, "exact"),
            ("Reciprocal", 13, "exact"),
            ("Sin", 7, "exact"),
            ("Softplus", 1, "exact"),
            ("Tanh", 13, "exact"),
            ("Where", 16, "exact"),
            // the four entries of version 7: copies and a store, exact
            ("ArgMax", 11, "exact"),
            ("ConstantOfShape", 9, "exact"),
            ("Expand", 13, "exact"),
            ("Gather", 11, "exact"),
            ("Gemm", 13, "exact"),
            ("LayerNormalization", 17, "exact"),
            ("Pad", 19, "exact"),
            ("ReduceMax", 11, "exact"),
            ("ReduceSum", 13, "exact"),
            ("Tile", 13, "exact"),
        ],
    },
];

const fn dtype_name(code: u32) -> &'static str {
    match code {
        FP32 => "fp32",
        INT32 => "int32",
        INT64 => "int64",
        UINT8 => "uint8",
        _ => "unknown",
    }
}

/// The SHA-256 of an entry's canonical schema text: the digest of its `onnx-schema`/1 hash.
#[must_use]
pub fn onnx_schema_digest(entry: &OnnxSchemaEntry) -> [u8; 32] {
    Sha256::digest(entry.canonical_text().as_bytes()).into()
}

fn content_hash(schema: &str, version: u32, digest: [u8; 32]) -> Result<ContentHash, Refusal> {
    let id = SchemaId::new(schema, version).map_err(|_| registration_refusal())?;
    Ok(ContentHash::new(id, digest))
}

fn registration_refusal() -> Refusal {
    Refusal::at(
        CheckClass::RegisteredSemantics,
        Location::Specification,
        RefusalKind::ConflictingOperationSemantics,
    )
}

/// The registered identity of an entry: `onnx/<lower case op_type>/<since>` with its schema hash.
///
/// # Errors
/// Refuses an entry whose name or version cannot be a semantic identity.
pub fn onnx_operation_id(entry: &OnnxSchemaEntry) -> Result<RegisteredSemanticId, Refusal> {
    let invalid = |_| registration_refusal();
    Ok(RegisteredSemanticId::new(
        SemanticNamespace::new(ONNX_NAMESPACE).map_err(invalid)?,
        SemanticName::new(&entry.op_type.to_ascii_lowercase()).map_err(invalid)?,
        SemanticVersion::new(u32::try_from(entry.since).map_err(|_| registration_refusal())?),
        content_hash("onnx-schema", 1, onnx_schema_digest(entry))?,
    ))
}

/// The canonical text whose SHA-256 is the CPU realization rule of an entry (contract 2.1).
#[must_use]
pub fn cpu_realization_text(entry: &OnnxSchemaEntry, realization: &OnnxRealization) -> String {
    let digest = onnx_schema_digest(entry);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        hex.push_str(&format!("{byte:02x}"));
    }
    let dtypes: Vec<&str> = realization
        .cpu_dtypes
        .iter()
        .map(|code| dtype_name(*code))
        .collect();
    format!(
        "onnx-cpu-realization 1\nentry ai.onnx {} {} {hex}\nsemantics {}-{}-s3-v{}\ndtypes {}\n",
        entry.op_type,
        entry.since,
        realization.semantics,
        entry.since,
        realization.revision,
        dtypes.join(" ")
    )
}

/// The canonical text whose SHA-256 is a GPU backend's realization rule of an entry (packet §7):
/// its schema line, the entry with its schema digest, the semantics `<entry>-<since>-<word>-v1`,
/// the numerical class against the CPU reference, and the one dtype a GPU computes in S6.
#[must_use]
pub fn gpu_realization_text(entry: &OnnxSchemaEntry, gpu: &GpuRealization, class: &str) -> String {
    let mut hex = String::with_capacity(64);
    for byte in onnx_schema_digest(entry) {
        hex.push_str(&format!("{byte:02x}"));
    }
    format!(
        "{} 1\nentry ai.onnx {} {} {hex}\nsemantics {}-{}-{}-v1\nclass {class}\ndtypes fp32\n",
        gpu.schema,
        entry.op_type,
        entry.since,
        entry.op_type.to_ascii_lowercase(),
        entry.since,
        gpu.word,
    )
}

/// The canonical text of an `onnx-graph` pass rule.
#[must_use]
pub fn pass_rule_text(pass: u32, name: &str) -> String {
    format!("onnx-graph-pass 1\npass {pass} 1 {name}\n")
}

/// The operands a head node carries for the entry after B3 folding, with the rank the entry fixes.
fn signature(op_type: &str) -> OperationSignature {
    let ranked = |rank: Option<usize>| OperandConstraint {
        element: ElementConstraint::Any,
        rank,
        layout: None,
    };
    let (operands, result) = match op_type {
        "Conv" => (
            vec![ranked(Some(4)), ranked(Some(4)), ranked(Some(1))],
            Some(4),
        ),
        "MaxPool" => (vec![ranked(Some(4))], Some(4)),
        "Add" => (vec![ranked(None), ranked(None)], None),
        "Constant" => (Vec::new(), None),
        _ => (vec![ranked(None)], None),
    };
    OperationSignature {
        operands,
        results: vec![ranked(result)],
        shape_relation: ShapeRelation::Unconstrained,
    }
}

/// The declaration of one entry with its realizations.
///
/// # Errors
/// Refuses an entry whose identity or rule hashes cannot be built.
pub fn onnx_declaration(
    entry: &OnnxSchemaEntry,
    realization: &OnnxRealization,
) -> Result<OperationDeclaration, Refusal> {
    let id = onnx_operation_id(entry)?;
    let mut declaration = OperationDeclaration::new(
        id.namespace().clone(),
        id.name().clone(),
        id.version(),
        DialectLevel::Core,
    );
    declaration.schema_hash = Some(id.schema_hash().clone());
    declaration.signature = Some(signature(entry.op_type));
    declaration.effects = Some(EffectDeclaration {
        mutates_state: false,
        communicates: false,
        consumes_rng: false,
        may_fail: false,
    });
    if let Some((pass, name)) = realization.eliminated_by {
        declaration.realizations.push(OperationRealization {
            target: RealizationTarget::CoreDecomposition,
            rule: content_hash(
                "onnx-graph-pass",
                1,
                Sha256::digest(pass_rule_text(pass, name).as_bytes()).into(),
            )?,
        });
    }
    if !realization.cpu_dtypes.is_empty() {
        let backend = BackendId::new(CPU_BACKEND_ID).map_err(|_| registration_refusal())?;
        declaration.realizations.push(OperationRealization {
            target: RealizationTarget::NativeRegion(backend),
            rule: content_hash(
                "onnx-cpu-realization",
                1,
                Sha256::digest(cpu_realization_text(entry, realization).as_bytes()).into(),
            )?,
        });
    }
    for gpu in &ONNX_GPU_REALIZATIONS {
        // the wider Resize-11 is claimed by the backends that run the linear mode, each in its own class
        let class = if crate::onnx_schema::is_resize_wide(entry) {
            RESIZE_LINEAR_GPU_CLASSES
                .iter()
                .find(|(backend, _)| *backend == gpu.backend)
                .map(|(_, class)| class)
        } else {
            gpu.classes
                .iter()
                .find(|(op_type, since, _)| *op_type == entry.op_type && *since == entry.since)
                .map(|(_, _, class)| class)
        };
        let Some(class) = class else {
            continue;
        };
        let backend = BackendId::new(gpu.backend).map_err(|_| registration_refusal())?;
        declaration.realizations.push(OperationRealization {
            target: RealizationTarget::NativeRegion(backend),
            rule: content_hash(
                gpu.schema,
                1,
                Sha256::digest(gpu_realization_text(entry, gpu, class).as_bytes()).into(),
            )?,
        });
    }
    Ok(declaration)
}

/// **The GPU backends that run the linear Resize** (the wider Resize-11 of profile version 8; ADR-0045 amendment of
/// 2026-12-01), each with the class of its sums against the CPU oracle. A backend is written here when its kernel holds
/// the definition's bits (`tenta_schedule::graph::resize_linear_axis`) on its device: AMD since 2026-12-01
/// (`emitter::graph_device_tests::the_linear_resize_is_the_definition_on_the_card`), NVIDIA since 2026-12-01 (its
/// `tests/graph_resize_linear.rs`, on the GB10), the Apple GPU since 2026-12-01, whose arithmetic flushes a subnormal, so its
/// class is the flush variant (`graph_resize_tests::the_linear_resize_is_the_definition_on_the_device`: every other bit, a
/// NaN's payload included). The shared admission's table of
/// the same backends is `tenta_schedule::graph::RESIZE_LINEAR_BACKENDS`, held equal to this one by a control there.
pub const RESIZE_LINEAR_GPU_CLASSES: [(&str, &str); 3] = [
    (AMD_BACKEND_ID, "exact"),
    (NVIDIA_BACKEND_ID, "exact"),
    (APPLE_GPU_BACKEND_ID, "exact-or-flush"),
];

/// Registers a schema table's entries with the realizations listed for them.
///
/// Refuses, before registering anything, a table in which two entries lower-case to the same
/// `(name, version)` (contract 2.1, control C1) or an entry with no listed realization.
///
/// # Errors
/// The collision, the missing realization, or the registry's own refusal of a declaration.
pub fn register_onnx_table(
    registry: &mut IrRegistry,
    table: &[OnnxSchemaEntry],
    realizations: &[OnnxRealization],
) -> Result<Vec<RegisteredSemanticId>, Refusal> {
    let mut seen = BTreeSet::new();
    let mut declarations = Vec::with_capacity(table.len());
    for entry in table {
        if !seen.insert((entry.op_type.to_ascii_lowercase(), entry.since)) {
            return Err(registration_refusal());
        }
        let realization = realizations
            .iter()
            .find(|r| r.op_type == entry.op_type && r.since == entry.since)
            .ok_or_else(registration_refusal)?;
        declarations.push(onnx_declaration(entry, realization)?);
    }
    declarations
        .into_iter()
        .map(|declaration| registry.register_operation(declaration))
        .collect()
}

/// Registers every entry of the schema table with its CPU realizations and the GPU claims that name it (contract 2.1; ADR-0045
/// amendments of 2026-11-01), and the wider Conv-11 and the wider Resize-11 (ADR-0045 amendment of 2026-12-01) as second
/// identities of `(Conv, 11)` and `(Resize, 11)` beside the originals.
///
/// # Errors
/// As [`register_onnx_table`].
pub fn register_onnx_entries(
    registry: &mut IrRegistry,
) -> Result<Vec<RegisteredSemanticId>, Refusal> {
    let mut registered = register_onnx_table(registry, &ONNX_SCHEMA_TABLE, &ONNX_REALIZATIONS)?;
    registered.extend(register_onnx_table(
        registry,
        &[*crate::onnx_schema::conv_s2_entry()],
        &ONNX_REALIZATIONS,
    )?);
    registered.extend(register_onnx_table(
        registry,
        &[*crate::onnx_schema::resize_s2_entry()],
        &ONNX_REALIZATIONS,
    )?);
    Ok(registered)
}

/// The registered identity of a head operation `(name, version, schema digest)` in profile `profile`'s table, or `None` when
/// the triple is not an entry of it (the host then refuses before any plugin call): a profile 1 head names only the ten original entries.
#[must_use]
pub fn head_operation_entry(
    profile: u32,
    name: &str,
    version: u32,
    schema_digest: &[u8; 32],
) -> Option<&'static OnnxSchemaEntry> {
    schema_table(profile).into_iter().find(|entry| {
        entry.op_type == name
            && u32::try_from(entry.since).ok() == Some(version)
            && onnx_schema_digest(entry) == *schema_digest
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_has_one_realization_row() {
        for entry in &ONNX_SCHEMA_TABLE {
            assert!(
                ONNX_REALIZATIONS
                    .iter()
                    .any(|r| r.op_type == entry.op_type && r.since == entry.since),
                "{}",
                entry.op_type
            );
        }
    }
}
