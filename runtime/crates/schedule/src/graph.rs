// =============================================================================
// File: graph.rs
// Description: The backend-neutral half of running an onnx-graph v1 head (TF-P02-080 S3,
//              contract section 5): admission against a backend's realization table, the shape
//              of every value re-derived from the operands, the work count, and the arena plan v1.
// Example: let program = admit(&head, &table, max_requests)?; let plan = plan(&program, |_| 0)?;
// =============================================================================

//! **The head's shapes are never trusted.** The S2 parser checks the grammar, not the operators'
//! schemas: a well-formed head can declare a result that a kernel would not produce. Executing it
//! would read or write the wrong extents, and on a GPU that is a real out-of-bounds write. So
//! every result's dimensions are derived again here from its operands and its record, and refused
//! unless they equal the head's (contract N4). Every backend runs the same rules (decision S3-2):
//! a parity table can only compare backends that agree on what the program is.
//!
//! **Nothing here touches a tensor's values.** Admission, shape derivation, work counting and
//! planning are about the program, not the arithmetic, so sharing them breaks no ADR-0002 rule:
//! the reference re-derives every shape on its own.
//!
//! **The order of the rules is the order of the refusals** (contract 5.3): operations, records,
//! nodes, output copies, weights, then the per-call bound. The first failing rule refuses, and a
//! refusal names the rule and where it fired.

use std::collections::BTreeMap;
use tenta_execution_artifact::{
    OnnxGraphDimension, OnnxGraphExpression, OnnxGraphField, OnnxGraphHead, OnnxGraphNode,
    OnnxGraphOperand, onnx_graph_dtype_width,
};

/// Work units one `run_graph` call may declare: `max_requests` × the per-request work (rules N5,
/// P1 and P2; charge table 3.3).
pub const GRAPH_WORK_CAP: u64 = 1 << 36;
/// Plan steps one load may take (charge table 3.4).
pub const GRAPH_PLAN_CAP: u64 = 67_108_864;
/// Arena slot alignment and rounding, in bytes (contract 5.4).
pub const GRAPH_ARENA_ALIGN: u64 = 64;

const ABSENT: u32 = u32::MAX;
const I64_MAX: u64 = i64::MAX as u64;

/// The SHA-256 of each canonical schema text of every entry any `onnx-graph` profile names, in the order of [`tenta_ir`'s table]
/// (`ONNX_SCHEMA_TABLE`; the wider Conv-11 follows the entries of its profile, and the wider Resize-11 of profile 8 is the last), as `(op_type, since, digest, profile)` with the
/// profile version that adds the entry; a test in `tenta-ir` pins them to that table.
pub const ONNX_SCHEMA_DIGESTS: [(&str, u32, [u8; 32], u32); 54] = [
    (
        "Add",
        7,
        [
            0x96, 0x3d, 0x58, 0x6b, 0x5e, 0x7e, 0x3a, 0xb9, 0x19, 0xe1, 0xf8, 0x1c, 0x09, 0xa3,
            0x6b, 0x86, 0x22, 0xe8, 0x4b, 0x19, 0x14, 0xb1, 0xa3, 0xf0, 0xbe, 0xa1, 0x32, 0xd3,
            0xd9, 0x84, 0x1a, 0x34,
        ],
        1,
    ),
    (
        "Constant",
        11,
        [
            0x6c, 0x4c, 0x5f, 0x7a, 0xb6, 0x47, 0xb8, 0x97, 0x2d, 0x65, 0x57, 0x27, 0xc2, 0x17,
            0x8f, 0xc2, 0x0d, 0xd3, 0xe8, 0xeb, 0x5b, 0xcb, 0x85, 0xd0, 0x43, 0xa8, 0x73, 0x36,
            0x27, 0x59, 0xa4, 0xa9,
        ],
        1,
    ),
    (
        "Conv",
        11,
        [
            0xc2, 0x4b, 0x74, 0x78, 0x09, 0x64, 0x11, 0x31, 0xcb, 0x04, 0x75, 0x9e, 0x21, 0x82,
            0x7d, 0x0c, 0x60, 0xb6, 0x36, 0x82, 0xc9, 0x45, 0x75, 0xbe, 0x08, 0x57, 0xeb, 0xa7,
            0xa8, 0x63, 0xdc, 0x06,
        ],
        1,
    ),
    (
        "Identity",
        1,
        [
            0x69, 0x80, 0x76, 0x7c, 0xc6, 0xca, 0xb4, 0x2a, 0xeb, 0x63, 0x72, 0x0b, 0xbd, 0x49,
            0x10, 0x4d, 0x03, 0x57, 0x22, 0x5c, 0x7b, 0xc1, 0x49, 0x61, 0xfa, 0xb5, 0x47, 0xaa,
            0xe2, 0x52, 0x06, 0x21,
        ],
        1,
    ),
    (
        "MaxPool",
        11,
        [
            0x39, 0x44, 0x48, 0xf5, 0xd4, 0xbb, 0xea, 0x97, 0x38, 0xab, 0xb9, 0xe5, 0x4b, 0x9f,
            0x22, 0x30, 0xaa, 0x5e, 0x1c, 0x99, 0x4c, 0xb2, 0x92, 0x3e, 0x3d, 0x68, 0x38, 0x36,
            0xb9, 0x31, 0xae, 0xcf,
        ],
        1,
    ),
    (
        "Relu",
        6,
        [
            0x30, 0xcb, 0xc2, 0xc9, 0xbf, 0xf0, 0xc2, 0xe1, 0xa8, 0xec, 0x30, 0x3a, 0x22, 0x48,
            0xef, 0xe1, 0x65, 0xc0, 0x51, 0x5c, 0xdc, 0x86, 0x0f, 0x08, 0x4e, 0x77, 0x30, 0x8e,
            0x74, 0x7e, 0xc8, 0x12,
        ],
        1,
    ),
    (
        "Reshape",
        5,
        [
            0xef, 0x1a, 0x74, 0xc9, 0x82, 0x41, 0x47, 0xe9, 0x21, 0x7a, 0x20, 0x8e, 0x97, 0x36,
            0xa7, 0x11, 0x95, 0xe7, 0x0c, 0x59, 0x4c, 0xdd, 0x47, 0xca, 0x0b, 0x7d, 0x40, 0xcd,
            0x4c, 0xca, 0x9c, 0xa9,
        ],
        1,
    ),
    (
        "Resize",
        11,
        [
            0xdd, 0x6c, 0x89, 0xe1, 0x1d, 0x45, 0xdc, 0x33, 0xa6, 0xe5, 0x00, 0xdb, 0xf6, 0x52,
            0xba, 0xf4, 0x61, 0xe3, 0x1a, 0x8c, 0x96, 0x60, 0x21, 0xa4, 0x11, 0x89, 0xf9, 0x1a,
            0x04, 0x1d, 0x15, 0x6a,
        ],
        1,
    ),
    (
        "Sigmoid",
        6,
        [
            0x42, 0x09, 0x79, 0x14, 0x02, 0xbf, 0x66, 0xa8, 0xc8, 0x10, 0x1e, 0xd2, 0x54, 0x3c,
            0xd5, 0x98, 0x2f, 0xa4, 0x1a, 0x9f, 0xb1, 0x51, 0x53, 0x8f, 0x68, 0x21, 0xa2, 0x7d,
            0x9e, 0xe2, 0x9e, 0x0b,
        ],
        1,
    ),
    (
        "Transpose",
        1,
        [
            0xe4, 0x79, 0x90, 0x04, 0x53, 0x5d, 0x5b, 0xd6, 0x50, 0xde, 0x83, 0xc4, 0xc8, 0x74,
            0x15, 0x44, 0xc4, 0xef, 0x00, 0xe9, 0x2f, 0x32, 0x4a, 0x32, 0x9a, 0xd0, 0xbd, 0x8b,
            0xe0, 0xd8, 0x4d, 0x9c,
        ],
        1,
    ),
    (
        "Concat",
        11,
        [
            0xe0, 0xd8, 0x13, 0x71, 0x4c, 0x7a, 0xa7, 0x0b, 0x40, 0xe9, 0x08, 0xe8, 0xbd, 0x69,
            0xd8, 0xa5, 0x6c, 0xfe, 0x7d, 0xc1, 0xe3, 0x9d, 0x28, 0x24, 0x43, 0xf8, 0xf0, 0xb8,
            0xc8, 0xe0, 0x73, 0xe1,
        ],
        2,
    ),
    (
        "Mul",
        7,
        [
            0x07, 0x43, 0xfa, 0x92, 0x07, 0x89, 0x03, 0xcb, 0x83, 0x40, 0xb8, 0xdc, 0x72, 0x9d,
            0xa9, 0x87, 0xc4, 0xf1, 0x8c, 0xcb, 0xc1, 0xe9, 0x95, 0x63, 0x40, 0x75, 0x67, 0xcd,
            0x3b, 0xb3, 0x59, 0x50,
        ],
        2,
    ),
    (
        "Slice",
        11,
        [
            0x6d, 0x0f, 0x7c, 0x99, 0x06, 0xc6, 0x29, 0x6e, 0x4d, 0x9e, 0x86, 0x16, 0xa4, 0x69,
            0x1d, 0x9d, 0x0a, 0x9d, 0x93, 0x23, 0x29, 0x71, 0x8b, 0x96, 0x34, 0x95, 0x9d, 0x2b,
            0xca, 0x47, 0xa5, 0x65,
        ],
        2,
    ),
    (
        "BatchNormalization",
        9,
        [
            0xad, 0x51, 0x7e, 0x58, 0xb4, 0xcd, 0xab, 0x31, 0x8e, 0x6d, 0x80, 0x26, 0xa5, 0x60,
            0xbf, 0xc8, 0x8a, 0x40, 0x01, 0x0f, 0x0c, 0x7a, 0x46, 0x3d, 0x39, 0x42, 0xd1, 0x37,
            0x04, 0xe7, 0x72, 0x58,
        ],
        3,
    ),
    (
        "ConvTranspose",
        11,
        [
            0xe0, 0x0b, 0xe6, 0x91, 0xd6, 0xb5, 0xf3, 0xdb, 0xa6, 0xef, 0x1c, 0x71, 0x79, 0x5e,
            0x62, 0x2d, 0xfd, 0x95, 0x99, 0x3e, 0x4d, 0xc7, 0x4e, 0x75, 0x3a, 0x17, 0x5e, 0x92,
            0xc2, 0xc4, 0x02, 0xe9,
        ],
        3,
    ),
    (
        "GlobalAveragePool",
        1,
        [
            0x88, 0x88, 0x21, 0xac, 0x6e, 0x5f, 0x0e, 0x16, 0xda, 0x22, 0x86, 0x08, 0x07, 0xa6,
            0x09, 0x27, 0x99, 0xc2, 0x7b, 0xf9, 0x3a, 0x5c, 0xff, 0xec, 0xac, 0xf4, 0x34, 0x73,
            0x48, 0x48, 0x9a, 0xef,
        ],
        3,
    ),
    (
        "HardSigmoid",
        6,
        [
            0xad, 0xb5, 0x95, 0x1f, 0x71, 0x2b, 0xef, 0xc0, 0xb3, 0x58, 0x70, 0x94, 0x12, 0x8b,
            0x77, 0x41, 0x69, 0x9f, 0xa8, 0xb3, 0x4a, 0xfb, 0xfb, 0xd5, 0x81, 0x42, 0x5b, 0x19,
            0x5b, 0xb0, 0x6f, 0xfa,
        ],
        3,
    ),
    (
        "AveragePool",
        11,
        [
            0x4c, 0xf0, 0xe2, 0x02, 0x8e, 0x37, 0xeb, 0x5d, 0xf0, 0x3d, 0xcb, 0xe8, 0x90, 0x23,
            0xc4, 0x73, 0x5e, 0x7b, 0x4c, 0x2d, 0x57, 0x16, 0xa8, 0xb8, 0x89, 0x29, 0x93, 0x3b,
            0xdc, 0xf0, 0x36, 0xdb,
        ],
        4,
    ),
    (
        "Div",
        7,
        [
            0x0e, 0x40, 0xde, 0xec, 0x12, 0x8d, 0x82, 0x25, 0x34, 0xc5, 0x75, 0x44, 0x32, 0xeb,
            0x95, 0x0e, 0x0b, 0x4a, 0xdb, 0x18, 0x39, 0x60, 0x45, 0xdc, 0x19, 0x6d, 0x8f, 0xa5,
            0xb9, 0x4e, 0xdf, 0xe8,
        ],
        4,
    ),
    (
        "MatMul",
        9,
        [
            0xf2, 0x95, 0x80, 0x80, 0xeb, 0xe2, 0x2f, 0x3e, 0xae, 0xed, 0xae, 0x33, 0x87, 0x37,
            0xac, 0x22, 0x52, 0x38, 0xa3, 0xd5, 0x06, 0x91, 0xe9, 0x4a, 0x37, 0xbe, 0x2d, 0x43,
            0x6c, 0x8e, 0x54, 0xaa,
        ],
        4,
    ),
    (
        "Pow",
        7,
        [
            0x2f, 0x09, 0x0d, 0x55, 0x01, 0x3e, 0x26, 0x6e, 0x0b, 0x66, 0xb6, 0xe4, 0x0a, 0x2a,
            0xf6, 0x3e, 0x0b, 0xc2, 0x01, 0x84, 0xb8, 0x42, 0x33, 0x37, 0xfd, 0xca, 0x20, 0x19,
            0xb4, 0x78, 0x70, 0x30,
        ],
        4,
    ),
    (
        "ReduceMean",
        11,
        [
            0xf3, 0xc9, 0xcf, 0x54, 0x65, 0x7a, 0x4f, 0x0f, 0xf1, 0x6c, 0x97, 0xa8, 0x25, 0xca,
            0xcc, 0x74, 0x36, 0x2c, 0xa3, 0x38, 0xe9, 0x24, 0x3f, 0x67, 0x5c, 0x8b, 0xb1, 0x9d,
            0xe2, 0xa1, 0xbd, 0x14,
        ],
        4,
    ),
    (
        "Softmax",
        11,
        [
            0x72, 0x71, 0x2e, 0x98, 0x19, 0xb8, 0x95, 0xcb, 0x1f, 0x72, 0xbe, 0x5f, 0xaa, 0x23,
            0x45, 0xae, 0x29, 0x47, 0xf1, 0x3e, 0x8c, 0x83, 0xef, 0x6d, 0x6f, 0x25, 0x55, 0x7e,
            0xb1, 0x68, 0xdd, 0xeb,
        ],
        4,
    ),
    (
        "Sqrt",
        6,
        [
            0x67, 0x76, 0x4a, 0x1b, 0x53, 0xdf, 0x60, 0xee, 0x0b, 0xe5, 0x1a, 0xd5, 0x8c, 0x59,
            0xce, 0xe8, 0x46, 0xeb, 0x48, 0x39, 0x3f, 0x5d, 0x5f, 0xdb, 0xe8, 0x54, 0x3a, 0x20,
            0x02, 0xb5, 0x4a, 0x52,
        ],
        4,
    ),
    (
        "Squeeze",
        11,
        [
            0x43, 0x5c, 0x8b, 0x54, 0x07, 0xe6, 0x21, 0x87, 0xab, 0xde, 0x4c, 0x2d, 0xd4, 0xfc,
            0xb6, 0x77, 0x2d, 0x85, 0x92, 0x7b, 0xb5, 0x29, 0xfa, 0xd4, 0x44, 0x54, 0x32, 0xe6,
            0x09, 0x8c, 0xaa, 0xc3,
        ],
        4,
    ),
    (
        "Sub",
        7,
        [
            0x98, 0x06, 0x12, 0x0a, 0x9b, 0xc5, 0x0b, 0x0d, 0x48, 0x54, 0x03, 0x4e, 0x2d, 0x45,
            0x7a, 0x93, 0x66, 0x6e, 0x4c, 0xf2, 0x56, 0x62, 0x43, 0xce, 0x62, 0x1c, 0xa0, 0x59,
            0x97, 0x88, 0x5d, 0x80,
        ],
        4,
    ),
    (
        "Unsqueeze",
        11,
        [
            0xa0, 0x88, 0x9d, 0xde, 0xba, 0x52, 0x92, 0x8a, 0x26, 0xf0, 0xb7, 0x74, 0xc9, 0x7a,
            0x73, 0x7a, 0x59, 0xe4, 0x64, 0xa1, 0x38, 0xa3, 0xcc, 0x9d, 0xcf, 0x0d, 0xd1, 0xe2,
            0x58, 0x60, 0xa9, 0x02,
        ],
        4,
    ),
    (
        "Softmax",
        13,
        [
            0x19, 0xe7, 0xf0, 0xe0, 0x2f, 0xd4, 0xe8, 0xa9, 0x4b, 0x24, 0x5a, 0x13, 0x01, 0x74,
            0xcf, 0xce, 0x35, 0x95, 0xf7, 0x3c, 0x81, 0xa1, 0x41, 0xed, 0x85, 0xfe, 0x3b, 0x41,
            0xf0, 0xde, 0x95, 0x40,
        ],
        5,
    ),
    (
        "Split",
        13,
        [
            0x08, 0xe0, 0xdf, 0x62, 0x48, 0x44, 0x18, 0x1a, 0x72, 0x3f, 0x72, 0x17, 0x4f, 0x76,
            0xb0, 0x96, 0x8d, 0xc0, 0xf4, 0xe2, 0x49, 0x2b, 0x47, 0x7f, 0x97, 0x7b, 0x0d, 0x3f,
            0x64, 0xdd, 0x29, 0xf1,
        ],
        5,
    ),
    (
        "Split",
        18,
        [
            0x47, 0x07, 0x35, 0x80, 0x2e, 0x01, 0x2c, 0x77, 0xcc, 0x18, 0xfc, 0xe8, 0xdf, 0x7d,
            0xa0, 0xec, 0x8b, 0x96, 0x80, 0x1c, 0x91, 0x52, 0xba, 0xc8, 0x34, 0x09, 0x8d, 0x4a,
            0x00, 0x5f, 0x78, 0xe1,
        ],
        5,
    ),
    (
        "Erf",
        13,
        [
            0xd0, 0xf1, 0x15, 0x88, 0x76, 0x3b, 0x1e, 0xfa, 0x5b, 0x4d, 0x23, 0xe0, 0xf7, 0x8f,
            0xf8, 0xcc, 0xdd, 0x77, 0x5b, 0x5a, 0x2f, 0x6a, 0xf8, 0x67, 0x68, 0x2b, 0xd1, 0x44,
            0x99, 0xcd, 0x88, 0xd2,
        ],
        6,
    ),
    (
        "Tanh",
        13,
        [
            0x28, 0x5a, 0xc8, 0x3b, 0xb6, 0xed, 0x64, 0x96, 0x7a, 0x98, 0x33, 0xea, 0xf3, 0x53,
            0x5b, 0x33, 0x0d, 0x3b, 0x80, 0x46, 0x6d, 0x9e, 0xac, 0xec, 0x26, 0x80, 0x3f, 0xed,
            0x8b, 0x17, 0x46, 0xdc,
        ],
        6,
    ),
    (
        "Sin",
        7,
        [
            0xcd, 0x3c, 0xf9, 0xef, 0xb6, 0x7b, 0x8a, 0xc2, 0x17, 0x00, 0xbc, 0xcc, 0xd4, 0x10,
            0xe6, 0x29, 0x98, 0x5f, 0x86, 0xd8, 0x2b, 0x4e, 0x9e, 0x30, 0x54, 0x47, 0xb0, 0x56,
            0xac, 0xc1, 0x14, 0xbf,
        ],
        6,
    ),
    (
        "Cos",
        7,
        [
            0xe9, 0x7e, 0x6c, 0xf6, 0xfd, 0xfc, 0x14, 0x18, 0xdc, 0x43, 0xde, 0xa0, 0xc9, 0x06,
            0x1d, 0xf5, 0x73, 0x71, 0x74, 0xc9, 0x40, 0x11, 0x95, 0x65, 0xbe, 0xf5, 0x3a, 0x83,
            0xce, 0x44, 0xa3, 0xe2,
        ],
        6,
    ),
    (
        "Exp",
        13,
        [
            0x9c, 0x11, 0x21, 0x48, 0xf7, 0xab, 0xc4, 0xa2, 0xcd, 0x24, 0x0d, 0x0d, 0xed, 0x65,
            0x88, 0xf4, 0xb9, 0x21, 0xec, 0x50, 0xc7, 0xb8, 0xdc, 0xd1, 0x4e, 0x04, 0xf4, 0xc7,
            0x2d, 0x9d, 0x35, 0x27,
        ],
        6,
    ),
    (
        "Reciprocal",
        13,
        [
            0x06, 0x2f, 0x89, 0xfd, 0x32, 0x97, 0xd8, 0x60, 0xf8, 0x05, 0xf8, 0xd5, 0x96, 0xee,
            0x82, 0x8d, 0x1f, 0xcb, 0x05, 0x4e, 0x4c, 0x1c, 0x87, 0x86, 0xdc, 0x6d, 0x88, 0x38,
            0x9d, 0xc4, 0x30, 0xbd,
        ],
        6,
    ),
    (
        "Softplus",
        1,
        [
            0x24, 0xa9, 0x01, 0xcf, 0x7d, 0xd0, 0xdb, 0xcd, 0x7d, 0x32, 0x8d, 0xf2, 0x27, 0xa6,
            0xeb, 0x19, 0xf2, 0xfa, 0x99, 0xa8, 0xfd, 0x17, 0xf7, 0x3c, 0x8e, 0x07, 0x1c, 0x7b,
            0x04, 0x69, 0xa5, 0x79,
        ],
        6,
    ),
    (
        "Clip",
        13,
        [
            0xf7, 0xdc, 0xe4, 0x76, 0x43, 0x5d, 0x58, 0x5b, 0x0c, 0x83, 0x2e, 0xee, 0xeb, 0x04,
            0x3a, 0x54, 0x21, 0x72, 0x68, 0x1f, 0xe8, 0xc3, 0x7b, 0x3b, 0xd7, 0xea, 0x68, 0x9f,
            0xd1, 0xaf, 0xf7, 0xc7,
        ],
        6,
    ),
    (
        "PRelu",
        16,
        [
            0xfe, 0x0c, 0x10, 0x2c, 0x6f, 0x9e, 0x9a, 0xf9, 0x62, 0x32, 0xb5, 0xed, 0x34, 0x80,
            0xe0, 0x7a, 0x6d, 0x6b, 0x01, 0x21, 0x07, 0xd5, 0xfa, 0x45, 0x02, 0x76, 0x85, 0x52,
            0x23, 0xc3, 0x18, 0x48,
        ],
        6,
    ),
    (
        "Equal",
        19,
        [
            0x3e, 0x61, 0x40, 0x23, 0xe9, 0x2a, 0xf1, 0x2a, 0xde, 0x10, 0x61, 0xb6, 0x47, 0x38,
            0x8d, 0x0a, 0x3a, 0x85, 0xc8, 0x11, 0xfe, 0xf1, 0x60, 0x2e, 0xaa, 0x72, 0xf9, 0x0f,
            0xdc, 0x4c, 0x31, 0xc5,
        ],
        6,
    ),
    (
        "Where",
        16,
        [
            0xf1, 0x0c, 0x62, 0x7a, 0xb2, 0x20, 0x99, 0x06, 0x04, 0x91, 0xe9, 0x41, 0xfd, 0x5f,
            0x14, 0xee, 0x7e, 0x64, 0x8c, 0x14, 0x12, 0xc4, 0x22, 0x1e, 0x39, 0x27, 0x72, 0x2f,
            0xe7, 0x52, 0xf0, 0x95,
        ],
        6,
    ),
    (
        "Cast",
        19,
        [
            0x16, 0x10, 0x58, 0x55, 0xe9, 0x0e, 0x0a, 0x04, 0xce, 0xd6, 0x0d, 0xd1, 0x56, 0x19,
            0x70, 0xe5, 0x83, 0xad, 0x4f, 0x70, 0x0a, 0x39, 0x93, 0x92, 0x09, 0xf9, 0x25, 0x18,
            0xaa, 0xc1, 0x73, 0x82,
        ],
        6,
    ),
    (
        "Conv",
        11,
        [
            0x7f, 0xc4, 0x9d, 0xf3, 0x8f, 0x54, 0x39, 0xa6, 0x5d, 0x19, 0xfe, 0x52, 0x5b, 0x0a,
            0x3b, 0xbe, 0x31, 0x26, 0x68, 0xc9, 0x60, 0x01, 0x5b, 0x9e, 0xff, 0xe6, 0x0e, 0x00,
            0x4b, 0xf8, 0x71, 0xc8,
        ],
        6,
    ),
    (
        "ArgMax",
        11,
        [
            0x82, 0x07, 0xfc, 0x56, 0x56, 0x29, 0xa8, 0x24, 0x3b, 0xa8, 0x99, 0x49, 0x13, 0x4d,
            0x02, 0xea, 0x18, 0x3e, 0x5d, 0x4a, 0x0f, 0xf5, 0x78, 0x24, 0x8d, 0x9c, 0x95, 0xfd,
            0xbd, 0x6e, 0xeb, 0x94,
        ],
        7,
    ),
    (
        "ConstantOfShape",
        9,
        [
            0x71, 0x19, 0x79, 0x4b, 0x6e, 0x07, 0xf2, 0x25, 0xc1, 0x24, 0x6c, 0x03, 0x1a, 0xae,
            0x44, 0x73, 0x9b, 0xd6, 0xa0, 0x6a, 0xd3, 0x7d, 0xfa, 0x98, 0x33, 0xa6, 0x44, 0x00,
            0xbe, 0xa0, 0xf2, 0x1e,
        ],
        7,
    ),
    (
        "Expand",
        13,
        [
            0xf5, 0xd1, 0x89, 0x0a, 0xb9, 0x5c, 0xff, 0xb2, 0xd3, 0x70, 0xd9, 0xc6, 0x17, 0x08,
            0x43, 0x60, 0x33, 0x3b, 0x1e, 0x37, 0x34, 0xbe, 0x2b, 0xee, 0xdc, 0x54, 0x8f, 0x32,
            0x2b, 0x8b, 0x01, 0xef,
        ],
        7,
    ),
    (
        "Gather",
        11,
        [
            0x7a, 0x68, 0xfe, 0xed, 0x60, 0x25, 0xee, 0x2b, 0xf0, 0x9c, 0xea, 0x5a, 0x06, 0x60,
            0x5e, 0xf4, 0xc4, 0x85, 0x8c, 0xd3, 0xec, 0xe3, 0x0f, 0x9e, 0x31, 0x20, 0x60, 0xa2,
            0x8c, 0x92, 0x9a, 0x06,
        ],
        7,
    ),
    (
        "Gemm",
        13,
        [
            0xb4, 0x84, 0xaa, 0x0c, 0x0b, 0xdb, 0x77, 0xa0, 0x75, 0x47, 0x1a, 0x75, 0xfc, 0x64,
            0x37, 0x87, 0x59, 0x50, 0x53, 0xbd, 0xbb, 0xa1, 0x50, 0x3a, 0x3c, 0x76, 0x2a, 0xf8,
            0x6a, 0x64, 0xfe, 0x14,
        ],
        7,
    ),
    (
        "LayerNormalization",
        17,
        [
            0xdf, 0x54, 0x1c, 0xc4, 0xcf, 0xbb, 0x75, 0xb3, 0x60, 0xd4, 0x94, 0x6b, 0x21, 0xf6,
            0x81, 0xc6, 0x1a, 0x23, 0xe6, 0xfe, 0x79, 0x60, 0xb7, 0x1e, 0xed, 0xbe, 0x7a, 0x6a,
            0x57, 0x22, 0x3b, 0x04,
        ],
        7,
    ),
    (
        "Pad",
        19,
        [
            0x3a, 0x09, 0x21, 0x50, 0x22, 0xde, 0x82, 0x37, 0x6a, 0x46, 0xac, 0x77, 0x8e, 0x9d,
            0x06, 0x29, 0xbb, 0x8d, 0x15, 0x0e, 0x07, 0xb4, 0xa1, 0xf7, 0x8c, 0xe4, 0x6a, 0x2e,
            0x19, 0xbe, 0xbf, 0x93,
        ],
        7,
    ),
    (
        "ReduceMax",
        11,
        [
            0xa3, 0x22, 0x1d, 0x95, 0x78, 0x77, 0x4e, 0xf6, 0xa5, 0x92, 0xb7, 0xcc, 0xe8, 0xbe,
            0x64, 0x30, 0x5b, 0x5b, 0xa8, 0xfd, 0xb2, 0x53, 0x8f, 0x4f, 0x7a, 0xd3, 0xe4, 0x66,
            0xfd, 0x1a, 0x7b, 0x0f,
        ],
        7,
    ),
    (
        "ReduceSum",
        13,
        [
            0x2d, 0x8e, 0x2a, 0xb0, 0xaa, 0x69, 0xce, 0xbd, 0xb8, 0x29, 0xbe, 0x68, 0x4f, 0xe3,
            0xc3, 0x84, 0x04, 0xd5, 0xc8, 0x25, 0x52, 0xd0, 0x54, 0xea, 0xa8, 0x2c, 0xd0, 0xcb,
            0xbd, 0xae, 0x5a, 0x1f,
        ],
        7,
    ),
    (
        "Tile",
        13,
        [
            0x88, 0xd9, 0xa2, 0x2b, 0x0f, 0xf8, 0x3e, 0xbc, 0x45, 0xd8, 0x5e, 0x88, 0x8d, 0x47,
            0x2a, 0xa4, 0xcb, 0x4b, 0xe1, 0x09, 0xdf, 0x0b, 0x99, 0x7b, 0x22, 0x55, 0xe8, 0x90,
            0x87, 0xd2, 0xc8, 0x01,
        ],
        7,
    ),
    (
        "Resize",
        11,
        [
            0x71, 0xc4, 0x63, 0x9a, 0xe4, 0x21, 0x7f, 0xa2, 0xa1, 0x4e, 0x67, 0x45, 0xeb, 0xa6,
            0x61, 0x65, 0xaa, 0x73, 0x02, 0x52, 0x63, 0xa5, 0xca, 0xfe, 0x05, 0x13, 0xb3, 0x90,
            0x69, 0x84, 0x77, 0x8b,
        ],
        8,
    ),
];

/// The `onnx-graph` profile versions this crate admits heads of.
pub const ONNX_PROFILE_VERSIONS: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

/// The first profile version whose Resize-11 admits the linear mode (ADR-0045 amendment of 2026-12-01, the linear Resize).
pub const RESIZE_LINEAR_PROFILE: u32 = 8;

/// Whether `(name, version, digest)` is an entry of profile `profile`'s table: the entries whose profile is at most `profile`, with
/// the wider Conv-11 of profile 6 and later and the wider Resize-11 of profile 8 and later in place of the originals.
#[must_use]
pub fn is_schema_entry(profile: u32, name: &str, version: u32, digest: &[u8; 32]) -> bool {
    ONNX_PROFILE_VERSIONS.contains(&profile)
        && ONNX_SCHEMA_DIGESTS.iter().any(|(n, v, d, since)| {
            *n == name
                && *v == version
                && d == digest
                && *since <= profile
                && !(profile >= 6 && *n == "Conv" && *since == 1)
                && !(profile >= RESIZE_LINEAR_PROFILE && *n == "Resize" && *since == 1)
        })
}

/// `cubic_coeff_a = −0.75` as f32 bits: the only value the admitted subset takes.
const CUBIC_DEFAULT: u32 = 0xBF40_0000;

/// What a backend computes: per entry the tensor dtypes it realizes and the first `onnx-graph` profile version that
/// admits it, the weight value dtypes whose encodings it can load (contract 2.2), and the dtypes of the input ports its
/// nodes read (the byte, code 100, is an image's bytes a `Cast` to float reads: ADR-0045 amendment of 2026-11-30, the byte
/// input). `profile` is the profile version the table answers for: an entry of a later version is not realized.
#[derive(Clone, Copy, Debug)]
pub struct RealizationTable {
    pub entries: &'static [(&'static str, &'static [u32], u32)],
    pub weight_dtypes: &'static [u32],
    pub port_dtypes: &'static [u32],
    pub profile: u32,
}

impl RealizationTable {
    /// This table as a profile version computes it: the entries admitted by `profile` and no later one.
    pub const fn at(self, profile: u32) -> Self {
        Self { profile, ..self }
    }

    fn realizes(&self, operation: &str, dtype: u32) -> bool {
        self.entries.iter().any(|(name, dtypes, since)| {
            *name == operation && *since <= self.profile && dtypes.contains(&dtype)
        })
    }
}

/// Why a head is refused (contract 5.3). [`GraphRefusal::is_unsupported`] maps it to the ABI
/// status: `UNSUPPORTED` for what this backend cannot run, `INVALID` for a malformed program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphRefusal {
    UnknownOperation {
        operation: usize,
    },
    NotExecutable {
        operation: usize,
    },
    RecordShape {
        record: usize,
    },
    RecordValue {
        record: usize,
        field: usize,
    },
    RecordNotAdmitted {
        record: usize,
        field: usize,
    },
    NodeArity {
        node: usize,
    },
    DtypeMismatch {
        node: usize,
    },
    DtypeNotRealized {
        node: usize,
    },
    OperandShape {
        node: usize,
    },
    ResultExtent {
        node: usize,
    },
    ResultShape {
        node: usize,
    },
    SymbolicShape {
        node: usize,
    },
    /// The work bound: at a node, at the output copies (`node == None`), or per call (P2).
    WorkCap {
        node: Option<usize>,
        per_call: bool,
    },
    WeightEncoding {
        weight: usize,
    },
    /// An input port a node reads, of a dtype the backend takes no port in.
    PortDtype {
        port: usize,
    },
    PlanCap,
    /// A stored width the planner cannot place (the ADR-0045 amendment of 2026-12-02, stored width),
    /// at the first dispatch of the stated list that states it: a width other than 2 or 4, a width
    /// for a dispatch that writes no `f32` value of the arena (an integer value, an input or output
    /// port, a weight, or no value), or a width other than the one an earlier dispatch stated for the
    /// same bytes. It refuses the load: a backend's wrong statement is its defect, and no other plan
    /// stands in for it.
    StoredWidth {
        step: usize,
        width: u8,
    },
}

impl GraphRefusal {
    /// Whether the refusal means "this backend cannot run this graph" (`UNSUPPORTED`) rather than
    /// "this program is malformed" (`INVALID`).
    #[must_use]
    pub const fn is_unsupported(self) -> bool {
        matches!(
            self,
            Self::UnknownOperation { .. }
                | Self::NotExecutable { .. }
                | Self::RecordNotAdmitted { .. }
                | Self::DtypeNotRealized { .. }
                | Self::SymbolicShape { .. }
                | Self::WorkCap { .. }
                | Self::WeightEncoding { .. }
                | Self::PortDtype { .. }
                | Self::PlanCap
                | Self::StoredWidth { .. }
        )
    }

    /// The rule's name, as the packet's goldens spell it.
    #[must_use]
    pub const fn rule(self) -> &'static str {
        match self {
            Self::UnknownOperation { .. } => "UnknownOperation",
            Self::NotExecutable { .. } => "NotExecutable",
            Self::RecordShape { .. } => "RecordShape",
            Self::RecordValue { .. } => "RecordValue",
            Self::RecordNotAdmitted { .. } => "RecordNotAdmitted",
            Self::NodeArity { .. } => "NodeArity",
            Self::DtypeMismatch { .. } => "DtypeMismatch",
            Self::DtypeNotRealized { .. } => "DtypeNotRealized",
            Self::OperandShape { .. } => "OperandShape",
            Self::ResultExtent { .. } => "ResultExtent",
            Self::ResultShape { .. } => "ResultShape",
            Self::SymbolicShape { .. } => "SymbolicShape",
            Self::WorkCap { .. } => "WorkCap",
            Self::WeightEncoding { .. } => "WeightEncoding",
            Self::PortDtype { .. } => "PortDtype",
            Self::PlanCap => "PlanCap",
            Self::StoredWidth { .. } => "StoredWidth",
        }
    }
}

/// One admitted operation with its record's parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphOp {
    /// `pads` = `[top, left, bottom, right]`.
    Conv {
        group: u64,
        kernel: [u64; 2],
        pads: [u64; 4],
        strides: [u64; 2],
        /// Version 6: the dilation of each kernel axis (`[1, 1]` in every head before it, and for a one-dimensional Conv on its unit axis).
        dilations: [u64; 2],
    },
    MaxPool {
        kernel: [u64; 2],
        pads: [u64; 4],
        strides: [u64; 2],
    },
    /// The scales as f32 bit patterns, one per axis. `linear` (version 8): the result interpolates the plane of
    /// `[N, C, H, W]` between its four nearest elements over half-pixel coordinates ([`resize_linear_axis`]); otherwise
    /// each result element is the nearest one below (`asymmetric`, `floor`).
    Resize {
        scales: Vec<u32>,
        linear: bool,
    },
    Add,
    Relu,
    Sigmoid,
    Transpose {
        perm: Vec<usize>,
    },
    Reshape,
    Identity,
    /// Version 2: the operands joined along `axis`, as the node states it (a negative axis counts from the end; the rank of
    /// the operands resolves it).
    Concat {
        axis: i64,
    },
    /// Version 2: the product of two operands, broadcast as Add's.
    Mul,
    /// Version 2: constant `starts`, `ends`, `axes` and `steps`, one per listed axis, as the node states them (a negative
    /// axis counts from the end, `starts` and `ends` clamp by the specification rules).
    Slice {
        starts: Vec<i64>,
        ends: Vec<i64>,
        axes: Vec<i64>,
        steps: Vec<i64>,
    },
    /// Version 3: the inference form; `epsilon` as f32 bits.
    BatchNormalization {
        epsilon: u32,
    },
    /// Version 3: a transposed convolution whose kernel is its stride (the admitted subset), one group, no padding.
    ConvTranspose {
        kernel: [u64; 2],
    },
    /// Version 3: the mean over the spatial plane of each channel.
    GlobalAveragePool,
    /// Version 3: `max(0, min(1, alpha * x + beta))`, both as f32 bits.
    HardSigmoid {
        alpha: u32,
        beta: u32,
    },
    /// Version 4: the elementwise difference, broadcast as Add's.
    Sub,
    /// Version 4: the elementwise quotient, broadcast as Add's.
    Div,
    /// Version 4: the square root.
    Sqrt,
    /// Version 4: `x * x` (the admitted exponent is 2.0).
    Pow,
    /// Version 4: the mean over the last axis, kept as a unit axis.
    ReduceMean,
    /// Version 4: the listed unit axes removed, as the node states them (a negative axis counts from the end).
    Squeeze {
        axes: Vec<i64>,
    },
    /// Version 4: the matrix product over the last two axes, the batch axes broadcast.
    MatMul,
    /// Version 4: the softmax over the last axis.
    Softmax,
    /// Version 4: the unit axes inserted, at the positions the node states in the result's rank.
    Unsqueeze {
        axes: Vec<i64>,
    },
    /// Version 4: the mean of each window, no padding.
    AveragePool {
        kernel: [u64; 2],
        strides: [u64; 2],
    },
    /// Version 6: the error function (`tenta-erf` v2: binary32, two polynomials, every step one rounded IEEE operation).
    Erf,
    /// Version 6: hyperbolic tangent (`tenta-tanh` v1).
    Tanh,
    /// Version 6: sine (`tenta-sin` v1).
    Sin,
    /// Version 6: cosine (`tenta-cos` v1).
    Cos,
    /// Version 6: e to the x (`tenta-exp` v1, rounded once).
    Exp,
    /// Version 6: `1 / x`, a correctly rounded binary32 division.
    Reciprocal,
    /// Version 6: `ln(1 + e^x)` (`tenta-softplus` v1).
    Softplus,
    /// Version 6: `min(max(x, lo), hi)` with the bounds as f32 bits (an absent bound is `None`).
    Clip {
        lo: Option<u32>,
        hi: Option<u32>,
    },
    /// Version 6: `x < 0 ? slope * x : x`, the slope broadcast to `x`.
    PRelu,
    /// Version 6: `a == b` into a bool byte.
    Equal,
    /// Version 6: `condition ? x : y`, the three broadcast.
    Where,
    /// Version 6: between f32 (ADR code 66) and the bool byte (100): `from` and `to` are the ADR codes.
    Cast {
        from: u32,
        to: u32,
    },
    /// Version 7: `Pad` by `pads` (the `before` extents of every axis, then the `after` extents), `edge` repeating the border or the constant
    /// `value` (f32 bits) filling it.
    Pad {
        pads: Vec<u64>,
        edge: bool,
        value: u32,
    },
    /// Version 7: the input broadcast to `shape` (right-aligned, an extent of 1 repeats).
    Expand {
        shape: Vec<u64>,
    },
    /// Version 7: the input repeated `repeats[axis]` times along each axis.
    Tile {
        repeats: Vec<u64>,
    },
    /// Version 7: a ConstantOfShape: `shape` filled with `value` (f32 bits). It reads no operand.
    Fill {
        shape: Vec<u64>,
        value: u32,
    },
    /// Version 7: the embedding lookup (Gather-11 on axis 0): operand 0 a float table `[V, ..]`, operand 1 `int64` indices; the result is the row of the
    /// table each index names, `indices.dims ++ table.dims[1..]`. An index outside `[-V, V)` (a negative one counts once from the end) gives a row of zeros.
    Embedding,
    /// Version 7: a float constant list the load computed (ADR-0045 amendment of 2026-11-01, static integer subgraphs): `shape` and the `values` in
    /// row-major order (f32 bits). It reads no operand; the result is a copy of the list.
    ConstantList {
        shape: Vec<u64>,
        values: Vec<u32>,
    },
    /// Version 7: the sum over the last axis, ascending from `+0.0` with each addition rounded (ReduceMean's order, without the division); the
    /// result keeps the axis with extent 1. A ReduceSum-13 over another axis, or without `keepdims`, is this node beside a Transpose and a Reshape.
    ReduceSum,
    /// Version 7: ArgMax over the last axis of a float tensor, `int64` (code 98) result, the axis kept with extent 1: the lowest index of the largest
    /// element, a NaN never the largest, 4294967295 for a row holding no number (`GreedyPickRepr::of_row`'s token).
    ArgMax,
    /// Version 7: the largest element over the last axis, the axis kept with extent 1: the first of equal elements, a NaN never the largest,
    /// negative infinity for a row holding no number (`GreedyPickRepr::of_row`'s value).
    ReduceMax,
    /// Version 7: LayerNormalization over the last axis, `y = ((x - mean) / sqrt(var + epsilon)) * scale + bias`; `epsilon` is f32 bits. The
    /// operands are `x`, `scale` and, when there is one, `bias`.
    LayerNorm {
        epsilon: u32,
    },
}

/// A dimension descriptor: static, or an expression of the head's table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dim {
    Static(u64),
    Expr(u32),
    /// A value-dependent dimension: never the result of a v1 operator.
    ValueDependent,
}

/// One admitted node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphNode {
    pub op: GraphOp,
    pub dtype: u32,
    /// Present data operands, value indices.
    pub operands: Vec<u32>,
    pub result: u32,
}

/// The admitted program a backend keeps (contract 5.5). Immutable after admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphProgram {
    pub input_count: u32,
    pub weight_count: u32,
    pub dtypes: Vec<u32>,
    pub dims: Vec<Vec<Dim>>,
    pub expressions: Vec<OnnxGraphExpression>,
    pub nodes: Vec<GraphNode>,
    /// The value each output port names, in port order.
    pub outputs: Vec<u32>,
    /// Per input port and dimension, the symbol it carries (0 = free).
    pub input_symbols: Vec<Vec<u32>>,
    /// Each symbol's `[min, max]` from the input ports.
    pub symbol_bounds: BTreeMap<u32, (u64, u64)>,
    /// Work units of one request at the max bounds, copies included.
    pub work_per_request: u64,
}

/// Where a value lives during a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueLocation {
    Input(usize),
    Weight(usize),
    /// Written straight into the caller's buffer of this output port.
    Output(usize),
    /// A slot of the seat's arena, at this byte offset.
    Arena(u64),
    /// A value no step writes: the initial location of every value a planner has not placed.
    Unused,
    /// A node result a fused dispatch never materializes (F1's Conv result, F2's Resize result,
    /// F3's Transpose and Reshape results): the dispatch that absorbs it computes it in registers.
    Absorbed,
}

/// The arena plan v1 (contract 5.4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArenaPlan {
    pub arena_bytes_per_seat: u64,
    pub steps: u64,
    /// Per value, where it lives.
    pub locations: Vec<ValueLocation>,
    /// Output ports filled by a copy after the last node: `(port, source value)`.
    pub copies: Vec<(usize, u32)>,
}

const fn layout(name: &str) -> Option<&'static [u8]> {
    // Field kinds: 1 int, 2 float, 3 spelling, 4 ints, 5 floats.
    match name.as_bytes() {
        b"Conv" => Some(&[3, 4, 1, 4, 4, 4]),
        b"MaxPool" => Some(&[3, 1, 4, 4, 4, 1, 4]),
        b"Resize" => Some(&[3, 2, 1, 2, 3, 3, 5, 5]),
        b"Transpose" | b"Reshape" => Some(&[4]),
        b"Add" | b"Relu" | b"Sigmoid" | b"Identity" | b"Mul" => Some(&[]),
        b"Concat" => Some(&[1]),
        b"Slice" => Some(&[4, 4, 4, 4]),
        b"BatchNormalization" | b"HardSigmoid" => Some(&[2, 2]),
        b"Sub" | b"Div" | b"Sqrt" | b"MatMul" => Some(&[]),
        b"Pow" => Some(&[5]),
        b"ReduceMean" | b"ReduceMax" => Some(&[4, 1]),
        // the axis, keepdims, select last index
        b"ArgMax" => Some(&[1, 1, 1]),
        b"Softmax" => Some(&[1]),
        // the axis, then the size of each result (resolved by the load from `split` or `num_outputs`)
        b"Split" => Some(&[1, 4]),
        b"Erf" | b"Tanh" | b"Sin" | b"Cos" | b"Exp" | b"Reciprocal" | b"Softplus" | b"PRelu"
        | b"Equal" | b"Where" => Some(&[]),
        // the bounds as lists of at most one f32 (empty: unbounded)
        b"Clip" => Some(&[5, 5]),
        // the target type, an ONNX code (1 float, 9 bool)
        b"Cast" => Some(&[1]),
        b"Squeeze" | b"Unsqueeze" => Some(&[4]),
        // version 7: the mode, the pads (before every axis, then after), the constant (empty: zero); the target shape; the repeats; the shape and the fill
        b"Pad" => Some(&[3, 4, 5]),
        b"Expand" | b"Tile" => Some(&[4]),
        b"ConstantOfShape" => Some(&[4, 5]),
        // the list node (version 7): the shape, the elements
        b"Constant" => Some(&[4, 5]),
        // the embedding lookup (version 7): the axis (0)
        b"Gather" => Some(&[1]),
        // alpha, beta, transA, transB; the axis, epsilon, stash type; keepdims, noop with empty axes, the axes
        b"Gemm" => Some(&[2, 2, 1, 1]),
        b"LayerNormalization" => Some(&[1, 2, 1]),
        b"ReduceSum" => Some(&[1, 1, 4]),
        b"AveragePool" => Some(&[3, 1, 1, 4, 4, 4]),
        b"GlobalAveragePool" => Some(&[]),
        b"ConvTranspose" => Some(&[3, 4, 1, 4, 4, 4, 4]),
        _ => None,
    }
}

/// The most elements one constant list node holds (ADR-0045 amendment of 2026-11-01, static integer subgraphs).
pub const CONSTANT_LIST_MAX_ELEMENTS: u64 = 1024;
/// The most constant list nodes one graph holds.
pub const CONSTANT_LIST_MAX_NODES: usize = 16;

/// The most operands one Concat joins (the head's operand count bound for version 2).
pub const CONCAT_MAX_OPERANDS: usize = 64;

const fn arity(name: &str) -> (usize, usize) {
    match name.as_bytes() {
        b"Conv" | b"ConvTranspose" => (2, 3),
        b"Add" | b"Mul" | b"Sub" | b"Div" | b"MatMul" | b"PRelu" | b"Equal" => (2, 2),
        b"Where" => (3, 3),
        b"ConstantOfShape" | b"Constant" => (0, 0),
        b"Gather" => (2, 2),
        b"Gemm" | b"LayerNormalization" => (2, 3),
        b"BatchNormalization" => (5, 5),
        b"Concat" => (1, CONCAT_MAX_OPERANDS),
        _ => (1, 1),
    }
}

fn kind_of(field: &OnnxGraphField) -> u8 {
    match field {
        OnnxGraphField::Int(_) => 1,
        OnnxGraphField::Float(_) => 2,
        OnnxGraphField::Spelling(_) => 3,
        OnnxGraphField::Ints(_) => 4,
        OnnxGraphField::Floats(_) => 5,
    }
}

fn int(fields: &[OnnxGraphField], index: usize) -> i64 {
    match fields.get(index) {
        Some(OnnxGraphField::Int(v)) => *v,
        _ => 0,
    }
}

fn float_bits(fields: &[OnnxGraphField], index: usize) -> u32 {
    match fields.get(index) {
        Some(OnnxGraphField::Float(v)) => *v,
        _ => 0,
    }
}

fn spelling(fields: &[OnnxGraphField], index: usize) -> &str {
    match fields.get(index) {
        Some(OnnxGraphField::Spelling(v)) => v.as_str(),
        _ => "",
    }
}

fn ints(fields: &[OnnxGraphField], index: usize) -> &[i64] {
    match fields.get(index) {
        Some(OnnxGraphField::Ints(v)) => v.as_slice(),
        _ => &[],
    }
}

fn floats(fields: &[OnnxGraphField], index: usize) -> &[u32] {
    match fields.get(index) {
        Some(OnnxGraphField::Floats(v)) => v.as_slice(),
        _ => &[],
    }
}

fn finite(bits: u32) -> bool {
    f32::from_bits(bits).is_finite()
}

/// **The nodes that expand to others** (ADR-0045 amendment of 2026-11-01, opset 13 and later): a `Split` is one `Slice` a result, and a
/// Softmax-13 over an axis that is not the last is a transpose that swaps the axis with the last, the last-axis softmax, and the same
/// transpose back (a swap is its own inverse). Both move or copy values and compute no new arithmetic, so no backend learns a new kernel.
/// `Ok(false)` when the node is an ordinary one for the caller to admit.
#[allow(clippy::too_many_arguments)]
fn expand_node(
    program: &mut GraphProgram,
    table: &RealizationTable,
    index: usize,
    node: &OnnxGraphNode,
    name: &str,
    version: u32,
    fields: &[OnnxGraphField],
    total: &mut u64,
) -> Result<bool, GraphRefusal> {
    let conv_1d = name == "Conv"
        && node
            .operands
            .first()
            .and_then(|v| usize::try_from(*v).ok())
            .and_then(|i| program.dims.get(i))
            .is_some_and(|dims| dims.len() == 3);
    if name == "Gemm" {
        return expand_gemm(program, table, index, node, fields, total);
    }
    if name == "ReduceSum" {
        return expand_reduce_sum(program, table, index, node, fields, total);
    }
    if name != "Split" && !(name == "Softmax" && version == 13) && !conv_1d {
        return Ok(false);
    }
    let arity = GraphRefusal::NodeArity { node: index };
    let shape = GraphRefusal::ResultShape { node: index };
    if conv_1d {
        return expand_conv_1d(program, table, index, node, fields, total);
    }
    let [operand] = node.operands.as_slice() else {
        return Err(arity);
    };
    let operand = *operand;
    let index_of = |value: u32| usize::try_from(value).ok();
    let (Some(x), Some(dtype)) = (
        index_of(operand).and_then(|i| program.dims.get(i)).cloned(),
        index_of(operand)
            .and_then(|i| program.dtypes.get(i))
            .copied(),
    ) else {
        return Err(arity);
    };
    let rank = i64::try_from(x.len()).unwrap_or(i64::MAX);
    let axis = int(fields, 0);
    if axis < -rank || axis >= rank {
        return Err(shape);
    }
    let axis = usize::try_from(if axis < 0 { axis + rank } else { axis }).map_err(|_| shape)?;
    let account = |program: &GraphProgram, total: &mut u64, result: u32, times: u64| {
        let out = program
            .max_dims(result)
            .and_then(|d| product(&d))
            .and_then(|out| out.checked_mul(times))
            .ok_or(GraphRefusal::ResultExtent { node: index })?;
        *total = total
            .checked_add(out)
            .filter(|t| *t <= GRAPH_WORK_CAP)
            .ok_or(GraphRefusal::WorkCap {
                node: Some(index),
                per_call: false,
            })?;
        Ok::<(), GraphRefusal>(())
    };
    if name == "Softmax" {
        if axis + 1 == x.len() {
            return Ok(false);
        }
        let [result] = node.results.as_slice() else {
            return Err(arity);
        };
        let result = *result;
        let declared = index_of(result).and_then(|i| program.dims.get(i));
        if result == ABSENT || declared != Some(&x) {
            return Err(shape);
        }
        if index_of(result)
            .and_then(|i| program.dtypes.get(i))
            .copied()
            != Some(dtype)
        {
            return Err(GraphRefusal::DtypeMismatch { node: index });
        }
        if !table.realizes("Softmax", dtype) || !table.realizes("Transpose", dtype) {
            return Err(GraphRefusal::DtypeNotRealized { node: index });
        }
        let mut perm: Vec<usize> = (0..x.len()).collect();
        let last = x.len() - 1;
        perm.swap(axis, last);
        let swapped: Vec<Dim> = perm.iter().filter_map(|p| x.get(*p).copied()).collect();
        let first = u32::try_from(program.dims.len()).map_err(|_| arity)?;
        for _ in 0..2 {
            program.dtypes.push(dtype);
            program.dims.push(swapped.clone());
        }
        let (t1, t2) = (first, first + 1);
        account(program, total, result, 3)?;
        program.nodes.push(GraphNode {
            op: GraphOp::Transpose { perm: perm.clone() },
            dtype,
            operands: vec![operand],
            result: t1,
        });
        program.nodes.push(GraphNode {
            op: GraphOp::Softmax,
            dtype,
            operands: vec![t1],
            result: t2,
        });
        program.nodes.push(GraphNode {
            op: GraphOp::Transpose { perm },
            dtype,
            operands: vec![t2],
            result,
        });
        return Ok(true);
    }
    // Split: the record is (axis, the size of each result), the sizes summing to the axis extent.
    let sizes = ints(fields, 1);
    let Some(&Dim::Static(extent)) = x.get(axis) else {
        return Err(shape);
    };
    let sum = sizes.iter().try_fold(0_u64, |sum, size| {
        sum.checked_add(u64::try_from(*size).ok()?)
    });
    if sum != Some(extent) || node.results.len() > sizes.len() {
        return Err(shape);
    }
    if !table.realizes("Split", dtype) || !table.realizes("Slice", dtype) {
        return Err(GraphRefusal::DtypeNotRealized { node: index });
    }
    let mut start = 0_i64;
    for (k, size) in sizes.iter().enumerate() {
        let from = start;
        start += *size;
        let result = node.results.get(k).copied().unwrap_or(ABSENT);
        if result == ABSENT {
            continue;
        }
        let mut want = x.clone();
        if let Some(slot) = want.get_mut(axis) {
            *slot = Dim::Static(u64::try_from(*size).map_err(|_| shape)?);
        }
        let declared = index_of(result).and_then(|i| program.dims.get(i));
        if declared != Some(&want) {
            return Err(shape);
        }
        if index_of(result)
            .and_then(|i| program.dtypes.get(i))
            .copied()
            != Some(dtype)
        {
            return Err(GraphRefusal::DtypeMismatch { node: index });
        }
        account(program, total, result, 1)?;
        program.nodes.push(GraphNode {
            op: GraphOp::Slice {
                starts: vec![from],
                ends: vec![start],
                axes: vec![i64::try_from(axis).map_err(|_| shape)?],
                steps: vec![1],
            },
            dtype,
            operands: vec![operand],
            result,
        });
    }
    Ok(true)
}

/// Adds `times` the result's elements to the work total, refusing past the cap.
fn account_work(
    program: &GraphProgram,
    total: &mut u64,
    index: usize,
    result: u32,
    times: u64,
) -> Result<(), GraphRefusal> {
    let out = program
        .max_dims(result)
        .and_then(|d| product(&d))
        .and_then(|out| out.checked_mul(times))
        .ok_or(GraphRefusal::ResultExtent { node: index })?;
    *total = total
        .checked_add(out)
        .filter(|t| *t <= GRAPH_WORK_CAP)
        .ok_or(GraphRefusal::WorkCap {
            node: Some(index),
            per_call: false,
        })?;
    Ok(())
}

/// The static extents of `dims`, if all are static.
fn statics_of(dims: &[Dim]) -> Option<Vec<u64>> {
    dims.iter()
        .map(|d| match d {
            Dim::Static(n) => Some(*n),
            _ => None,
        })
        .collect()
}

/// **A Gemm is a Transpose, a MatMul and an Add** (ADR-0045 amendment of 2026-11-01, structural operators): `B` is transposed when `transB`,
/// the product of the two rank-two operands is the MatMul's, and `C` (broadcast to the result) is added as a separate rounding. No new kernel.
fn expand_gemm(
    program: &mut GraphProgram,
    table: &RealizationTable,
    index: usize,
    node: &OnnxGraphNode,
    fields: &[OnnxGraphField],
    total: &mut u64,
) -> Result<bool, GraphRefusal> {
    let arity = GraphRefusal::NodeArity { node: index };
    let shape = GraphRefusal::ResultShape { node: index };
    let operand_shape = GraphRefusal::OperandShape { node: index };
    let mismatch = GraphRefusal::DtypeMismatch { node: index };
    let (a, b) = match node.operands.as_slice() {
        [a, b] | [a, b, _] => (*a, *b),
        _ => return Err(arity),
    };
    let c = node.operands.get(2).copied();
    let [result] = node.results.as_slice() else {
        return Err(arity);
    };
    let result = *result;
    let dims_of = |v: u32| {
        usize::try_from(v)
            .ok()
            .and_then(|i| program.dims.get(i))
            .cloned()
    };
    let dtype_of = |v: u32| {
        usize::try_from(v)
            .ok()
            .and_then(|i| program.dtypes.get(i))
            .copied()
    };
    let (Some(ad), Some(bd), Some(od)) = (dims_of(a), dims_of(b), dims_of(result)) else {
        return Err(arity);
    };
    let dtype = dtype_of(result).ok_or(arity)?;
    if node
        .operands
        .iter()
        .any(|v| *v == ABSENT || dtype_of(*v) != Some(dtype))
    {
        return Err(mismatch);
    }
    let transpose_b = int(fields, 3) == 1;
    let (Some(a_s), Some(b_s), Some(o_s)) = (statics_of(&ad), statics_of(&bd), statics_of(&od))
    else {
        return Err(GraphRefusal::SymbolicShape { node: index });
    };
    let (&[m, k], &[b0, b1], &[mo, no]) = (a_s.as_slice(), b_s.as_slice(), o_s.as_slice()) else {
        return Err(operand_shape);
    };
    let (kb, n) = if transpose_b { (b1, b0) } else { (b0, b1) };
    if kb != k || mo != m || no != n {
        return Err(shape);
    }
    if let Some(c) = c {
        let cd = dims_of(c).ok_or(arity)?;
        if broadcast_dims(&cd, &od, index)? != od {
            return Err(operand_shape);
        }
    }
    for needed in ["Gemm", "MatMul"] {
        if !table.realizes(needed, dtype) {
            return Err(GraphRefusal::DtypeNotRealized { node: index });
        }
    }
    if (transpose_b && !table.realizes("Transpose", dtype))
        || (c.is_some() && !table.realizes("Add", dtype))
    {
        return Err(GraphRefusal::DtypeNotRealized { node: index });
    }
    let first = u32::try_from(program.dims.len()).map_err(|_| arity)?;
    let mut next = first;
    let mut fresh = |program: &mut GraphProgram, dims: Vec<Dim>| {
        program.dtypes.push(dtype);
        program.dims.push(dims);
        next += 1;
        next - 1
    };
    let right = if transpose_b {
        let transposed = fresh(program, vec![Dim::Static(k), Dim::Static(n)]);
        account_work(program, total, index, transposed, 1)?;
        program.nodes.push(GraphNode {
            op: GraphOp::Transpose { perm: vec![1, 0] },
            dtype,
            operands: vec![b],
            result: transposed,
        });
        transposed
    } else {
        b
    };
    let product_value = if c.is_some() {
        fresh(program, od.clone())
    } else {
        result
    };
    account_work(program, total, index, product_value, k.max(1))?;
    program.nodes.push(GraphNode {
        op: GraphOp::MatMul,
        dtype,
        operands: vec![a, right],
        result: product_value,
    });
    if let Some(c) = c {
        account_work(program, total, index, result, 1)?;
        program.nodes.push(GraphNode {
            op: GraphOp::Add,
            dtype,
            operands: vec![product_value, c],
            result,
        });
    }
    Ok(true)
}

/// **A ReduceSum is a Transpose, a Reshape, the last-axis sum and a Reshape** (ADR-0045 amendment of 2026-11-01, structural operators): the
/// reduced axes (normalised, ascending) move to the end in that order and the other axes keep theirs, several reduced axes are one trailing
/// axis (a Reshape), the sum runs over it ascending (the last reduced axis varies fastest), and the result is viewed as the node declares it.
/// `keepdims` needs the reduced axes already trailing, which leaves the result where the sum puts it.
fn expand_reduce_sum(
    program: &mut GraphProgram,
    table: &RealizationTable,
    index: usize,
    node: &OnnxGraphNode,
    fields: &[OnnxGraphField],
    total: &mut u64,
) -> Result<bool, GraphRefusal> {
    let arity = GraphRefusal::NodeArity { node: index };
    let shape = GraphRefusal::ResultShape { node: index };
    let [operand] = node.operands.as_slice() else {
        return Err(arity);
    };
    let operand = *operand;
    let [result] = node.results.as_slice() else {
        return Err(arity);
    };
    let result = *result;
    let dims_of = |v: u32| {
        usize::try_from(v)
            .ok()
            .and_then(|i| program.dims.get(i))
            .cloned()
    };
    let dtype_of = |v: u32| {
        usize::try_from(v)
            .ok()
            .and_then(|i| program.dtypes.get(i))
            .copied()
    };
    let (Some(xd), Some(od)) = (dims_of(operand), dims_of(result)) else {
        return Err(arity);
    };
    let dtype = dtype_of(result).ok_or(arity)?;
    if dtype_of(operand) != Some(dtype) {
        return Err(GraphRefusal::DtypeMismatch { node: index });
    }
    let rank = xd.len();
    let axes: Vec<usize> = ints(fields, 2)
        .iter()
        .map(|axis| usize::try_from(*axis).map_err(|_| shape))
        .collect::<Result<_, _>>()?;
    if axes.is_empty() || axes.iter().any(|axis| *axis >= rank) {
        return Err(shape);
    }
    let reduced = axes.len();
    let keepdims = int(fields, 0) == 1;
    let trailing = axes.iter().copied().eq(rank - reduced..rank);
    if keepdims && !trailing {
        return Err(shape);
    }
    let kept: Vec<usize> = (0..rank).filter(|p| !axes.contains(p)).collect();
    let kept_dims: Vec<Dim> = kept.iter().filter_map(|p| xd.get(*p).copied()).collect();
    let mut width = 1_u64;
    for axis in &axes {
        match xd.get(*axis) {
            Some(Dim::Static(n)) => {
                width = width
                    .checked_mul(*n)
                    .ok_or(GraphRefusal::ResultExtent { node: index })?;
            }
            _ => return Err(GraphRefusal::SymbolicShape { node: index }),
        }
    }
    let mut summed = kept_dims.clone();
    summed.push(Dim::Static(1));
    let want = if keepdims {
        let mut v = kept_dims.clone();
        v.extend(std::iter::repeat_n(Dim::Static(1), reduced));
        v
    } else {
        kept_dims.clone()
    };
    if od != want {
        return Err(shape);
    }
    if !table.realizes("ReduceSum", dtype) {
        return Err(GraphRefusal::DtypeNotRealized { node: index });
    }
    if (!trailing && !table.realizes("Transpose", dtype))
        || ((reduced > 1 || od != summed) && !table.realizes("Reshape", dtype))
    {
        return Err(GraphRefusal::DtypeNotRealized { node: index });
    }
    let mut next = u32::try_from(program.dims.len()).map_err(|_| arity)?;
    let mut fresh = |program: &mut GraphProgram, dims: Vec<Dim>| {
        program.dtypes.push(dtype);
        program.dims.push(dims);
        next += 1;
        next - 1
    };
    let mut source = operand;
    if !trailing {
        let perm: Vec<usize> = kept.iter().chain(&axes).copied().collect();
        let moved: Vec<Dim> = perm.iter().filter_map(|p| xd.get(*p).copied()).collect();
        let transposed = fresh(program, moved);
        account_work(program, total, index, transposed, 1)?;
        program.nodes.push(GraphNode {
            op: GraphOp::Transpose { perm },
            dtype,
            operands: vec![source],
            result: transposed,
        });
        source = transposed;
    }
    if reduced > 1 {
        let mut flat = kept_dims.clone();
        flat.push(Dim::Static(width));
        let flattened = fresh(program, flat);
        account_work(program, total, index, flattened, 1)?;
        program.nodes.push(GraphNode {
            op: GraphOp::Reshape,
            dtype,
            operands: vec![source],
            result: flattened,
        });
        source = flattened;
    }
    // the sum writes the result itself when its shape is already the result's
    let sum_result = if od == summed {
        result
    } else {
        fresh(program, summed)
    };
    account_work(program, total, index, sum_result, width.max(1))?;
    program.nodes.push(GraphNode {
        op: GraphOp::ReduceSum,
        dtype,
        operands: vec![source],
        result: sum_result,
    });
    if sum_result != result {
        account_work(program, total, index, result, 1)?;
        program.nodes.push(GraphNode {
            op: GraphOp::Reshape,
            dtype,
            operands: vec![sum_result],
            result,
        });
    }
    Ok(true)
}

/// **A one-dimensional Conv is a two-dimensional one with a unit axis** (ADR-0045 amendment of 2026-11-01, wider Conv-11): the activation is
/// viewed as `[N, C, 1, W]` (a Reshape), the weight (a constant of the weights span, the same bytes) as `[M, C/g, 1, k]` by the program's view of
/// its dimensions, the node is the two-dimensional Conv with kernel `[1, k]`, strides `[1, s]`, dilations `[1, d]` and pads `[0, l, 0, r]`, and
/// its result is viewed back as `[N, M, W']` (a Reshape). The views move values and compute nothing.
fn expand_conv_1d(
    program: &mut GraphProgram,
    table: &RealizationTable,
    index: usize,
    node: &OnnxGraphNode,
    fields: &[OnnxGraphField],
    total: &mut u64,
) -> Result<bool, GraphRefusal> {
    let arity = GraphRefusal::NodeArity { node: index };
    let shape = GraphRefusal::ResultShape { node: index };
    let operand_shape = GraphRefusal::OperandShape { node: index };
    let symbolic = GraphRefusal::SymbolicShape { node: index };
    let (x_value, w_value, bias_value) = match node.operands.as_slice() {
        [x, w] => (*x, *w, None),
        [x, w, b] => (*x, *w, Some(*b)),
        _ => return Err(arity),
    };
    let [result] = node.results.as_slice() else {
        return Err(arity);
    };
    let result = *result;
    let statics = |program: &GraphProgram, value: u32| -> Result<Vec<u64>, GraphRefusal> {
        let dims = usize::try_from(value)
            .ok()
            .and_then(|i| program.dims.get(i))
            .ok_or(arity)?;
        dims.iter()
            .map(|d| match d {
                Dim::Static(n) => Ok(*n),
                _ => Err(symbolic),
            })
            .collect()
    };
    let (x, w) = (statics(program, x_value)?, statics(program, w_value)?);
    let dtype = usize::try_from(x_value)
        .ok()
        .and_then(|i| program.dtypes.get(i))
        .copied()
        .ok_or(arity)?;
    let (&[n, c, width], &[m, cg, k]) = (x.as_slice(), w.as_slice()) else {
        return Err(operand_shape);
    };
    let group = u64::try_from(int(fields, 2)).unwrap_or(0);
    if group == 0 || c % group != 0 || m % group != 0 || cg != c / group {
        return Err(operand_shape);
    }
    if let Some(b) = bias_value
        && statics(program, b)? != [m]
    {
        return Err(operand_shape);
    }
    let (kernel, dilation, stride) = (
        as_u64s(ints(fields, 3)),
        as_u64s(ints(fields, 1)),
        as_u64s(ints(fields, 5)),
    );
    let pads = as_u64s(ints(fields, 4));
    let (&[kernel], &[dilation], &[stride], &[pad_begin, pad_end]) = (
        kernel.as_slice(),
        dilation.as_slice(),
        stride.as_slice(),
        pads.as_slice(),
    ) else {
        return Err(GraphRefusal::RecordShape { record: index });
    };
    if kernel != k || dilation == 0 || stride == 0 {
        return Err(operand_shape);
    }
    let Some(window) = (k - 1).checked_mul(dilation).and_then(|s| s.checked_add(1)) else {
        return Err(shape);
    };
    let Some(span) = width
        .checked_add(pad_begin)
        .and_then(|v| v.checked_add(pad_end))
        .and_then(|v| v.checked_sub(window))
    else {
        return Err(shape);
    };
    let out_width = span / stride + 1;
    if statics(program, result)? != [n, m, out_width] {
        return Err(shape);
    }
    if !table.realizes("Conv", dtype) || !table.realizes("Reshape", dtype) {
        return Err(GraphRefusal::DtypeNotRealized { node: index });
    }
    // the two temporaries, then the weight seen with its unit axis
    let first = u32::try_from(program.dims.len()).map_err(|_| arity)?;
    program.dtypes.push(dtype);
    program.dims.push(vec![
        Dim::Static(n),
        Dim::Static(c),
        Dim::Static(1),
        Dim::Static(width),
    ]);
    program.dtypes.push(dtype);
    program.dims.push(vec![
        Dim::Static(n),
        Dim::Static(m),
        Dim::Static(1),
        Dim::Static(out_width),
    ]);
    let (t1, t2) = (first, first + 1);
    if let Some(slot) = usize::try_from(w_value)
        .ok()
        .and_then(|i| program.dims.get_mut(i))
    {
        *slot = vec![
            Dim::Static(m),
            Dim::Static(cg),
            Dim::Static(1),
            Dim::Static(k),
        ];
    }
    let elements = n
        .checked_mul(m)
        .and_then(|v| v.checked_mul(out_width))
        .ok_or(GraphRefusal::ResultExtent { node: index })?;
    let per = cg
        .checked_mul(k)
        .and_then(|v| v.checked_add(1))
        .ok_or(GraphRefusal::ResultExtent { node: index })?;
    let copies = n
        .checked_mul(c)
        .and_then(|v| v.checked_mul(width))
        .and_then(|v| v.checked_add(elements))
        .ok_or(GraphRefusal::ResultExtent { node: index })?;
    *total = elements
        .checked_mul(per)
        .and_then(|work| work.checked_add(copies))
        .and_then(|work| total.checked_add(work))
        .filter(|t| *t <= GRAPH_WORK_CAP)
        .ok_or(GraphRefusal::WorkCap {
            node: Some(index),
            per_call: false,
        })?;
    program.nodes.push(GraphNode {
        op: GraphOp::Reshape,
        dtype,
        operands: vec![x_value],
        result: t1,
    });
    let mut operands = vec![t1, w_value];
    operands.extend(bias_value);
    program.nodes.push(GraphNode {
        op: GraphOp::Conv {
            group,
            kernel: [1, k],
            pads: [0, pad_begin, 0, pad_end],
            strides: [1, stride],
            dilations: [1, dilation],
        },
        dtype,
        operands,
        result: t2,
    });
    program.nodes.push(GraphNode {
        op: GraphOp::Reshape,
        dtype,
        operands: vec![t2],
        result,
    });
    Ok(true)
}

/// Rules R1–R3 for one record (contract 5.3).
fn check_record(
    profile: u32,
    name: &str,
    fields: &[OnnxGraphField],
    record: usize,
) -> Result<(), GraphRefusal> {
    let Some(kinds) = layout(name) else {
        return Err(GraphRefusal::RecordShape { record });
    };
    if fields.len() != kinds.len() || fields.iter().map(kind_of).ne(kinds.iter().copied()) {
        return Err(GraphRefusal::RecordShape { record });
    }
    let invalid = |field| Err(GraphRefusal::RecordValue { record, field });
    let unsupported = |field| Err(GraphRefusal::RecordNotAdmitted { record, field });
    match name {
        "Conv" | "MaxPool" => {
            let (dil, kernel, pads, strides) = if name == "Conv" {
                if int(fields, 2) < 1 {
                    return invalid(2);
                }
                (1, 3, 4, 5)
            } else {
                (2, 3, 4, 6)
            };
            if spelling(fields, 0) != "NOTSET" {
                return unsupported(0);
            }
            if name == "MaxPool" {
                match int(fields, 1) {
                    0 => {}
                    1 => return unsupported(1),
                    _ => return invalid(1),
                }
                match int(fields, 5) {
                    0 => {}
                    1 => return unsupported(5),
                    _ => return invalid(5),
                }
            }
            // version 6 admits one spatial axis (lists of one extent, pads of two) and any dilation of a Conv
            let wide = name == "Conv" && profile >= 6;
            let spatial = ints(fields, kernel).len();
            if spatial != 2 && !(wide && spatial == 1) {
                return invalid(kernel);
            }
            let d = ints(fields, dil);
            if d.len() != spatial || d.iter().any(|v| *v < 1) {
                return invalid(dil);
            }
            if !wide && d.iter().any(|v| *v != 1) {
                return unsupported(dil);
            }
            let k = ints(fields, kernel);
            if k.iter().any(|v| *v < 1) {
                return invalid(kernel);
            }
            let p = ints(fields, pads);
            if p.len() != 2 * spatial || p.iter().any(|v| *v < 0) {
                return invalid(pads);
            }
            let s = ints(fields, strides);
            if s.len() != spatial || s.iter().any(|v| *v < 1) {
                return invalid(strides);
            }
            if name == "MaxPool"
                && p.iter()
                    .enumerate()
                    .any(|(i, pad)| k.get(i % 2).is_some_and(|kernel| pad >= kernel))
            {
                return invalid(pads);
            }
        }
        "Resize" => {
            // version 8: the linear mode reads half-pixel coordinates and no `nearest_mode`
            let linear = profile >= RESIZE_LINEAR_PROFILE && spelling(fields, 4) == "linear";
            if spelling(fields, 0) != if linear { "half_pixel" } else { "asymmetric" } {
                return unsupported(0);
            }
            if float_bits(fields, 1) != CUBIC_DEFAULT {
                return unsupported(1);
            }
            if int(fields, 2) != 0 {
                return unsupported(2);
            }
            if !matches!(float_bits(fields, 3), 0 | 0x8000_0000) {
                return unsupported(3);
            }
            if !linear && spelling(fields, 4) != "nearest" {
                return unsupported(4);
            }
            if !linear && spelling(fields, 5) != "floor" {
                return unsupported(5);
            }
            if floats(fields, 6).iter().any(|r| !finite(*r)) {
                return invalid(6);
            }
            if floats(fields, 7)
                .iter()
                .any(|s| !(finite(*s) && f32::from_bits(*s) > 0.0))
            {
                return invalid(7);
            }
            // the linear mode interpolates over the plane of `[N, C, H, W]` alone
            let one = 1.0_f32.to_bits();
            if linear && !matches!(floats(fields, 7), [n, c, _, _] if *n == one && *c == one) {
                return unsupported(7);
            }
        }
        "BatchNormalization" => {
            let epsilon = f32::from_bits(float_bits(fields, 0));
            if !(epsilon.is_finite() && epsilon > 0.0) {
                return invalid(0);
            }
            if !finite(float_bits(fields, 1)) {
                return invalid(1);
            }
        }
        "Pow" => {
            // the admitted subset: the exponent is the scalar 2.0
            if floats(fields, 0) != [2.0_f32.to_bits()] {
                return unsupported(0);
            }
        }
        "ReduceMean" | "ReduceMax" => {
            if ints(fields, 0).len() != 1 {
                return invalid(0);
            }
            if int(fields, 1) != 1 {
                return unsupported(1);
            }
        }
        "ArgMax" => {
            if int(fields, 1) != 1 {
                return unsupported(1);
            }
            if int(fields, 2) != 0 {
                return unsupported(2);
            }
        }
        "Clip" => {
            // each bound is empty (unbounded) or one finite number, and the lower is not above the upper
            let (lo, hi) = (floats(fields, 0), floats(fields, 1));
            if lo.len() > 1 || hi.len() > 1 {
                return invalid(0);
            }
            if lo.iter().chain(hi).any(|bits| !finite(*bits)) {
                return invalid(0);
            }
            if let (Some(lo), Some(hi)) = (lo.first(), hi.first())
                && f32::from_bits(*lo) > f32::from_bits(*hi)
            {
                return invalid(1);
            }
        }
        "Cast" => {
            // f32 (ONNX 1) and bool (9) only; the other targets are shape arithmetic the load folds
            if !matches!(int(fields, 0), 1 | 9) {
                return unsupported(0);
            }
        }
        "Pad" => {
            if !matches!(spelling(fields, 0), "constant" | "edge") {
                return unsupported(0);
            }
            let pads = ints(fields, 1);
            if pads.is_empty()
                || !pads.len().is_multiple_of(2)
                || pads.len() > 8
                || pads.iter().any(|p| *p < 0)
            {
                return invalid(1);
            }
            let value = floats(fields, 2);
            if value.len() > 1 || value.iter().any(|bits| !finite(*bits)) {
                return invalid(2);
            }
        }
        "Gemm" => {
            if float_bits(fields, 0) != 1.0_f32.to_bits() {
                return unsupported(0);
            }
            if float_bits(fields, 1) != 1.0_f32.to_bits() {
                return unsupported(1);
            }
            if int(fields, 2) != 0 {
                return unsupported(2);
            }
            if !matches!(int(fields, 3), 0 | 1) {
                return unsupported(3);
            }
        }
        "LayerNormalization" => {
            if int(fields, 0) != -1 {
                return unsupported(0);
            }
            let epsilon = f32::from_bits(float_bits(fields, 1));
            if !(epsilon.is_finite() && epsilon > 0.0) {
                return invalid(1);
            }
            if int(fields, 2) != 1 {
                return unsupported(2);
            }
        }
        "ReduceSum" => {
            if !matches!(int(fields, 0), 0 | 1) {
                return invalid(0);
            }
            if int(fields, 1) != 0 {
                return unsupported(1);
            }
            // the axes, normalised and strictly ascending
            let axes = ints(fields, 2);
            if axes.is_empty()
                || axes.len() > 4
                || axes.iter().any(|axis| *axis < 0)
                || axes.windows(2).any(|pair| matches!(pair, [a, b] if a >= b))
            {
                return invalid(2);
            }
        }
        "Expand" | "Tile" => {
            let list = ints(fields, 0);
            if list.is_empty() || list.len() > 4 || list.iter().any(|d| *d < 1) {
                return invalid(0);
            }
        }
        "ConstantOfShape" => {
            let shape = ints(fields, 0);
            if shape.is_empty() || shape.len() > 4 || shape.iter().any(|d| *d < 1) {
                return invalid(0);
            }
            let value = floats(fields, 1);
            if value.len() != 1 || value.iter().any(|bits| !finite(*bits)) {
                return invalid(1);
            }
        }
        // the embedding lookup: axis 0 only
        "Gather" => {
            if int(fields, 0) != 0 {
                return unsupported(0);
            }
        }
        // the list node: a shape of one to four extents and exactly that many finite elements, at most CONSTANT_LIST_MAX_ELEMENTS
        "Constant" => {
            let shape = ints(fields, 0);
            if shape.is_empty() || shape.len() > 4 || shape.iter().any(|d| *d < 1) {
                return invalid(0);
            }
            let count = shape
                .iter()
                .try_fold(1_u64, |n, d| n.checked_mul(u64::try_from(*d).ok()?));
            let values = floats(fields, 1);
            if count.is_none_or(|n| n > CONSTANT_LIST_MAX_ELEMENTS)
                || Some(values.len() as u64) != count
                || values.iter().any(|bits| !finite(*bits))
            {
                return invalid(1);
            }
        }
        "Split" => {
            let sizes = ints(fields, 1);
            if sizes.is_empty() || sizes.len() > 64 || sizes.iter().any(|size| *size < 1) {
                return invalid(1);
            }
        }
        "Squeeze" | "Unsqueeze" => {
            let axes = ints(fields, 0);
            if axes.is_empty() || axes.len() > 8 {
                return invalid(0);
            }
        }
        "AveragePool" => {
            if spelling(fields, 0) != "NOTSET" {
                return unsupported(0);
            }
            if int(fields, 1) != 0 {
                return unsupported(1);
            }
            if int(fields, 2) != 0 {
                return unsupported(2);
            }
            let k = ints(fields, 3);
            if k.len() != 2 || k.iter().any(|v| *v < 1) {
                return invalid(3);
            }
            let p = ints(fields, 4);
            if p.len() != 4 || p.iter().any(|v| *v < 0) {
                return invalid(4);
            }
            if p.iter().any(|v| *v != 0) {
                return unsupported(4);
            }
            let st = ints(fields, 5);
            if st.len() != 2 || st.iter().any(|v| *v < 1) {
                return invalid(5);
            }
        }
        "HardSigmoid" => {
            for field in 0..2 {
                if !finite(float_bits(fields, field)) {
                    return invalid(field);
                }
            }
        }
        "ConvTranspose" => {
            if spelling(fields, 0) != "NOTSET" {
                return unsupported(0);
            }
            if int(fields, 2) != 1 {
                return unsupported(2);
            }
            let d = ints(fields, 1);
            if d.len() != 2 || d.iter().any(|v| *v < 1) {
                return invalid(1);
            }
            if d.iter().any(|v| *v != 1) {
                return unsupported(1);
            }
            let k = ints(fields, 3);
            if k.len() != 2 || k.iter().any(|v| *v < 1) {
                return invalid(3);
            }
            let o = ints(fields, 4);
            if o.len() != 2 || o.iter().any(|v| *v < 0) {
                return invalid(4);
            }
            if o.iter().any(|v| *v != 0) {
                return unsupported(4);
            }
            let p = ints(fields, 5);
            if p.len() != 4 || p.iter().any(|v| *v < 0) {
                return invalid(5);
            }
            if p.iter().any(|v| *v != 0) {
                return unsupported(5);
            }
            let s = ints(fields, 6);
            if s.len() != 2 || s.iter().any(|v| *v < 1) {
                return invalid(6);
            }
            // the admitted subset: no two input pixels write the same output pixel
            if s != k {
                return unsupported(6);
            }
        }
        "Transpose" => {
            let perm = ints(fields, 0);
            let mut seen = vec![false; perm.len()];
            for p in perm {
                match usize::try_from(*p).ok().and_then(|i| seen.get_mut(i)) {
                    Some(slot) if !*slot => *slot = true,
                    _ => return invalid(0),
                }
            }
        }
        "Reshape" => {
            let shape = ints(fields, 0);
            if shape.iter().any(|v| *v < -1) || shape.iter().filter(|v| **v == -1).count() > 1 {
                return invalid(0);
            }
        }
        "Slice" => {
            let (starts, ends, axes, steps) = (
                ints(fields, 0),
                ints(fields, 1),
                ints(fields, 2),
                ints(fields, 3),
            );
            if starts.is_empty() || ends.len() != starts.len() {
                return invalid(1);
            }
            if axes.len() != starts.len() {
                return invalid(2);
            }
            if steps.len() != starts.len() || steps.contains(&0) {
                return invalid(3);
            }
        }
        _ => {}
    }
    Ok(())
}

fn as_u64s(values: &[i64]) -> Vec<u64> {
    values
        .iter()
        .map(|v| u64::try_from(*v).unwrap_or(0))
        .collect()
}

fn pair(values: &[u64]) -> [u64; 2] {
    [
        values.first().copied().unwrap_or(0),
        values.get(1).copied().unwrap_or(0),
    ]
}

fn quad(values: &[u64]) -> [u64; 4] {
    [
        values.first().copied().unwrap_or(0),
        values.get(1).copied().unwrap_or(0),
        values.get(2).copied().unwrap_or(0),
        values.get(3).copied().unwrap_or(0),
    ]
}

/// A dilation pair: `[1, 1]` for an empty list (a head before version 6 states one of two), `[1, d]` for the one extent of a one-dimensional Conv.
fn pair_or_ones(values: &[u64]) -> [u64; 2] {
    match values {
        [a, b] => [*a, *b],
        [d] => [1, *d],
        _ => [1, 1],
    }
}

fn op_of(name: &str, fields: &[OnnxGraphField]) -> GraphOp {
    match name {
        "Conv" => GraphOp::Conv {
            group: u64::try_from(int(fields, 2)).unwrap_or(1),
            kernel: pair(&as_u64s(ints(fields, 3))),
            pads: quad(&as_u64s(ints(fields, 4))),
            strides: pair(&as_u64s(ints(fields, 5))),
            dilations: pair_or_ones(&as_u64s(ints(fields, 1))),
        },
        "MaxPool" => GraphOp::MaxPool {
            kernel: pair(&as_u64s(ints(fields, 3))),
            pads: quad(&as_u64s(ints(fields, 4))),
            strides: pair(&as_u64s(ints(fields, 6))),
        },
        "Resize" => GraphOp::Resize {
            scales: floats(fields, 7).to_vec(),
            linear: spelling(fields, 4) == "linear",
        },
        "Add" => GraphOp::Add,
        "Relu" => GraphOp::Relu,
        "Sigmoid" => GraphOp::Sigmoid,
        "Transpose" => GraphOp::Transpose {
            perm: as_u64s(ints(fields, 0))
                .into_iter()
                .map(|p| usize::try_from(p).unwrap_or(0))
                .collect(),
        },
        "Reshape" => GraphOp::Reshape,
        "Mul" => GraphOp::Mul,
        "Concat" => GraphOp::Concat {
            axis: int(fields, 0),
        },
        "Slice" => GraphOp::Slice {
            starts: ints(fields, 0).to_vec(),
            ends: ints(fields, 1).to_vec(),
            axes: ints(fields, 2).to_vec(),
            steps: ints(fields, 3).to_vec(),
        },
        "BatchNormalization" => GraphOp::BatchNormalization {
            epsilon: float_bits(fields, 0),
        },
        "ConvTranspose" => GraphOp::ConvTranspose {
            kernel: pair(&as_u64s(ints(fields, 3))),
        },
        "GlobalAveragePool" => GraphOp::GlobalAveragePool,
        "Sub" => GraphOp::Sub,
        "Div" => GraphOp::Div,
        "Sqrt" => GraphOp::Sqrt,
        "Erf" => GraphOp::Erf,
        "Tanh" => GraphOp::Tanh,
        "Sin" => GraphOp::Sin,
        "Cos" => GraphOp::Cos,
        "Exp" => GraphOp::Exp,
        "Reciprocal" => GraphOp::Reciprocal,
        "Softplus" => GraphOp::Softplus,
        "Clip" => GraphOp::Clip {
            lo: floats(fields, 0).first().copied(),
            hi: floats(fields, 1).first().copied(),
        },
        "PRelu" => GraphOp::PRelu,
        "Equal" => GraphOp::Equal,
        "Where" => GraphOp::Where,
        "Cast" => GraphOp::Cast { from: 66, to: 100 },
        "Pad" => GraphOp::Pad {
            pads: as_u64s(ints(fields, 1)),
            edge: spelling(fields, 0) == "edge",
            value: floats(fields, 2).first().copied().unwrap_or(0),
        },
        "Expand" => GraphOp::Expand {
            shape: as_u64s(ints(fields, 0)),
        },
        "Tile" => GraphOp::Tile {
            repeats: as_u64s(ints(fields, 0)),
        },
        "ConstantOfShape" => GraphOp::Fill {
            shape: as_u64s(ints(fields, 0)),
            value: floats(fields, 1).first().copied().unwrap_or(0),
        },
        "Gather" => GraphOp::Embedding,
        "Constant" => GraphOp::ConstantList {
            shape: as_u64s(ints(fields, 0)),
            values: floats(fields, 1).to_vec(),
        },
        "LayerNormalization" => GraphOp::LayerNorm {
            epsilon: float_bits(fields, 1),
        },
        "ReduceSum" => GraphOp::ReduceSum,
        "Pow" => GraphOp::Pow,
        "ReduceMean" => GraphOp::ReduceMean,
        "ReduceMax" => GraphOp::ReduceMax,
        "ArgMax" => GraphOp::ArgMax,
        "MatMul" => GraphOp::MatMul,
        "Softmax" => GraphOp::Softmax,
        "Squeeze" => GraphOp::Squeeze {
            axes: ints(fields, 0).to_vec(),
        },
        "Unsqueeze" => GraphOp::Unsqueeze {
            axes: ints(fields, 0).to_vec(),
        },
        "AveragePool" => GraphOp::AveragePool {
            kernel: pair(&as_u64s(ints(fields, 3))),
            strides: pair(&as_u64s(ints(fields, 5))),
        },
        "HardSigmoid" => GraphOp::HardSigmoid {
            alpha: float_bits(fields, 0),
            beta: float_bits(fields, 1),
        },
        _ => GraphOp::Identity,
    }
}

fn dim_of(dimension: &OnnxGraphDimension) -> Dim {
    match dimension {
        OnnxGraphDimension::Static(n) => Dim::Static(*n),
        OnnxGraphDimension::Expression(e) => Dim::Expr(*e),
        OnnxGraphDimension::ValueDependent { .. } => Dim::ValueDependent,
    }
}

/// The numpy broadcast of two shapes: an extent of 1 stretches, equal extents agree, anything else is `OperandShape` (and a symbolic
/// pair that is not the same expression is `SymbolicShape`).
fn broadcast_dims(first: &[Dim], second: &[Dim], node: usize) -> Result<Vec<Dim>, GraphRefusal> {
    let rank = first.len().max(second.len());
    let pad = |d: &[Dim]| -> Vec<Dim> {
        let mut out = vec![Dim::Static(1); rank - d.len()];
        out.extend_from_slice(d);
        out
    };
    let (a, b) = (pad(first), pad(second));
    let mut out = Vec::with_capacity(rank);
    for (p, q) in a.into_iter().zip(b) {
        if p == q {
            out.push(p);
        } else if p == Dim::Static(1) {
            out.push(q);
        } else if q == Dim::Static(1) {
            out.push(p);
        } else if matches!((p, q), (Dim::Static(_), Dim::Static(_))) {
            return Err(GraphRefusal::OperandShape { node });
        } else {
            return Err(GraphRefusal::SymbolicShape { node });
        }
    }
    Ok(out)
}

/// Rule N4 for one node: the result's dimensions from the operands' (contract 5.3, N4a–N4d).
fn infer(
    name: &str,
    fields: &[OnnxGraphField],
    operands: &[&[Dim]],
    node: usize,
) -> Result<Vec<Dim>, GraphRefusal> {
    let operand_shape = Err(GraphRefusal::OperandShape { node });
    let extent = Err(GraphRefusal::ResultExtent { node });
    let first = operands.first().copied().unwrap_or(&[]);
    match name {
        "Relu" | "Sigmoid" | "Identity" | "HardSigmoid" | "Sqrt" | "Pow" => {
            return Ok(first.to_vec());
        }
        "LayerNormalization" => return Ok(first.to_vec()),
        // the embedding lookup: the indices' shape, then the table's row
        "Gather" => {
            let [table, indices] = operands else {
                return operand_shape;
            };
            if table.len() != 2 || indices.is_empty() || indices.len() > 3 {
                return operand_shape;
            }
            let mut out = indices.to_vec();
            out.extend_from_slice(table.get(1..).unwrap_or(&[]));
            return Ok(out);
        }
        "ConstantOfShape" | "Constant" => {
            return Ok(ints(fields, 0)
                .iter()
                .filter_map(|d| u64::try_from(*d).ok())
                .map(Dim::Static)
                .collect());
        }
        // the input broadcast to the target shape, right-aligned
        "Expand" => {
            let target: Vec<Dim> = ints(fields, 0)
                .iter()
                .filter_map(|d| u64::try_from(*d).ok())
                .map(Dim::Static)
                .collect();
            if target.len() < first.len() {
                return operand_shape;
            }
            let joined = broadcast_dims(first, &target, node)?;
            if joined != target {
                return operand_shape;
            }
            return Ok(joined);
        }
        "Softmax" => {
            // the admitted subset: the last axis (opset 11 flattens at `axis`, the same only there)
            let rank = i64::try_from(first.len()).unwrap_or(0);
            let axis = int(fields, 0);
            let axis = if axis < 0 { axis + rank } else { axis };
            if rank == 0 || axis != rank - 1 {
                return operand_shape;
            }
            return Ok(first.to_vec());
        }
        "Transpose" => {
            let perm = ints(fields, 0);
            if perm.len() != first.len() {
                return operand_shape;
            }
            return Ok(perm
                .iter()
                .filter_map(|p| usize::try_from(*p).ok().and_then(|i| first.get(i)).copied())
                .collect());
        }
        "Add" | "Mul" | "Sub" | "Div" | "Equal" => {
            let second = operands.get(1).copied().unwrap_or(&[]);
            return broadcast_dims(first, second, node);
        }
        "Where" => {
            let second = operands.get(1).copied().unwrap_or(&[]);
            let third = operands.get(2).copied().unwrap_or(&[]);
            let joined = broadcast_dims(first, second, node)?;
            return broadcast_dims(&joined, third, node);
        }
        // the slope broadcasts to the input; the result is the input's shape
        "PRelu" => {
            let second = operands.get(1).copied().unwrap_or(&[]);
            let joined = broadcast_dims(first, second, node)?;
            if joined.as_slice() != first {
                return operand_shape;
            }
            return Ok(joined);
        }
        "Erf" | "Tanh" | "Sin" | "Cos" | "Exp" | "Reciprocal" | "Softplus" | "Clip" | "Cast" => {
            return Ok(first.to_vec());
        }
        _ => {}
    }
    let mut extents: Vec<Vec<u64>> = Vec::with_capacity(operands.len());
    for dims in operands {
        let mut statics = Vec::with_capacity(dims.len());
        for d in *dims {
            match d {
                Dim::Static(n) => statics.push(*n),
                _ => return Err(GraphRefusal::SymbolicShape { node }),
            }
        }
        extents.push(statics);
    }
    let xd = extents.first().cloned().unwrap_or_default();
    match name {
        "Tile" => {
            let repeats = as_u64s(ints(fields, 0));
            if repeats.len() != xd.len() {
                return operand_shape;
            }
            xd.iter()
                .zip(&repeats)
                .map(|(d, r)| d.checked_mul(*r).map(Dim::Static))
                .collect::<Option<Vec<_>>>()
                .ok_or(GraphRefusal::ResultExtent { node })
        }
        "Pad" => {
            let pads = as_u64s(ints(fields, 1));
            if pads.len() != 2 * xd.len() {
                return operand_shape;
            }
            let (before, after) = pads.split_at(xd.len());
            xd.iter()
                .zip(before.iter().zip(after))
                .map(|(d, (b, a))| {
                    d.checked_add(*b)
                        .and_then(|v| v.checked_add(*a))
                        .map(Dim::Static)
                })
                .collect::<Option<Vec<_>>>()
                .ok_or(GraphRefusal::ResultExtent { node })
        }
        "Reshape" => {
            let shape = ints(fields, 0);
            let count = xd.iter().try_fold(1_u64, |a, d| a.checked_mul(*d));
            let Some(count) = count else {
                return operand_shape;
            };
            let mut out: Vec<Option<u64>> = Vec::with_capacity(shape.len());
            for (i, s) in shape.iter().enumerate() {
                match *s {
                    0 => match xd.get(i) {
                        Some(d) => out.push(Some(*d)),
                        None => return operand_shape,
                    },
                    -1 => out.push(None),
                    v => out.push(u64::try_from(v).ok()),
                }
            }
            let known = out
                .iter()
                .flatten()
                .try_fold(1_u64, |a, d| a.checked_mul(*d));
            let Some(known) = known else {
                return operand_shape;
            };
            if out.iter().any(Option::is_none) {
                if known == 0 || count % known != 0 {
                    return operand_shape;
                }
                let fill = count / known;
                Ok(out
                    .into_iter()
                    .map(|d| Dim::Static(d.unwrap_or(fill)))
                    .collect())
            } else {
                if known != count {
                    return operand_shape;
                }
                Ok(out
                    .into_iter()
                    .map(|d| Dim::Static(d.unwrap_or(0)))
                    .collect())
            }
        }
        "Conv" | "MaxPool" | "AveragePool" => {
            if xd.len() != 4 {
                return operand_shape;
            }
            let x = |i: usize| xd.get(i).copied().unwrap_or(0);
            let (kernel, pads, strides) = if name == "MaxPool" {
                (ints(fields, 3), ints(fields, 4), ints(fields, 6))
            } else {
                (ints(fields, 3), ints(fields, 4), ints(fields, 5))
            };
            let kernel = as_u64s(kernel);
            let pads = as_u64s(pads);
            let strides = as_u64s(strides);
            let m = if name == "Conv" {
                let wd = extents.get(1).cloned().unwrap_or_default();
                let group = u64::try_from(int(fields, 2)).unwrap_or(1).max(1);
                if wd.len() != 4 {
                    return operand_shape;
                }
                let w = |i: usize| wd.get(i).copied().unwrap_or(0);
                if x(1) % group != 0 || w(0) % group != 0 || w(1) != x(1) / group {
                    return operand_shape;
                }
                if [w(2), w(3)] != pair(&kernel) {
                    return operand_shape;
                }
                if let Some(bias) = extents.get(2)
                    && bias.as_slice() != [w(0)]
                {
                    return operand_shape;
                }
                w(0)
            } else {
                x(1)
            };
            let mut out = vec![Dim::Static(x(0)), Dim::Static(m)];
            for k in 0..2 {
                let pad_begin = pads.get(k).copied().unwrap_or(0);
                let pad_end = pads.get(k + 2).copied().unwrap_or(0);
                // The total bounds the partial sum, so one i64 check on it covers both (contract N4b).
                let Some(padded) = x(2 + k).checked_add(pad_begin) else {
                    return extent;
                };
                let Some(total) = padded.checked_add(pad_end).filter(|v| *v <= I64_MAX) else {
                    return extent;
                };
                let kernel_k = kernel.get(k).copied().unwrap_or(1);
                // the window of a dilated kernel (version 6; a unit dilation, and every earlier head, is the kernel itself)
                let dilation = if name == "Conv" {
                    as_u64s(ints(fields, 1)).get(k).copied().unwrap_or(1).max(1)
                } else {
                    1
                };
                let Some(window) = kernel_k
                    .checked_sub(1)
                    .and_then(|steps| steps.checked_mul(dilation))
                    .and_then(|span| span.checked_add(1))
                else {
                    return extent;
                };
                let Some(numerator) = total.checked_sub(window) else {
                    return extent;
                };
                let stride = strides.get(k).copied().unwrap_or(1).max(1);
                out.push(Dim::Static(numerator / stride + 1));
            }
            Ok(out)
        }
        "ReduceMean" | "ReduceMax" | "ArgMax" => {
            let rank = i64::try_from(xd.len()).unwrap_or(0);
            let axis = if name == "ArgMax" {
                int(fields, 0)
            } else {
                ints(fields, 0).first().copied().unwrap_or(0)
            };
            let axis = if axis < 0 { axis + rank } else { axis };
            if rank == 0 || axis != rank - 1 {
                return operand_shape;
            }
            let mut out: Vec<Dim> = xd.iter().map(|d| Dim::Static(*d)).collect();
            if let Some(last) = out.last_mut() {
                *last = Dim::Static(1);
            }
            Ok(out)
        }
        "Unsqueeze" => {
            let axes = ints(fields, 0);
            let out_rank = xd.len() + axes.len();
            let rank = i64::try_from(out_rank).unwrap_or(0);
            let mut inserted = vec![false; out_rank];
            for axis in axes {
                let at = usize::try_from(if *axis < 0 { *axis + rank } else { *axis }).ok();
                let Some(slot) = at.and_then(|at| inserted.get_mut(at)) else {
                    return operand_shape;
                };
                if std::mem::replace(slot, true) {
                    return operand_shape;
                }
            }
            let mut source = xd.iter();
            Ok(inserted
                .iter()
                .map(|new| {
                    if *new {
                        Dim::Static(1)
                    } else {
                        Dim::Static(source.next().copied().unwrap_or(1))
                    }
                })
                .collect())
        }
        "Squeeze" => {
            let rank = i64::try_from(xd.len()).unwrap_or(0);
            let mut drop = vec![false; xd.len()];
            for axis in ints(fields, 0) {
                let at = usize::try_from(if *axis < 0 { *axis + rank } else { *axis }).ok();
                let (Some(slot), Some(dim)) = (
                    at.and_then(|at| drop.get_mut(at)),
                    at.and_then(|at| xd.get(at)),
                ) else {
                    return operand_shape;
                };
                if *dim != 1 || std::mem::replace(slot, true) {
                    return operand_shape;
                }
            }
            Ok(xd
                .iter()
                .zip(&drop)
                .filter(|(_, dropped)| !**dropped)
                .map(|(d, _)| Dim::Static(*d))
                .collect())
        }
        "MatMul" => {
            let bd = extents.get(1).cloned().unwrap_or_default();
            if !(2..=4).contains(&xd.len()) || !(2..=4).contains(&bd.len()) {
                return operand_shape;
            }
            let (a_batch, a_mat) = xd.split_at(xd.len() - 2);
            let (b_batch, b_mat) = bd.split_at(bd.len() - 2);
            let (&[m, k], &[k2, n]) = (a_mat, b_mat) else {
                return operand_shape;
            };
            if k != k2 {
                return operand_shape;
            }
            let rank = a_batch.len().max(b_batch.len());
            let pad = |d: &[u64]| {
                let mut out = vec![1_u64; rank - d.len()];
                out.extend_from_slice(d);
                out
            };
            let mut out = Vec::with_capacity(rank + 2);
            for (p, q) in pad(a_batch).into_iter().zip(pad(b_batch)) {
                if p == q || q == 1 {
                    out.push(Dim::Static(p));
                } else if p == 1 {
                    out.push(Dim::Static(q));
                } else {
                    return operand_shape;
                }
            }
            out.push(Dim::Static(m));
            out.push(Dim::Static(n));
            Ok(out)
        }
        "BatchNormalization" => {
            if xd.len() < 2 {
                return operand_shape;
            }
            let channels = xd.get(1).copied().unwrap_or(0);
            for parameter in 1..5 {
                if extents.get(parameter).map(Vec::as_slice) != Some(&[channels][..]) {
                    return operand_shape;
                }
            }
            Ok(first.to_vec())
        }
        "GlobalAveragePool" => {
            if xd.len() != 4 {
                return operand_shape;
            }
            Ok(vec![
                Dim::Static(xd.first().copied().unwrap_or(0)),
                Dim::Static(xd.get(1).copied().unwrap_or(0)),
                Dim::Static(1),
                Dim::Static(1),
            ])
        }
        "ConvTranspose" => {
            let wd = extents.get(1).cloned().unwrap_or_default();
            let (Ok([n, c, h, w]), Ok([wc, wm, wh, ww])) = (
                <[u64; 4]>::try_from(xd.as_slice()),
                <[u64; 4]>::try_from(wd.as_slice()),
            ) else {
                return operand_shape;
            };
            let kernel = pair(&as_u64s(ints(fields, 3)));
            if wc != c || [wh, ww] != kernel {
                return operand_shape;
            }
            if let Some(bias) = extents.get(2)
                && bias.as_slice() != [wm]
            {
                return operand_shape;
            }
            let (Some(height), Some(width)) = (h.checked_mul(kernel[0]), w.checked_mul(kernel[1]))
            else {
                return extent;
            };
            if height > I64_MAX || width > I64_MAX {
                return extent;
            }
            Ok(vec![
                Dim::Static(n),
                Dim::Static(wm),
                Dim::Static(height),
                Dim::Static(width),
            ])
        }
        "Concat" => {
            let rank = i64::try_from(xd.len()).unwrap_or(0);
            let axis = int(fields, 0);
            if rank == 0 || axis < -rank || axis >= rank {
                return operand_shape;
            }
            let axis = usize::try_from(if axis < 0 { axis + rank } else { axis }).unwrap_or(0);
            let mut total = 0_u64;
            for shape in &extents {
                if shape.len() != xd.len()
                    || shape
                        .iter()
                        .zip(&xd)
                        .enumerate()
                        .any(|(a, (p, q))| a != axis && p != q)
                {
                    return operand_shape;
                }
                let Some(sum) = shape.get(axis).and_then(|n| total.checked_add(*n)) else {
                    return extent;
                };
                total = sum;
            }
            let mut out: Vec<Dim> = xd.iter().map(|d| Dim::Static(*d)).collect();
            let Some(slot) = out.get_mut(axis) else {
                return operand_shape;
            };
            *slot = Dim::Static(total);
            Ok(out)
        }
        "Slice" => {
            let (starts, ends, axes, steps) = (
                ints(fields, 0),
                ints(fields, 1),
                ints(fields, 2),
                ints(fields, 3),
            );
            let rank = i64::try_from(xd.len()).unwrap_or(0);
            let mut out: Vec<u64> = xd.clone();
            let mut seen = vec![false; xd.len()];
            for (((start, end), axis), step) in starts.iter().zip(ends).zip(axes).zip(steps) {
                if *axis < -rank || *axis >= rank {
                    return operand_shape;
                }
                let axis =
                    usize::try_from(if *axis < 0 { *axis + rank } else { *axis }).unwrap_or(0);
                let (Some(seen_axis), Some(dim), Some(slot)) =
                    (seen.get_mut(axis), xd.get(axis), out.get_mut(axis))
                else {
                    return operand_shape;
                };
                if std::mem::replace(seen_axis, true) {
                    return operand_shape;
                }
                let dim = i64::try_from(*dim).unwrap_or(i64::MAX);
                *slot = slice_extent(dim, *start, *end, *step);
            }
            if out.contains(&0) {
                return extent;
            }
            Ok(out.into_iter().map(Dim::Static).collect())
        }
        "Resize" => {
            let roi = floats(fields, 6);
            let scales = floats(fields, 7);
            if (!roi.is_empty() && roi.len() != 2 * xd.len()) || scales.len() != xd.len() {
                return operand_shape;
            }
            let mut out = Vec::with_capacity(xd.len());
            for (d, s) in xd.iter().zip(scales) {
                #[allow(clippy::cast_precision_loss)]
                let product = (*d as f64) * f64::from(f32::from_bits(*s));
                // Checked before any conversion: `f64 as u64` saturates silently.
                if !product.is_finite() || product >= 18_446_744_073_709_551_616.0 {
                    return extent;
                }
                let floor = product.floor();
                if floor < 1.0 {
                    return extent;
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                out.push(Dim::Static(floor as u64));
            }
            Ok(out)
        }
        _ => operand_shape,
    }
}

/// The count Slice selects on an axis of extent `dim` (the specification clamps; the same rule as `tenta-ir`'s
/// `slice_extent` and the CPU kernel's `slice_axis`, which tests pin together).
fn slice_extent(dim: i64, start: i64, end: i64, step: i64) -> u64 {
    let wrap = |v: i64| if v < 0 { v.saturating_add(dim) } else { v };
    let (start, end) = (wrap(start), wrap(end));
    let count = if step > 0 {
        let (s, e) = (start.clamp(0, dim), end.clamp(0, dim));
        if e > s { (e - s + step - 1) / step } else { 0 }
    } else {
        let (s, e) = (start.clamp(0, dim - 1), end.clamp(-1, dim - 1));
        if s > e {
            (s - e + (-step) - 1) / (-step)
        } else {
            0
        }
    };
    u64::try_from(count).unwrap_or(0)
}

/// Interval evaluation of an expression: `(min, max)` when the symbols take their bounds.
fn interval(
    expressions: &[OnnxGraphExpression],
    index: u32,
    symbols: &BTreeMap<u32, (u64, u64)>,
    depth: usize,
) -> Option<(u64, u64)> {
    if depth > expressions.len() {
        return None;
    }
    let value = |operand: OnnxGraphOperand| match operand {
        OnnxGraphOperand::Constant(c) => Some((c, c)),
        OnnxGraphOperand::Expression(e) => interval(expressions, e, symbols, depth + 1),
    };
    match *expressions.get(usize::try_from(index).ok()?)? {
        OnnxGraphExpression::Symbol(s) => symbols.get(&s).copied(),
        OnnxGraphExpression::Add(a, b) => {
            let (a, b) = (value(a)?, value(b)?);
            Some((a.0.checked_add(b.0)?, a.1.checked_add(b.1)?))
        }
        OnnxGraphExpression::Sub(a, b) => {
            let (a, b) = (value(a)?, value(b)?);
            Some((a.0.checked_sub(b.1)?, a.1.checked_sub(b.0)?))
        }
        OnnxGraphExpression::Mul(a, b) => {
            let (a, b) = (value(a)?, value(b)?);
            Some((a.0.checked_mul(b.0)?, a.1.checked_mul(b.1)?))
        }
        OnnxGraphExpression::FloorDiv(a, d) => {
            let a = value(a)?;
            Some((a.0.checked_div(d)?, a.1.checked_div(d)?))
        }
        OnnxGraphExpression::CeilDiv(a, d) => {
            let a = value(a)?;
            Some((
                a.0.checked_add(d.checked_sub(1)?)? / d,
                a.1.checked_add(d - 1)? / d,
            ))
        }
        OnnxGraphExpression::Max(a, b) => {
            let (a, b) = (value(a)?, value(b)?);
            Some((a.0.max(b.0), a.1.max(b.1)))
        }
        OnnxGraphExpression::Min(a, b) => {
            let (a, b) = (value(a)?, value(b)?);
            Some((a.0.min(b.0), a.1.min(b.1)))
        }
    }
}

impl GraphProgram {
    /// A value's dimensions with every expression at its upper bound.
    #[must_use]
    pub fn max_dims(&self, value: u32) -> Option<Vec<u64>> {
        self.dims_with(value, &self.symbol_bounds)
    }

    /// A value's dimensions with every expression at its lower bound (`None` where a bound is not known, a difference
    /// whose lower bound would fall under zero included).
    #[must_use]
    pub fn min_dims(&self, value: u32) -> Option<Vec<u64>> {
        self.dims
            .get(usize::try_from(value).ok()?)?
            .iter()
            .map(|d| match d {
                Dim::Static(n) => Some(*n),
                Dim::Expr(e) => {
                    interval(&self.expressions, *e, &self.symbol_bounds, 0).map(|(lo, _)| lo)
                }
                Dim::ValueDependent => None,
            })
            .collect()
    }

    /// A value's dimensions once every symbol has a value (a run: `min == max`).
    #[must_use]
    pub fn dims_with(&self, value: u32, symbols: &BTreeMap<u32, (u64, u64)>) -> Option<Vec<u64>> {
        self.dims
            .get(usize::try_from(value).ok()?)?
            .iter()
            .map(|d| match d {
                Dim::Static(n) => Some(*n),
                Dim::Expr(e) => interval(&self.expressions, *e, symbols, 0).map(|(_, hi)| hi),
                Dim::ValueDependent => None,
            })
            .collect()
    }

    /// The symbols a request binds, from its input shapes (the host has checked them against the
    /// bounds and each other; the backend's second line answers `None` on a disagreement).
    #[must_use]
    pub fn bind(&self, input_shapes: &[&[u64]]) -> Option<BTreeMap<u32, (u64, u64)>> {
        let mut symbols = BTreeMap::new();
        for (port, shape) in input_shapes.iter().enumerate() {
            for (axis, symbol) in self.input_symbols.get(port)?.iter().enumerate() {
                if *symbol == 0 {
                    continue;
                }
                let extent = *shape.get(axis)?;
                let (lo, hi) = *self.symbol_bounds.get(symbol)?;
                if extent < lo || extent > hi {
                    return None;
                }
                match symbols.insert(*symbol, (extent, extent)) {
                    Some(previous) if previous != (extent, extent) => return None,
                    _ => {}
                }
            }
        }
        Some(symbols)
    }

    /// A value's size in bytes at the given symbols, checked.
    #[must_use]
    pub fn bytes_with(&self, value: u32, symbols: &BTreeMap<u32, (u64, u64)>) -> Option<u64> {
        let width = onnx_graph_dtype_width(*self.dtypes.get(usize::try_from(value).ok()?)?)?;
        self.dims_with(value, symbols)?
            .iter()
            .try_fold(width, |a, d| a.checked_mul(*d))
    }
}

fn product(dims: &[u64]) -> Option<u64> {
    dims.iter().try_fold(1_u64, |a, d| a.checked_mul(*d))
}

/// Admits a head of `onnx-graph` profile version `profile` against a backend's realization table and the load's `max_requests`
/// (contract 5.3). Operation rule O1 knows the entries of that version, and the table realizes the entries of that version.
/// Pure: allocates only the program.
///
/// # Errors
/// The first rule the head breaks; an operation outside the profile's table is `UnknownOperation`.
pub fn admit(
    profile: u32,
    head: &OnnxGraphHead,
    table: &RealizationTable,
    max_requests: u32,
) -> Result<GraphProgram, GraphRefusal> {
    // what the table's backend runs, whatever the head's version
    let realized = table.profile;
    let table = &table.at(profile);
    // O1: operations.
    for (index, operation) in head.operations.iter().enumerate() {
        let known = is_schema_entry(
            profile,
            &operation.name,
            operation.version,
            &operation.schema,
        );
        // a Constant is not executable until the list node of profile 7 (a computed float list the load kept)
        if operation.namespace == "onnx" && operation.name == "Constant" && known && profile < 7 {
            return Err(GraphRefusal::NotExecutable { operation: index });
        }
        if operation.namespace != "onnx" || !known || layout(&operation.name).is_none() {
            return Err(GraphRefusal::UnknownOperation { operation: index });
        }
    }
    let name_of = |operation: u32| {
        usize::try_from(operation)
            .ok()
            .and_then(|i| head.operations.get(i))
            .map_or("", |o| o.name.as_str())
    };
    // R1–R3: records.
    for (index, record) in head.records.iter().enumerate() {
        check_record(profile, name_of(record.operation), &record.fields, index)?;
    }
    let dims: Vec<Vec<Dim>> = head
        .values
        .iter()
        .map(|v| v.dimensions.iter().map(dim_of).collect())
        .collect();
    let dtypes: Vec<u32> = head.values.iter().map(|v| v.dtype).collect();
    let mut symbol_bounds = BTreeMap::new();
    let mut input_symbols = Vec::with_capacity(head.inputs.len());
    for row in &head.inputs {
        let rank = usize::try_from(row.rank).unwrap_or(0).min(8);
        let mut symbols = Vec::with_capacity(rank);
        for axis in 0..rank {
            let symbol = row.symbol.get(axis).copied().unwrap_or(0);
            if symbol != 0 {
                symbol_bounds.insert(
                    symbol,
                    (
                        row.min.get(axis).copied().unwrap_or(0),
                        row.max.get(axis).copied().unwrap_or(0),
                    ),
                );
            }
            symbols.push(symbol);
        }
        input_symbols.push(symbols);
    }
    let mut program = GraphProgram {
        input_count: head.input_count,
        weight_count: head.weight_count,
        dtypes,
        dims,
        expressions: head.expressions.clone(),
        nodes: Vec::with_capacity(head.nodes.len()),
        outputs: head.outputs.iter().map(|(_, value)| *value).collect(),
        input_symbols,
        symbol_bounds,
        work_per_request: 0,
    };
    let extent = |node: usize| GraphRefusal::ResultExtent { node };
    let mut total: u64 = 0;
    // N1–N5: nodes, in order.
    for (index, node) in head.nodes.iter().enumerate() {
        let name = name_of(node.operation);
        let version = usize::try_from(node.operation)
            .ok()
            .and_then(|i| head.operations.get(i))
            .map_or(0, |o| o.version);
        {
            let fields = usize::try_from(node.record)
                .ok()
                .and_then(|r| head.records.get(r))
                .map_or(&[][..], |r| r.fields.as_slice());
            if expand_node(
                &mut program,
                table,
                index,
                node,
                name,
                version,
                fields,
                &mut total,
            )? {
                continue;
            }
        }
        // the list nodes are few: at most CONSTANT_LIST_MAX_NODES of them in one graph
        if name == "Constant"
            && head
                .nodes
                .iter()
                .take(index + 1)
                .filter(|n| name_of(n.operation) == "Constant")
                .count()
                > CONSTANT_LIST_MAX_NODES
        {
            return Err(GraphRefusal::NodeArity { node: index });
        }
        let (lo, hi) = arity(name);
        let result = node.results.first().copied().unwrap_or(ABSENT);
        if node.results.len() != 1
            || result == ABSENT
            || !(lo..=hi).contains(&node.operands.len())
            || node.operands.contains(&ABSENT)
        {
            return Err(GraphRefusal::NodeArity { node: index });
        }
        let dtype_of = |v: u32| {
            usize::try_from(v)
                .ok()
                .and_then(|i| program.dtypes.get(i))
                .copied()
        };
        let fields = usize::try_from(node.record)
            .ok()
            .and_then(|r| head.records.get(r))
            .map_or(&[][..], |r| r.fields.as_slice());
        // The dtypes: the result's and the operands' agree, except where the operator's meaning changes them (version 6): a comparison reads
        // f32 and gives the bool byte (100), a Where reads a bool byte and two f32, a Cast gives the type it names. `dtype` is the key of the
        // realization table and what the node computes in.
        let result_dtype = dtype_of(result).ok_or(GraphRefusal::NodeArity { node: index })?;
        let dtype = match name {
            "Equal" | "Cast" | "ArgMax" => {
                dtype_of(node.operands.first().copied().unwrap_or(ABSENT))
                    .ok_or(GraphRefusal::NodeArity { node: index })?
            }
            _ => result_dtype,
        };
        let mismatch = GraphRefusal::DtypeMismatch { node: index };
        match name {
            "Equal" => {
                if result_dtype != 100 || node.operands.iter().any(|v| dtype_of(*v) != Some(dtype))
                {
                    return Err(mismatch);
                }
            }
            "Where" => {
                let kinds: Vec<Option<u32>> = node.operands.iter().map(|v| dtype_of(*v)).collect();
                if kinds != [Some(100), Some(dtype), Some(dtype)] {
                    return Err(mismatch);
                }
            }
            // the pick reads floats and gives `int64` (the ADR code 98)
            "ArgMax" => {
                if result_dtype != 98 || node.operands.iter().any(|v| dtype_of(*v) != Some(dtype)) {
                    return Err(mismatch);
                }
            }
            // the embedding lookup reads a float table by `int64` indices (the ADR code 98) and gives floats
            "Gather" => {
                let kinds: Vec<Option<u32>> = node.operands.iter().map(|v| dtype_of(*v)).collect();
                if kinds != [Some(66), Some(98)] || result_dtype != 66 {
                    return Err(mismatch);
                }
            }
            "Cast" => {
                let target = match int(fields, 0) {
                    1 => 66,
                    9 => 100,
                    _ => return Err(mismatch),
                };
                if result_dtype != target || !matches!(dtype, 66 | 100) {
                    return Err(mismatch);
                }
            }
            _ => {
                for operand in &node.operands {
                    if dtype_of(*operand) != Some(dtype) {
                        return Err(mismatch);
                    }
                }
            }
        }
        if !table.realizes(name, dtype) {
            return Err(GraphRefusal::DtypeNotRealized { node: index });
        }
        // version 8: the linear Resize is realized in f32, by a table of that version (a backend that stops below it
        // runs the nearest Resize alone)
        if name == "Resize"
            && spelling(fields, 4) == "linear"
            && (dtype != 66 || realized < RESIZE_LINEAR_PROFILE)
        {
            return Err(GraphRefusal::DtypeNotRealized { node: index });
        }
        let operand_dims: Vec<&[Dim]> = node
            .operands
            .iter()
            .map(|v| {
                usize::try_from(*v)
                    .ok()
                    .and_then(|i| program.dims.get(i))
                    .map_or(&[][..], Vec::as_slice)
            })
            .collect();
        let derived = infer(name, fields, &operand_dims, index)?;
        let declared = usize::try_from(result)
            .ok()
            .and_then(|i| program.dims.get(i))
            .map_or(&[][..], Vec::as_slice);
        if derived.as_slice() != declared {
            return Err(GraphRefusal::ResultShape { node: index });
        }
        let out = program
            .max_dims(result)
            .and_then(|d| product(&d))
            .ok_or(extent(index))?;
        let work = match name {
            "Conv" => {
                let w = node
                    .operands
                    .get(1)
                    .and_then(|v| program.max_dims(*v))
                    .ok_or(extent(index))?;
                let per = w
                    .get(1..4)
                    .and_then(product)
                    .and_then(|p| p.checked_add(1))
                    .ok_or(extent(index))?;
                out.checked_mul(per)
            }
            "MaxPool" => {
                let kernel = as_u64s(ints(fields, 3));
                product(&kernel).and_then(|k| out.checked_mul(k))
            }
            // four taps a result element
            "Resize" if spelling(fields, 4) == "linear" => out.checked_mul(4),
            _ => Some(out),
        };
        total = work
            .and_then(|w| total.checked_add(w))
            .filter(|t| *t <= GRAPH_WORK_CAP)
            .ok_or(GraphRefusal::WorkCap {
                node: Some(index),
                per_call: false,
            })?;
        let mut op = op_of(name, fields);
        if let GraphOp::Cast { from, to } = &mut op {
            (*from, *to) = (dtype, result_dtype);
        }
        program.nodes.push(GraphNode {
            op,
            dtype,
            operands: node.operands.clone(),
            result,
        });
    }
    // P1: output copies.
    let first = head.input_count.saturating_add(head.weight_count);
    let produced: std::collections::BTreeSet<u32> =
        program.nodes.iter().map(|n| n.result).collect();
    let mut seen = std::collections::BTreeSet::new();
    let copy_cap = GraphRefusal::WorkCap {
        node: None,
        per_call: false,
    };
    for value in &program.outputs {
        if *value < first || seen.contains(value) || !produced.contains(value) {
            let elements = program
                .max_dims(*value)
                .and_then(|d| product(&d))
                .ok_or(copy_cap)?;
            total = total
                .checked_add(elements)
                .filter(|t| *t <= GRAPH_WORK_CAP)
                .ok_or(copy_cap)?;
        }
        seen.insert(*value);
    }
    // W1: weight encodings.
    for weight in 0..head.weight_count {
        let value = head.input_count.saturating_add(weight);
        let dtype = usize::try_from(value)
            .ok()
            .and_then(|i| program.dtypes.get(i))
            .copied()
            .unwrap_or(0);
        if !table.weight_dtypes.contains(&dtype) {
            return Err(GraphRefusal::WeightEncoding {
                weight: usize::try_from(weight).unwrap_or(usize::MAX),
            });
        }
    }
    // W2: the dtypes of the input ports a node reads (a port no node reads is moved by its width and computed by nothing).
    for port in 0..head.input_count {
        if !program
            .nodes
            .iter()
            .any(|node| node.operands.contains(&port))
        {
            continue;
        }
        let dtype = usize::try_from(port)
            .ok()
            .and_then(|i| program.dtypes.get(i))
            .copied()
            .unwrap_or(0);
        if !table.port_dtypes.contains(&dtype) {
            return Err(GraphRefusal::PortDtype {
                port: usize::try_from(port).unwrap_or(usize::MAX),
            });
        }
    }
    // P2: the per-call bound.
    if total
        .checked_mul(u64::from(max_requests))
        .is_none_or(|t| t > GRAPH_WORK_CAP)
    {
        return Err(GraphRefusal::WorkCap {
            node: None,
            per_call: true,
        });
    }
    program.work_per_request = total;
    Ok(program)
}

/// The arena plan v1 (contract 5.4): first fit in node order, results placed before the node's
/// operands are released, 64-byte slots, plus a transient slot of `workspace_of(node)` bytes.
///
/// # Errors
/// [`GraphRefusal::PlanCap`] past [`GRAPH_PLAN_CAP`] steps or on an overflowing size.
pub fn plan(
    program: &GraphProgram,
    workspace_of: impl Fn(&GraphNode) -> u64,
) -> Result<ArenaPlan, GraphRefusal> {
    let steps: Vec<PlanStep<'_>> = program
        .nodes
        .iter()
        .map(|node| PlanStep {
            reads: &node.operands,
            write: node.result,
            workspace: workspace_of(node),
        })
        .collect();
    plan_steps(program, &steps)
}

/// One step the planner places: the values it reads, the one value it writes and its transient
/// workspace in bytes.
struct PlanStep<'a> {
    reads: &'a [u32],
    write: u32,
    workspace: u64,
}

/// **The arena plan over a step list** (contract 5.4's rule, applied to whatever the steps are):
/// in step order, each step's written value is placed first fit while every value the step reads
/// is still live, then its workspace; after the step, a value it read for the last time, its own
/// value when no later step reads it, and its workspace are released. So a value's bytes are its
/// own from the step that writes it to the last step that reads it, and no step's write shares a
/// byte with a value it reads. [`plan`] runs it over the program's nodes, [`fuse`] over the fused
/// dispatches (where a write or a read moves to another step than the node's own).
fn plan_steps(program: &GraphProgram, steps: &[PlanStep<'_>]) -> Result<ArenaPlan, GraphRefusal> {
    let value_count = program.dims.len();
    let first = program.input_count.saturating_add(program.weight_count);
    let mut locations = vec![ValueLocation::Unused; value_count];
    for value in 0..program.input_count {
        if let Some(slot) = locations.get_mut(value as usize) {
            *slot = ValueLocation::Input(value as usize);
        }
    }
    for weight in 0..program.weight_count {
        if let Some(slot) = locations.get_mut((program.input_count + weight) as usize) {
            *slot = ValueLocation::Weight(weight as usize);
        }
    }
    let produced: std::collections::BTreeSet<u32> = steps.iter().map(|s| s.write).collect();
    let mut named = std::collections::BTreeSet::new();
    let mut copies = Vec::new();
    for (port, value) in program.outputs.iter().enumerate() {
        if *value >= first && produced.contains(value) && !named.contains(value) {
            if let Some(slot) = locations.get_mut(*value as usize) {
                *slot = ValueLocation::Output(port);
            }
        } else {
            copies.push((port, *value));
        }
        named.insert(*value);
    }
    let mut last = BTreeMap::new();
    for (index, step) in steps.iter().enumerate() {
        for read in step.reads {
            if *read >= first {
                last.insert(*read, index);
            }
        }
    }
    let round = |bytes: u64| {
        bytes
            .checked_add(GRAPH_ARENA_ALIGN - 1)
            .map(|b| b / GRAPH_ARENA_ALIGN * GRAPH_ARENA_ALIGN)
    };
    // Live slots: (offset, end, value or u32::MAX for a step's transient workspace).
    let mut live: Vec<(u64, u64, u32)> = Vec::new();
    let mut peak = 0_u64;
    let mut counted = 0_u64;
    let place = |live: &mut Vec<(u64, u64, u32)>, size: u64, owner: u32, counted: &mut u64| {
        *counted = counted.saturating_add(1 + live.len() as u64);
        live.sort_unstable();
        let mut offset = 0_u64;
        for (start, end, _) in live.iter() {
            if offset.checked_add(size).is_some_and(|e| e <= *start) {
                break;
            }
            offset = offset.max(*end);
        }
        let end = offset.checked_add(size)?;
        live.push((offset, end, owner));
        Some((offset, end))
    };
    for (index, step) in steps.iter().enumerate() {
        counted = counted.saturating_add(1);
        let result = step.write;
        if !named.contains(&result) {
            let size = program
                .max_dims(result)
                .and_then(|d| product(&d))
                .and_then(|n| {
                    onnx_graph_dtype_width(*program.dtypes.get(result as usize)?)?.checked_mul(n)
                })
                .and_then(round)
                .ok_or(GraphRefusal::PlanCap)?;
            let (offset, end) =
                place(&mut live, size, result, &mut counted).ok_or(GraphRefusal::PlanCap)?;
            peak = peak.max(end);
            if let Some(slot) = locations.get_mut(result as usize) {
                *slot = ValueLocation::Arena(offset);
            }
        }
        let workspace = round(step.workspace).ok_or(GraphRefusal::PlanCap)?;
        if workspace > 0 {
            let (_, end) =
                place(&mut live, workspace, u32::MAX, &mut counted).ok_or(GraphRefusal::PlanCap)?;
            peak = peak.max(end);
        }
        live.retain(|(_, _, owner)| {
            let read_done = step.reads.contains(owner) && last.get(owner) == Some(&index);
            let unread = *owner == result && !last.contains_key(owner);
            !(read_done || unread || *owner == u32::MAX)
        });
        if counted > GRAPH_PLAN_CAP {
            return Err(GraphRefusal::PlanCap);
        }
    }
    Ok(ArenaPlan {
        arena_bytes_per_seat: peak.max(GRAPH_ARENA_ALIGN),
        steps: counted,
        locations,
        copies,
    })
}

// ---- S6: the GPU realization table, the fused program and the dispatch order -------------------
//
// TF-P02-080 S6 packet §3 and decision S6-6: the fusion legality, the rewrite into the fused
// program and the barrier derivation are pure functions over the admitted program, shared by both
// GPU backends; only the kernel each fused step runs is a backend's choice. Nothing below reads a
// tensor value.

/// **What both GPU backends realize** (packet §7, decisions S6-5; ADR-0045 amendments of 2026-11-01): every executable entry at fp32
/// only, and fp32 weights only, each with the first `onnx-graph` profile version that admits it. `66` is the `f32` tensor dtype code
/// (ADR-0045), written as the CPU's table writes it. The table is at the latest profile version; [`RealizationTable::at`] narrows it
/// to an older one, which [`admit`] does for the head it admits.
pub const GPU_F32_REALIZATIONS: RealizationTable = RealizationTable {
    entries: &[
        ("Add", &[66], 1),
        ("ArgMax", &[66], 7),
        ("AveragePool", &[66], 4),
        ("BatchNormalization", &[66], 3),
        ("Cast", &[66, 100], 6),
        ("Clip", &[66], 6),
        ("Concat", &[66], 2),
        ("Constant", &[66], 7),
        ("ConstantOfShape", &[66], 7),
        ("Conv", &[66], 1),
        ("ConvTranspose", &[66], 3),
        ("Cos", &[66], 6),
        ("Div", &[66], 4),
        ("Equal", &[66], 6),
        ("Erf", &[66], 6),
        ("Exp", &[66], 6),
        ("Expand", &[66], 7),
        ("Gather", &[66], 7),
        ("Gemm", &[66], 7),
        ("GlobalAveragePool", &[66], 3),
        ("HardSigmoid", &[66], 3),
        ("Identity", &[66], 1),
        ("LayerNormalization", &[66], 7),
        ("MatMul", &[66], 4),
        ("MaxPool", &[66], 1),
        ("Mul", &[66], 2),
        ("PRelu", &[66], 6),
        ("Pad", &[66], 7),
        ("Pow", &[66], 4),
        ("Reciprocal", &[66], 6),
        ("ReduceMean", &[66], 4),
        ("ReduceMax", &[66], 7),
        ("ReduceSum", &[66], 7),
        ("Relu", &[66], 1),
        ("Reshape", &[66], 1),
        ("Resize", &[66], 1),
        ("Sigmoid", &[66], 1),
        ("Sin", &[66], 6),
        ("Slice", &[66], 2),
        ("Softmax", &[66], 4),
        ("Softplus", &[66], 6),
        ("Split", &[66], 5),
        ("Sqrt", &[66], 4),
        ("Squeeze", &[66], 4),
        ("Sub", &[66], 4),
        ("Tanh", &[66], 6),
        ("Tile", &[66], 7),
        ("Transpose", &[66], 1),
        ("Unsqueeze", &[66], 4),
        ("Where", &[66], 6),
    ],
    weight_dtypes: &[66],
    port_dtypes: &[66, 98],
    profile: 7,
};

/// **The GPU backends whose kernel runs the linear Resize** (ADR-0045 amendment of 2026-12-01, decision 8): each admits by
/// profile version 8 and loads it. The registry's `tenta_ir::onnx_registry::RESIZE_LINEAR_GPU_CLASSES` names the same
/// backends with the class of their sums (held equal by `onnx_graph_program`'s control): a backend is written into both
/// when its kernel holds the definition's bits on its device.
pub const RESIZE_LINEAR_BACKENDS: [&str; 3] = [
    AMD_QUEUE_BACKEND_ID,
    NVIDIA_GRAPH_BACKEND_ID,
    APPLE_GRAPH_BACKEND_ID,
];

/// **The table a GPU backend admits by** (ADR-0045 amendment of 2026-11-30, the byte input, decision 6): the shared table, and
/// a row a backend for what its kernels add. AMD, NVIDIA and the Apple GPU take an input port of bytes (the byte, code 100):
/// each has the kernel that reads a byte's value from the planner's table ([`crate::byte_input`]). The host admits a head by
/// the same table before a load begins, so a head a backend would refuse is refused before the device is asked.
#[must_use]
pub fn backend_realizations(backend_id: &str) -> RealizationTable {
    let profile = if RESIZE_LINEAR_BACKENDS.contains(&backend_id) {
        RESIZE_LINEAR_PROFILE
    } else {
        GPU_F32_REALIZATIONS.profile
    };
    if backend_id == AMD_QUEUE_BACKEND_ID
        || backend_id == NVIDIA_GRAPH_BACKEND_ID
        || backend_id == APPLE_GRAPH_BACKEND_ID
    {
        RealizationTable {
            port_dtypes: &[66, 98, 100],
            profile,
            ..GPU_F32_REALIZATIONS
        }
    } else {
        RealizationTable {
            profile,
            ..GPU_F32_REALIZATIONS
        }
    }
}

impl GraphOp {
    /// The entry's ONNX operation name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Conv { .. } => "Conv",
            Self::MaxPool { .. } => "MaxPool",
            Self::Resize { .. } => "Resize",
            Self::Add => "Add",
            Self::Relu => "Relu",
            Self::Sigmoid => "Sigmoid",
            Self::Transpose { .. } => "Transpose",
            Self::Reshape => "Reshape",
            Self::Identity => "Identity",
            Self::Concat { .. } => "Concat",
            Self::Mul => "Mul",
            Self::Slice { .. } => "Slice",
            Self::BatchNormalization { .. } => "BatchNormalization",
            Self::ConvTranspose { .. } => "ConvTranspose",
            Self::GlobalAveragePool => "GlobalAveragePool",
            Self::HardSigmoid { .. } => "HardSigmoid",
            Self::Sub => "Sub",
            Self::Div => "Div",
            Self::Sqrt => "Sqrt",
            Self::Pow => "Pow",
            Self::ReduceMean => "ReduceMean",
            Self::Squeeze { .. } => "Squeeze",
            Self::Unsqueeze { .. } => "Unsqueeze",
            Self::MatMul => "MatMul",
            Self::Softmax => "Softmax",
            Self::AveragePool { .. } => "AveragePool",
            Self::Erf => "Erf",
            Self::Tanh => "Tanh",
            Self::Sin => "Sin",
            Self::Cos => "Cos",
            Self::Exp => "Exp",
            Self::Reciprocal => "Reciprocal",
            Self::Softplus => "Softplus",
            Self::Clip { .. } => "Clip",
            Self::Pad { .. } => "Pad",
            Self::Expand { .. } => "Expand",
            Self::Tile { .. } => "Tile",
            Self::Fill { .. } => "ConstantOfShape",
            Self::ConstantList { .. } => "Constant",
            Self::Embedding => "Gather",
            Self::ReduceSum => "ReduceSum",
            Self::ArgMax => "ArgMax",
            Self::ReduceMax => "ReduceMax",
            Self::LayerNorm { .. } => "LayerNormalization",
            Self::PRelu => "PRelu",
            Self::Equal => "Equal",
            Self::Where => "Where",
            Self::Cast { .. } => "Cast",
        }
    }
}

/// One fusion site of the shared rewrite (packet §3), by head node index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusionSite {
    /// F1: the Conv writes its Relu's result through a Relu epilogue.
    ConvRelu { conv: usize, relu: usize },
    /// F2: the Add reads the Resize's operand through the Resize's index maps instead of its result.
    ResizeAdd { resize: usize, add: usize },
    /// F3: the Transpose writes the output port at the end of its chain: the Reshape (a row-major
    /// view) and, when present, a Sigmoid in the same kernel.
    TransposePort {
        transpose: usize,
        reshape: usize,
        sigmoid: Option<usize>,
    },
}

/// What a fused step applies to its result before it is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epilogue {
    None,
    /// F1: `y > 0 || isnan(y) ? y : +0`.
    Relu,
    /// F3 with a Sigmoid.
    Sigmoid,
}

/// One dispatch of the fused program, in program order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FusedStep {
    /// One kernel over head node `node` (the leading node of a fusion).
    Node {
        node: usize,
        /// The values read, in operand order; an F2 Add reads the Resize's operand in place of the
        /// Resize's result.
        reads: Vec<u32>,
        /// The value written: the node's own result, F1's Relu result or F3's chain result.
        write: u32,
        epilogue: Epilogue,
        /// F2: the operand position the Add gathers, and the Resize node whose index maps it uses.
        gather: Option<(usize, usize)>,
    },
    /// An output port filled by a copy after every node (contract 5.6): a port naming an input, a
    /// weight or a value an earlier port already names.
    PortCopy { port: usize, value: u32 },
}

/// The fused program: its dispatches in order, the fusion sites they absorbed (the lineage a
/// backend reports, control C12) and the arena plan of exactly these dispatches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedProgram {
    pub steps: Vec<FusedStep>,
    pub sites: Vec<FusionSite>,
    /// The arena plan v1 rule run over `steps` (not over the nodes): a fused write is live from
    /// its dispatch, an F2-gathered source until its Add. Unfused, it equals [`plan`] with zero
    /// workspace. Its `arena_bytes_per_seat` is the arena a backend running this variant answers.
    pub arena: ArenaPlan,
}

impl FusedProgram {
    /// How many sites of each kind, `(F1, F2, F3)`.
    #[must_use]
    pub fn site_counts(&self) -> (usize, usize, usize) {
        self.sites
            .iter()
            .fold((0, 0, 0), |(f1, f2, f3), site| match site {
                FusionSite::ConvRelu { .. } => (f1 + 1, f2, f3),
                FusionSite::ResizeAdd { .. } => (f1, f2 + 1, f3),
                FusionSite::TransposePort { .. } => (f1, f2, f3 + 1),
            })
    }
}

/// **The shared rewrite of an admitted program into its dispatch list** (packet §3, decision
/// S6-6). With `fused` false every node is its own dispatch (the unfused plan of control C32).
/// With it, the three rewrites apply exactly where they are legal, checked per site:
///
/// - **F1** where a Conv result's only reader is a Relu and that result is no output port;
/// - **F2** where a Resize result's only reader is one Add operand and that result is no output
///   port, and that Add gathers no other operand;
/// - **F3** where a Transpose result's only reader is a Reshape and is no output port, and either
///   the Reshape's result is an output port nothing reads, or its only reader is a Sigmoid whose
///   result is an output port nothing reads while the Reshape's result is no port.
///
/// **F1's port condition differs from the packet's wording.** Packet §3 asks that "the Relu's
/// result is not an output port named by another port"; this rule (and the S6-0 oracle's) puts no
/// condition on the Relu's result. A value two ports name is written to the first port and copied
/// to the later one after every node (contract 5.6) whether or not its writer is fused, so the
/// fused Conv writes the first port exactly as the Relu would. The condition that matters is that
/// the Conv's own result, which fusion never materializes, is no port.
///
/// A rewrite never changes a weight. The output ports `plan` copies follow every node.
///
/// **The arena is planned over the dispatches, not reused from the nodes.** F1 moves the Relu
/// result's write to the Conv's dispatch and F2 moves the read of the Resize's source to the
/// Add's, so the unfused plan's offsets are not valid for the fused list: there the Relu result
/// often sits in the Conv input's freed slot, and the fused Conv would read and write the same
/// bytes. [`FusedProgram::arena`] runs the plan v1 rule over the fused steps, so every written
/// value owns its bytes from its dispatch to its last reader and no dispatch reads what it writes.
/// Its peak may exceed the unfused plan's (a fused write is placed earlier, a gathered source
/// lives longer). Every S6 kernel has zero workspace (packet §8), so the steps carry none.
///
/// # Errors
/// [`GraphRefusal::PlanCap`] when the plan over the dispatches refuses (past [`GRAPH_PLAN_CAP`]
/// steps or an overflowing size).
pub fn fuse(program: &GraphProgram, fused: bool) -> Result<FusedProgram, GraphRefusal> {
    let nodes = &program.nodes;
    let ports: std::collections::BTreeSet<u32> = program.outputs.iter().copied().collect();
    let mut readers: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut producer: BTreeMap<u32, usize> = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
        for operand in &node.operands {
            readers.entry(*operand).or_default().push(index);
        }
        producer.insert(node.result, index);
    }
    let only_reader = |value: u32| match readers.get(&value).map(Vec::as_slice) {
        Some([reader]) => Some(*reader),
        _ => None,
    };
    let unread = |value: u32| readers.get(&value).is_none_or(Vec::is_empty);
    let op = |index: usize| nodes.get(index).map(|node| &node.op);
    // Per node: absorbed into another dispatch, or the value it writes and its epilogue.
    let mut absorbed = std::collections::BTreeSet::new();
    let mut writes: BTreeMap<usize, (u32, Epilogue)> = BTreeMap::new();
    let mut gathers: BTreeMap<usize, (u32, u32, usize)> = BTreeMap::new();
    let mut sites = Vec::new();
    if fused {
        for (index, node) in nodes.iter().enumerate() {
            match node.op {
                GraphOp::Relu => {
                    let Some(source) = node.operands.first().copied() else {
                        continue;
                    };
                    let Some(conv) = producer.get(&source).copied() else {
                        continue;
                    };
                    if matches!(op(conv), Some(GraphOp::Conv { .. }))
                        && only_reader(source) == Some(index)
                        && !ports.contains(&source)
                    {
                        absorbed.insert(index);
                        writes.insert(conv, (node.result, Epilogue::Relu));
                        sites.push(FusionSite::ConvRelu { conv, relu: index });
                    }
                }
                // a gather reads one element a result element: the nearest Resize alone
                GraphOp::Resize { linear: false, .. } => {
                    let Some(add) = only_reader(node.result) else {
                        continue;
                    };
                    let Some(source) = node.operands.first().copied() else {
                        continue;
                    };
                    if matches!(op(add), Some(GraphOp::Add))
                        && !ports.contains(&node.result)
                        && !gathers.contains_key(&add)
                    {
                        absorbed.insert(index);
                        gathers.insert(add, (node.result, source, index));
                        sites.push(FusionSite::ResizeAdd { resize: index, add });
                    }
                }
                GraphOp::Transpose { .. } => {
                    let Some(reshape) = only_reader(node.result) else {
                        continue;
                    };
                    if !matches!(op(reshape), Some(GraphOp::Reshape))
                        || ports.contains(&node.result)
                    {
                        continue;
                    }
                    let Some(viewed) = nodes.get(reshape).map(|n| n.result) else {
                        continue;
                    };
                    let chain = if ports.contains(&viewed) && unread(viewed) {
                        Some((viewed, None))
                    } else {
                        only_reader(viewed)
                            .filter(|sigmoid| matches!(op(*sigmoid), Some(GraphOp::Sigmoid)))
                            .and_then(|sigmoid| {
                                let out = nodes.get(sigmoid)?.result;
                                (!ports.contains(&viewed) && ports.contains(&out) && unread(out))
                                    .then_some((out, Some(sigmoid)))
                            })
                    };
                    if let Some((out, sigmoid)) = chain {
                        absorbed.insert(reshape);
                        if let Some(sigmoid) = sigmoid {
                            absorbed.insert(sigmoid);
                        }
                        let epilogue = if sigmoid.is_some() {
                            Epilogue::Sigmoid
                        } else {
                            Epilogue::None
                        };
                        writes.insert(index, (out, epilogue));
                        sites.push(FusionSite::TransposePort {
                            transpose: index,
                            reshape,
                            sigmoid,
                        });
                    }
                }
                _ => {}
            }
        }
    }
    let mut steps = Vec::with_capacity(nodes.len() + program.outputs.len());
    for (index, node) in nodes.iter().enumerate() {
        if absorbed.contains(&index) {
            continue;
        }
        let mut reads = node.operands.clone();
        let mut gather = None;
        if let Some((gone, source, resize)) = gathers.get(&index).copied()
            && let Some(position) = reads.iter().position(|value| *value == gone)
            && let Some(slot) = reads.get_mut(position)
        {
            *slot = source;
            gather = Some((position, resize));
        }
        let (write, epilogue) = writes
            .get(&index)
            .copied()
            .unwrap_or((node.result, Epilogue::None));
        steps.push(FusedStep::Node {
            node: index,
            reads,
            write,
            epilogue,
            gather,
        });
    }
    let planned: Vec<PlanStep<'_>> = steps
        .iter()
        .filter_map(|step| match step {
            FusedStep::Node { reads, write, .. } => Some(PlanStep {
                reads,
                write: *write,
                workspace: 0,
            }),
            FusedStep::PortCopy { .. } => None,
        })
        .collect();
    let mut arena = plan_steps(program, &planned)?;
    for node in nodes {
        if let Some(slot) = arena.locations.get_mut(node.result as usize)
            && *slot == ValueLocation::Unused
        {
            *slot = ValueLocation::Absorbed;
        }
    }
    for (port, value) in &arena.copies {
        steps.push(FusedStep::PortCopy {
            port: *port,
            value: *value,
        });
    }
    Ok(FusedProgram {
        steps,
        sites,
        arena,
    })
}

/// **The dispatch list with the views elided** (ADR-0045 amendment of 2026-11-01, structural operators; a backend that runs a Reshape, Squeeze, Unsqueeze or
/// Identity as a copy asks for this list instead of [`fuse`]`(program, false)`). Those four give their operand's bytes under another shape, so no dispatch
/// is needed: the result is **placed where its operand (or the operand's own root) lives**, and every kernel that reads the result reads those bytes with the
/// result's own dimensions. A view whose result is an output port keeps its copy (the port has its own staging). The arena plan is the plan v1 rule over the
/// remaining dispatches with each read named by its root, so a root's bytes live until the last reader of any view of it, and nothing writes over them.
///
/// Every other node is a dispatch as in the unfused list, in order; a program with no view gives exactly the unfused list and plan.
///
/// # Errors
/// [`GraphRefusal::PlanCap`] when the plan refuses (past [`GRAPH_PLAN_CAP`] steps or an overflowing size).
pub fn fuse_views(program: &GraphProgram) -> Result<FusedProgram, GraphRefusal> {
    let ports: std::collections::BTreeSet<u32> = program.outputs.iter().copied().collect();
    // each elided view's result -> the value whose bytes it is
    let mut root: BTreeMap<u32, u32> = BTreeMap::new();
    let mut steps = Vec::with_capacity(program.nodes.len() + program.outputs.len());
    for (index, node) in program.nodes.iter().enumerate() {
        let view = matches!(
            node.op,
            GraphOp::Reshape
                | GraphOp::Squeeze { .. }
                | GraphOp::Unsqueeze { .. }
                | GraphOp::Identity
        );
        if view
            && !ports.contains(&node.result)
            && let [source] = node.operands.as_slice()
        {
            let bytes = *root.get(source).unwrap_or(source);
            root.insert(node.result, bytes);
            continue;
        }
        steps.push(FusedStep::Node {
            node: index,
            reads: node.operands.clone(),
            write: node.result,
            epilogue: Epilogue::None,
            gather: None,
        });
    }
    let renamed: Vec<Vec<u32>> = steps
        .iter()
        .filter_map(|step| match step {
            FusedStep::Node { reads, .. } => Some(
                reads
                    .iter()
                    .map(|value| *root.get(value).unwrap_or(value))
                    .collect(),
            ),
            FusedStep::PortCopy { .. } => None,
        })
        .collect();
    let planned: Vec<PlanStep<'_>> = steps
        .iter()
        .zip(&renamed)
        .filter_map(|(step, reads)| match step {
            FusedStep::Node { write, .. } => Some(PlanStep {
                reads,
                write: *write,
                workspace: 0,
            }),
            FusedStep::PortCopy { .. } => None,
        })
        .collect();
    let mut arena = plan_steps(program, &planned)?;
    for (view, bytes) in &root {
        let at = arena.locations.get(*bytes as usize).copied();
        if let (Some(at), Some(slot)) = (at, arena.locations.get_mut(*view as usize)) {
            *slot = at;
        }
    }
    for node in &program.nodes {
        if let Some(slot) = arena.locations.get_mut(node.result as usize)
            && *slot == ValueLocation::Unused
        {
            *slot = ValueLocation::Absorbed;
        }
    }
    for (port, value) in &arena.copies {
        steps.push(FusedStep::PortCopy {
            port: *port,
            value: *value,
        });
    }
    Ok(FusedProgram {
        steps,
        sites: Vec::new(),
        arena,
    })
}

/// What a dispatch of a backend's own list is to [`place_copies`]. An offset `at` is counted at the
/// dtype's width of the value it is an offset into, as [`slice_run`] and [`concat_part_run`] count
/// it; the planner counts it at the width that value is stored in ([`PlacedStep::stored_width`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacedCopy {
    /// Any dispatch that computes.
    None,
    /// The dispatch's whole effect is `write = source[at .. at + bytes(write)]`: a Slice whose
    /// selection is one run of the source's bytes.
    Window { source: u32, at: u64 },
    /// The dispatch's whole effect is `write[at .. at + bytes(operand)] = operand`: one operand of a
    /// Concat whose parts are each one run of the result's bytes.
    Part { operand: u32, at: u64 },
}

/// One dispatch of the list a backend runs, as [`place_copies`] reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacedStep {
    /// Every value whose bytes it reads (a value it takes only extents from is none).
    pub reads: Vec<u32>,
    /// The value it writes, where that is a value of the plan (`None`: an output port's staging by a
    /// copy, or memory outside the plan).
    pub write: Option<u32>,
    pub copy: PlacedCopy,
    /// The stored width in bytes of the `f32` value it writes (the ADR-0045 amendment of 2026-12-02,
    /// stored width): `4` (`f32`) or `2` (binary16). `None` states nothing: the value keeps its
    /// dtype's width. A backend states it from the precision plan of its load, never from the batch
    /// or the call; every step that writes a value states the same width, and a view is its owner's
    /// bytes, so it holds its owner's width.
    pub stored_width: Option<u8>,
}

/// What [`place_copies`] decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopyPlacement {
    /// The dispatches that go, ascending.
    pub elided: Vec<usize>,
    /// The plan of the dispatches that stay.
    pub arena: ArenaPlan,
    /// Each value that lives inside another: `(the value whose bytes hold it, the byte offset)`,
    /// resolved to the value that owns the bytes.
    pub inside: BTreeMap<u32, (u32, u64)>,
}

/// **The copies a list need not run, and the arena plan without them** (the ADR-0045 amendment of
/// 2026-11-30, placed copies). A Slice that takes one run of its source's bytes is those bytes: its
/// result is placed inside the source and the dispatch goes. An operand of a Concat that lands as one
/// run of the result's bytes is written there in the first place: the value that owns the operand's
/// bytes is placed inside the result, at the part's offset, and the part's dispatch goes. Every
/// dispatch that computes stays as it is and writes the same elements; only where they lie changes,
/// so every value's bits are the list's own.
///
/// `steps` is the list a backend runs after its own rewrites, `before` the plan it ran with (which
/// values are arena values) and `views` the values that already are another's bytes at offset zero
/// (an elided Reshape). A copy goes only where:
///
/// - the values it names have static dimensions and live in the arena (no input, weight or port);
/// - its offset and its length are whole [`GRAPH_ARENA_ALIGN`] slots, so a kernel that writes its
///   slot to the end writes nothing of a neighbour;
/// - a Slice's result has that one writer;
/// - a Concat's operand is the whole of the value that owns its bytes (or consecutive parts are
///   consecutive windows of one such value, covering it), and that value is in no other result yet;
/// - the window or the part, the value it lies in and the bytes that own them are stored at one
///   width (the ADR-0045 amendment of 2026-12-02, stored width): a copy between two widths is the
///   dispatch that converts, and stays.
///
/// Every value is sized, and every offset counted, at the width it is stored in
/// ([`PlacedStep::stored_width`]); a list that states no width is planned as before, byte for byte.
///
/// The plan is the plan v1 rule over the values that own bytes: such a value is placed at the first
/// dispatch that writes any value inside it and released after the last dispatch that reads or
/// writes one, so no dispatch's write shares a byte with a value another dispatch still reads. The
/// answer is checked before it is given: a dispatch whose write would meet one of its reads gives
/// `None`, as a list with nothing to elide does, and the caller keeps its plan.
///
/// # Errors
/// [`GraphRefusal::PlanCap`] past [`GRAPH_PLAN_CAP`] steps or on an overflowing size;
/// [`GraphRefusal::StoredWidth`] on a stored width it cannot place, before anything is planned.
pub fn place_copies(
    program: &GraphProgram,
    before: &ArenaPlan,
    views: &BTreeMap<u32, u32>,
    steps: &[PlacedStep],
) -> Result<Option<CopyPlacement>, GraphRefusal> {
    let widths = StoredWidths::of(program, before, views, steps)?;
    let width_of = |value: u32| widths.width(value);
    let in_arena = |value: u32| {
        matches!(
            before.locations.get(value as usize),
            Some(ValueLocation::Arena(_))
        )
    };
    let fixed = |value: u32| {
        program
            .dims
            .get(value as usize)
            .is_some_and(|dims| dims.iter().all(|dim| matches!(dim, Dim::Static(_))))
    };
    let bytes = |value: u32| widths.bytes(value);
    let whole = |length: u64| length.is_multiple_of(GRAPH_ARENA_ALIGN);
    let mut parent: BTreeMap<u32, (u32, u64)> =
        views.iter().map(|(view, of)| (*view, (*of, 0))).collect();
    // the value that owns `value`'s bytes and the offset inside it (`None`: a cycle or an overflow)
    let resolve = |parent: &BTreeMap<u32, (u32, u64)>, value: u32| -> Option<(u32, u64)> {
        let (mut at, mut offset) = (value, 0_u64);
        for _ in 0..=parent.len() {
            match parent.get(&at) {
                Some((of, inside)) => {
                    offset = offset.checked_add(*inside)?;
                    at = *of;
                }
                None => return Some((at, offset)),
            }
        }
        None
    };
    let mut writers: BTreeMap<u32, usize> = BTreeMap::new();
    for step in steps {
        if let Some(value) = step.write {
            *writers.entry(value).or_default() += 1;
        }
    }
    let mut elided = std::collections::BTreeSet::new();
    let mut index = 0;
    while let Some(step) = steps.get(index) {
        match (step.copy, step.write) {
            (PlacedCopy::Window { source, at }, Some(result)) => {
                let placed = (|| {
                    let length = bytes(result)?;
                    let (owner, inside) = resolve(&parent, source)?;
                    // one width: the window, its source and the bytes it lies in
                    let width = width_of(result)?;
                    let at = widths.offset(source, at)?;
                    let fits = at.checked_add(length)? <= bytes(source)?;
                    (width_of(source) == Some(width)
                        && width_of(owner) == Some(width)
                        && in_arena(result)
                        && in_arena(owner)
                        && owner != result
                        && fixed(result)
                        && fixed(source)
                        && fixed(owner)
                        && writers.get(&result) == Some(&1)
                        && !parent.contains_key(&result)
                        && whole(at)
                        && whole(inside)
                        && fits)
                        .then_some(at)
                })();
                if let Some(at) = placed {
                    parent.insert(result, (source, at));
                    elided.insert(index);
                }
                index += 1;
            }
            (PlacedCopy::Part { operand, at }, Some(result)) => {
                // the run of consecutive parts of this result whose operands are consecutive windows
                // of one value, covering it; one part where the operand is that whole value
                let run = (|| {
                    // (an operand that starts inside its owner begins no run: the walk below refuses it)
                    let (owner, _) = resolve(&parent, operand)?;
                    let (result_owner, _) = resolve(&parent, result)?;
                    // one width: the part, the bytes that own it and the result it lies in
                    let width = width_of(result)?;
                    let at = widths.offset(result, at)?;
                    if !in_arena(result)
                        || width_of(owner) != Some(width)
                        || !in_arena(owner)
                        || owner == result_owner
                        || !fixed(result)
                        || !fixed(owner)
                        || !whole(at)
                        || !whole(bytes(owner)?)
                        || at.checked_add(bytes(owner)?)? > bytes(result)?
                    {
                        return None;
                    }
                    let mut covered = 0_u64;
                    let mut length = 0_usize;
                    while covered < bytes(owner)? {
                        let next = steps.get(index + length)?;
                        let (PlacedCopy::Part { operand, at: lands }, Some(into)) =
                            (next.copy, next.write)
                        else {
                            return None;
                        };
                        if into != result
                            || !fixed(operand)
                            || width_of(operand) != Some(width)
                            || resolve(&parent, operand)? != (owner, covered)
                            || widths.offset(result, lands)? != at.checked_add(covered)?
                        {
                            return None;
                        }
                        covered = covered.checked_add(bytes(operand)?)?;
                        length += 1;
                    }
                    (covered == bytes(owner)?).then_some((owner, at, length))
                })();
                match run {
                    Some((owner, at, length)) => {
                        parent.insert(owner, (result, at));
                        elided.extend(index..index + length);
                        index += length;
                    }
                    None => index += 1,
                }
            }
            _ => index += 1,
        }
    }
    if elided.is_empty() {
        return Ok(None);
    }
    let Some(inside) = parent
        .keys()
        .map(|value| resolve(&parent, *value).map(|at| (*value, at)))
        .collect::<Option<BTreeMap<u32, (u32, u64)>>>()
    else {
        return Ok(None);
    };
    let kept: Vec<&PlacedStep> = steps
        .iter()
        .enumerate()
        .filter(|(index, _)| !elided.contains(index))
        .map(|(_, step)| step)
        .collect();
    Ok(
        plan_owned_either(&widths, before, &inside, &kept)?.map(|arena| CopyPlacement {
            elided: elided.into_iter().collect(),
            arena,
            inside,
        }),
    )
}

/// **The arena plan of a dispatch list as its backend states it, nothing elided**: the plan
/// [`place_copies`] makes, for a backend whose list is not the fused list the plan it holds was made
/// for (a dispatch that will run with the next one as its epilogue is stated as one step that reads
/// what both read and writes what the second writes). `steps` are the dispatches in order, `before`
/// says which values are arena values and `views` which values are another's bytes at offset zero.
/// `None` where the list cannot be planned (a value read before anything wrote its bytes, a dispatch
/// whose write would meet one of its reads): the caller keeps the plan it had. Every value is sized
/// at the width it is stored in ([`PlacedStep::stored_width`]).
///
/// # Errors
/// [`GraphRefusal::PlanCap`] past [`GRAPH_PLAN_CAP`] steps or on an overflowing size;
/// [`GraphRefusal::StoredWidth`] on a stored width it cannot place, before anything is planned. That
/// refusal refuses the load: the caller keeps no plan in its place.
pub fn plan_stated_steps(
    program: &GraphProgram,
    before: &ArenaPlan,
    views: &BTreeMap<u32, u32>,
    steps: &[PlacedStep],
) -> Result<Option<ArenaPlan>, GraphRefusal> {
    let widths = StoredWidths::of(program, before, views, steps)?;
    // each view resolved to the value that owns its bytes (a chain of views ends at one; a cycle
    // plans nothing)
    let Some(inside) = owners_of_views(views) else {
        return Ok(None);
    };
    let kept: Vec<&PlacedStep> = steps.iter().collect();
    plan_owned_either(&widths, before, &inside, &kept)
}

/// **The plan of a list by both placements, the smaller arena of the two** (first fit on a tie): by
/// first fit, and with each value first tried at the place the plan before gave it
/// ([`Fit::Before`]). A list planned from nothing by first fit can come out larger than the plan it
/// was handed: where an earlier rewrite freed the arena's first slot, the next value takes it and a
/// large value behind finds no run of its size (the Apple GPU's recognition graph grew by one small
/// value under [`place_copies`] after [`group_steps`] had kept the plan). The places of the plan
/// before are a plan that is known to fit.
fn plan_owned_either(
    widths: &StoredWidths,
    before: &ArenaPlan,
    inside: &BTreeMap<u32, (u32, u64)>,
    kept: &[&PlacedStep],
) -> Result<Option<ArenaPlan>, GraphRefusal> {
    let first = plan_owned(widths, before, inside, kept, Fit::First)?;
    let had = plan_owned(widths, before, inside, kept, Fit::Before)?;
    Ok(match (first, had) {
        (Some(first), Some(had)) if had.arena_bytes_per_seat < first.arena_bytes_per_seat => {
            Some(had)
        }
        (first, had) => first.or(had),
    })
}

/// The views of [`plan_stated_steps`], each resolved to the value that owns its bytes; `None` on a
/// cycle.
fn owners_of_views(views: &BTreeMap<u32, u32>) -> Option<BTreeMap<u32, (u32, u64)>> {
    let mut inside = BTreeMap::new();
    for view in views.keys() {
        let mut owner = *view;
        let mut hops = 0;
        while let Some(of) = views.get(&owner) {
            owner = *of;
            hops += 1;
            if hops > views.len() {
                return None;
            }
        }
        inside.insert(*view, (owner, 0));
    }
    Some(inside)
}

/// **The stored width of each value a list states one for** (the ADR-0045 amendment of 2026-12-02,
/// stored width), keyed by the value that owns its bytes through `views`. A value no dispatch states
/// a width for keeps its dtype's width, and its bytes are [`GraphProgram::bytes_with`]'s at the
/// symbols' bounds: a list that states no width is planned byte for byte as before.
struct StoredWidths<'a> {
    program: &'a GraphProgram,
    views: &'a BTreeMap<u32, u32>,
    stated: BTreeMap<u32, u64>,
}

impl<'a> StoredWidths<'a> {
    /// The widths `steps` state, each checked (decision 7): 2 or 4, on a dispatch that writes an
    /// `f32` value of the arena (`before` says which), one width for one value's bytes.
    fn of<'s>(
        program: &'a GraphProgram,
        before: &ArenaPlan,
        views: &'a BTreeMap<u32, u32>,
        steps: impl IntoIterator<Item = &'s PlacedStep>,
    ) -> Result<Self, GraphRefusal> {
        let mut widths = Self {
            program,
            views,
            stated: BTreeMap::new(),
        };
        for (step, placed) in steps.into_iter().enumerate() {
            let Some(width) = placed.stored_width else {
                continue;
            };
            let refused = GraphRefusal::StoredWidth { step, width };
            let Some(value) = placed.write else {
                return Err(refused);
            };
            let root = widths.root(value);
            // 66 is the `f32` tensor dtype code, the one float the arena holds
            let float = [value, root]
                .iter()
                .all(|at| program.dtypes.get(*at as usize) == Some(&66));
            let outside = [value, root].iter().any(|at| {
                matches!(
                    before.locations.get(*at as usize),
                    None | Some(
                        ValueLocation::Input(_)
                            | ValueLocation::Weight(_)
                            | ValueLocation::Output(_)
                    )
                )
            });
            if !matches!(width, 2 | 4) || !float || outside {
                return Err(refused);
            }
            match widths.stated.insert(root, u64::from(width)) {
                Some(had) if had != u64::from(width) => return Err(refused),
                _ => {}
            }
        }
        Ok(widths)
    }

    /// The value that owns `value`'s bytes through the views (itself on a cycle's cut).
    fn root(&self, value: u32) -> u32 {
        let mut owner = value;
        for _ in 0..self.views.len() {
            match self.views.get(&owner) {
                Some(of) => owner = *of,
                None => break,
            }
        }
        owner
    }

    /// The width `value` is stored in: the stated one, else its dtype's.
    fn width(&self, value: u32) -> Option<u64> {
        match self.stated.get(&self.root(value)) {
            Some(width) => Some(*width),
            None => onnx_graph_dtype_width(*self.program.dtypes.get(value as usize)?),
        }
    }

    /// `value`'s bytes at the symbols' bounds: its elements times the width it is stored in.
    fn bytes(&self, value: u32) -> Option<u64> {
        let program = self.program;
        match self.stated.get(&self.root(value)) {
            Some(width) => program
                .max_dims(value)?
                .iter()
                .try_fold(*width, |bytes, dim| bytes.checked_mul(*dim)),
            None => program.bytes_with(value, &program.symbol_bounds),
        }
    }

    /// A byte offset into `value` counted at its dtype's width (as [`slice_run`] and
    /// [`concat_part_run`] count it), counted at the width it is stored in; `None` where it is no
    /// whole element.
    fn offset(&self, value: u32, at: u64) -> Option<u64> {
        let own = onnx_graph_dtype_width(*self.program.dtypes.get(value as usize)?)?;
        let stored = self.width(value)?;
        if stored == own {
            return Some(at);
        }
        at.is_multiple_of(own)
            .then(|| (at / own).checked_mul(stored))
            .flatten()
    }
}

/// Where [`plan_owned`] first looks for a value's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fit {
    /// The plan v1 rule: the first run of free slots from the arena's start.
    First,
    /// The place the plan before gave the value, where every byte of it is free at the value's
    /// first write; the first fit elsewhere.
    Before,
}

/// **The values a half storage from a Conv may store as binary16** (the ADR-0050 amendment of
/// 2026-12-04, half storage from a Conv): the results of the program's nodes from its `first`-th
/// Conv on, counted from one in the program's order (a `ConvTranspose` is no Conv); `first` zero is
/// every node's result, the whole graph. A program of fewer Convs answers none, so its values keep
/// their dtype's width. A backend half-stores only values of this set that its own rule stores as
/// binary16; the cut is a measured row of a profile, so every backend that computes the word reads
/// the same values.
#[must_use]
pub fn produced_from_conv(program: &GraphProgram, first: u32) -> std::collections::BTreeSet<u32> {
    let start = if first == 0 {
        Some(0)
    } else {
        program
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| matches!(node.op, GraphOp::Conv { .. }))
            .nth(first as usize - 1)
            .map(|(at, _)| at)
    };
    start
        .and_then(|start| program.nodes.get(start..))
        .map_or_else(std::collections::BTreeSet::new, |nodes| {
            nodes.iter().map(|node| node.result).collect()
        })
}

/// **Whether two values' dimensions hold the same elements in the same order**: equal once every
/// axis of extent one is left out (row-major, an axis of one moves no element). A dimension that is
/// an expression is compared as it is written, never evaluated.
#[must_use]
pub fn same_elements(a: &[Dim], b: &[Dim]) -> bool {
    let wide = |dims: &[Dim]| -> Vec<Dim> {
        dims.iter()
            .filter(|dim| **dim != Dim::Static(1))
            .copied()
            .collect()
    };
    wide(a) == wide(b)
}

/// What a dispatch is to [`group_steps`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupRole {
    /// One elementwise operation: each element of its result is a function of the elements of its
    /// operands at that index (after broadcast), so a program that holds an operand's element in a
    /// register computes it there.
    Elementwise,
    /// A dispatch whose program can run elementwise operations on each element of its result before
    /// it stores it (a convolution with an epilogue).
    Head,
    /// A copy by position: each element of its result is one element of its one operand, chosen by
    /// the element's position alone (a nearest Resize). It is a member of no group, but a group's
    /// elementwise member that is its result's only reader may read its operand through it
    /// ([`GroupSource::Gathered`]), so the copy is never stored.
    Gather,
    /// Anything else: a member of no group.
    Other,
}

/// One dispatch of the list a backend runs, as [`group_steps`] reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupStep {
    /// The dispatch as the plan reads it. An [`GroupRole::Elementwise`] dispatch states its
    /// operands in its operation's order.
    pub step: PlacedStep,
    /// The value it computes, also where it stores it outside the plan (an output port's staging).
    pub result: Option<u32>,
    pub role: GroupRole,
}

/// Where a member of a group takes an operand from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupSource {
    /// A value in memory.
    Value(u32),
    /// The result of the group's member at this index, which the group never stores.
    Member(usize),
    /// The result of the [`GroupRole::Gather`] dispatch at this index of the list, read through
    /// that copy from its operand: the group runs the copy neither as a dispatch nor stores its
    /// result, and reads the copy's operand where the copy read it.
    Gathered(usize),
}

/// One dispatch of a group and its operands in the dispatch's own order (a head's are its reads).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupMember {
    /// Its index in the list.
    pub step: usize,
    pub operands: Vec<GroupSource>,
}

/// What [`group_steps`] decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepGrouping {
    /// The groups, by their first dispatch: each runs as one dispatch at its last member's place,
    /// reads every [`GroupSource::Value`] of its members and writes its last member's result.
    pub groups: Vec<Vec<GroupMember>>,
    /// The plan of the list with every group one dispatch.
    pub arena: ArenaPlan,
}

/// **Which dispatches run as one**: elementwise operations that follow one another, and those that
/// follow a dispatch whose program runs them as its epilogue. The rule is the planner's and one for
/// every backend; a backend says only what its programs run (`takes`) and how far a group may grow
/// (`most` members).
///
/// A group starts at a [`GroupRole::Head`] or [`GroupRole::Elementwise`] dispatch and takes, again
/// and again, the first later dispatch that reads its last member's result (the stream), where that
/// is an elementwise operation whose result holds the stream's elements in their order: its
/// dimensions are the stream's but for axes of extent one ([`same_elements`]; a Conv of one row read
/// through the Squeeze of that row, as a speech model's pointwise Conv and its GELU; the ADR-0045
/// amendment of 2026-12-01, a group across axes of one). A backend's `takes` judges each member's
/// operands against that member's own result. Members need not be
/// neighbours in the list. Of the prefixes so grown, the longest is taken that is whole and that
/// the backend takes. A prefix is whole where every result but the last is read by members alone
/// (through every view), is written once, is stored in the plan as its own bytes and is no output
/// port, and no dispatch between a member and the last member writes a value that member reads
/// (the group runs at its last member's place, and the plan keeps every value to its last reader).
///
/// **A copy read through** (the ADR-0045 amendment of 2026-12-04, gathers read through): an
/// elementwise member's operand that is the result of a [`GroupRole::Gather`] dispatch earlier in
/// the list is read through that copy ([`GroupSource::Gathered`]) where the member is the copy's
/// only reader, the copy's result is written once, is stored in the plan as its own bytes and is no
/// output port, and nothing after the copy writes the copy's operand. The copy is then no dispatch
/// of the list and its result is never stored; a group of one member is taken where it reads a copy
/// through. A member whose read through makes its prefix one the backend does not take reads the
/// copy's result from memory, as before the rule. A copy moves each element unchanged, so the
/// values are the list's.
///
/// **The values are the list's.** A group computes on each element what its members computed, in
/// their order, on the operands at their positions; the results it no longer stores are read by
/// nothing else. Which bits a program computes for an operation in a register is the backend's to
/// hold, as it was for its own chains.
///
/// **The plan.** The grouped list is planned as stated ([`plan_stated_steps`]): a group reads what
/// all its members read, so its result takes none of those bytes. Where the first fit is larger
/// than `before`, the list is planned once more with each value first tried at the place `before`
/// gave it (a group's result that took other bytes can leave first fit a later value in the middle
/// of the run a later group's result needs; YuNet on the Apple GPU, the amendment's note of
/// 2026-11-30). Where that is larger too, groups are taken one by one, from the one whose reads hold the fewest bytes up, each
/// kept only where the plan stays within `before`; with no group the plan is `before` itself.
///
/// # Errors
/// [`GraphRefusal::PlanCap`] and [`GraphRefusal::StoredWidth`] as [`plan_stated_steps`].
pub fn group_steps<F>(
    program: &GraphProgram,
    before: &ArenaPlan,
    views: &BTreeMap<u32, u32>,
    steps: &[GroupStep],
    most: usize,
    takes: F,
) -> Result<StepGrouping, GraphRefusal>
where
    F: Fn(&[GroupMember]) -> bool,
{
    let widths = StoredWidths::of(program, before, views, steps.iter().map(|step| &step.step))?;
    let root_of = |value: u32| {
        let mut owner = value;
        let mut hops = 0;
        while let Some(of) = views.get(&owner) {
            owner = *of;
            hops += 1;
            if hops > views.len() {
                break;
            }
        }
        owner
    };
    let ports: std::collections::BTreeSet<u32> =
        program.outputs.iter().map(|v| root_of(*v)).collect();
    let mut readers: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut writers: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (index, step) in steps.iter().enumerate() {
        let read: std::collections::BTreeSet<u32> =
            step.step.reads.iter().map(|v| root_of(*v)).collect();
        for value in read {
            readers.entry(value).or_default().push(index);
        }
        if let Some(value) = step.step.write.or(step.result) {
            writers.entry(root_of(value)).or_default().push(index);
        }
    }
    // the copy at `gather`'s operand: not written between the copy and the group's last member
    let source_of = |gather: usize| -> Option<u32> {
        let step = steps.get(gather)?;
        match step.step.reads.as_slice() {
            [source] => Some(*source),
            _ => None,
        }
    };
    let whole = |members: &[GroupMember]| -> bool {
        let Some((last, earlier)) = members.split_last() else {
            return false;
        };
        let inside = |index: usize| members.iter().any(|member| member.step == index);
        earlier.iter().all(|member| {
            let Some(step) = steps.get(member.step) else {
                return false;
            };
            let Some(value) = step.result else {
                return false;
            };
            step.step.write == Some(value)
                && root_of(value) == value
                && !ports.contains(&value)
                && writers.get(&value).is_some_and(|by| by.len() == 1)
                && readers
                    .get(&value)
                    .is_none_or(|by| by.iter().all(|reader| inside(*reader)))
                // it runs at the last member's place: nothing in between writes what it reads
                && member.operands.iter().all(|operand| match operand {
                    GroupSource::Member(_) | GroupSource::Gathered(_) => true,
                    GroupSource::Value(read) => {
                        writers.get(&root_of(*read)).is_none_or(|by| {
                            by.iter()
                                .all(|writer| *writer <= member.step || *writer >= last.step)
                        })
                    }
                })
        })
    };
    // the copy whose result `read` is, where the elementwise dispatch `reader` may read it through it
    let gather_of = |read: u32, reader: usize, taken: &[bool]| -> Option<usize> {
        let root = root_of(read);
        let &[gather] = writers.get(&root)?.as_slice() else {
            return None;
        };
        let step = steps.get(gather)?;
        (gather < reader
            && step.role == GroupRole::Gather
            && taken.get(gather) == Some(&false)
            && step.result == Some(root)
            && step.step.write == Some(root)
            && root_of(root) == root
            && !ports.contains(&root)
            // nothing after the copy writes its operand, so the group's place reads what the copy read
            && source_of(gather).is_some_and(|source| {
                writers
                    .get(&root_of(source))
                    .is_none_or(|by| by.iter().all(|writer| *writer < gather))
            })
            && readers
                .get(&root)
                .is_some_and(|by| by.as_slice() == [reader]))
        .then_some(gather)
    };
    let gathers_of = |members: &[GroupMember]| -> Vec<usize> {
        members
            .iter()
            .flat_map(|member| &member.operands)
            .filter_map(|operand| match operand {
                GroupSource::Gathered(gather) => Some(*gather),
                _ => None,
            })
            .collect()
    };
    let useful = |members: &[GroupMember]| members.len() >= 2 || !gathers_of(members).is_empty();
    let mut taken = vec![false; steps.len()];
    let mut groups: Vec<Vec<GroupMember>> = Vec::new();
    for (first, head) in steps.iter().enumerate() {
        if taken.get(first) != Some(&false)
            || matches!(head.role, GroupRole::Other | GroupRole::Gather)
        {
            continue;
        }
        let elementwise = head.role == GroupRole::Elementwise;
        let mut members = vec![GroupMember {
            step: first,
            operands: head
                .step
                .reads
                .iter()
                .map(|value| {
                    elementwise
                        .then(|| gather_of(*value, first, &taken))
                        .flatten()
                        .map_or(GroupSource::Value(*value), GroupSource::Gathered)
                })
                .collect(),
        }];
        // a read through that the backend does not take is read from memory, as before the rule
        let plain = |member: &mut GroupMember| {
            let reads = steps
                .get(member.step)
                .map_or(&[][..], |step| step.step.reads.as_slice());
            for (operand, read) in member.operands.iter_mut().zip(reads) {
                if matches!(operand, GroupSource::Gathered(_)) {
                    *operand = GroupSource::Value(*read);
                }
            }
        };
        if !gathers_of(&members).is_empty() && !(whole(&members) && takes(&members)) {
            members.iter_mut().for_each(plain);
        }
        let mut best = usize::from(useful(&members) && whole(&members) && takes(&members));
        while members.len() < most {
            let Some(last) = members.last().and_then(|member| steps.get(member.step)) else {
                break;
            };
            let at = members.last().map_or(first, |member| member.step);
            let Some(stream) = last.result else { break };
            let Some(next) = readers
                .get(&stream)
                .and_then(|by| by.iter().copied().find(|reader| *reader > at))
            else {
                break;
            };
            let Some(candidate) = steps.get(next) else {
                break;
            };
            let Some(result) = candidate.result else {
                break;
            };
            if taken.get(next) != Some(&false)
                || candidate.role != GroupRole::Elementwise
                || !program
                    .dims
                    .get(result as usize)
                    .zip(program.dims.get(stream as usize))
                    .is_some_and(|(result, stream)| same_elements(result, stream))
            {
                break;
            }
            let operands = candidate
                .step
                .reads
                .iter()
                .map(|read| {
                    let root = root_of(*read);
                    members
                        .iter()
                        .position(|member| {
                            steps.get(member.step).and_then(|step| step.result) == Some(root)
                        })
                        .map_or_else(
                            || {
                                gather_of(*read, next, &taken)
                                    .map_or(GroupSource::Value(*read), GroupSource::Gathered)
                            },
                            GroupSource::Member,
                        )
                })
                .collect();
            members.push(GroupMember {
                step: next,
                operands,
            });
            let read_through = members
                .last()
                .is_some_and(|member| !gathers_of(std::slice::from_ref(member)).is_empty());
            if read_through && !(whole(&members) && takes(&members)) {
                members.last_mut().into_iter().for_each(plain);
            }
            if whole(&members) && takes(&members) {
                best = members.len();
            }
        }
        if best >= 1 {
            members.truncate(best);
            for at in members
                .iter()
                .map(|member| member.step)
                .chain(gathers_of(&members))
            {
                if let Some(slot) = taken.get_mut(at) {
                    *slot = true;
                }
            }
            groups.push(members);
        }
    }
    // the list with each chosen group one dispatch at its last member's place
    let reads_of = |members: &[GroupMember]| -> Vec<u32> {
        let mut reads = Vec::new();
        for source in members.iter().flat_map(|member| &member.operands) {
            let value = match source {
                GroupSource::Value(value) => Some(*value),
                GroupSource::Gathered(gather) => source_of(*gather),
                GroupSource::Member(_) => None,
            };
            if let Some(value) = value
                && !reads.contains(&value)
            {
                reads.push(value);
            }
        }
        reads
    };
    let stated = |chosen: &[bool]| -> Vec<PlacedStep> {
        let mut group_of: BTreeMap<usize, usize> = BTreeMap::new();
        let mut read_through = std::collections::BTreeSet::new();
        for (index, members) in groups.iter().enumerate() {
            if chosen.get(index) == Some(&true) {
                for member in members {
                    group_of.insert(member.step, index);
                }
                read_through.extend(gathers_of(members));
            }
        }
        steps
            .iter()
            .enumerate()
            .filter_map(|(index, step)| {
                if read_through.contains(&index) {
                    return None;
                }
                let Some(members) = group_of.get(&index).and_then(|group| groups.get(*group))
                else {
                    return Some(step.step.clone());
                };
                (members.last().map(|member| member.step) == Some(index)).then(|| PlacedStep {
                    reads: reads_of(members),
                    write: step.step.write,
                    copy: PlacedCopy::None,
                    stored_width: step.step.stored_width,
                })
            })
            .collect()
    };
    // the stated plan by first fit; where that is larger than the plan before, the plan that keeps
    // each value where the plan before had it (first fit may have split the run a later group's
    // result needs); else the groups the plan has room for, the fewest bytes held first
    let held = |index: usize| -> u64 {
        groups.get(index).map_or(0, |members| {
            reads_of(members)
                .iter()
                .filter_map(|value| widths.bytes(root_of(*value)))
                .fold(0_u64, u64::saturating_add)
        })
    };
    let (chosen, arena) = rewrites_within(&widths, before, views, groups.len(), &stated, &held)?;
    let groups = groups
        .into_iter()
        .zip(chosen)
        .filter_map(|(members, kept)| kept.then_some(members))
        .collect();
    Ok(StepGrouping {
        groups,
        arena: arena.unwrap_or_else(|| before.clone()),
    })
}

/// One dispatch of the list a backend runs, as the planner's rewrites read it ([`fold_pads`],
/// [`fold_channel_norms`], [`compose_copies`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeStep {
    /// The dispatch as the plan reads it; a Conv states its input first, a layer norm its operands
    /// in the node's order, a Concat part the one operand it copies.
    pub step: PlacedStep,
    /// The node of the program the dispatch runs (`None`: a dispatch of a backend's own that runs
    /// no node). A backend may name the node a fused or folded dispatch stands for, whose reads are
    /// then not the node's operands: a fold reads `node` for its kind alone and checks `step`'s
    /// reads and write itself ([`fold_channel_norms`] matches both; [`fold_pads`] reads Pad and
    /// Conv nodes only).
    pub node: Option<usize>,
    /// Where the dispatch is one part of a Concat `node`, the operand it copies (`None`: it runs
    /// its node whole, or no node). A backend that runs a Concat as one dispatch an operand names
    /// each; one that runs it otherwise names none, and [`compose_copies`] then takes no Concat.
    pub part: Option<usize>,
}

/// **Who reads and writes each value of a list**, every value counted as the value that owns its
/// bytes through `views` (what [`fold_pads`] and [`fold_channel_norms`] read of a list).
struct ListAccess<'a> {
    views: &'a BTreeMap<u32, u32>,
    /// The values the output ports name, as owners.
    ports: std::collections::BTreeSet<u32>,
    /// Each owner's readers and writers, by their dispatch, ascending.
    readers: BTreeMap<u32, Vec<usize>>,
    writers: BTreeMap<u32, Vec<usize>>,
}

impl<'a> ListAccess<'a> {
    /// The access of `steps`, each with its index in the list (a list a rewrite has taken dispatches
    /// out of keeps the indices of those that stay).
    fn of<'s>(
        program: &GraphProgram,
        views: &'a BTreeMap<u32, u32>,
        steps: impl IntoIterator<Item = (usize, &'s PlacedStep)>,
    ) -> Self {
        let mut access = Self {
            views,
            ports: std::collections::BTreeSet::new(),
            readers: BTreeMap::new(),
            writers: BTreeMap::new(),
        };
        access.ports = program.outputs.iter().map(|v| access.root(*v)).collect();
        for (index, step) in steps {
            let read: std::collections::BTreeSet<u32> =
                step.reads.iter().map(|v| access.root(*v)).collect();
            for value in read {
                access.readers.entry(value).or_default().push(index);
            }
            if let Some(value) = step.write {
                let root = access.root(value);
                access.writers.entry(root).or_default().push(index);
            }
        }
        access
    }

    /// The value that owns `value`'s bytes through the views (a cycle cut after as many hops as
    /// there are views).
    fn root(&self, value: u32) -> u32 {
        let mut owner = value;
        let mut hops = 0;
        while let Some(of) = self.views.get(&owner) {
            owner = *of;
            hops += 1;
            if hops > self.views.len() {
                break;
            }
        }
        owner
    }

    /// Whether `value` is its own bytes in `before`'s arena, no output port, and written by the
    /// dispatch `at` alone.
    fn owned_by(&self, value: u32, at: usize, before: &ArenaPlan) -> bool {
        self.root(value) == value
            && matches!(
                before.locations.get(value as usize),
                Some(ValueLocation::Arena(_))
            )
            && !self.ports.contains(&value)
            && self
                .writers
                .get(&value)
                .is_some_and(|by| by.as_slice() == [at])
    }

    /// The dispatches that read `value`'s bytes through any view.
    fn readers_of(&self, value: u32) -> &[usize] {
        self.readers.get(&value).map_or(&[], Vec::as_slice)
    }

    /// Whether a dispatch after `from` and before `to` writes the bytes `value` lies in.
    fn written_between(&self, value: u32, from: usize, to: usize) -> bool {
        self.writers
            .get(&self.root(value))
            .is_some_and(|by| by.iter().any(|writer| *writer > from && *writer < to))
    }
}

/// One Pad read as the padding of the Conv behind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PadFold {
    /// The Pad's dispatch in the list, which goes.
    pub pad: usize,
    /// The Conv's dispatch, which stays at its place.
    pub conv: usize,
    /// The value the Conv reads in place of the Pad's result: the Pad's input, `[N, C, H, W]`, or
    /// `[N, C, W]` read as one row.
    pub source: u32,
    /// The Conv's padding with the Pad's amounts added, `[top, left, bottom, right]`.
    pub pads: [u64; 4],
    /// The Pad repeats the border (the Conv's own padding is zero then): a padding position is the
    /// nearest element inside. Otherwise it is `+0.0`.
    pub edge: bool,
}

/// What [`fold_pads`] decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PadFolding {
    /// The folds, by their Pad's dispatch.
    pub folds: Vec<PadFold>,
    /// The plan of the list without the folded Pads, each Conv reading its Pad's input.
    pub arena: ArenaPlan,
}

/// **Which Pads are the padding of the Conv behind them** (the ADR-0045 amendment of 2026-11-30, a
/// Pad is its Conv's padding). An exporter that cannot say a Conv's padding in the Conv (padding on
/// one side alone, as a strided Conv of a framework that pads "same" has it; a border repeated)
/// writes a Pad before it, and a list runs that Pad as a copy of the whole tensor. The rule is the
/// planner's and one for every backend; a backend says only whether its Conv program reads such a
/// padding (`takes`).
///
/// A Pad folds where:
///
/// - it pads the plane alone (the last two axes of `[N, C, H, W]`, or the last of `[N, C, W]`
///   which the Conv reads as one row), by the constant `+0.0` or by its border;
/// - its result is its own bytes in the plan, written by that one dispatch, no output port, and
///   read (through every view) by one dispatch alone, a later Conv, as its input;
/// - a Pad by its border meets a Conv with no padding of its own (zeros outside a repeated border
///   are not a border);
/// - no dispatch between the two writes the Pad's input (the Conv reads it at its own place);
/// - the backend takes it.
///
/// **The values are the list's.** A Conv reads a padding position as `+0.0` and takes its product
/// like any other tap; the Pad wrote `+0.0` there. A border Pad wrote the nearest element inside,
/// which a program that clamps its reads reads. Every output's terms and their order are the ones
/// the padded tensor gave. That a program does so (and does not skip a padding tap, whose product
/// with an infinite weight is a NaN) is what `takes` answers for.
///
/// **The plan.** The list without the Pads is planned as stated ([`plan_stated_steps`]); a Conv
/// that reads its Pad's input keeps that input to its own place. Folds are kept only where the plan
/// stays within `before`, as [`group_steps`] keeps its groups; with no fold the plan is `before`.
///
/// # Errors
/// [`GraphRefusal::PlanCap`] and [`GraphRefusal::StoredWidth`] as [`plan_stated_steps`].
pub fn fold_pads<F>(
    program: &GraphProgram,
    before: &ArenaPlan,
    views: &BTreeMap<u32, u32>,
    steps: &[NodeStep],
    takes: F,
) -> Result<PadFolding, GraphRefusal>
where
    F: Fn(&PadFold) -> bool,
{
    let widths = StoredWidths::of(program, before, views, steps.iter().map(|step| &step.step))?;
    let access = ListAccess::of(
        program,
        views,
        steps.iter().map(|step| &step.step).enumerate(),
    );
    let root_of = |value: u32| access.root(value);
    let node_of = |index: usize| {
        steps
            .get(index)
            .and_then(|step| step.node)
            .and_then(|node| program.nodes.get(node))
    };
    let fold_of = |index: usize| -> Option<PadFold> {
        let pad = steps.get(index)?;
        let node = node_of(index)?;
        let GraphOp::Pad { pads, edge, value } = &node.op else {
            return None;
        };
        // +0.0 alone is a Conv's padding
        if !*edge && *value != 0 {
            return None;
        }
        let padded = node.result;
        let source = *node.operands.first()?;
        if pad.step.write != Some(padded) || pad.step.reads.as_slice() != [source] {
            return None;
        }
        // [top, left, bottom, right]; a tensor of one row has no rows to pad
        let amounts = match pads.as_slice() {
            [0, 0, top, left, 0, 0, bottom, right] => [*top, *left, *bottom, *right],
            [0, 0, left, 0, 0, right] => [0, *left, 0, *right],
            _ => return None,
        };
        let plane = program.dims.get(padded as usize)?.as_slice();
        let own = access.owned_by(padded, index, before);
        let &[conv] = access.readers_of(padded) else {
            return None;
        };
        if !own || conv <= index {
            return None;
        }
        let reader = steps.get(conv)?;
        let GraphOp::Conv {
            pads: conv_pads, ..
        } = &node_of(conv)?.op
        else {
            return None;
        };
        // its input, and no other operand of it
        let (input, others) = reader.step.reads.split_first()?;
        if root_of(*input) != padded || others.iter().any(|read| root_of(*read) == padded) {
            return None;
        }
        // the Conv reads the padded plane itself, or the one row it is
        let read_as = program.dims.get(*input as usize)?.as_slice();
        let same_plane = match (plane, read_as) {
            ([_, _, _, _], _) => read_as == plane,
            ([n, c, w], [rn, rc, Dim::Static(1), rw]) => rn == n && rc == c && rw == w,
            _ => false,
        };
        if !same_plane || (*edge && *conv_pads != [0; 4]) {
            return None;
        }
        // the Conv reads the Pad's input at its own place: nothing in between writes it
        if access.written_between(source, index, conv) {
            return None;
        }
        let mut folded = [0_u64; 4];
        for (slot, (had, more)) in folded.iter_mut().zip(conv_pads.iter().zip(amounts)) {
            *slot = had.checked_add(more)?;
        }
        Some(PadFold {
            pad: index,
            conv,
            source,
            pads: folded,
            edge: *edge,
        })
    };
    // one fold a Conv: each Pad has one reader and each Conv one input
    let folds: Vec<PadFold> = (0..steps.len())
        .filter_map(fold_of)
        .filter(|fold| takes(fold))
        .collect();
    let stated = |chosen: &[bool]| -> Vec<PlacedStep> {
        let kept: Vec<&PadFold> = folds
            .iter()
            .zip(chosen)
            .filter_map(|(fold, kept)| kept.then_some(fold))
            .collect();
        steps
            .iter()
            .enumerate()
            .filter(|(index, _)| !kept.iter().any(|fold| fold.pad == *index))
            .map(|(index, step)| {
                let mut step = step.step.clone();
                if let Some(fold) = kept.iter().find(|fold| fold.conv == index)
                    && let Some(input) = step.reads.first_mut()
                {
                    *input = fold.source;
                }
                step
            })
            .collect()
    };
    let held = |index: usize| -> u64 {
        folds
            .get(index)
            .and_then(|fold| widths.bytes(root_of(fold.source)))
            .unwrap_or(0)
    };
    let (chosen, arena) = rewrites_within(&widths, before, views, folds.len(), &stated, &held)?;
    let folds = folds
        .into_iter()
        .zip(chosen)
        .filter_map(|(fold, kept)| kept.then_some(fold))
        .collect();
    Ok(PadFolding {
        folds,
        arena: arena.unwrap_or_else(|| before.clone()),
    })
}

/// One `Transpose -> LayerNormalization -> Transpose` read as one layer norm over the channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelNorm {
    /// The first Transpose's dispatch, `[N, C, W]` to `[N, W, C]`, which goes.
    pub first: usize,
    /// The layer norm's dispatch over the last axis of `[N, W, C]`, which goes.
    pub norm: usize,
    /// The second Transpose's dispatch, back to `[N, C, W]`, which stays at its place: it runs the
    /// norm over axis 1 of `source`, reads `source`, `scale` and `bias`, and writes its own result.
    pub second: usize,
    /// The first Transpose's input, `[N, C, W]`.
    pub source: u32,
    /// The norm's scale and bias, weights of `[C]` (no bias: the norm has none).
    pub scale: u32,
    pub bias: Option<u32>,
    /// The norm's epsilon, as f32 bits.
    pub epsilon: u32,
}

/// What [`fold_channel_norms`] decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelNormFolding {
    /// The folds, by their first Transpose's dispatch.
    pub folds: Vec<ChannelNorm>,
    /// The plan of the list without the folded Transposes and norms, each second Transpose's
    /// dispatch reading the source, the scale and the bias.
    pub arena: ArenaPlan,
}

/// **Which layer norms over the last axis, between two Transposes of the last two axes, are one
/// norm over the channels**. An exporter that normalizes the channels of `[N, C, W]` with a
/// LayerNormalization (which normalizes the last axis) writes `Transpose(perm = [0, 2, 1])`, the
/// norm, and `Transpose(perm = [0, 2, 1])` back, and a list runs that as two copies of the whole
/// tensor around the norm. The rule is the planner's and one for every backend; a backend says only
/// whether its program computes the norm over axis 1 (`takes`).
///
/// A site folds where:
///
/// - the first dispatch runs `Transpose(perm = [0, 2, 1])` of a rank-3 source `[N, C, W]`, `C`
///   static, into `[N, W, C]`;
/// - the norm reads exactly that result, the scale and, where it has one, the bias, the scale and
///   the bias weights of `[C]`, into a result of `[N, W, C]`;
/// - the second dispatch runs `Transpose(perm = [0, 2, 1])` of exactly the norm's result into
///   `[N, C, W]`, the source's dimensions;
/// - each of the three runs its own node whole: no placed copy and no fusion takes it in;
/// - the first Transpose's and the norm's results are their own bytes in the plan, written by their
///   one dispatch, no output port, and read (through every view) by the next dispatch of the site
///   alone;
/// - no dispatch between the first Transpose and the second writes the source (the folded
///   dispatch reads it at the second's place);
/// - the source and the first result are stored at one width, and so are the norm's result and
///   the second's (the ADR-0045 amendment of 2026-12-02, stored width): a Transpose between two
///   widths converts, and the fold would skip that rounding;
/// - no dispatch of the site is a dispatch of an earlier site;
/// - the backend takes it.
///
/// **The values are the list's.** A Transpose moves elements and computes nothing: each row of
/// the norm's input is the column `(n, ., w)` of the source, in channel order, and each element of
/// the second result is the norm's element of that column. A program that computes each column's
/// norm with the operations of its row kernel, in their order, writes every bit the list wrote.
/// That a program does so is what `takes` answers for.
///
/// **The plan.** The list without the first Transposes and the norms is planned as stated
/// ([`plan_stated_steps`]); the source lives to the second Transpose's place. Folds are kept only
/// where the plan stays within `before`, as [`fold_pads`] keeps its folds; with no fold the plan
/// is `before`.
///
/// # Errors
/// [`GraphRefusal::PlanCap`] and [`GraphRefusal::StoredWidth`] as [`plan_stated_steps`].
pub fn fold_channel_norms<F>(
    program: &GraphProgram,
    before: &ArenaPlan,
    views: &BTreeMap<u32, u32>,
    steps: &[NodeStep],
    takes: F,
) -> Result<ChannelNormFolding, GraphRefusal>
where
    F: Fn(&ChannelNorm) -> bool,
{
    let widths = StoredWidths::of(program, before, views, steps.iter().map(|step| &step.step))?;
    let access = ListAccess::of(
        program,
        views,
        steps.iter().map(|step| &step.step).enumerate(),
    );
    let dims_of = |value: u32| program.dims.get(value as usize).map(Vec::as_slice);
    // the dispatch at `index` runs its node whole, reading its operands and writing its result
    let whole = |index: usize| -> Option<&GraphNode> {
        let step = steps.get(index)?;
        let node = program.nodes.get(step.node?)?;
        (step.step.copy == PlacedCopy::None
            && step.part.is_none()
            && step.step.write == Some(node.result)
            && step.step.reads == node.operands)
            .then_some(node)
    };
    let swaps_last_two =
        |op: &GraphOp| matches!(op, GraphOp::Transpose { perm } if perm.as_slice() == [0, 2, 1]);
    let weight_of = |value: u32, channels: Dim| {
        matches!(
            before.locations.get(value as usize),
            Some(ValueLocation::Weight(_))
        ) && dims_of(value) == Some(&[channels][..])
    };
    let fold_of = |first: usize| -> Option<ChannelNorm> {
        let transpose = whole(first)?;
        if !swaps_last_two(&transpose.op) {
            return None;
        }
        let (&[source], moved) = (transpose.operands.as_slice(), transpose.result) else {
            return None;
        };
        let &[n, channels @ Dim::Static(_), w] = dims_of(source)? else {
            return None;
        };
        if dims_of(moved)? != [n, w, channels] || !access.owned_by(moved, first, before) {
            return None;
        }
        let &[norm] = access.readers_of(moved) else {
            return None;
        };
        let normed = whole(norm)?;
        let GraphOp::LayerNorm { epsilon } = normed.op else {
            return None;
        };
        let (scale, bias) = match normed.operands.as_slice() {
            [x, scale] if *x == moved => (*scale, None),
            [x, scale, bias] if *x == moved => (*scale, Some(*bias)),
            _ => return None,
        };
        if norm <= first
            || !weight_of(scale, channels)
            || bias.is_some_and(|bias| !weight_of(bias, channels))
            || dims_of(normed.result)? != [n, w, channels]
            || !access.owned_by(normed.result, norm, before)
        {
            return None;
        }
        let &[second] = access.readers_of(normed.result) else {
            return None;
        };
        let back = whole(second)?;
        if second <= norm
            || !swaps_last_two(&back.op)
            || back.operands.as_slice() != [normed.result]
            || dims_of(back.result)? != [n, channels, w]
            || access.written_between(source, first, second)
            || widths.width(source) != widths.width(moved)
            || widths.width(normed.result) != widths.width(back.result)
        {
            return None;
        }
        Some(ChannelNorm {
            first,
            norm,
            second,
            source,
            scale,
            bias,
            epsilon,
        })
    };
    let mut folds: Vec<ChannelNorm> = Vec::new();
    for fold in (0..steps.len()).filter_map(fold_of) {
        let taken = |at: usize| {
            folds
                .iter()
                .any(|kept| [kept.first, kept.norm, kept.second].contains(&at))
        };
        if !(taken(fold.first) || taken(fold.norm) || taken(fold.second)) && takes(&fold) {
            folds.push(fold);
        }
    }
    let stated = |chosen: &[bool]| -> Vec<PlacedStep> {
        let kept: Vec<&ChannelNorm> = folds
            .iter()
            .zip(chosen)
            .filter_map(|(fold, kept)| kept.then_some(fold))
            .collect();
        steps
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                !kept
                    .iter()
                    .any(|fold| fold.first == *index || fold.norm == *index)
            })
            .map(|(index, step)| {
                let mut step = step.step.clone();
                if let Some(fold) = kept.iter().find(|fold| fold.second == index) {
                    step.reads = std::iter::once(fold.source)
                        .chain(std::iter::once(fold.scale))
                        .chain(fold.bias)
                        .collect();
                }
                step
            })
            .collect()
    };
    let held = |index: usize| -> u64 {
        folds
            .get(index)
            .and_then(|fold| widths.bytes(access.root(fold.source)))
            .unwrap_or(0)
    };
    let (chosen, arena) = rewrites_within(&widths, before, views, folds.len(), &stated, &held)?;
    let folds = folds
        .into_iter()
        .zip(chosen)
        .filter_map(|(fold, kept)| kept.then_some(fold))
        .collect();
    Ok(ChannelNormFolding {
        folds,
        arena: arena.unwrap_or_else(|| before.clone()),
    })
}

/// **One copy as a table an axis** ([`copy_tables`]): the dispatch writes a box of its result, and
/// the element at box coordinate `c` is the source element at `tables[0][c[0]] + tables[1][c[1]] +
/// ...`, an offset counted in elements of the source's row-major order. A copy moves elements and
/// computes nothing, so any two maps that name the same source offset for every element write the
/// same bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopyMap {
    /// Per axis of the box, the source offset each coordinate adds; a table's length is the box's
    /// extent on that axis.
    pub tables: Vec<Vec<u64>>,
    /// Where the box starts in the value written, per axis: zeros where the copy writes its whole
    /// result, a Concat part's place on the Concat's axis.
    pub origin: Vec<u64>,
}

impl CopyMap {
    /// The box's extents.
    #[must_use]
    pub fn extents(&self) -> Vec<u64> {
        self.tables.iter().map(|table| table.len() as u64).collect()
    }

    /// The source offset of the element at box coordinate `at` (`None` off the box).
    #[must_use]
    pub fn offset(&self, at: &[u64]) -> Option<u64> {
        if at.len() != self.tables.len() {
            return None;
        }
        self.tables
            .iter()
            .zip(at)
            .try_fold(0_u64, |sum, (table, c)| {
                sum.checked_add(*table.get(usize::try_from(*c).ok()?)?)
            })
    }

    /// Whether the map writes its whole result, from its first element.
    fn whole(&self) -> bool {
        self.origin.iter().all(|at| *at == 0)
    }
}

/// The row-major element strides of `dims`.
fn row_strides(dims: &[u64]) -> Option<Vec<u64>> {
    let mut strides = vec![1_u64; dims.len()];
    for axis in (0..dims.len().saturating_sub(1)).rev() {
        let next = strides.get(axis + 1)?.checked_mul(*dims.get(axis + 1)?)?;
        *strides.get_mut(axis)? = next;
    }
    Some(strides)
}

/// An axis as a node states it, resolved against `rank` (a negative axis counts from the end).
fn axis_of(axis: i64, rank: usize) -> Option<usize> {
    let rank = i64::try_from(rank).ok()?;
    if axis < -rank || axis >= rank {
        return None;
    }
    usize::try_from(if axis < 0 { axis + rank } else { axis }).ok()
}

/// **The tables of one copy** over static dimensions: a Slice (constant selections applied in
/// order, the specification's wraps and clamps, any nonzero step), a Transpose, an Expand (right
/// aligned, an extent of one repeats), a Tile, or part `part` of a Concat. `operands` are the
/// dimensions of the node's operands (one for every copy but a Concat), `result` its result's.
/// The map's offsets count elements of the source: the operand for a Slice, a Transpose, an Expand
/// or a Tile, operand `part` for a Concat part, whose box is that operand's place in the result.
/// `None` for any other operation, a part of anything but a Concat, or dimensions the operation
/// does not give.
#[must_use]
pub fn copy_tables(
    op: &GraphOp,
    operands: &[Vec<u64>],
    result: &[u64],
    part: Option<usize>,
) -> Option<CopyMap> {
    let whole = |tables: Vec<Vec<u64>>| -> Option<CopyMap> {
        (tables
            .iter()
            .map(|table| table.len() as u64)
            .eq(result.iter().copied()))
        .then(|| CopyMap {
            origin: vec![0; tables.len()],
            tables,
        })
    };
    let axis_table = |extent: u64, at: &dyn Fn(u64) -> Option<u64>| -> Option<Vec<u64>> {
        (0..extent).map(at).collect()
    };
    match (op, part) {
        (GraphOp::Concat { axis }, Some(part)) => {
            let operand = operands.get(part)?;
            let axis = axis_of(*axis, result.len())?;
            let mut along = 0_u64;
            let mut at = 0_u64;
            for (index, dims) in operands.iter().enumerate() {
                let agrees = dims.len() == result.len()
                    && dims
                        .iter()
                        .zip(result)
                        .enumerate()
                        .all(|(each, (own, whole))| each == axis || own == whole);
                if !agrees {
                    return None;
                }
                if index == part {
                    at = along;
                }
                along = along.checked_add(*dims.get(axis)?)?;
            }
            if along != *result.get(axis)? {
                return None;
            }
            let strides = row_strides(operand)?;
            let tables = operand
                .iter()
                .zip(&strides)
                .map(|(extent, stride)| axis_table(*extent, &|i| i.checked_mul(*stride)))
                .collect::<Option<Vec<_>>>()?;
            let mut origin = vec![0; result.len()];
            *origin.get_mut(axis)? = at;
            Some(CopyMap { tables, origin })
        }
        (_, Some(_)) => None,
        (op, None) => {
            let [source] = operands else { return None };
            let strides = row_strides(source)?;
            match op {
                GraphOp::Slice {
                    starts,
                    ends,
                    axes,
                    steps,
                } => {
                    if [starts.len(), ends.len(), steps.len()] != [axes.len(); 3] {
                        return None;
                    }
                    // each axis as `first + i * step` of the source, a later selection cutting what the earlier left
                    let mut first = vec![0_i128; source.len()];
                    let mut step = vec![1_i128; source.len()];
                    let mut extents = source.to_vec();
                    for (((axis, start), end), by) in axes.iter().zip(starts).zip(ends).zip(steps) {
                        let axis = axis_of(*axis, source.len())?;
                        if *by == 0 {
                            return None;
                        }
                        let extent = i64::try_from(*extents.get(axis)?).ok()?;
                        let length = slice_extent(extent, *start, *end, *by);
                        if length == 0 {
                            return None;
                        }
                        let wrapped = if *start < 0 {
                            start.saturating_add(extent)
                        } else {
                            *start
                        };
                        let at = if *by > 0 {
                            wrapped.clamp(0, extent)
                        } else {
                            wrapped.clamp(0, extent - 1)
                        };
                        let had = *step.get(axis)?;
                        *first.get_mut(axis)? += i128::from(at) * had;
                        *step.get_mut(axis)? = had * i128::from(*by);
                        *extents.get_mut(axis)? = length;
                    }
                    let tables = (0..source.len())
                        .map(|axis| {
                            let (first, step, stride) =
                                (*first.get(axis)?, *step.get(axis)?, *strides.get(axis)?);
                            axis_table(*extents.get(axis)?, &|i| {
                                let element = first + i128::from(i) * step;
                                u64::try_from(element).ok()?.checked_mul(stride)
                            })
                        })
                        .collect::<Option<Vec<_>>>()?;
                    whole(tables)
                }
                GraphOp::Transpose { perm } => {
                    let mut seen = vec![false; source.len()];
                    if perm.len() != source.len()
                        || perm.iter().any(|axis| {
                            seen.get_mut(*axis)
                                .is_none_or(|seen| std::mem::replace(seen, true))
                        })
                    {
                        return None;
                    }
                    let tables = perm
                        .iter()
                        .map(|axis| {
                            let stride = *strides.get(*axis)?;
                            axis_table(*source.get(*axis)?, &|i| i.checked_mul(stride))
                        })
                        .collect::<Option<Vec<_>>>()?;
                    whole(tables)
                }
                GraphOp::Expand { .. } => {
                    let lead = result.len().checked_sub(source.len())?;
                    let tables = result
                        .iter()
                        .enumerate()
                        .map(|(axis, extent)| {
                            let own = axis
                                .checked_sub(lead)
                                .map(|own| Some((*source.get(own)?, *strides.get(own)?)));
                            match own {
                                None => Some(vec![0; usize::try_from(*extent).ok()?]),
                                Some(Some((from, stride))) if from == *extent => {
                                    axis_table(*extent, &|i| i.checked_mul(stride))
                                }
                                Some(Some((1, _))) => Some(vec![0; usize::try_from(*extent).ok()?]),
                                Some(_) => None,
                            }
                        })
                        .collect::<Option<Vec<_>>>()?;
                    whole(tables)
                }
                GraphOp::Tile { .. } => {
                    if result.len() != source.len() {
                        return None;
                    }
                    let tables = result
                        .iter()
                        .zip(source)
                        .zip(&strides)
                        .map(|((extent, own), stride)| {
                            if *own == 0 || extent % own != 0 {
                                return None;
                            }
                            axis_table(*extent, &|i| (i % own).checked_mul(*stride))
                        })
                        .collect::<Option<Vec<_>>>()?;
                    whole(tables)
                }
                _ => None,
            }
        }
    }
}

/// **Two copies as one**: `second` reads `middle` (the value `first` writes whole, of dimensions
/// `middle`, read by `second` through any view of the same bytes), and the answer reads `first`'s
/// source, writing `second`'s box. Each offset `second` names is cut into the middle's coordinates;
/// where every middle axis is reached by one axis of `second` at most, the coordinates of a sum are
/// the coordinates of its terms and the composed offset of each axis is `first`'s offsets of the
/// middle axes it reaches. `None` where two axes of `second` reach one middle axis (a composed
/// offset could carry across an axis, or `first`'s table there is no sum of terms), an offset past
/// the middle, `first` not writing the whole middle, or a box of no axis.
#[must_use]
pub fn compose_copy_tables(second: &CopyMap, middle: &[u64], first: &CopyMap) -> Option<CopyMap> {
    if !first.whole() || first.extents() != middle || second.tables.is_empty() {
        return None;
    }
    let strides = row_strides(middle)?;
    let count = product(middle)?;
    let coordinates = |offset: u64| -> Option<Vec<u64>> {
        (offset < count).then(|| {
            strides
                .iter()
                .zip(middle)
                .map(|(stride, extent)| (offset / stride) % extent)
                .collect()
        })
    };
    // the one axis of `second` that reaches each middle axis
    let mut reached_by: Vec<Option<usize>> = vec![None; middle.len()];
    for (axis, table) in second.tables.iter().enumerate() {
        for offset in table {
            for (at, coordinate) in coordinates(*offset)?.into_iter().enumerate() {
                if coordinate == 0 {
                    continue;
                }
                match reached_by.get(at)? {
                    Some(other) if *other != axis => return None,
                    _ => *reached_by.get_mut(at)? = Some(axis),
                }
            }
        }
    }
    let unreached = reached_by
        .iter()
        .zip(&first.tables)
        .filter(|(by, _)| by.is_none())
        .try_fold(0_u64, |sum, (_, table)| sum.checked_add(*table.first()?))?;
    let tables = second
        .tables
        .iter()
        .enumerate()
        .map(|(axis, table)| {
            table
                .iter()
                .map(|offset| {
                    let own = coordinates(*offset)?
                        .iter()
                        .zip(&reached_by)
                        .zip(&first.tables)
                        .filter(|((_, by), _)| **by == Some(axis))
                        .try_fold(0_u64, |sum, ((coordinate, _), table)| {
                            sum.checked_add(*table.get(usize::try_from(*coordinate).ok()?)?)
                        })?;
                    if axis == 0 {
                        own.checked_add(unreached)
                    } else {
                        Some(own)
                    }
                })
                .collect::<Option<Vec<u64>>>()
        })
        .collect::<Option<Vec<_>>>()?;
    Some(CopyMap {
        tables,
        origin: second.origin.clone(),
    })
}

/// **The parts of one Concat as one copy**: each part's map reads one source and writes its box of
/// `result` along `axis`; where the parts' tables differ only by a constant on every other axis,
/// the whole Concat is one map that reads the parts' source, the constants moved to `axis`'s table.
/// `None` where the boxes do not tile the result along `axis` in order or the tables differ.
fn join_parts(parts: &[CopyMap], axis: usize, result: &[u64]) -> Option<CopyMap> {
    let mut along = 0_u64;
    let mut joined: Vec<Vec<i128>> = Vec::new();
    for part in parts {
        let extents = part.extents();
        let fits = extents.len() == result.len()
            && part.origin.len() == result.len()
            && (0..result.len()).all(|each| {
                each == axis
                    || (extents.get(each) == result.get(each) && part.origin.get(each) == Some(&0))
            })
            && part.origin.get(axis) == Some(&along);
        if !fits {
            return None;
        }
        along = along.checked_add(*extents.get(axis)?)?;
        let base: Vec<i128> = part
            .tables
            .iter()
            .map(|table| table.first().map(|first| i128::from(*first)))
            .collect::<Option<_>>()?;
        let constant: i128 = base.iter().sum();
        let normal: Vec<Vec<i128>> = part
            .tables
            .iter()
            .zip(&base)
            .enumerate()
            .map(|(each, (table, base))| {
                table
                    .iter()
                    .map(|entry| {
                        i128::from(*entry) - base + if each == axis { constant } else { 0 }
                    })
                    .collect()
            })
            .collect();
        if joined.is_empty() {
            joined = normal;
            continue;
        }
        for (each, table) in normal.into_iter().enumerate() {
            if each == axis {
                joined.get_mut(axis)?.extend(table);
            } else if *joined.get(each)? != table {
                return None;
            }
        }
    }
    if along != *result.get(axis)? {
        return None;
    }
    let tables = joined
        .into_iter()
        .map(|table| {
            table
                .into_iter()
                .map(|entry| u64::try_from(entry).ok())
                .collect()
        })
        .collect::<Option<Vec<Vec<u64>>>>()?;
    Some(CopyMap {
        origin: vec![0; tables.len()],
        tables,
    })
}

/// One copy of a list composed onto the source of the copies before it ([`compose_copies`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposedCopy {
    /// The dispatch that runs it: the last copy's own, or a Concat's last part where the whole
    /// Concat is one copy.
    pub at: usize,
    /// The value it reads, at its own place (a view reads its owner's bytes).
    pub source: u32,
    /// The value it writes whole.
    pub result: u32,
    /// Per axis of `result`, the offset in `source`'s elements each coordinate adds
    /// ([`CopyMap::tables`]).
    pub tables: Vec<Vec<u64>>,
}

/// What [`compose_copies`] decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopyComposition {
    /// The dispatches that run a composed copy, by `at`, ascending: each reads its `source` alone
    /// and writes its `result`.
    pub copies: Vec<ComposedCopy>,
    /// The dispatches that go, ascending: the copies whose results no dispatch reads any more, and
    /// the parts of a Concat that is one copy but the one that runs it.
    pub gone: Vec<usize>,
    /// The plan of the list without `gone`, each composed copy reading its source.
    pub arena: ArenaPlan,
}

/// A copy of the working list of [`compose_copies`]: one source, a map over its whole result.
#[derive(Clone, Debug)]
struct CopyUnit {
    source: u32,
    result: u32,
    map: CopyMap,
}

/// One rewrite of [`compose_copies`], made over the list the rewrites before it left.
#[derive(Clone, Debug)]
struct CopySite {
    gone: Vec<usize>,
    stays: Vec<(usize, CopyUnit)>,
    /// The earlier sites whose copies it reads: it is made only where they are.
    after: Vec<usize>,
}

/// **Which copies read the source of the copy before them.** A copy moves elements: where a copy writes a value whose only readers are
/// copies, each reader can read the first copy's source through the two copies' tables composed
/// ([`compose_copy_tables`]) and the first copy goes. A Concat whose every part reads a value such
/// a copy wrote from one source is one copy of that source ([`join_parts`]): its last part runs it
/// and the other parts and the copies before them go. The rule runs again over what it made, so a
/// chain of copies is one copy.
///
/// The copies are a dispatch that runs a Slice, a Transpose, an Expand or a Tile whole, and the
/// parts of a Concat a backend names ([`NodeStep::part`]), over static dimensions. A site is made
/// where:
///
/// - the middle value is its own bytes, an arena value, on no output port, written by the first
///   copy alone and read (through every view) by copies alone: dispatches the rule reads as copies
///   whose tables compose, or the parts of one Concat whose every part composes onto one source;
/// - no dispatch between the first copy and a reader writes the source;
/// - the source, the middle and the result are stored at one width (the ADR-0045 amendment of
///   2026-12-02, stored width): a copy between two widths rounds, and reading the source would skip
///   that;
/// - it runs fewer dispatches than it takes out (a placed copy, [`PlacedCopy::Window`] or
///   [`PlacedCopy::Part`], counts as none: a reader that was one becomes a dispatch);
/// - the backend takes every copy it makes (`takes`, the composed copy over its result).
///
/// **The values are the list's.** Every element of a composed copy is the source element the
/// chain of copies moved there, and no copy computes, so the result's bits are the list's.
///
/// **The plan.** The list without the gone dispatches, each composed copy reading its source alone,
/// is planned as stated ([`plan_stated_steps`]); sites are kept where the plan stays within
/// `before`, through `rewrites_within`, a site made over another only with it. With no site the
/// plan is `before`.
///
/// # Errors
/// [`GraphRefusal::PlanCap`] and [`GraphRefusal::StoredWidth`] as [`plan_stated_steps`].
pub fn compose_copies<F>(
    program: &GraphProgram,
    before: &ArenaPlan,
    views: &BTreeMap<u32, u32>,
    steps: &[NodeStep],
    takes: F,
) -> Result<CopyComposition, GraphRefusal>
where
    F: Fn(&ComposedCopy) -> bool,
{
    let widths = StoredWidths::of(program, before, views, steps.iter().map(|step| &step.step))?;
    let dims_of = |value: u32| static_dims(program, value);
    let dtype_of = |value: u32| program.dtypes.get(value as usize).copied();
    // the copies of the list as stated: one source, its node run whole
    let mut units: BTreeMap<usize, CopyUnit> = BTreeMap::new();
    for (index, step) in steps.iter().enumerate() {
        let Some(node) = step.node.and_then(|node| program.nodes.get(node)) else {
            continue;
        };
        let &[source] = node.operands.as_slice() else {
            continue;
        };
        let copy = matches!(
            node.op,
            GraphOp::Slice { .. }
                | GraphOp::Transpose { .. }
                | GraphOp::Expand { .. }
                | GraphOp::Tile { .. }
        );
        if !copy
            || step.part.is_some()
            || step.step.write != Some(node.result)
            || step.step.reads != node.operands
            || dtype_of(source) != dtype_of(node.result)
        {
            continue;
        }
        let (Some(from), Some(to)) = (dims_of(source), dims_of(node.result)) else {
            continue;
        };
        if let Some(map) = copy_tables(&node.op, &[from], &to, None) {
            units.insert(
                index,
                CopyUnit {
                    source,
                    result: node.result,
                    map,
                },
            );
        }
    }
    // the Concats whose parts the list names, each part once and in order: (node, its parts' dispatches)
    let mut concats: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, step) in steps.iter().enumerate() {
        if let (Some(node), Some(_)) = (step.node, step.part) {
            concats.entry(node).or_default().push(index);
        }
    }
    concats.retain(|node, parts| {
        let Some(concat) = program.nodes.get(*node) else {
            return false;
        };
        matches!(concat.op, GraphOp::Concat { .. })
            && parts.len() == concat.operands.len()
            && parts.iter().enumerate().all(|(part, at)| {
                steps.get(*at).is_some_and(|step| {
                    step.part == Some(part)
                        && step.step.write == Some(concat.result)
                        && concat
                            .operands
                            .get(part)
                            .is_some_and(|operand| step.step.reads.as_slice() == [*operand])
                })
            })
    });
    let mut list: Vec<Option<PlacedStep>> =
        steps.iter().map(|step| Some(step.step.clone())).collect();
    let mut sites: Vec<CopySite> = Vec::new();
    // the site that last made the copy at each dispatch
    let mut made_by: BTreeMap<usize, usize> = BTreeMap::new();
    let same_width = |values: &[u32]| {
        values.windows(2).all(|pair| match pair {
            [a, b] => widths.width(*a) == widths.width(*b) && dtype_of(*a) == dtype_of(*b),
            _ => false,
        })
    };
    // dispatches that ran before and run after (a placed copy runs none)
    let runs = |list: &[Option<PlacedStep>], at: usize| {
        list.get(at)
            .and_then(Option::as_ref)
            .is_some_and(|step| step.copy == PlacedCopy::None)
    };
    loop {
        let access = ListAccess::of(
            program,
            views,
            list.iter()
                .enumerate()
                .filter_map(|(index, step)| Some((index, step.as_ref()?))),
        );
        let producer = |middle: u32| -> Option<(usize, &CopyUnit)> {
            units
                .iter()
                .find(|(_, unit)| unit.result == middle)
                .map(|(at, unit)| (*at, unit))
        };
        // a Concat whose every part composes onto one source
        let joined = |node: usize, parts: &[usize]| -> Option<CopySite> {
            let concat = program.nodes.get(node)?;
            let GraphOp::Concat { axis } = concat.op else {
                return None;
            };
            let result = dims_of(concat.result)?;
            let axis = axis_of(axis, result.len())?;
            let operands: Vec<Vec<u64>> = concat
                .operands
                .iter()
                .map(|operand| dims_of(*operand))
                .collect::<Option<_>>()?;
            let &last = parts.last()?;
            let mut firsts = Vec::with_capacity(parts.len());
            let mut maps = Vec::with_capacity(parts.len());
            let mut source = None;
            for (part, at) in parts.iter().enumerate() {
                let middle = access.root(*concat.operands.get(part)?);
                let (first, unit) = producer(middle)?;
                if first >= *at
                    || !access.owned_by(middle, first, before)
                    || access.readers_of(middle) != [*at]
                    || !same_width(&[unit.source, middle, concat.result])
                    || source.is_some_and(|(_, root)| root != access.root(unit.source))
                {
                    return None;
                }
                source = Some((unit.source, access.root(unit.source)));
                let own = copy_tables(&concat.op, &operands, &result, Some(part))?;
                maps.push(compose_copy_tables(&own, &dims_of(middle)?, &unit.map)?);
                firsts.push(first);
            }
            let (source, _) = source?;
            let earliest = *firsts.iter().min()?;
            if access.written_between(source, earliest, last) {
                return None;
            }
            let map = join_parts(&maps, axis, &result)?;
            let ran = firsts
                .iter()
                .chain(parts)
                .filter(|at| runs(&list, **at))
                .count();
            let copy = ComposedCopy {
                at: last,
                source,
                result: concat.result,
                tables: map.tables.clone(),
            };
            if ran <= 1 || !takes(&copy) {
                return None;
            }
            let gone: Vec<usize> = firsts
                .iter()
                .chain(parts)
                .copied()
                .filter(|at| *at != last)
                .collect();
            let after = gone
                .iter()
                .filter_map(|at| made_by.get(at).copied())
                .collect();
            Some(CopySite {
                gone,
                stays: vec![(
                    last,
                    CopyUnit {
                        source,
                        result: concat.result,
                        map,
                    },
                )],
                after,
            })
        };
        // a copy whose every reader is a copy that composes onto its source
        let read_through = |first: usize, unit: &CopyUnit| -> Option<CopySite> {
            let middle = unit.result;
            if !access.owned_by(middle, first, before) {
                return None;
            }
            let readers = access.readers_of(middle);
            if readers.is_empty() {
                return None;
            }
            let middle_dims = dims_of(middle)?;
            let mut stays = Vec::with_capacity(readers.len());
            for at in readers {
                let reader = units.get(at)?;
                if *at <= first
                    || access.root(reader.source) != middle
                    || !same_width(&[unit.source, middle, reader.result])
                    || access.written_between(unit.source, first, *at)
                {
                    return None;
                }
                let map = compose_copy_tables(&reader.map, &middle_dims, &unit.map)?;
                let copy = ComposedCopy {
                    at: *at,
                    source: unit.source,
                    result: reader.result,
                    tables: map.tables.clone(),
                };
                if !takes(&copy) {
                    return None;
                }
                stays.push((
                    *at,
                    CopyUnit {
                        source: unit.source,
                        result: reader.result,
                        map,
                    },
                ));
            }
            let ran = std::iter::once(&first)
                .chain(readers)
                .filter(|at| runs(&list, **at))
                .count();
            if stays.len() >= ran {
                return None;
            }
            let after = std::iter::once(&first)
                .chain(readers)
                .filter_map(|at| made_by.get(at).copied())
                .collect();
            Some(CopySite {
                gone: vec![first],
                stays,
                after,
            })
        };
        // the first site in the list's order
        let found = (0..list.len()).find_map(|at| {
            if let Some((node, parts)) =
                concats.iter().find(|(_, parts)| parts.first() == Some(&at))
                && let Some(site) = joined(*node, parts)
            {
                return Some((Some(*node), site));
            }
            units
                .get(&at)
                .and_then(|unit| read_through(at, unit))
                .map(|site| (None, site))
        });
        let Some((concat, site)) = found else {
            break;
        };
        if let Some(node) = concat {
            concats.remove(&node);
        }
        let index = sites.len();
        for at in &site.gone {
            if let Some(slot) = list.get_mut(*at) {
                *slot = None;
            }
            units.remove(at);
            made_by.remove(at);
        }
        for (at, unit) in &site.stays {
            if let Some(Some(step)) = list.get_mut(*at) {
                step.reads = vec![unit.source];
                step.copy = PlacedCopy::None;
            }
            units.insert(*at, unit.clone());
            made_by.insert(*at, index);
        }
        sites.push(site);
    }
    // the sites made where every site each was made over is made too, in order
    let made = |chosen: &[bool]| -> Vec<bool> {
        let mut made: Vec<bool> = Vec::with_capacity(sites.len());
        for (index, site) in sites.iter().enumerate() {
            let now = chosen.get(index).copied().unwrap_or(false)
                && site
                    .after
                    .iter()
                    .all(|earlier| made.get(*earlier).copied().unwrap_or(false));
            made.push(now);
        }
        made
    };
    // the list with the made sites: the dispatches that go and the copies that stay, the later site's copy where two make one
    let outcome =
        |made: &[bool]| -> (std::collections::BTreeSet<usize>, BTreeMap<usize, CopyUnit>) {
            let mut gone = std::collections::BTreeSet::new();
            let mut stays: BTreeMap<usize, CopyUnit> = BTreeMap::new();
            for (site, _) in sites.iter().zip(made).filter(|(_, made)| **made) {
                for at in &site.gone {
                    gone.insert(*at);
                    stays.remove(at);
                }
                for (at, unit) in &site.stays {
                    stays.insert(*at, unit.clone());
                }
            }
            (gone, stays)
        };
    let stated = |chosen: &[bool]| -> Vec<PlacedStep> {
        let (gone, stays) = outcome(&made(chosen));
        steps
            .iter()
            .enumerate()
            .filter(|(index, _)| !gone.contains(index))
            .map(|(index, step)| {
                let mut step = step.step.clone();
                if let Some(unit) = stays.get(&index) {
                    step.reads = vec![unit.source];
                    step.copy = PlacedCopy::None;
                }
                step
            })
            .collect()
    };
    let root_of = |value: u32| {
        let mut owner = value;
        for _ in 0..=views.len() {
            match views.get(&owner) {
                Some(of) => owner = *of,
                None => break,
            }
        }
        owner
    };
    let held = |index: usize| -> u64 {
        sites
            .get(index)
            .and_then(|site| site.stays.first())
            .and_then(|(_, unit)| widths.bytes(root_of(unit.source)))
            .unwrap_or(0)
    };
    let (chosen, arena) = rewrites_within(&widths, before, views, sites.len(), &stated, &held)?;
    let (gone, stays) = outcome(&made(&chosen));
    Ok(CopyComposition {
        copies: stays
            .into_iter()
            .map(|(at, unit)| ComposedCopy {
                at,
                source: unit.source,
                result: unit.result,
                tables: unit.map.tables,
            })
            .collect(),
        gone: gone.into_iter().collect(),
        arena: arena.unwrap_or_else(|| before.clone()),
    })
}

/// **The rewrites of a list its plan has room for**: `count` rewrites, `stated` the list with the
/// chosen ones made. All of them where that list's plan is within `before` (by first fit; where
/// that is larger, with each value first tried at the place `before` gave it); else one by one,
/// from the one whose `held` bytes are fewest up, each kept only where the plan stays within
/// `before`. The plan is `None` with no rewrite kept.
fn rewrites_within(
    widths: &StoredWidths,
    before: &ArenaPlan,
    views: &BTreeMap<u32, u32>,
    count: usize,
    stated: &dyn Fn(&[bool]) -> Vec<PlacedStep>,
    held: &dyn Fn(usize) -> u64,
) -> Result<(Vec<bool>, Option<ArenaPlan>), GraphRefusal> {
    let inside = owners_of_views(views);
    let within = |chosen: &[bool]| -> Result<Option<ArenaPlan>, GraphRefusal> {
        let Some(inside) = &inside else {
            return Ok(None);
        };
        let list = stated(chosen);
        let kept: Vec<&PlacedStep> = list.iter().collect();
        for fit in [Fit::First, Fit::Before] {
            let plan = plan_owned(widths, before, inside, &kept, fit)?
                .filter(|plan| plan.arena_bytes_per_seat <= before.arena_bytes_per_seat);
            if plan.is_some() {
                return Ok(plan);
            }
        }
        Ok(None)
    };
    let mut chosen = vec![true; count];
    let mut arena = if count == 0 { None } else { within(&chosen)? };
    if arena.is_none() {
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by_key(|index| (held(*index), *index));
        chosen = vec![false; count];
        for index in order {
            if let Some(slot) = chosen.get_mut(index) {
                *slot = true;
            }
            match within(&chosen)? {
                Some(plan) => arena = Some(plan),
                None => {
                    if let Some(slot) = chosen.get_mut(index) {
                        *slot = false;
                    }
                }
            }
        }
    }
    Ok((chosen, arena))
}

/// The plan v1 rule over the values that own bytes (`inside`: each value that lives in another, its
/// owner and offset), for the dispatches `kept`, with the answer's own check ([`place_copies`]).
/// `fit` says where a value's bytes are looked for first; liveness, the refusals and the check are
/// the same either way.
fn plan_owned(
    widths: &StoredWidths,
    before: &ArenaPlan,
    inside: &BTreeMap<u32, (u32, u64)>,
    kept: &[&PlacedStep],
    fit: Fit,
) -> Result<Option<ArenaPlan>, GraphRefusal> {
    let in_arena = |value: u32| {
        matches!(
            before.locations.get(value as usize),
            Some(ValueLocation::Arena(_))
        )
    };
    let bytes = |value: u32| widths.bytes(value);
    let owner_of = |value: u32| inside.get(&value).map_or(value, |(owner, _)| *owner);
    // the last dispatch that reads or writes a value inside each owner
    let mut last: BTreeMap<u32, usize> = BTreeMap::new();
    for (index, step) in kept.iter().enumerate() {
        for value in step.reads.iter().chain(&step.write) {
            let owner = owner_of(*value);
            if in_arena(owner) {
                last.insert(owner, index);
            }
        }
    }
    let round = |length: u64| {
        length
            .checked_add(GRAPH_ARENA_ALIGN - 1)
            .map(|b| b / GRAPH_ARENA_ALIGN * GRAPH_ARENA_ALIGN)
    };
    let mut locations: Vec<ValueLocation> = before
        .locations
        .iter()
        .map(|location| match location {
            ValueLocation::Arena(_) => ValueLocation::Absorbed,
            other => *other,
        })
        .collect();
    // live slots: (offset, end, owner)
    let mut live: Vec<(u64, u64, u32)> = Vec::new();
    let mut placed_at: BTreeMap<u32, u64> = BTreeMap::new();
    let mut peak = 0_u64;
    let mut counted = 0_u64;
    for (index, step) in kept.iter().enumerate() {
        counted = counted.saturating_add(1);
        let owner = step.write.map(owner_of).filter(|owner| in_arena(*owner));
        if let Some(owner) = owner
            && !live.iter().any(|(_, _, held)| *held == owner)
        {
            if placed_at.contains_key(&owner) {
                // written again after its last use: the bytes are no longer its own
                return Ok(None);
            }
            let size = bytes(owner).and_then(round).ok_or(GraphRefusal::PlanCap)?;
            counted = counted.saturating_add(1 + live.len() as u64);
            live.sort_unstable();
            // the place it had, where nothing live (its dispatch's reads among them) holds a byte of it
            let had = match (fit, before.locations.get(owner as usize)) {
                (Fit::Before, Some(ValueLocation::Arena(at))) => {
                    at.checked_add(size).and_then(|end| {
                        live.iter()
                            .all(|(from, to, _)| *to <= *at || end <= *from)
                            .then_some(*at)
                    })
                }
                _ => None,
            };
            let offset = had.unwrap_or_else(|| {
                let mut offset = 0_u64;
                for (start, end, _) in &live {
                    if offset.checked_add(size).is_some_and(|e| e <= *start) {
                        break;
                    }
                    offset = offset.max(*end);
                }
                offset
            });
            let end = offset.checked_add(size).ok_or(GraphRefusal::PlanCap)?;
            live.push((offset, end, owner));
            placed_at.insert(owner, offset);
            peak = peak.max(end);
        }
        // a value read before any dispatch wrote its bytes has no place
        if step
            .reads
            .iter()
            .map(|value| owner_of(*value))
            .any(|owner| in_arena(owner) && !placed_at.contains_key(&owner))
        {
            return Ok(None);
        }
        live.retain(|(_, _, held)| last.get(held) != Some(&index));
        if counted > GRAPH_PLAN_CAP {
            return Err(GraphRefusal::PlanCap);
        }
    }
    for (owner, offset) in &placed_at {
        if let Some(slot) = locations.get_mut(*owner as usize) {
            *slot = ValueLocation::Arena(*offset);
        }
    }
    for (value, (owner, offset)) in inside {
        let place = match locations.get(*owner as usize) {
            Some(ValueLocation::Arena(at)) => match at.checked_add(*offset) {
                Some(at) => ValueLocation::Arena(at),
                None => return Err(GraphRefusal::PlanCap),
            },
            Some(other) if *offset == 0 => *other,
            // inside a value no dispatch that stays reads or writes
            Some(ValueLocation::Absorbed) => ValueLocation::Absorbed,
            _ => return Ok(None),
        };
        if let Some(slot) = locations.get_mut(*value as usize) {
            *slot = place;
        }
    }
    // the answer's own check: no dispatch writes a byte it reads. A part that stays writes its own
    // run of the result and reads its operand's bytes alone (the others give it their extents).
    let span = |value: u32| match locations.get(value as usize) {
        Some(ValueLocation::Arena(at)) => Some((*at, at.checked_add(bytes(value)?)?)),
        _ => None,
    };
    for step in kept.iter().copied() {
        let Some(write) = step.write else { continue };
        let Some((start, end)) = span(write) else {
            if in_arena(write) {
                return Ok(None);
            }
            continue;
        };
        let (start, end, reads): (u64, u64, &[u32]) = match &step.copy {
            PlacedCopy::Part { operand, at } => {
                // the run the converting dispatch writes: the operand's elements at the result's width
                let length = bytes(*operand).and_then(|stored| {
                    (stored / widths.width(*operand)?).checked_mul(widths.width(write)?)
                });
                let (Some(length), Some(at)) = (length, widths.offset(write, *at)) else {
                    return Ok(None);
                };
                let from = start.saturating_add(at);
                (
                    from,
                    from.saturating_add(length).min(end),
                    std::slice::from_ref(operand),
                )
            }
            _ => (start, end, &step.reads),
        };
        if reads.iter().any(|read| {
            *read != write && span(*read).is_some_and(|(from, to)| from < end && start < to)
        }) {
            return Ok(None);
        }
    }
    Ok(Some(ArenaPlan {
        arena_bytes_per_seat: peak.max(GRAPH_ARENA_ALIGN),
        steps: counted,
        locations,
        copies: before.copies.clone(),
    }))
}

/// A value's dimensions where every one is static (whatever the symbols bind), else `None`.
fn static_dims(program: &GraphProgram, value: u32) -> Option<Vec<u64>> {
    let dims = program.dims.get(usize::try_from(value).ok()?)?;
    dims.iter()
        .all(|dim| matches!(dim, Dim::Static(_)))
        .then(|| program.max_dims(value))
        .flatten()
}

/// **The run of its source's bytes a Slice takes**, as its byte offset in `source`: what a backend
/// states as a [`PlacedCopy::Window`]. `selection` is the dispatch's `(axis, start, end, step)` list
/// in order (a later entry cuts what the earlier ones left, so a backend that merged two Slices
/// states both). A run where every step is one, at most one axis is cut, every axis before it has
/// extent one and every axis after it is whole, all over static dimensions, and the selection gives
/// `result`'s dimensions; `None` otherwise (the Slice stays a copy). The clamps are the
/// specification's ([`slice_extent`]). Tensors are row-major on every backend, so this is the
/// planner's to say, not a backend's. The offset is counted at the source's dtype width;
/// [`place_copies`] counts it at the width the source is stored in, and places the window only where
/// the result shares that width.
#[must_use]
pub fn slice_run(
    program: &GraphProgram,
    source: u32,
    result: u32,
    selection: &[(i64, i64, i64, i64)],
) -> Option<u64> {
    let dims = static_dims(program, source)?;
    let rank = i64::try_from(dims.len()).ok()?;
    let mut extents = dims.clone();
    let mut first = 0_u64;
    for &(axis, start, end, step) in selection {
        let axis = usize::try_from(if axis < 0 { axis + rank } else { axis }).ok()?;
        if step != 1 {
            return None;
        }
        let extent = i64::try_from(*extents.get(axis)?).ok()?;
        let length = slice_extent(extent, start, end, 1);
        if length == 0 {
            return None;
        }
        let wrapped = if start < 0 {
            start.saturating_add(extent)
        } else {
            start
        };
        let at = u64::try_from(wrapped.clamp(0, extent)).ok()?;
        let stride: u64 = dims.get(axis + 1..)?.iter().product();
        first = at.checked_mul(stride)?.checked_add(first)?;
        *extents.get_mut(axis)? = length;
    }
    if Some(&extents) != static_dims(program, result).as_ref() {
        return None;
    }
    let mut cut = dims
        .iter()
        .zip(&extents)
        .enumerate()
        .filter(|(_, (whole, kept))| whole != kept)
        .map(|(axis, _)| axis);
    if let Some(axis) = cut.next()
        && (cut.next().is_some() || dims.get(..axis)?.iter().any(|extent| *extent != 1))
    {
        return None;
    }
    let count: u64 = dims.iter().product();
    let width = program
        .bytes_with(source, &program.symbol_bounds)?
        .checked_div(count)?;
    first.checked_mul(width)
}

/// **The run of the result's bytes operand `operand` of a Concat lands on**, as its byte offset in
/// `result`: what a backend states as a [`PlacedCopy::Part`]. A run where the result's axes before
/// the Concat's all have extent one, over static dimensions of the result, the operand and every
/// operand before it; `None` otherwise (the part stays a copy). The offset is counted at the
/// result's dtype width; [`place_copies`] counts it at the width the result is stored in, and places
/// the part only where the operand shares that width.
#[must_use]
pub fn concat_part_run(
    program: &GraphProgram,
    result: u32,
    axis: i64,
    operands: &[u32],
    operand: usize,
) -> Option<u64> {
    let out = static_dims(program, result)?;
    let rank = i64::try_from(out.len()).ok()?;
    let axis = usize::try_from(if axis < 0 { axis + rank } else { axis }).ok()?;
    if out.get(..axis)?.iter().any(|extent| *extent != 1) {
        return None;
    }
    let mut at = 0_u64;
    for earlier in operands.get(..operand)? {
        static_dims(program, *earlier)?;
        at = at.checked_add(program.bytes_with(*earlier, &program.symbol_bounds)?)?;
    }
    static_dims(program, *operands.get(operand)?)?;
    Some(at)
}

/// The memory a dispatch addresses: the input staging, the weights span (read only), the seat's
/// arena, or the output staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Space {
    Input,
    Weights,
    Arena,
    Output,
}

/// A half-open byte range `[start, end)` in one space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteRange {
    pub space: Space,
    pub start: u64,
    pub end: u64,
}

impl ByteRange {
    /// Whether two non-empty ranges of one space share a byte.
    #[must_use]
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.space as u8 == other.space as u8
            && self.start < self.end
            && other.start < other.end
            && self.start < other.end
            && other.start < self.end
    }
}

/// What one dispatch reads and writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchAccess {
    pub reads: Vec<ByteRange>,
    pub writes: Vec<ByteRange>,
}

/// **The staging layout of a seat** (packet §4, §8): the request inputs packed in port order, the
/// weights packed in order (the span's own alignment does not matter to ordering, it is read
/// only) and the output ports packed in port order, each at its bytes at the max bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagingLayout {
    /// Per request input, its offset in the input staging.
    pub inputs: Vec<u64>,
    /// Per weight, its offset in the weights span as packed here.
    pub weights: Vec<u64>,
    /// Per output port, its offset in the output staging.
    pub outputs: Vec<u64>,
    pub input_bytes: u64,
    pub weight_bytes: u64,
    pub output_bytes: u64,
}

impl StagingLayout {
    /// The layout of `program`, or `None` when a size overflows or a value has no width.
    #[must_use]
    pub fn of(program: &GraphProgram) -> Option<Self> {
        let size = |value: u32| program.bytes_with(value, &program.symbol_bounds);
        let packed = |values: &mut dyn Iterator<Item = u32>| -> Option<(Vec<u64>, u64)> {
            let mut offsets = Vec::new();
            let mut at = 0_u64;
            for value in values {
                offsets.push(at);
                at = at.checked_add(size(value)?)?;
            }
            Some((offsets, at))
        };
        let (inputs, input_bytes) = packed(&mut (0..program.input_count))?;
        let first = program.input_count.checked_add(program.weight_count)?;
        let (weights, weight_bytes) = packed(&mut (program.input_count..first))?;
        let (outputs, output_bytes) = packed(&mut program.outputs.iter().copied())?;
        Some(Self {
            inputs,
            weights,
            outputs,
            input_bytes,
            weight_bytes,
            output_bytes,
        })
    }
}

/// **What every dispatch of a fused program reads and writes**, as byte ranges in the staging
/// layout and the program's own arena plan ([`FusedProgram::arena`]). `None` when a value has no
/// location or a size overflows.
#[must_use]
pub fn dispatch_access(
    program: &GraphProgram,
    layout: &StagingLayout,
    fused: &FusedProgram,
) -> Option<Vec<DispatchAccess>> {
    let range = |value: u32| -> Option<ByteRange> {
        let size = program.bytes_with(value, &program.symbol_bounds)?;
        let (space, start) = match *fused.arena.locations.get(usize::try_from(value).ok()?)? {
            ValueLocation::Input(k) => (Space::Input, *layout.inputs.get(k)?),
            ValueLocation::Weight(k) => (Space::Weights, *layout.weights.get(k)?),
            ValueLocation::Output(p) => (Space::Output, *layout.outputs.get(p)?),
            ValueLocation::Arena(offset) => (Space::Arena, offset),
            ValueLocation::Unused | ValueLocation::Absorbed => return None,
        };
        Some(ByteRange {
            space,
            start,
            end: start.checked_add(size)?,
        })
    };
    fused
        .steps
        .iter()
        .map(|step| match step {
            FusedStep::Node { reads, write, .. } => Some(DispatchAccess {
                reads: reads.iter().map(|v| range(*v)).collect::<Option<_>>()?,
                writes: vec![range(*write)?],
            }),
            FusedStep::PortCopy { port, value } => {
                let start = *layout.outputs.get(*port)?;
                let size = program.bytes_with(*value, &program.symbol_bounds)?;
                Some(DispatchAccess {
                    reads: vec![range(*value)?],
                    writes: vec![ByteRange {
                        space: Space::Output,
                        start,
                        end: start.checked_add(size)?,
                    }],
                })
            }
        })
        .collect()
}

/// A hazard between an earlier dispatch and a later one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hazard {
    /// The earlier one writes what the later one reads.
    Raw,
    /// The earlier one reads what the later one writes (a reused arena slot).
    War,
    /// Both write the same bytes.
    Waw,
}

/// A dispatch that carries the barrier bit, with every earlier dispatch since the last barrier it
/// conflicts with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Barrier {
    pub dispatch: usize,
    pub after: Vec<(usize, Hazard)>,
}

/// **The ordering of a dispatch list: RAW, WAR and WAW over byte ranges** (packet §3.1, decision
/// S6-6, control C31). Greedy in program order: dispatch `k` carries the barrier bit (it waits for
/// every earlier dispatch to complete) when any dispatch issued since the last barrier — that
/// barrier's own dispatch included — writes what `k` reads, reads what `k` writes, or writes what
/// `k` writes. Pure and device-free; Metal's serial encoder needs no list, and runs it in its tests
/// so both backends share one ordering contract.
#[must_use]
pub fn dispatch_order(dispatches: &[DispatchAccess]) -> Vec<Barrier> {
    let meets =
        |a: &[ByteRange], b: &[ByteRange]| a.iter().any(|x| b.iter().any(|y| x.overlaps(y)));
    let mut open: Vec<usize> = Vec::new();
    let mut barriers = Vec::new();
    for (k, access) in dispatches.iter().enumerate() {
        let mut after = Vec::new();
        for j in &open {
            let Some(earlier) = dispatches.get(*j) else {
                continue;
            };
            if meets(&earlier.writes, &access.reads) {
                after.push((*j, Hazard::Raw));
            }
            if meets(&earlier.reads, &access.writes) {
                after.push((*j, Hazard::War));
            }
            if meets(&earlier.writes, &access.writes) {
                after.push((*j, Hazard::Waw));
            }
        }
        if after.is_empty() {
            open.push(k);
        } else {
            barriers.push(Barrier { dispatch: k, after });
            open.clear();
            open.push(k);
        }
    }
    barriers
}

/// Bytes of one dispatch's kernel arguments on AMD (`KERNARG_BLOCK`, packet §4).
pub const GRAPH_KERNARG_BYTES: u64 = 192;
/// The host page AMD's pinned staging is charged in (packet §8 table: 4 KiB pages).
pub const GRAPH_HOST_STAGING_PAGE: u64 = 4096;

/// **A two-tier device's pinned host staging for one graph load** (packet §8 rule 3, control C35):
/// `seats × (page(Σ input bytes at max) + page(Σ output bytes at max) + page(dispatches × 192))`,
/// with 4 KiB pages: every seat has its own kernel arguments, so the requests of one call run at
/// once on the load's seats (the ADR-0045 note of 2026-11-30; one block a load before it, which is
/// the same figure at one seat). The host computes it from the load's ports and charges it to its
/// graph account's host side; the backend allocates exactly this figure by this same function.
/// YuNet at one seat with 71 dispatches: 5,472,256 bytes. `None` on overflow.
#[must_use]
pub fn host_staging_bytes(layout: &StagingLayout, dispatches: usize, seats: u32) -> Option<u64> {
    let page = |bytes: u64| {
        bytes
            .checked_add(GRAPH_HOST_STAGING_PAGE - 1)
            .map(|b| b / GRAPH_HOST_STAGING_PAGE * GRAPH_HOST_STAGING_PAGE)
    };
    let per_seat = page(layout.input_bytes)?.checked_add(page(layout.output_bytes)?)?;
    let kernargs = page(
        u64::try_from(dispatches)
            .ok()?
            .checked_mul(GRAPH_KERNARG_BYTES)?,
    )?;
    per_seat
        .checked_add(kernargs)?
        .checked_mul(u64::from(seats))
}

/// **The two-tier staging figure of an admitted program**, end to end: the dispatch list of the
/// variant the backend runs (`fused` true for F1–F3, false for the unfused list of control C32),
/// its layout and [`host_staging_bytes`]. The kernarg page counts that variant's dispatches, so a
/// backend running unfused is charged for its own dispatch count. `None` when the plan refuses or
/// a size overflows.
#[must_use]
pub fn program_host_staging_bytes(program: &GraphProgram, seats: u32, fused: bool) -> Option<u64> {
    let dispatches = fuse(program, fused)
        .ok()?
        .steps
        .iter()
        .try_fold(0_usize, |total, step| {
            total.checked_add(step_dispatches(program, step)?)
        })?;
    host_staging_bytes(&StagingLayout::of(program)?, dispatches, seats)
}

/// **The AMD dispatches one step of a fused program takes** (profile version 2): a Concat is one
/// scatter copy an operand, every other step one dispatch. The kernel-argument page and the
/// geometry slots count them, so a version 1 program's figures are unchanged. `None` for a step
/// the program does not have.
#[must_use]
pub fn step_dispatches(program: &GraphProgram, step: &FusedStep) -> Option<usize> {
    match step {
        FusedStep::PortCopy { .. } => Some(1),
        FusedStep::Node { node, .. } => {
            let node = program.nodes.get(*node)?;
            Some(match node.op {
                GraphOp::Concat { .. } => node.operands.len(),
                _ => 1,
            })
        }
    }
}

/// Bytes of one axis record of a gather dispatch's geometry block on AMD (S6-AMD-1's
/// `GRAPH_AXIS_RECORD_BYTES`; the gather programs read eight words an axis).
pub const GRAPH_GEOMETRY_RECORD_BYTES: u64 = 32;
/// The most axes a gather geometry carries (the gather programs' rank bound).
pub const GRAPH_GEOMETRY_MAX_AXES: u64 = 8;
/// Bytes of one Resize index-map entry in a geometry block.
pub const GRAPH_GEOMETRY_ENTRY_BYTES: u64 = 4;
/// The alignment of each dispatch's slot in a load's geometry buffer.
pub const GRAPH_GEOMETRY_SLOT_ALIGN: u64 = 64;

/// Table entries a linear Resize carries per result coordinate of a plane axis: the two taps and their two weights.
pub const RESIZE_LINEAR_ENTRIES: u64 = 4;

/// One result coordinate of a linear Resize on one plane axis: the two input coordinates it reads and their weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearTap {
    /// The lower input coordinate.
    pub first: u64,
    /// The upper one, or `first` again where the coordinate lies on an element (an end of the axis included).
    pub second: u64,
    /// The weight of `first`, as the binary32 every backend multiplies by.
    pub first_weight: f32,
    /// The weight of `second`.
    pub second_weight: f32,
}

/// **The taps of a linear Resize on one axis** (ADR-0045 amendment of 2026-12-01, the linear Resize): the one definition
/// every backend reads, computed on the host. For result coordinate `i` of an axis of `extent` input elements under
/// `scale` (the node's binary32, read as binary64):
///
/// - `c = (i + 0.5) / scale - 0.5` in binary64 (`half_pixel`), held to `[0, extent - 1]`;
/// - `first = floor(c)`, `t = c - first`;
/// - where `t` is zero the coordinate lies on `first` (every coordinate held to an end of the axis does):
///   `second = first` and both weights are one half, so the result is the element (an infinity stays an infinity;
///   no product with a zero weight makes a NaN of a neighbour);
/// - otherwise `second = first + 1`, `first_weight = 1 - t` and `second_weight = t`, each rounded once to binary32.
///
/// A result element is `(a00 * wx0 + a01 * wx1) * wy0 + (a10 * wx0 + a11 * wx1) * wy1`: the two rows first, each
/// product and each sum rounded to binary32, the first tap's term the left operand of every sum, no fused
/// multiply-add. A NaN's payload is [`resize_linear_bits`]' rule, never what a compiler made of these sums. `None` for an
/// empty axis or a scale that is not a positive finite number.
#[must_use]
pub fn resize_linear_axis(extent: u64, result: u64, scale: f32) -> Option<Vec<LinearTap>> {
    if extent == 0 || !(scale.is_finite() && scale > 0.0) {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let last = (extent - 1) as f64;
    let scale = f64::from(scale);
    let taps = (0..result)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let c = ((i as f64 + 0.5) / scale - 0.5).clamp(0.0, last);
            let floor = c.floor();
            let t = c - floor;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let first = floor as u64;
            // `c` is at most the last element, so a `first` that is the last has `t` zero: `first + 1` is on the axis
            if t == 0.0 {
                LinearTap {
                    first,
                    second: first,
                    first_weight: 0.5,
                    second_weight: 0.5,
                }
            } else {
                #[allow(clippy::cast_possible_truncation)]
                LinearTap {
                    first,
                    second: first + 1,
                    first_weight: (1.0 - t) as f32,
                    second_weight: t as f32,
                }
            }
        })
        .collect();
    Some(taps)
}

/// **The linear Resize of one plane by its taps**, the scalar definition ([`resize_linear_axis`]): `x` is `height` rows
/// of `width` elements, the result one row a tap of `rows`, one element a tap of `columns`.
#[must_use]
pub fn resize_linear_plane(
    x: &[f32],
    width: usize,
    rows: &[LinearTap],
    columns: &[LinearTap],
) -> Vec<f32> {
    let at = |row: u64, column: u64| plane_element(x, width, row, column);
    let mut out = Vec::with_capacity(rows.len().saturating_mul(columns.len()));
    for row in rows {
        for column in columns {
            let upper = at(row.first, column.first) * column.first_weight
                + at(row.first, column.second) * column.second_weight;
            let lower = at(row.second, column.first) * column.first_weight
                + at(row.second, column.second) * column.second_weight;
            out.push(upper * row.first_weight + lower * row.second_weight);
        }
    }
    out
}

/// **The bits a device's linear Resize of the planes of `x` is held to**, one comparison for every backend: each number,
/// and where a NaN stands, are [`resize_linear_plane`]'s; a NaN's payload is this rule's. An operation answers its first NaN
/// operand, quieted, else its second, and `invalid`, the device's own NaN, where it is invalid itself (an infinity less an
/// infinity); the operands stand in the definition's order ([`resize_linear_axis`]). Rust does not say which of two NaN
/// operands a sum answers, and an optimised build exchanges the terms of a sum, so no build of [`resize_linear_plane`] says
/// it either.
///
/// `x` holds planes of `height` by `width`, the result as many of `rows` by `columns` under the scales of the two axes.
/// `None` where [`resize_linear_axis`] has no taps, or `x` is not whole planes.
#[must_use]
pub fn resize_linear_bits(
    x: &[f32],
    [height, width]: [u64; 2],
    [rows, columns]: [u64; 2],
    [row_scale, column_scale]: [f32; 2],
    invalid: u32,
) -> Option<Vec<u32>> {
    const QUIET: u32 = 0x0040_0000;
    let rows = resize_linear_axis(height, rows, row_scale)?;
    let columns = resize_linear_axis(width, columns, column_scale)?;
    let width = usize::try_from(width).ok()?;
    let elements = usize::try_from(height).ok()?.checked_mul(width)?;
    if !x.len().is_multiple_of(elements) {
        return None;
    }
    let answer = |first: f32, second: f32, result: f32| {
        let bits = match (first.is_nan(), second.is_nan()) {
            (true, _) => first.to_bits() | QUIET,
            (false, true) => second.to_bits() | QUIET,
            (false, false) if result.is_nan() => invalid,
            (false, false) => return result,
        };
        f32::from_bits(bits)
    };
    let sum = |[(a, wa), (b, wb)]: [(f32, f32); 2]| {
        let (a, b) = (answer(a, wa, a * wa), answer(b, wb, b * wb));
        answer(a, b, a + b)
    };
    let mut bits = Vec::new();
    for plane in x.chunks_exact(elements) {
        let numbers = resize_linear_plane(plane, width, &rows, &columns);
        let taps = rows
            .iter()
            .flat_map(|row| columns.iter().map(move |column| (row, column)));
        bits.extend(numbers.iter().zip(taps).map(|(number, (row, column))| {
            if !number.is_nan() {
                return number.to_bits();
            }
            let across = |line: u64| {
                sum([
                    (
                        plane_element(plane, width, line, column.first),
                        column.first_weight,
                    ),
                    (
                        plane_element(plane, width, line, column.second),
                        column.second_weight,
                    ),
                ])
            };
            sum([
                (across(row.first), row.first_weight),
                (across(row.second), row.second_weight),
            ])
            .to_bits()
        }));
    }
    Some(bits)
}

/// The element of a plane of rows of `width`, a NaN outside it.
fn plane_element(x: &[f32], width: usize, row: u64, column: u64) -> f32 {
    usize::try_from(row)
        .ok()
        .zip(usize::try_from(column).ok())
        .and_then(|(row, column)| x.get(row.checked_mul(width)?.checked_add(column)?))
        .copied()
        .unwrap_or(f32::NAN)
}

/// The Resize index-map entries a gather through `resize` can carry: one per result coordinate of
/// every axis whose scale is not exactly one, at the max bounds. A linear Resize carries
/// [`RESIZE_LINEAR_ENTRIES`] per result coordinate of each plane axis (its two taps and their weights).
/// `None` when `resize` is not a Resize node or a dimension cannot be evaluated.
fn resize_map_entries(program: &GraphProgram, resize: usize) -> Option<u64> {
    let node = program.nodes.get(resize)?;
    let GraphOp::Resize { scales, linear } = &node.op else {
        return None;
    };
    let dims = program.max_dims(node.result)?;
    if dims.len() != scales.len() {
        return None;
    }
    if *linear {
        let [_, _, height, width] = dims.as_slice() else {
            return None;
        };
        return height
            .checked_add(*width)?
            .checked_mul(RESIZE_LINEAR_ENTRIES);
    }
    dims.iter()
        .zip(scales)
        .filter(|(_, scale)| **scale != 1.0_f32.to_bits())
        .try_fold(0_u64, |entries, (extent, _)| entries.checked_add(*extent))
}

/// The table entries a Pad-19 copy carries on AMD (profile version 7): on each padded axis (a nonzero `before` or `after`), one
/// entry per result coordinate for the operand, and as many again for `constant`'s window, at the max bounds. `None` when
/// `pad` is not a Pad node or a dimension cannot be evaluated.
fn pad_table_entries(program: &GraphProgram, pad: usize) -> Option<u64> {
    let node = program.nodes.get(pad)?;
    let GraphOp::Pad { pads, edge, .. } = &node.op else {
        return None;
    };
    let dims = program.max_dims(node.result)?;
    let rank = dims.len();
    if pads.len() != 2 * rank {
        return None;
    }
    let columns = if *edge { 1 } else { 2 };
    let (before, after) = pads.split_at(rank);
    dims.iter()
        .zip(before.iter().zip(after))
        .filter(|(_, (before, after))| **before != 0 || **after != 0)
        .try_fold(0_u64, |entries, (extent, _)| {
            entries.checked_add(extent.checked_mul(columns)?)
        })
}

/// **The geometry slot of one dispatch of a fused program on AMD** (decision (4) of the S6-AMD-2
/// brief, S6-AMD-1's `block_bytes()`): the gather family (Add, Resize, Transpose, Reshape,
/// Identity and port copies; version 2's Mul, Slice and Concat; version 4's Sub, Div, Squeeze and
/// Unsqueeze) reads a per-dispatch block of at
/// most eight 32-byte axis records and its Resize maps, four bytes an entry; the other programs
/// read none. The slot is that bound with the maps rounded up to 64 bytes, so every slot starts
/// 64-byte aligned; a Concat step holds one slot for each of its [`step_dispatches`]. A symbolic
/// program is bounded at its max dims: any binding's block is no larger. `None` on overflow or a
/// step the program does not have.
#[must_use]
pub fn step_geometry_bytes(program: &GraphProgram, step: &FusedStep) -> Option<u64> {
    let records = GRAPH_GEOMETRY_RECORD_BYTES.checked_mul(GRAPH_GEOMETRY_MAX_AXES)?;
    let slot = |entries: u64| -> Option<u64> {
        let maps = entries
            .checked_mul(GRAPH_GEOMETRY_ENTRY_BYTES)?
            .checked_add(GRAPH_GEOMETRY_SLOT_ALIGN - 1)?
            / GRAPH_GEOMETRY_SLOT_ALIGN
            * GRAPH_GEOMETRY_SLOT_ALIGN;
        records.checked_add(maps)
    };
    match step {
        FusedStep::PortCopy { .. } => slot(0),
        FusedStep::Node { node, gather, .. } => match &program.nodes.get(*node)?.op {
            GraphOp::Conv { .. }
            | GraphOp::MaxPool { .. }
            | GraphOp::Relu
            | GraphOp::Sigmoid
            | GraphOp::BatchNormalization { .. }
            | GraphOp::ConvTranspose { .. }
            | GraphOp::GlobalAveragePool
            | GraphOp::HardSigmoid { .. }
            | GraphOp::Sqrt
            | GraphOp::Pow
            | GraphOp::ReduceMean
            | GraphOp::MatMul
            | GraphOp::Softmax
            | GraphOp::Erf
            | GraphOp::Tanh
            | GraphOp::Sin
            | GraphOp::Cos
            | GraphOp::Exp
            | GraphOp::Reciprocal
            | GraphOp::Softplus
            | GraphOp::Clip { .. }
            | GraphOp::Cast { .. }
            | GraphOp::Fill { .. }
            | GraphOp::Embedding
            | GraphOp::ReduceSum
            | GraphOp::ArgMax
            | GraphOp::ReduceMax
            | GraphOp::LayerNorm { .. }
            | GraphOp::AveragePool { .. } => Some(0),
            GraphOp::Transpose { .. }
            | GraphOp::Reshape
            | GraphOp::Identity
            | GraphOp::Squeeze { .. }
            | GraphOp::Unsqueeze { .. }
            | GraphOp::Expand { .. }
            | GraphOp::Tile { .. }
            | GraphOp::Mul
            | GraphOp::Sub
            | GraphOp::Div
            // version 6: the broadcast operators read their operands through a geometry on AMD
            | GraphOp::PRelu
            | GraphOp::Equal
            | GraphOp::Where
            | GraphOp::Slice { .. } => slot(0),
            // one slot for each operand's scatter copy
            GraphOp::Concat { .. } => {
                slot(0)?.checked_mul(u64::try_from(step_dispatches(program, step)?).ok()?)
            }
            GraphOp::Resize { .. } => slot(resize_map_entries(program, *node)?),
            // version 7: a padded axis reads the operand through a table of its result's extent, and `constant` adds the
            // window's table beside it
            GraphOp::Pad { .. } => slot(pad_table_entries(program, *node)?),
            // version 7: the constant list's values follow the copy's one record in its own block
            GraphOp::ConstantList { values, .. } => slot(u64::try_from(values.len()).ok()?),
            GraphOp::Add => match gather {
                Some((_, resize)) => slot(resize_map_entries(program, *resize)?),
                None => slot(0),
            },
        },
    }
}

/// **The geometry bytes of a two-tier load** (decision (4) of the S6-AMD-2 brief): the sum of
/// [`step_geometry_bytes`] over the dispatch list of the variant the backend runs. AMD holds the
/// blocks in a per-load device buffer of this size (page-rounded) and builds each one on the host
/// first, so the host charges this figure to its graph account's host side with the pinned
/// staging; YuNet fused: 4,544 bytes. `None` when the plan refuses or a size overflows.
#[must_use]
pub fn program_geometry_bytes(program: &GraphProgram, fused: bool) -> Option<u64> {
    fuse(program, fused)
        .ok()?
        .steps
        .iter()
        .try_fold(0_u64, |total, step| {
            total.checked_add(step_geometry_bytes(program, step)?)
        })
}

/// The AMD plugin's registration id (the IR's `AMD_BACKEND_ID`; a test pins the two together).
pub const AMD_QUEUE_BACKEND_ID: &str = "amd-gfx1201";
/// The Apple GPU plugin's registration id (the IR's `APPLE_GPU_BACKEND_ID`; a test pins the two together).
pub const APPLE_GRAPH_BACKEND_ID: &str = "apple-gpu";
/// The NVIDIA plugin's registration id (the IR's `NVIDIA_BACKEND_ID`; a test pins the two together).
pub const NVIDIA_GRAPH_BACKEND_ID: &str = "nvidia-cuda";
/// The ring of one AMD graph queue (`QueueRing`, GTT: host memory), shared by the graph loads of
/// one security envelope on a card ([`backend_queue_shared_per_envelope`]).
pub const AMD_QUEUE_RING_BYTES: u64 = 8 << 20;
/// One AMD graph queue's descriptor (`QueueControl`, 4 KiB) and completion signal (`HostData`,
/// 4 KiB).
pub const AMD_QUEUE_CONTROL_BYTES: u64 = 4096 + 4096;
/// Where the firmware saves the waves of one AMD queue it takes off the card (`ContextSave`, GTT: host memory): the
/// R9700's `cwsr_size` as its KFD topology reports it, and 64 KiB.
pub const AMD_QUEUE_SAVE_BYTES: u64 = 30_699_520 + 65_536;

/// **The host memory one graph GPU queue takes, by backend kind** (TF-P02-080 S6-AMD-2 PM
/// decision, owner question 1): no ABI field reports it, so the shared host formula carries it as
/// a constant of the backend kind. AMD (`amd-gfx1201`): 8 MiB ring + 4 KiB descriptor + 4 KiB
/// completion signal + the context-save area per queue, one queue per device and security envelope
/// ([`backend_queue_shared_per_envelope`]). CPU: 0 (no queue). Apple GPU: 0 for now, **unmeasured**. Any other
/// id: 0.
#[must_use]
pub fn backend_queue_host_bytes(backend_id: &str) -> u64 {
    if backend_id == AMD_QUEUE_BACKEND_ID {
        AMD_QUEUE_RING_BYTES + AMD_QUEUE_CONTROL_BYTES + AMD_QUEUE_SAVE_BYTES
    } else {
        0
    }
}

/// **Whether a backend kind's graph loads share their queue** (TF-P02-082, ADR-0039 amendment of
/// 2026-11-02, one graph queue per card): an AMD device runs every graph load of one security
/// envelope (context and tenant) on one queue, so [`backend_queue_host_bytes`] is held once per
/// envelope on a device, by its first load, and given back with its last. Every other kind holds
/// its queue figure (zero today) with each load. Like the figure itself, no ABI field carries it:
/// it is a fact of the backend kind.
#[must_use]
pub fn backend_queue_shared_per_envelope(backend_id: &str) -> bool {
    backend_id == AMD_QUEUE_BACKEND_ID
}

/// **Whether a backend kind's graph loads stage their ports in host memory its device reads** ([`program_host_staging_bytes`],
/// [`program_geometry_bytes`]; no ABI field carries it, a fact of the kind): AMD stages a seat's inputs, outputs, kernel
/// arguments and gather geometry there. NVIDIA keeps a seat's ports inside the seat's device buffer, charged with it to the
/// device, and holds no host staging, so a two-tier account charges it none. Every other kind stages as AMD does.
#[must_use]
pub fn backend_stages_ports_on_the_host(backend_id: &str) -> bool {
    backend_id != NVIDIA_GRAPH_BACKEND_ID
}

#[cfg(test)]
mod s6_tests {
    use super::*;

    /// The per-backend queue constant: AMD 8 MiB + 8 KiB and the context-save area, every other kind 0, and the id matches
    /// the IR's registration id.
    #[test]
    fn the_queue_host_bytes_belong_to_the_backend_kind() {
        assert_eq!(
            AMD_QUEUE_BACKEND_ID,
            tenta_ir::onnx_registry::AMD_BACKEND_ID
        );
        assert_eq!(
            APPLE_GRAPH_BACKEND_ID,
            tenta_ir::onnx_registry::APPLE_GPU_BACKEND_ID
        );
        assert_eq!(
            NVIDIA_GRAPH_BACKEND_ID,
            tenta_ir::onnx_registry::NVIDIA_BACKEND_ID
        );
        assert_eq!(
            backend_queue_host_bytes(tenta_ir::onnx_registry::AMD_BACKEND_ID),
            8 * 1024 * 1024 + 8 * 1024 + 30_765_056
        );
        for other in [
            tenta_ir::onnx_registry::CPU_BACKEND_ID,
            tenta_ir::onnx_registry::APPLE_GPU_BACKEND_ID,
            "",
        ] {
            assert_eq!(backend_queue_host_bytes(other), 0, "{other}");
            assert!(!backend_queue_shared_per_envelope(other), "{other}");
        }
        assert!(backend_queue_shared_per_envelope(
            tenta_ir::onnx_registry::AMD_BACKEND_ID
        ));
    }

    /// A program of f32 values with static dimensions, `inputs` request inputs and no weights.
    fn program(
        values: &[&[u64]],
        inputs: u32,
        nodes: Vec<GraphNode>,
        outputs: &[u32],
    ) -> GraphProgram {
        GraphProgram {
            input_count: inputs,
            weight_count: 0,
            dtypes: vec![66; values.len()],
            dims: values
                .iter()
                .map(|dims| dims.iter().map(|d| Dim::Static(*d)).collect())
                .collect(),
            expressions: Vec::new(),
            nodes,
            outputs: outputs.to_vec(),
            input_symbols: (0..inputs)
                .map(|k| vec![0; values[k as usize].len()])
                .collect(),
            symbol_bounds: BTreeMap::new(),
            work_per_request: 0,
        }
    }

    /// **A value's dimensions at the lower and upper bounds of its expressions**: with `latent_length` in `[16, 96]`, the dimensions
    /// `[2, latent_length * 2, latent_length]` read `[2, 32, 16]` at the bottom and `[2, 192, 96]` at the top; `latent_length - 20`, whose
    /// lower bound falls under zero, has no lower dimension.
    ///
    /// **Mutation.** Read the upper bound for `min_dims`: the bottom reads the top.
    #[test]
    fn min_dims_reads_every_expression_at_its_lower_bound() {
        let mut p = program(&[&[2, 1, 1]], 1, Vec::new(), &[0]);
        p.expressions = vec![
            OnnxGraphExpression::Symbol(1),
            OnnxGraphExpression::Mul(
                OnnxGraphOperand::Expression(0),
                OnnxGraphOperand::Constant(2),
            ),
            OnnxGraphExpression::Sub(
                OnnxGraphOperand::Expression(0),
                OnnxGraphOperand::Constant(20),
            ),
        ];
        p.dims = vec![
            vec![Dim::Static(2), Dim::Expr(1), Dim::Expr(0)],
            vec![Dim::Expr(2)],
        ];
        p.symbol_bounds.insert(1, (16, 96));
        assert_eq!(p.min_dims(0), Some(vec![2, 32, 16]));
        assert_eq!(p.max_dims(0), Some(vec![2, 192, 96]));
        assert_eq!(p.min_dims(1), None);
    }

    fn node(op: GraphOp, operands: &[u32], result: u32) -> GraphNode {
        GraphNode {
            op,
            dtype: 66,
            operands: operands.to_vec(),
            result,
        }
    }

    fn fused(program: &GraphProgram) -> FusedProgram {
        fuse(program, true).expect("plan")
    }

    const X: &[u64] = &[1, 2, 4, 4];
    const UP: &[u64] = &[1, 2, 8, 8];
    const T: &[u64] = &[1, 4, 4, 2];
    const V: &[u64] = &[1, 16, 2];

    fn conv() -> GraphOp {
        GraphOp::Conv {
            group: 1,
            kernel: [1, 1],
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
        }
    }

    fn resize() -> GraphOp {
        GraphOp::Resize {
            scales: vec![0x3F80_0000, 0x3F80_0000, 0x4000_0000, 0x4000_0000],
            linear: false,
        }
    }

    fn transpose() -> GraphOp {
        GraphOp::Transpose {
            perm: vec![0, 2, 3, 1],
        }
    }

    /// F1 is illegal when the Conv result is itself an output port, legal otherwise.
    #[test]
    fn f1_needs_a_conv_result_no_port_names() {
        let nodes = || vec![node(conv(), &[0, 1], 2), node(GraphOp::Relu, &[2], 3)];
        let values: &[&[u64]] = &[X, &[2, 2, 1, 1], X, X];
        let legal = fused(&program(values, 2, nodes(), &[3]));
        assert_eq!(legal.sites, [FusionSite::ConvRelu { conv: 0, relu: 1 }]);
        assert!(matches!(
            legal.steps[..],
            [FusedStep::Node {
                node: 0,
                write: 3,
                epilogue: Epilogue::Relu,
                ..
            }]
        ));
        let ported = fused(&program(values, 2, nodes(), &[2, 3]));
        assert!(ported.sites.is_empty(), "{:?}", ported.sites);
        assert_eq!(ported.steps.len(), 2);
    }

    /// F2 is illegal when the Resize result is an output port; an Add of two Resize results
    /// gathers one of them only, and the other Resize stays a dispatch.
    #[test]
    fn f2_gathers_one_operand_of_an_add_whose_resize_no_port_names() {
        let values: &[&[u64]] = &[X, UP, UP, UP];
        let nodes = || vec![node(resize(), &[0], 2), node(GraphOp::Add, &[2, 1], 3)];
        let legal = fused(&program(values, 2, nodes(), &[3]));
        assert_eq!(legal.sites, [FusionSite::ResizeAdd { resize: 0, add: 1 }]);
        assert!(matches!(
            &legal.steps[..],
            [FusedStep::Node { node: 1, reads, gather: Some((0, 0)), .. }] if reads == &[0, 1]
        ));
        let ported = fused(&program(values, 2, nodes(), &[2, 3]));
        assert!(ported.sites.is_empty(), "{:?}", ported.sites);
        // Two resized operands: the first is gathered, the second stays its own dispatch.
        let values: &[&[u64]] = &[X, X, UP, UP, UP];
        let both = fused(&program(
            values,
            2,
            vec![
                node(resize(), &[0], 2),
                node(resize(), &[1], 3),
                node(GraphOp::Add, &[2, 3], 4),
            ],
            &[4],
        ));
        assert_eq!(both.sites, [FusionSite::ResizeAdd { resize: 0, add: 2 }]);
        assert_eq!(both.steps.len(), 2);
        assert!(matches!(
            &both.steps[1],
            FusedStep::Node { node: 2, reads, gather: Some((0, 0)), .. } if reads == &[0, 3]
        ));
    }

    /// **F2 gathers the nearest Resize alone**: a linear Resize an Add reads stays its own dispatch (a gather reads one
    /// element a result element, a linear Resize four), and its geometry block holds four entries a result row and a
    /// result column where the nearest one's holds one.
    /// **Mutations caught:** the F2 arm matching any Resize; the linear block charged as the nearest one's.
    #[test]
    fn a_linear_resize_is_no_gather_and_carries_its_taps() {
        let linear = || GraphOp::Resize {
            scales: vec![0x3F80_0000, 0x3F80_0000, 0x4000_0000, 0x4000_0000],
            linear: true,
        };
        let values: &[&[u64]] = &[X, UP, UP, UP];
        let read_by_an_add = program(
            values,
            2,
            vec![node(linear(), &[0], 2), node(GraphOp::Add, &[2, 1], 3)],
            &[3],
        );
        let plan = fused(&read_by_an_add);
        assert!(plan.sites.is_empty(), "{:?}", plan.sites);
        assert!(matches!(
            &plan.steps[..],
            [
                FusedStep::Node { node: 0, .. },
                FusedStep::Node {
                    node: 1,
                    gather: None,
                    ..
                }
            ]
        ));
        let records = GRAPH_GEOMETRY_RECORD_BYTES * GRAPH_GEOMETRY_MAX_AXES;
        let block = |entries: u64| {
            records
                + (entries * GRAPH_GEOMETRY_ENTRY_BYTES).div_ceil(GRAPH_GEOMETRY_SLOT_ALIGN)
                    * GRAPH_GEOMETRY_SLOT_ALIGN
        };
        // eight rows and eight columns, four entries each
        assert_eq!(
            step_geometry_bytes(&read_by_an_add, &plan.steps[0]),
            Some(block((8 + 8) * 4))
        );
        let nearest = program(values, 2, vec![node(resize(), &[0], 2)], &[2]);
        assert_eq!(
            step_geometry_bytes(&nearest, &fused(&nearest).steps[0]),
            Some(block(8 + 8))
        );
        assert_ne!(block((8 + 8) * 4), block(8 + 8));
    }

    /// F3 writes the port at the end of its chain; it is illegal when the Transpose result is a
    /// port, or when the Sigmoid's result (the port) is also read by another node.
    #[test]
    fn f3_needs_an_unread_port_at_the_end_of_its_chain() {
        let values: &[&[u64]] = &[X, T, V, V, V];
        let chain = || {
            vec![
                node(transpose(), &[0], 1),
                node(GraphOp::Reshape, &[1], 2),
                node(GraphOp::Sigmoid, &[2], 3),
            ]
        };
        let legal = fused(&program(values, 1, chain(), &[3]));
        assert_eq!(
            legal.sites,
            [FusionSite::TransposePort {
                transpose: 0,
                reshape: 1,
                sigmoid: Some(2)
            }]
        );
        assert!(matches!(
            legal.steps[..],
            [FusedStep::Node {
                node: 0,
                write: 3,
                epilogue: Epilogue::Sigmoid,
                ..
            }]
        ));
        let mut read = chain();
        read.push(node(GraphOp::Relu, &[3], 4));
        let read = fused(&program(values, 1, read, &[3, 4]));
        assert!(read.sites.is_empty(), "{:?}", read.sites);
        let ported = fused(&program(values, 1, chain(), &[1, 3]));
        assert!(ported.sites.is_empty(), "{:?}", ported.sites);
        // Without a Sigmoid: the Reshape's own result is the port.
        let values: &[&[u64]] = &[X, T, V];
        let plain = fused(&program(
            values,
            1,
            vec![node(transpose(), &[0], 1), node(GraphOp::Reshape, &[1], 2)],
            &[2],
        ));
        assert_eq!(
            plain.sites,
            [FusionSite::TransposePort {
                transpose: 0,
                reshape: 1,
                sigmoid: None
            }]
        );
    }
}

#[cfg(test)]
mod version_two_tests {
    use super::*;

    fn dims(shape: &[u64]) -> Vec<Dim> {
        shape.iter().map(|d| Dim::Static(*d)).collect()
    }

    /// **A version 1 head knows only the ten entries, a version 2 head also the three**, by name, version and digest.
    /// **Mutation caught:** a version 2 digest accepted under profile 1.
    #[test]
    fn the_profile_decides_which_entries_are_known() {
        for (name, version, digest, _) in ONNX_SCHEMA_DIGESTS.iter().filter(|e| e.3 == 2).copied() {
            assert!(!is_schema_entry(1, name, version, &digest), "{name}");
            assert!(is_schema_entry(2, name, version, &digest), "{name}");
            assert!(!is_schema_entry(2, name, version + 1, &digest), "{name}");
            assert!(is_schema_entry(3, name, version, &digest), "{name}");
            assert!(is_schema_entry(4, name, version, &digest), "{name}");
            assert!(is_schema_entry(6, name, version, &digest), "{name}");
            assert!(is_schema_entry(7, name, version, &digest), "{name}");
            assert!(is_schema_entry(8, name, version, &digest), "{name}");
            assert!(!is_schema_entry(9, name, version, &digest), "{name}");
        }
        // Resize-11: the original entry below version 8, the wider one from it, never both
        let resize: Vec<_> = ONNX_SCHEMA_DIGESTS
            .iter()
            .filter(|e| e.0 == "Resize")
            .copied()
            .collect();
        let [(_, _, narrow, 1), (_, _, wide, 8)] = resize.as_slice() else {
            panic!("{resize:?}");
        };
        for profile in 1..=7 {
            assert!(is_schema_entry(profile, "Resize", 11, narrow), "{profile}");
            assert!(!is_schema_entry(profile, "Resize", 11, wide), "{profile}");
        }
        assert!(!is_schema_entry(8, "Resize", 11, narrow));
        assert!(is_schema_entry(8, "Resize", 11, wide));
        for (name, version, digest, _) in ONNX_SCHEMA_DIGESTS.iter().filter(|e| e.3 == 1).copied() {
            assert!(is_schema_entry(1, name, version, &digest), "{name}");
            assert!(is_schema_entry(2, name, version, &digest), "{name}");
        }
    }

    /// **The records of the three**: Concat one integer, Mul none, Slice four integer lists of one length with no zero step.
    #[test]
    fn the_records_of_the_added_entries_are_checked() {
        use OnnxGraphField::{Int, Ints};
        assert!(check_record(2, "Concat", &[Int(1)], 0).is_ok());
        assert!(check_record(2, "Concat", &[Ints(vec![1])], 0).is_err());
        assert!(check_record(2, "Mul", &[], 0).is_ok());
        let slice = |starts: Vec<i64>, ends: Vec<i64>, axes: Vec<i64>, steps: Vec<i64>| {
            check_record(
                2,
                "Slice",
                &[Ints(starts), Ints(ends), Ints(axes), Ints(steps)],
                0,
            )
        };
        assert!(slice(vec![0, 1], vec![4, 5], vec![0, 1], vec![1, 2]).is_ok());
        assert!(
            slice(vec![], vec![], vec![], vec![]).is_err(),
            "an empty selection"
        );
        assert!(
            slice(vec![0], vec![4, 5], vec![0], vec![1]).is_err(),
            "unequal lists"
        );
        assert!(
            slice(vec![0], vec![4], vec![0], vec![0]).is_err(),
            "a zero step"
        );
        assert_eq!(arity("Concat"), (1, CONCAT_MAX_OPERANDS));
        assert_eq!((arity("Mul"), arity("Slice")), ((2, 2), (1, 1)));
    }

    /// **The operations the records give**.
    #[test]
    fn the_added_operations_are_read_from_their_records() {
        use OnnxGraphField::{Int, Ints};
        assert_eq!(op_of("Concat", &[Int(-1)]), GraphOp::Concat { axis: -1 });
        assert_eq!(op_of("Concat", &[Int(2)]), GraphOp::Concat { axis: 2 });
        assert_eq!(op_of("Mul", &[]), GraphOp::Mul);
        assert_eq!(
            op_of(
                "Slice",
                &[
                    Ints(vec![1]),
                    Ints(vec![i64::MAX]),
                    Ints(vec![2]),
                    Ints(vec![2])
                ]
            ),
            GraphOp::Slice {
                starts: vec![1],
                ends: vec![i64::MAX],
                axes: vec![2],
                steps: vec![2]
            }
        );
        assert_eq!(GraphOp::Mul.name(), "Mul");
    }

    /// **Result shapes**: Mul broadcasts as Add, Concat sums its axis and refuses unequal others, Slice applies the
    /// specification clamps and refuses an empty result.
    /// **Mutation caught:** the negative-step end clamped to 0.
    #[test]
    fn the_added_operations_infer_their_shapes() {
        use OnnxGraphField::{Int, Ints};
        let a = dims(&[2, 3, 1]);
        let b = dims(&[3, 4]);
        assert_eq!(infer("Mul", &[], &[&a, &b], 0).unwrap(), dims(&[2, 3, 4]));
        assert!(infer("Mul", &[], &[&dims(&[2, 3]), &dims(&[4])], 0).is_err());
        let x = dims(&[2, 3, 4]);
        let y = dims(&[2, 5, 4]);
        assert_eq!(
            infer("Concat", &[Int(-2)], &[&x, &y], 0).unwrap(),
            dims(&[2, 8, 4])
        );
        assert_eq!(infer("Concat", &[Int(1)], &[&x], 0).unwrap(), x);
        assert!(infer("Concat", &[Int(1)], &[&x, &dims(&[2, 5, 3])], 0).is_err());
        assert!(infer("Concat", &[Int(3)], &[&x], 0).is_err());
        let selection = |starts: Vec<i64>, ends: Vec<i64>, axes: Vec<i64>, steps: Vec<i64>| {
            infer(
                "Slice",
                &[Ints(starts), Ints(ends), Ints(axes), Ints(steps)],
                &[&dims(&[7, 10])],
                0,
            )
        };
        assert_eq!(
            selection(
                vec![1, -1],
                vec![i64::MAX, i64::MIN],
                vec![0, -1],
                vec![2, -3]
            )
            .unwrap(),
            dims(&[3, 4])
        );
        assert!(
            selection(vec![8], vec![2], vec![1], vec![1]).is_err(),
            "empty"
        );
        assert!(
            selection(vec![0, 0], vec![1, 1], vec![1, -1], vec![1, 1]).is_err(),
            "repeated axis"
        );
        assert_eq!(slice_extent(10, 9, i64::MIN, -1), 10);
        assert_eq!(slice_extent(10, -3, i64::MAX, 1), 3);
        let symbolic = vec![Dim::Expr(0), Dim::Static(4)];
        assert!(infer("Concat", &[Int(1)], &[&symbolic], 0).is_err());
    }

    fn program_of(values: &[&[u64]]) -> GraphProgram {
        GraphProgram {
            input_count: 1,
            weight_count: 0,
            dtypes: vec![66; values.len()],
            dims: values.iter().map(|shape| dims(shape)).collect(),
            expressions: Vec::new(),
            nodes: Vec::new(),
            outputs: Vec::new(),
            input_symbols: Vec::new(),
            symbol_bounds: BTreeMap::new(),
            work_per_request: 0,
        }
    }

    fn node_of(operands: Vec<u32>, results: Vec<u32>) -> OnnxGraphNode {
        OnnxGraphNode {
            operation: 0,
            record: 0,
            operands,
            results,
        }
    }

    /// **A one-dimensional Conv is a two-dimensional one with a unit axis** (version 6): the activation is viewed `[N, C, 1, W]`, the weight
    /// `[M, C/g, 1, k]`, the Conv has kernel `[1, k]`, pads `[0, l, 0, r]`, dilations `[1, d]`, the result is viewed back; a head before version
    /// 6 refuses a dilation or one axis by name.
    /// **Mutation caught:** the dilation dropped; the extent of the result computed without the dilated window; the weight left three-dimensional.
    #[test]
    fn a_conv_1d_is_a_conv_2d_with_a_unit_axis() {
        use OnnxGraphField::{Int, Ints, Spelling};
        let fields = [
            Spelling("NOTSET".to_owned()),
            Ints(vec![2]),
            Int(4),
            Ints(vec![5]),
            Ints(vec![4, 4]),
            Ints(vec![1]),
        ];
        // [1, 4, 32] * [4, 1, 5] dilated by 2 with pads 4 and 4: 32 + 8 - 2 * 4 - 1 + 1 = 32
        let mut program = program_of(&[&[1, 4, 32], &[4, 1, 5], &[4], &[1, 4, 32]]);
        let node = node_of(vec![0, 1, 2], vec![3]);
        let mut total = 0;
        assert!(
            expand_node(
                &mut program,
                &GPU_F32_REALIZATIONS,
                0,
                &node,
                "Conv",
                11,
                &fields,
                &mut total
            )
            .unwrap()
        );
        assert_eq!(program.nodes.len(), 3);
        assert_eq!(program.nodes[0].op, GraphOp::Reshape);
        assert_eq!(
            program.nodes[1].op,
            GraphOp::Conv {
                group: 4,
                kernel: [1, 5],
                pads: [0, 4, 0, 4],
                strides: [1, 1],
                dilations: [1, 2],
            }
        );
        assert_eq!(program.nodes[1].operands, vec![4, 1, 2]);
        assert_eq!(program.nodes[2].op, GraphOp::Reshape);
        assert_eq!(
            (program.nodes[2].operands.clone(), program.nodes[2].result),
            (vec![5], 3)
        );
        assert_eq!(program.dims[4], dims(&[1, 4, 1, 32]));
        assert_eq!(program.dims[5], dims(&[1, 4, 1, 32]));
        assert_eq!(
            program.dims[1],
            dims(&[4, 1, 1, 5]),
            "the weight is seen with its unit axis"
        );
        // a declared result of another width is refused
        let mut wrong = program_of(&[&[1, 4, 32], &[4, 1, 5], &[4], &[1, 4, 31]]);
        assert!(
            expand_node(
                &mut wrong,
                &GPU_F32_REALIZATIONS,
                0,
                &node,
                "Conv",
                11,
                &fields,
                &mut 0
            )
            .is_err()
        );
        // a head of version 5 refuses a Conv with one spatial axis and one with a dilation
        let one_axis = [
            Spelling("NOTSET".to_owned()),
            Ints(vec![1]),
            Int(1),
            Ints(vec![5]),
            Ints(vec![2, 2]),
            Ints(vec![1]),
        ];
        assert!(check_record(5, "Conv", &one_axis, 0).is_err());
        assert!(check_record(6, "Conv", &one_axis, 0).is_ok());
        let dilated = [
            Spelling("NOTSET".to_owned()),
            Ints(vec![2, 2]),
            Int(1),
            Ints(vec![3, 3]),
            Ints(vec![2, 2, 2, 2]),
            Ints(vec![1, 1]),
        ];
        assert!(check_record(5, "Conv", &dilated, 0).is_err());
        assert!(check_record(6, "Conv", &dilated, 0).is_ok());
    }

    /// **The records and result shapes of the version 7 operators**: a Pad's mode is `constant` or `edge` and its pads are two per axis and
    /// not negative; an Expand broadcasts right-aligned; a Tile multiplies each extent; a fill is its shape. `infer` gives the results the load declares.
    #[test]
    fn the_records_and_shapes_of_the_version_seven_operators_are_checked() {
        use OnnxGraphField::{Floats, Ints, Spelling};
        let pad = |mode: &str, pads: &[i64], value: &[u32]| {
            check_record(
                7,
                "Pad",
                &[
                    Spelling(mode.to_owned()),
                    Ints(pads.to_vec()),
                    Floats(value.to_vec()),
                ],
                0,
            )
        };
        assert!(pad("constant", &[0, 1, 0, 1], &[]).is_ok());
        assert!(pad("edge", &[2, 0, 2, 0], &[]).is_ok());
        assert!(pad("reflect", &[1, 1], &[]).is_err());
        assert!(pad("constant", &[1, 1, 1], &[]).is_err());
        assert!(pad("constant", &[-1, 0], &[]).is_err());
        assert!(pad("constant", &[1, 1], &[f32::NAN.to_bits()]).is_err());
        assert!(check_record(7, "Expand", &[Ints(vec![2, 3])], 0).is_ok());
        assert!(check_record(7, "Expand", &[Ints(vec![0, 3])], 0).is_err());
        assert!(check_record(7, "Tile", &[Ints(vec![1, 2])], 0).is_ok());
        assert!(check_record(7, "Tile", &[Ints(vec![])], 0).is_err());
        assert!(check_record(7, "ConstantOfShape", &[Ints(vec![3]), Floats(vec![0])], 0).is_ok());
        // the list node: a shape and exactly that many finite elements, at most 1,024
        let one = 1.0_f32.to_bits();
        assert!(check_record(7, "Constant", &[Ints(vec![2, 2]), Floats(vec![one; 4])], 0).is_ok());
        assert!(check_record(7, "Constant", &[Ints(vec![2, 2]), Floats(vec![one; 3])], 0).is_err());
        assert!(check_record(7, "Constant", &[Ints(vec![]), Floats(vec![one])], 0).is_err());
        assert!(
            check_record(
                7,
                "Constant",
                &[Ints(vec![2]), Floats(vec![one, f32::NAN.to_bits()])],
                0
            )
            .is_err()
        );
        assert!(
            check_record(
                7,
                "Constant",
                &[Ints(vec![1024]), Floats(vec![one; 1024])],
                0
            )
            .is_ok()
        );
        assert!(
            check_record(
                7,
                "Constant",
                &[Ints(vec![1025]), Floats(vec![one; 1025])],
                0
            )
            .is_err()
        );
        assert_eq!(arity("Constant"), (0, 0));
        assert!(check_record(7, "ConstantOfShape", &[Ints(vec![3]), Floats(vec![])], 0).is_err());
        assert_eq!(arity("ConstantOfShape"), (0, 0));
        let x = dims(&[2, 3]);
        let fields_of = |list: &[i64]| vec![Ints(list.to_vec())];
        assert_eq!(
            infer("Expand", &fields_of(&[4, 2, 3]), &[&x], 0),
            Ok(dims(&[4, 2, 3]))
        );
        assert!(infer("Expand", &fields_of(&[4, 2, 2]), &[&x], 0).is_err());
        assert_eq!(
            infer("Tile", &fields_of(&[2, 3]), &[&x], 0),
            Ok(dims(&[4, 9]))
        );
        assert_eq!(
            infer(
                "Pad",
                &[
                    Spelling("edge".to_owned()),
                    Ints(vec![1, 0, 2, 3]),
                    Floats(vec![])
                ],
                &[&x],
                0
            ),
            Ok(dims(&[5, 6]))
        );
        assert_eq!(
            infer(
                "ConstantOfShape",
                &[Ints(vec![2, 5]), Floats(vec![0])],
                &[],
                0
            ),
            Ok(dims(&[2, 5]))
        );
        assert_eq!(
            op_of("Tile", &[Ints(vec![1, 2])]),
            GraphOp::Tile {
                repeats: vec![1, 2]
            }
        );
        assert!(GPU_F32_REALIZATIONS.at(7).realizes("Pad", 66));
        assert!(!GPU_F32_REALIZATIONS.at(6).realizes("Pad", 66));
    }

    /// **The records of the version 6 operators**: a Clip's bounds are empty or one finite number with the lower not above the upper; a Cast
    /// names f32 or bool.
    #[test]
    fn the_records_of_the_version_six_operators_are_checked() {
        use OnnxGraphField::{Floats, Int};
        let bits = |v: f32| v.to_bits();
        assert!(
            check_record(
                6,
                "Clip",
                &[Floats(vec![bits(-1.0)]), Floats(vec![bits(1.0)])],
                0
            )
            .is_ok()
        );
        assert!(check_record(6, "Clip", &[Floats(vec![]), Floats(vec![])], 0).is_ok());
        assert!(
            check_record(
                6,
                "Clip",
                &[Floats(vec![bits(2.0)]), Floats(vec![bits(1.0)])],
                0
            )
            .is_err()
        );
        assert!(
            check_record(
                6,
                "Clip",
                &[Floats(vec![bits(f32::NAN)]), Floats(vec![])],
                0
            )
            .is_err()
        );
        assert!(
            check_record(
                6,
                "Clip",
                &[Floats(vec![bits(1.0), bits(2.0)]), Floats(vec![])],
                0
            )
            .is_err()
        );
        assert!(check_record(6, "Cast", &[Int(1)], 0).is_ok());
        assert!(check_record(6, "Cast", &[Int(9)], 0).is_ok());
        assert!(check_record(6, "Cast", &[Int(7)], 0).is_err());
        assert_eq!(arity("Where"), (3, 3));
        assert_eq!(
            (arity("PRelu"), arity("Equal"), arity("Erf")),
            ((2, 2), (2, 2), (1, 1))
        );
        assert_eq!(
            op_of("Cast", &[Int(9)]),
            GraphOp::Cast { from: 66, to: 100 }
        );
        assert_eq!(
            op_of("Clip", &[Floats(vec![bits(0.5)]), Floats(vec![])]),
            GraphOp::Clip {
                lo: Some(bits(0.5)),
                hi: None
            }
        );
    }

    /// **A Split is one Slice a result** (ADR-0045 amendment of 2026-11-01): the starts run through the sizes, an absent result is
    /// skipped, and a result whose declared shape is not the slice's, or sizes that do not sum to the axis, are refused.
    /// **Mutation caught:** the start of a part not the sum of the sizes before it; a size past the axis accepted.
    #[test]
    fn a_split_is_a_slice_a_result() {
        use OnnxGraphField::{Int, Ints};
        let mut program = program_of(&[&[1, 6, 4], &[1, 1, 4], &[1, 2, 4], &[1, 3, 4]]);
        let mut total = 0;
        let fields = [Int(-2), Ints(vec![1, 2, 3])];
        let handled = expand_node(
            &mut program,
            &GPU_F32_REALIZATIONS,
            0,
            &node_of(vec![0], vec![1, 2, 3]),
            "Split",
            13,
            &fields,
            &mut total,
        )
        .unwrap();
        assert!(handled);
        let starts: Vec<(i64, i64, u32)> = program
            .nodes
            .iter()
            .map(|n| match &n.op {
                GraphOp::Slice {
                    starts,
                    ends,
                    axes,
                    steps,
                } => {
                    assert_eq!(
                        (axes.as_slice(), steps.as_slice()),
                        (&[1_i64][..], &[1_i64][..])
                    );
                    (starts[0], ends[0], n.result)
                }
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(starts, [(0, 1, 1), (1, 3, 2), (3, 6, 3)]);
        assert_eq!(total, 4 + 8 + 12);
        // the middle result unused: skipped, the others unchanged
        let mut skipping = program_of(&[&[1, 6, 4], &[1, 1, 4], &[1, 2, 4], &[1, 3, 4]]);
        assert!(
            expand_node(
                &mut skipping,
                &GPU_F32_REALIZATIONS,
                0,
                &node_of(vec![0], vec![1, ABSENT, 3]),
                "Split",
                13,
                &fields,
                &mut 0
            )
            .unwrap()
        );
        assert_eq!(skipping.nodes.len(), 2);
        // a declared shape that is not the slice's
        let mut wrong = program_of(&[&[1, 6, 4], &[1, 2, 4], &[1, 2, 4], &[1, 3, 4]]);
        assert!(
            expand_node(
                &mut wrong,
                &GPU_F32_REALIZATIONS,
                0,
                &node_of(vec![0], vec![1, 2, 3]),
                "Split",
                13,
                &fields,
                &mut 0
            )
            .is_err()
        );
        // sizes that do not sum to the axis
        let mut short = program_of(&[&[1, 6, 4], &[1, 1, 4], &[1, 2, 4], &[1, 2, 4]]);
        let short_fields = [Int(1), Ints(vec![1, 2, 2])];
        assert!(
            expand_node(
                &mut short,
                &GPU_F32_REALIZATIONS,
                0,
                &node_of(vec![0], vec![1, 2, 3]),
                "Split",
                13,
                &short_fields,
                &mut 0
            )
            .is_err()
        );
        // version 4 has no Split
        assert!(!GPU_F32_REALIZATIONS.at(4).realizes("Split", 66));
        assert!(GPU_F32_REALIZATIONS.at(5).realizes("Split", 66));
    }

    /// **A Softmax-13 over an axis that is not the last is a swap, the last-axis softmax and the swap back**; over the last axis,
    /// or as version 11, it is an ordinary node.
    /// **Mutation caught:** the swap not undone; a version 11 node expanded.
    #[test]
    fn a_softmax_over_another_axis_is_swapped_to_the_last() {
        use OnnxGraphField::Int;
        let mut program = program_of(&[&[2, 3, 4], &[2, 3, 4]]);
        let mut total = 0;
        assert!(
            expand_node(
                &mut program,
                &GPU_F32_REALIZATIONS,
                0,
                &node_of(vec![0], vec![1]),
                "Softmax",
                13,
                &[Int(1)],
                &mut total
            )
            .unwrap()
        );
        assert_eq!(program.nodes.len(), 3);
        assert_eq!(program.dims.len(), 4);
        assert_eq!(program.dims[2], dims(&[2, 4, 3]));
        assert_eq!(
            program.nodes[0].op,
            GraphOp::Transpose {
                perm: vec![0, 2, 1]
            }
        );
        assert_eq!(program.nodes[1].op, GraphOp::Softmax);
        assert_eq!(
            (program.nodes[1].operands.clone(), program.nodes[1].result),
            (vec![2], 3)
        );
        assert_eq!(
            program.nodes[2].op,
            GraphOp::Transpose {
                perm: vec![0, 2, 1]
            }
        );
        assert_eq!(
            (program.nodes[2].operands.clone(), program.nodes[2].result),
            (vec![3], 1)
        );
        for fields in [[Int(2)], [Int(-1)]] {
            let mut last = program_of(&[&[2, 3, 4], &[2, 3, 4]]);
            assert!(
                !expand_node(
                    &mut last,
                    &GPU_F32_REALIZATIONS,
                    0,
                    &node_of(vec![0], vec![1]),
                    "Softmax",
                    13,
                    &fields,
                    &mut 0
                )
                .unwrap()
            );
            assert!(last.nodes.is_empty());
        }
        let mut eleven = program_of(&[&[2, 3, 4], &[2, 3, 4]]);
        assert!(
            !expand_node(
                &mut eleven,
                &GPU_F32_REALIZATIONS,
                0,
                &node_of(vec![0], vec![1]),
                "Softmax",
                11,
                &[Int(1)],
                &mut 0
            )
            .unwrap()
        );
    }

    /// **The version 2 table realizes the three on f32 and nothing else changes for version 1**.
    #[test]
    fn the_version_two_table_adds_exactly_the_three() {
        for name in ["Concat", "Mul", "Slice"] {
            assert!(GPU_F32_REALIZATIONS.at(2).realizes(name, 66), "{name}");
            assert!(!GPU_F32_REALIZATIONS.at(2).realizes(name, 80), "{name}");
            assert!(!GPU_F32_REALIZATIONS.at(1).realizes(name, 66), "{name}");
        }
        let admitted = |profile: u32| {
            GPU_F32_REALIZATIONS
                .entries
                .iter()
                .filter(|entry| entry.2 <= profile)
                .count()
        };
        assert_eq!(admitted(2), admitted(1) + 3);
    }
}

#[cfg(test)]
mod linear_resize_tests {
    use super::*;

    /// The taps of an axis as `(first, second, first weight bits, second weight bits)`.
    fn taps(extent: u64, result: u64, scale: f32) -> Vec<(u64, u64, u32, u32)> {
        resize_linear_axis(extent, result, scale)
            .expect("taps")
            .iter()
            .map(|tap| {
                (
                    tap.first,
                    tap.second,
                    tap.first_weight.to_bits(),
                    tap.second_weight.to_bits(),
                )
            })
            .collect()
    }

    const HALF: u32 = 0x3F00_0000;
    const QUARTER: u32 = 0x3E80_0000;
    const THREE_QUARTERS: u32 = 0x3F40_0000;
    /// The binary32 nearest one third and two thirds.
    const THIRD: u32 = 0x3EAA_AAAB;
    const TWO_THIRDS: u32 = 0x3F2A_AAAB;

    /// **The taps of an axis are the half-pixel coordinate's two neighbours and its distance to each**: held to the axis
    /// at both ends, a coordinate on an element or at an end reading that element twice by one half, the weights
    /// rounded once to binary32.
    /// **Mutations caught:** the asymmetric coordinate (`i / scale`); the coordinate not held to the axis; the two
    /// weights swapped; a coordinate on an element reading its neighbour by a zero weight.
    #[test]
    fn the_taps_of_an_axis_follow_the_half_pixel_coordinate() {
        // twice three elements: -0.25, 0.25, 0.75, 1.25, 1.75, 2.25
        assert_eq!(
            taps(3, 6, 2.0),
            [
                (0, 0, HALF, HALF),
                (0, 1, THREE_QUARTERS, QUARTER),
                (0, 1, QUARTER, THREE_QUARTERS),
                (1, 2, THREE_QUARTERS, QUARTER),
                (1, 2, QUARTER, THREE_QUARTERS),
                (2, 2, HALF, HALF),
            ]
        );
        // half of four: 0.5 and 2.5, each between two elements
        assert_eq!(taps(4, 2, 0.5), [(0, 1, HALF, HALF), (2, 3, HALF, HALF)]);
        // three times three: -1/3, 0, 1/3, 2/3, 1, 4/3, 5/3, 2, 7/3; the second, fifth and eighth lie on an element
        assert_eq!(
            taps(3, 9, 3.0),
            [
                (0, 0, HALF, HALF),
                (0, 0, HALF, HALF),
                (0, 1, TWO_THIRDS, THIRD),
                (0, 1, THIRD, TWO_THIRDS),
                (1, 1, HALF, HALF),
                (1, 2, TWO_THIRDS, THIRD),
                (1, 2, THIRD, TWO_THIRDS),
                (2, 2, HALF, HALF),
                (2, 2, HALF, HALF),
            ]
        );
        // one element: every coordinate is it
        assert_eq!(taps(1, 3, 3.0), [(0, 0, HALF, HALF); 3]);
        // a scale of one: the elements themselves
        assert_eq!(
            taps(3, 3, 1.0),
            [(0, 0, HALF, HALF), (1, 1, HALF, HALF), (2, 2, HALF, HALF)]
        );
        for scale in [0.0, -2.0, f32::NAN, f32::INFINITY] {
            assert!(resize_linear_axis(3, 6, scale).is_none(), "{scale}");
        }
        assert!(resize_linear_axis(0, 6, 2.0).is_none());
    }

    /// **A result element is the two rows' sums, then theirs**: `(a00 * wx0 + a01 * wx1) * wy0 + (a10 * wx0 + a11 * wx1) *
    /// wy1`, every product and sum rounded to binary32, against a restatement over taps written out by hand. An
    /// element a coordinate lies on comes back as it is, an infinity included; a scale of one is the plane.
    /// **Mutations caught:** the columns summed before the rows; a tap's two weights swapped; the sums taken in
    /// binary64.
    #[test]
    fn a_plane_is_summed_rows_first_in_binary32() {
        // values whose products round: each sum order gives other bits
        let x = [1.000_000_1_f32, 3.333_333_3, -7.777_777_7e-3, 1.677_721_7e7];
        let hand: [(usize, usize, f32, f32); 4] = [
            (0, 0, 0.5, 0.5),
            (0, 1, 0.75, 0.25),
            (0, 1, 0.25, 0.75),
            (1, 1, 0.5, 0.5),
        ];
        let mut expected = Vec::new();
        for (r0, r1, wy0, wy1) in hand {
            for (c0, c1, wx0, wx1) in hand {
                let upper: f32 = x[r0 * 2 + c0] * wx0 + x[r0 * 2 + c1] * wx1;
                let lower: f32 = x[r1 * 2 + c0] * wx0 + x[r1 * 2 + c1] * wx1;
                expected.push((upper * wy0 + lower * wy1).to_bits());
            }
        }
        let axis = resize_linear_axis(2, 4, 2.0).expect("taps");
        let bits = |plane: Vec<f32>| -> Vec<u32> { plane.iter().map(|v| v.to_bits()).collect() };
        let actual = bits(resize_linear_plane(&x, 2, &axis, &axis));
        assert_eq!(actual, expected);
        // the other association is other bits somewhere, so the order is held by the comparison above
        let columns_first: Vec<u32> = hand
            .iter()
            .flat_map(|(r0, r1, wy0, wy1)| {
                hand.iter().map(move |(c0, c1, wx0, wx1)| {
                    let left: f32 = x[r0 * 2 + c0] * wy0 + x[r1 * 2 + c0] * wy1;
                    let right: f32 = x[r0 * 2 + c1] * wy0 + x[r1 * 2 + c1] * wy1;
                    (left * wx0 + right * wx1).to_bits()
                })
            })
            .collect();
        assert_ne!(columns_first, expected);

        // an infinity at a corner stays one where the coordinate lies on it, and spreads to what reads it
        let x = [f32::INFINITY, 1.0, 2.0, f32::NEG_INFINITY];
        let out = resize_linear_plane(&x, 2, &axis, &axis);
        assert_eq!(out[0], f32::INFINITY);
        assert_eq!(out[15], f32::NEG_INFINITY);
        assert_eq!(out[1], f32::INFINITY);
        assert!(out[5].is_nan(), "both infinities meet: {}", out[5]);
        assert_eq!(out[3].to_bits(), 1.0_f32.to_bits());
        assert_eq!(out[12].to_bits(), 2.0_f32.to_bits());

        // a scale of one: the plane's own bits, a NaN a NaN
        let x = [
            1.5_f32,
            -0.0,
            f32::INFINITY,
            3.0e-30,
            f32::MAX,
            f32::MIN_POSITIVE * 2.0,
        ];
        let rows = resize_linear_axis(2, 2, 1.0).expect("rows");
        let columns = resize_linear_axis(3, 3, 1.0).expect("columns");
        assert_eq!(
            bits(resize_linear_plane(&x, 3, &rows, &columns)),
            bits(x.to_vec())
        );
        let nan = resize_linear_plane(&[f32::NAN, 1.0], 2, &rows[..1], &columns[..2]);
        assert!(nan[0].is_nan() && nan[1] == 1.0);

        // a rectangle: three rows of two become six rows of four, each element from its own row and column taps
        let x = [0.0_f32, 1.0, 10.0, 11.0, 20.0, 21.0];
        let rows = resize_linear_axis(3, 6, 2.0).expect("rows");
        let out = resize_linear_plane(&x, 2, &rows, &axis);
        assert_eq!(out.len(), 24);
        // row 1 is 0.75 of row 0 and 0.25 of row 1, column 1 the same of the columns: (0.25) * 0.75 + (10.25) * 0.25
        assert_eq!(out[4 + 1], 2.75);
        assert_eq!(out[5 * 4 + 2], 20.75);
    }

    /// **A NaN's payload is the first NaN operand's, in the definition's order**: across a row, then between the rows; a
    /// signalling one comes back quiet, an infinity less an infinity is the device's own NaN, and every number is the
    /// plane's.
    /// **Mutations caught:** the operands of either sum exchanged; `invalid` answered for an operand's NaN; a second plane
    /// read from the first.
    #[test]
    fn a_nan_of_a_linear_resize_is_its_first_operands() {
        const INVALID: u32 = 0xffc0_0000;
        let nan = |payload: u32| f32::from_bits(0x7fc0_0000 | payload);
        let of = |x: &[f32], dims: [u64; 2], out: [u64; 2], scales: [f32; 2]| {
            resize_linear_bits(x, dims, out, scales, INVALID).expect("whole planes")
        };
        // one row of two: the second and the third result read both elements
        let row = |a: f32, b: f32| of(&[a, b], [1, 2], [1, 4], [1.0, 2.0]);
        let (one, two) = (nan(1).to_bits(), nan(2).to_bits());
        assert_eq!(row(nan(1), nan(2)), [one, one, one, two]);
        assert_eq!(row(3.0, nan(2)), [3.0_f32.to_bits(), two, two, two]);
        let signalling = f32::from_bits(0xff80_0007);
        assert_eq!(row(signalling, 1.0)[1], 0xffc0_0007);
        let infinities = row(f32::INFINITY, f32::NEG_INFINITY);
        assert_eq!(infinities[1..3], [INVALID; 2]);
        // one column of two, then two planes of it: the upper row's before the lower row's
        let column = [nan(1), nan(2), 1.0, 5.0];
        let four = [1.0_f32, 2.0, 4.0, 5.0].map(f32::to_bits);
        assert_eq!(
            of(&column, [2, 1], [4, 1], [2.0, 1.0]),
            [[one, one, one, two], four].concat()
        );
        assert!(resize_linear_bits(&[1.0; 3], [1, 2], [1, 4], [1.0, 2.0], INVALID).is_none());
    }

    /// **The record of a linear Resize is a version 8 record**: `linear` over `half_pixel`, whatever its
    /// `nearest_mode`, scaling the plane alone; below version 8 the record is refused, and the nearest record is the
    /// same at every version.
    /// **Mutations caught:** the linear mode admitted below version 8; over asymmetric coordinates; with a scaled
    /// channel axis; `nearest_mode` checked for it.
    #[test]
    fn the_record_of_a_linear_resize_is_checked() {
        use OnnxGraphField::{Float, Floats, Int, Spelling};
        let record = |transformation: &str, mode: &str, nearest: &str, scales: [f32; 4]| {
            vec![
                Spelling(transformation.to_owned()),
                Float(CUBIC_DEFAULT),
                Int(0),
                Float(0),
                Spelling(mode.to_owned()),
                Spelling(nearest.to_owned()),
                Floats(Vec::new()),
                Floats(scales.iter().map(|s| s.to_bits()).collect()),
            ]
        };
        let twice = [1.0, 1.0, 2.0, 2.0];
        let check =
            |profile: u32, fields: &[OnnxGraphField]| check_record(profile, "Resize", fields, 3);
        let not_admitted = |field| Err(GraphRefusal::RecordNotAdmitted { record: 3, field });
        let linear = record("half_pixel", "linear", "round_prefer_floor", twice);
        assert_eq!(check(8, &linear), Ok(()));
        assert_eq!(check(7, &linear), not_admitted(0));
        assert_eq!(check(1, &linear), not_admitted(0));
        assert_eq!(
            check(7, &record("asymmetric", "linear", "floor", twice)),
            not_admitted(4)
        );
        assert_eq!(
            check(8, &record("asymmetric", "linear", "floor", twice)),
            not_admitted(0)
        );
        assert_eq!(
            check(8, &record("align_corners", "linear", "floor", twice)),
            not_admitted(0)
        );
        assert_eq!(
            check(8, &record("half_pixel", "cubic", "floor", twice)),
            not_admitted(0)
        );
        assert_eq!(
            check(8, &record("asymmetric", "cubic", "floor", twice)),
            not_admitted(4)
        );
        for scales in [[1.0, 2.0, 2.0, 2.0], [2.0, 1.0, 2.0, 2.0]] {
            assert_eq!(
                check(8, &record("half_pixel", "linear", "floor", scales)),
                not_admitted(7)
            );
        }
        let mut rank_three = linear.clone();
        rank_three[7] = Floats(vec![1.0_f32.to_bits(); 3]);
        assert_eq!(check(8, &rank_three), not_admitted(7));
        // the nearest record: every version, any axis scaled
        let nearest = record("asymmetric", "nearest", "floor", [1.0, 2.0, 2.0, 2.0]);
        for profile in [1, 7, 8] {
            assert_eq!(check(profile, &nearest), Ok(()), "{profile}");
        }
        assert_eq!(
            check(
                8,
                &record("asymmetric", "nearest", "round_prefer_floor", twice)
            ),
            not_admitted(5)
        );
    }
}
