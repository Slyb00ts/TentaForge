// =============================================================================
// File: graph_ops_tests.rs
// Description: One small ONNX document per operation the Metal graph programs run beyond version 1, built into a head by the host compiler, loaded and run through the plugin words and judged against the CPU reference.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_ops -- --ignored --nocapture
// =============================================================================

//! A case passes when every element is the reference's bit for bit, or within the case's own bound
//! in units in the last place (a transcendental computed in f32 on the GPU against the reference's
//! binary64), or a subnormal the GPU flushed. The documents are written with the same minimal
//! protobuf writer the host compiler's tests use.

use crate::graph_device_tests::{floats, signed, ulps, with_cpu_session, with_session};
use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
use tenta_serving::graph::{GraphSession, HostTensor};

fn varint(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

fn ld(number: u64, payload: &[u8]) -> Vec<u8> {
    [
        varint(number << 3 | 2),
        varint(payload.len() as u64),
        payload.to_vec(),
    ]
    .concat()
}

fn vi(number: u64, value: u64) -> Vec<u8> {
    [varint(number << 3), varint(value)].concat()
}

const DTYPE_F32: u64 = 1;
const DTYPE_I64: u64 = 7;

pub(crate) fn value_info(name: &str, dims: &[u64]) -> Vec<u8> {
    let shape: Vec<u8> = dims.iter().flat_map(|d| ld(1, &vi(1, *d))).collect();
    let tensor_type = [vi(1, DTYPE_F32), ld(2, &shape)].concat();
    [ld(1, name.as_bytes()), ld(2, &ld(1, &tensor_type))].concat()
}

pub(crate) fn int_attribute(name: &str, value: i64) -> Vec<u8> {
    [ld(1, name.as_bytes()), vi(3, value as u64), vi(20, 2)].concat()
}

pub(crate) fn node(op: &str, inputs: &[&str], outputs: &[&str], attributes: &[Vec<u8>]) -> Vec<u8> {
    let mut body: Vec<u8> = inputs.iter().flat_map(|i| ld(1, i.as_bytes())).collect();
    body.extend(outputs.iter().flat_map(|o| ld(2, o.as_bytes())));
    body.extend(ld(3, b"n0"));
    body.extend(ld(4, op.as_bytes()));
    body.extend(attributes.iter().flat_map(|a| ld(5, a)));
    body
}

fn tensor(name: &str, dtype: u64, dims: &[u64], raw: &[u8]) -> Vec<u8> {
    let mut body: Vec<u8> = dims.iter().flat_map(|d| vi(1, *d)).collect();
    body.extend(vi(2, dtype));
    body.extend(ld(8, name.as_bytes()));
    body.extend(ld(9, raw));
    body
}

pub(crate) fn ints_attribute(name: &str, values: &[i64]) -> Vec<u8> {
    let mut body = ld(1, name.as_bytes());
    body.extend(values.iter().flat_map(|v| vi(8, *v as u64)));
    body.extend(vi(20, 7));
    body
}

pub(crate) fn float_attribute(name: &str, value: f32) -> Vec<u8> {
    [
        ld(1, name.as_bytes()),
        varint(2 << 3 | 5),
        value.to_le_bytes().to_vec(),
        vi(20, 1),
    ]
    .concat()
}

/// `count` deterministic weights in (-1, 1), seeded.
pub(crate) fn weights(seed: u32, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let h = (i as u32 + 1)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40_503));
            ((h >> 8) % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

pub(crate) fn int64s(name: &str, values: &[i64]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(name, DTYPE_I64, &[values.len() as u64], &raw)
}

pub(crate) fn floats_init(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(name, DTYPE_F32, dims, &raw)
}

pub(crate) fn model(
    nodes: &[Vec<u8>],
    initializers: &[Vec<u8>],
    inputs: &[Vec<u8>],
    output: &[u8],
    opset: u64,
) -> Vec<u8> {
    let mut graph: Vec<u8> = nodes.iter().flat_map(|n| ld(1, n)).collect();
    graph.extend(ld(2, b"g"));
    graph.extend(initializers.iter().flat_map(|t| ld(5, t)));
    graph.extend(inputs.iter().flat_map(|i| ld(11, i)));
    graph.extend(ld(12, output));
    [
        vi(1, 6),
        ld(8, &[ld(1, b""), vi(2, opset)].concat()),
        ld(7, &graph),
    ]
    .concat()
}

pub(crate) fn string_attribute(name: &str, value: &str) -> Vec<u8> {
    [ld(1, name.as_bytes()), ld(4, value.as_bytes()), vi(20, 3)].concat()
}

pub(crate) fn tensor_attribute(name: &str, tensor_body: &[u8]) -> Vec<u8> {
    [ld(1, name.as_bytes()), ld(5, tensor_body), vi(20, 4)].concat()
}

/// A value-info of `dtype`.
pub(crate) fn typed_info(name: &str, dtype: u64, dims: &[u64]) -> Vec<u8> {
    let shape: Vec<u8> = dims.iter().flat_map(|d| ld(1, &vi(1, *d))).collect();
    let tensor_type = [vi(1, dtype), ld(2, &shape)].concat();
    [ld(1, name.as_bytes()), ld(2, &ld(1, &tensor_type))].concat()
}

/// One case: a label, its document and the bound in ulp its elements may differ by.
struct Case {
    label: &'static str,
    document: Vec<u8>,
    ulp: u64,
}

fn cases() -> Vec<Case> {
    vec![
        // Version 2.
        Case {
            label: "mul broadcast",
            document: model(
                &[node("Mul", &["x", "w"], &["y"], &[])],
                &[floats_init("w", &[1, 2, 1, 1], &[2.0, -3.0])],
                &[value_info("x", &[1, 2, 3, 4])],
                &value_info("y", &[1, 2, 3, 4]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "concat axis -3 with a weight",
            document: model(
                &[node(
                    "Concat",
                    &["a", "b", "w"],
                    &["y"],
                    &[int_attribute("axis", -3)],
                )],
                &[floats_init("w", &[1, 1, 3, 4], &[0.5; 12])],
                &[
                    value_info("a", &[1, 2, 3, 4]),
                    value_info("b", &[1, 3, 3, 4]),
                ],
                &value_info("y", &[1, 6, 3, 4]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "concat axis 3",
            document: model(
                &[node(
                    "Concat",
                    &["a", "b"],
                    &["y"],
                    &[int_attribute("axis", 3)],
                )],
                &[],
                &[
                    value_info("a", &[1, 2, 3, 4]),
                    value_info("b", &[1, 2, 3, 5]),
                ],
                &value_info("y", &[1, 2, 3, 9]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "slice strided",
            document: model(
                &[node("Slice", &["x", "s", "e", "a", "t"], &["y"], &[])],
                &[
                    int64s("s", &[0, 1]),
                    int64s("e", &[i64::MAX, 7]),
                    int64s("a", &[2, -1]),
                    int64s("t", &[2, 3]),
                ],
                &[value_info("x", &[1, 3, 16, 16])],
                &value_info("y", &[1, 3, 8, 2]),
                11,
            ),
            ulp: 0,
        },
        // Version 3.
        Case {
            label: "hardsigmoid",
            document: model(
                &[node(
                    "HardSigmoid",
                    &["x"],
                    &["y"],
                    &[float_attribute("alpha", 0.2), float_attribute("beta", 0.5)],
                )],
                &[],
                &[value_info("x", &[1, 3, 8, 8])],
                &value_info("y", &[1, 3, 8, 8]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "batchnormalization",
            document: model(
                &[node(
                    "BatchNormalization",
                    &["x", "scale", "b", "mean", "var"],
                    &["y"],
                    &[float_attribute("epsilon", 1e-3)],
                )],
                &[
                    floats_init("scale", &[3], &[1.5, -2.0, 0.75]),
                    floats_init("b", &[3], &[0.1, -0.2, 0.3]),
                    floats_init("mean", &[3], &[0.5, -1.5, 2.0]),
                    floats_init("var", &[3], &[1.0, 2.5, 0.125]),
                ],
                &[value_info("x", &[2, 3, 5, 5])],
                &value_info("y", &[2, 3, 5, 5]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "globalaveragepool",
            document: model(
                &[node("GlobalAveragePool", &["x"], &["y"], &[])],
                &[],
                &[value_info("x", &[2, 3, 7, 5])],
                &value_info("y", &[2, 3, 1, 1]),
                11,
            ),
            // Owner exception (2026-11-05, TF-P02-104): the Apple GlobalAveragePool sums in a fixed tree, the CPU
            // plugin in row-major order, so the means differ in the last bits (measured 4 ulp); bounded at 8.
            ulp: 8,
        },
        Case {
            label: "convtranspose with a bias",
            document: model(
                &[node(
                    "ConvTranspose",
                    &["x", "wt", "cb"],
                    &["y"],
                    &[ints_attribute("strides", &[2, 2])],
                )],
                &[
                    floats_init("wt", &[3, 2, 2, 2], &weights(1, 24)),
                    floats_init("cb", &[2], &[0.25, -0.25]),
                ],
                &[value_info("x", &[1, 3, 4, 4])],
                &value_info("y", &[1, 2, 8, 8]),
                11,
            ),
            ulp: 0,
        },
        // The matrix-unit pointwise convolution: Conv is held to its dot bound, and a sum in another
        // order is within a few ulps of a result of ordinary size and many ulps of one that cancels,
        // so the allowance is wide; a wrong index or tile edge is out by whole values.
        Case {
            label: "pointwise conv with a bias, one partial tile",
            document: model(
                &[node("Conv", &["x", "pw", "pb"], &["y"], &[])],
                &[
                    floats_init("pw", &[32, 16, 1, 1], &weights(3, 512)),
                    floats_init("pb", &[32], &weights(4, 32)),
                ],
                &[value_info("x", &[1, 16, 4, 8])],
                &value_info("y", &[1, 32, 4, 8]),
                11,
            ),
            ulp: 20_000,
        },
        Case {
            label: "pointwise conv, two batches, two co tiles",
            document: model(
                &[node("Conv", &["x", "pw"], &["y"], &[])],
                &[floats_init("pw", &[80, 24, 1, 1], &weights(5, 1920))],
                &[value_info("x", &[2, 24, 2, 8])],
                &value_info("y", &[2, 80, 2, 8]),
                11,
            ),
            ulp: 20_000,
        },
        Case {
            label: "1-D conv with taps, dilation and a bias on the matrix units",
            document: model(
                &[node(
                    "Conv",
                    &["x", "tw", "tb"],
                    &["y"],
                    &[
                        ints_attribute("pads", &[2, 2]),
                        ints_attribute("dilations", &[2]),
                    ],
                )],
                &[
                    floats_init("tw", &[32, 8, 3], &weights(6, 768)),
                    floats_init("tb", &[32], &weights(7, 32)),
                ],
                &[value_info("x", &[2, 8, 48])],
                &value_info("y", &[2, 32, 48]),
                11,
            ),
            ulp: 20_000,
        },
        Case {
            label: "matmul in tiles: edges of m, n and k, three batches",
            document: model(
                &[node("MatMul", &["x", "mw"], &["y"], &[])],
                &[floats_init("mw", &[3, 37, 70], &weights(8, 3 * 37 * 70))],
                &[value_info("x", &[3, 40, 37])],
                &value_info("y", &[3, 40, 70]),
                9,
            ),
            ulp: 0,
        },
        Case {
            label: "the four chained",
            document: model(
                &[
                    node(
                        "BatchNormalization",
                        &["x", "scale", "b", "mean", "var"],
                        &["bn"],
                        &[float_attribute("epsilon", 1e-3)],
                    ),
                    node(
                        "HardSigmoid",
                        &["bn"],
                        &["hs"],
                        &[float_attribute("alpha", 0.25), float_attribute("beta", 0.5)],
                    ),
                    node(
                        "ConvTranspose",
                        &["hs", "wt", "cb"],
                        &["ct"],
                        &[ints_attribute("strides", &[2, 2])],
                    ),
                    node("GlobalAveragePool", &["ct"], &["y"], &[]),
                ],
                &[
                    floats_init("scale", &[3], &[1.0, 2.0, 3.0]),
                    floats_init("b", &[3], &[0.0; 3]),
                    floats_init("mean", &[3], &[0.5; 3]),
                    floats_init("var", &[3], &[1.0; 3]),
                    floats_init("wt", &[3, 2, 2, 2], &weights(2, 24)),
                    floats_init("cb", &[2], &[0.25, -0.25]),
                ],
                &[value_info("x", &[1, 3, 4, 4])],
                &value_info("y", &[1, 2, 1, 1]),
                11,
            ),
            // The same exception: the chain ends in a GlobalAveragePool (measured 5 ulp); bounded at 8.
            ulp: 8,
        },
        // Version 4.
        Case {
            label: "sub and div broadcast",
            document: model(
                &[
                    node("Sub", &["x", "m"], &["d"], &[]),
                    node("Div", &["d", "s"], &["y"], &[]),
                ],
                &[
                    floats_init("m", &[1, 3, 1, 1], &[0.5, -1.0, 2.0]),
                    floats_init("s", &[1, 3, 1, 1], &[2.0, 4.0, 0.5]),
                ],
                &[value_info("x", &[2, 3, 4, 4])],
                &value_info("y", &[2, 3, 4, 4]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "pow two and sqrt",
            document: model(
                &[
                    node("Pow", &["x", "two"], &["p"], &[]),
                    node("Sqrt", &["p"], &["y"], &[]),
                ],
                &[floats_init("two", &[], &[2.0])],
                &[value_info("x", &[1, 2, 5, 5])],
                &value_info("y", &[1, 2, 5, 5]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "reducemean last axis",
            document: model(
                &[node(
                    "ReduceMean",
                    &["x"],
                    &["y"],
                    &[ints_attribute("axes", &[-1])],
                )],
                &[],
                &[value_info("x", &[2, 3, 7])],
                &value_info("y", &[2, 3, 1]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "softmax last axis",
            document: model(
                &[node(
                    "Softmax",
                    &["x"],
                    &["y"],
                    &[int_attribute("axis", -1)],
                )],
                &[],
                &[value_info("x", &[2, 3, 9])],
                &value_info("y", &[2, 3, 9]),
                11,
            ),
            ulp: 4,
        },
        Case {
            label: "matmul of one row: a classifier's head, 1280 by 8",
            document: model(
                &[node("MatMul", &["x", "w"], &["y"], &[])],
                &[floats_init("w", &[1280, 8], &weights(11, 1280 * 8))],
                &[value_info("x", &[1, 1280])],
                &value_info("y", &[1, 8]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "matmul of one row: chunk and column-block edges, two batches",
            document: model(
                &[node("MatMul", &["x", "w"], &["y"], &[])],
                &[floats_init(
                    "w",
                    &[2, 1000, 13],
                    &weights(12, 2 * 1000 * 13),
                )],
                &[value_info("x", &[2, 1, 1000])],
                &value_info("y", &[2, 1, 13]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "matmul of one row: a broadcast weight, a sum past a multiple of eight",
            document: model(
                &[node("MatMul", &["x", "w"], &["y"], &[])],
                &[floats_init("w", &[1001, 13], &weights(13, 1001 * 13))],
                &[value_info("x", &[2, 1, 1001])],
                &value_info("y", &[2, 1, 13]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "matmul with a broadcast weight",
            document: model(
                &[node("MatMul", &["x", "w"], &["y"], &[])],
                &[floats_init("w", &[5, 4], &weights(3, 20))],
                &[value_info("x", &[2, 3, 6, 5])],
                &value_info("y", &[2, 3, 6, 4]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "averagepool",
            document: model(
                &[node(
                    "AveragePool",
                    &["x"],
                    &["y"],
                    &[
                        ints_attribute("kernel_shape", &[2, 2]),
                        ints_attribute("strides", &[2, 2]),
                    ],
                )],
                &[],
                &[value_info("x", &[1, 3, 8, 8])],
                &value_info("y", &[1, 3, 4, 4]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "squeeze and unsqueeze",
            document: model(
                &[
                    node("Squeeze", &["x", "sa"], &["s"], &[]),
                    node("Unsqueeze", &["s", "ua"], &["y"], &[]),
                ],
                &[int64s("sa", &[1]), int64s("ua", &[0])],
                &[value_info("x", &[2, 1, 4])],
                &value_info("y", &[1, 2, 4]),
                13,
            ),
            ulp: 0,
        },
        // Version 5.
        Case {
            label: "softmax-13 on a middle axis",
            document: model(
                &[node("Softmax", &["x"], &["y"], &[int_attribute("axis", 1)])],
                &[],
                &[value_info("x", &[2, 5, 3])],
                &value_info("y", &[2, 5, 3]),
                13,
            ),
            ulp: 4,
        },
        Case {
            label: "split-13 along an axis",
            document: model(
                &[node(
                    "Split",
                    &["x", "sizes"],
                    &["a", "b"],
                    &[int_attribute("axis", 1)],
                )],
                &[int64s("sizes", &[2, 4])],
                &[value_info("x", &[2, 6, 3])],
                &value_info("b", &[2, 4, 3]),
                13,
            ),
            ulp: 0,
        },
        // Version 6.
        Case {
            label: "erf",
            document: model(
                &[node("Erf", &["x"], &["y"], &[])],
                &[],
                &[value_info("x", &[2, 3, 8, 8])],
                &value_info("y", &[2, 3, 8, 8]),
                19,
            ),
            ulp: 0,
        },
        Case {
            label: "tanh",
            document: model(
                &[node("Tanh", &["x"], &["y"], &[])],
                &[],
                &[value_info("x", &[2, 3, 8, 8])],
                &value_info("y", &[2, 3, 8, 8]),
                19,
            ),
            ulp: 8,
        },
        Case {
            label: "sin",
            document: model(
                &[node("Sin", &["x"], &["y"], &[])],
                &[],
                &[value_info("x", &[2, 3, 8, 8])],
                &value_info("y", &[2, 3, 8, 8]),
                19,
            ),
            ulp: 8,
        },
        Case {
            label: "cos",
            document: model(
                &[node("Cos", &["x"], &["y"], &[])],
                &[],
                &[value_info("x", &[2, 3, 8, 8])],
                &value_info("y", &[2, 3, 8, 8]),
                19,
            ),
            ulp: 8,
        },
        Case {
            label: "exp",
            document: model(
                &[node("Exp", &["x"], &["y"], &[])],
                &[],
                &[value_info("x", &[2, 3, 8, 8])],
                &value_info("y", &[2, 3, 8, 8]),
                19,
            ),
            ulp: 8,
        },
        Case {
            label: "an elementwise chain with broadcast operands",
            document: model(
                &[
                    node("Sub", &["x", "m"], &["a"], &[]),
                    node("Mul", &["a", "s"], &["b"], &[]),
                    node("Add", &["b", "one"], &["c"], &[]),
                    node("Relu", &["c"], &["d"], &[]),
                    node("Div", &["two", "d"], &["e"], &[]),
                    node("Sqrt", &["e"], &["y"], &[]),
                ],
                &[
                    floats_init("m", &[1, 3, 1, 1], &[0.5, -1.0, 2.0]),
                    floats_init(
                        "s",
                        &[1, 1, 1, 8],
                        &[2.0, 4.0, 0.5, 1.5, -2.0, 3.0, 0.25, 1.0],
                    ),
                    floats_init("one", &[], &[1.0]),
                    floats_init("two", &[], &[2.0]),
                ],
                &[value_info("x", &[2, 3, 8, 8])],
                &value_info("y", &[2, 3, 8, 8]),
                11,
            ),
            ulp: 0,
        },
        Case {
            label: "reciprocal",
            document: model(
                &[node("Reciprocal", &["x"], &["y"], &[])],
                &[],
                &[value_info("x", &[2, 3, 8, 8])],
                &value_info("y", &[2, 3, 8, 8]),
                19,
            ),
            ulp: 0,
        },
        Case {
            label: "softplus",
            document: model(
                &[node("Softplus", &["x"], &["y"], &[])],
                &[],
                &[value_info("x", &[2, 3, 8, 8])],
                &value_info("y", &[2, 3, 8, 8]),
                19,
            ),
            ulp: 8,
        },
        Case {
            label: "clip both bounds",
            document: model(
                &[node("Clip", &["x", "lo", "hi"], &["y"], &[])],
                &[
                    floats_init("lo", &[], &[-3.5]),
                    floats_init("hi", &[], &[7.25]),
                ],
                &[value_info("x", &[2, 3, 8, 8])],
                &value_info("y", &[2, 3, 8, 8]),
                19,
            ),
            ulp: 0,
        },
        Case {
            label: "prelu with a per-channel slope",
            document: model(
                &[node("PRelu", &["x", "s"], &["y"], &[])],
                &[floats_init("s", &[1, 3, 1, 1], &[0.25, -0.5, 1.5])],
                &[value_info("x", &[2, 3, 8, 8])],
                &value_info("y", &[2, 3, 8, 8]),
                19,
            ),
            ulp: 0,
        },
        Case {
            label: "where over an equality, broadcast",
            document: model(
                &[
                    node("Equal", &["x", "c"], &["e"], &[]),
                    node("Where", &["e", "a", "b"], &["y"], &[]),
                ],
                &[
                    floats_init("c", &[1, 3, 1, 1], &[0.0, 1.0, 2.0]),
                    floats_init("a", &[2, 3, 1, 1], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                    floats_init("b", &[1], &[-7.0]),
                ],
                &[value_info("x", &[2, 3, 4, 4])],
                &value_info("y", &[2, 3, 4, 4]),
                19,
            ),
            ulp: 0,
        },
        Case {
            label: "cast to bool and back",
            document: model(
                &[
                    node("Cast", &["x"], &["b"], &[int_attribute("to", 9)]),
                    node("Cast", &["b"], &["y"], &[int_attribute("to", 1)]),
                ],
                &[],
                &[value_info("x", &[2, 3, 4, 4])],
                &value_info("y", &[2, 3, 4, 4]),
                19,
            ),
            ulp: 0,
        },
        // Version 7.
        Case {
            label: "pad constant, pad edge, expand and tile",
            document: model(
                &[
                    node(
                        "Pad",
                        &["x", "pads", "cv"],
                        &["p"],
                        &[string_attribute("mode", "constant")],
                    ),
                    node(
                        "Pad",
                        &["p", "pads"],
                        &["q"],
                        &[string_attribute("mode", "edge")],
                    ),
                    node("Expand", &["q", "shape"], &["e"], &[]),
                    node("Tile", &["e", "repeats"], &["y"], &[]),
                ],
                &[
                    int64s("pads", &[0, 0, 1, 0, 0, 2]),
                    floats_init("cv", &[], &[0.5]),
                    int64s("shape", &[2, 4, 12]),
                    int64s("repeats", &[1, 1, 2]),
                ],
                &[value_info("x", &[1, 4, 6])],
                &value_info("y", &[2, 4, 24]),
                19,
            ),
            ulp: 0,
        },
        Case {
            label: "constant of shape added",
            document: model(
                &[
                    node(
                        "ConstantOfShape",
                        &["shape"],
                        &["bias"],
                        &[tensor_attribute(
                            "value",
                            &tensor("", DTYPE_F32, &[1], &1.5_f32.to_le_bytes()),
                        )],
                    ),
                    node("Add", &["x", "bias"], &["y"], &[]),
                ],
                &[int64s("shape", &[1, 6])],
                &[value_info("x", &[1, 6])],
                &value_info("y", &[1, 6]),
                19,
            ),
            ulp: 0,
        },
        Case {
            label: "constant list added",
            document: model(
                &[
                    node("Slice", &["ids", "lo", "hi"], &["head"], &[]),
                    node("Cast", &["head"], &["list"], &[int_attribute("to", 1)]),
                    node("Add", &["x", "list"], &["y"], &[]),
                ],
                &[
                    int64s("ids", &[0, 1, 2, 3, 4, 5, 6, 16_777_217, 8, 9]),
                    int64s("lo", &[5]),
                    int64s("hi", &[9]),
                ],
                &[value_info("x", &[1, 4])],
                &value_info("y", &[1, 4]),
                19,
            ),
            ulp: 0,
        },
        Case {
            label: "layernormalization, reducesum and gemm",
            document: model(
                &[
                    node(
                        "LayerNormalization",
                        &["x", "scale", "bias"],
                        &["ln"],
                        &[float_attribute("epsilon", 1e-6)],
                    ),
                    node(
                        "ReduceSum",
                        &["ln", "axes"],
                        &["rs"],
                        &[int_attribute("keepdims", 0)],
                    ),
                    node(
                        "Gemm",
                        &["rs", "w", "c"],
                        &["y"],
                        &[int_attribute("transB", 1)],
                    ),
                ],
                &[
                    floats_init("scale", &[8], &weights(1, 8)),
                    floats_init("bias", &[8], &weights(2, 8)),
                    int64s("axes", &[-1, 2]),
                    floats_init("w", &[5, 3], &weights(3, 15)),
                    floats_init("c", &[5], &weights(4, 5)),
                ],
                &[value_info("x", &[2, 3, 4, 8])],
                &value_info("y", &[2, 5]),
                19,
            ),
            ulp: 0,
        },
        Case {
            label: "embedding gather with out of range indices",
            document: model(
                &[node("Gather", &["table", "ids"], &["y"], &[])],
                &[floats_init("table", &[40, 6], &weights(5, 240))],
                &[typed_info("ids", 7, &[2, 5])],
                &value_info("y", &[2, 5, 6]),
                13,
            ),
            ulp: 0,
        },
    ]
}

/// A case built into the bytes a plugin loads and the tensors it runs on.
struct Prepared {
    label: &'static str,
    ulp: u64,
    head: Vec<u8>,
    weights: Vec<Vec<u8>>,
    inputs: Vec<HostTensor>,
}

fn prepare(case: Case) -> Prepared {
    let mut construction =
        prepare_onnx_graph(&case.document, Vec::new(), &OnnxGraphAllowance::DEFAULT)
            .unwrap_or_else(|e| panic!("{}: prepare {e:?}", case.label));
    build_onnx_graph(&mut construction)
        .unwrap_or_else(|e| panic!("{}: build {e:?} {:?}", case.label, construction.cause()));
    let artifact = construction.result().expect("the artifact");
    let (head, _) = tenta_execution_artifact::decode_onnx_graph_head(
        artifact.head(),
        artifact.profile(),
        &tenta_execution_artifact::OnnxGraphParseLimits::FIXED,
    )
    .expect("the head decodes");
    let inputs = head
        .inputs
        .iter()
        .enumerate()
        .map(|(k, row)| {
            let dims: Vec<u64> = row.max[..row.rank as usize].to_vec();
            let count = dims.iter().product::<u64>() as usize;
            let bytes = if row.dtype == 98 {
                // indices the table of forty rows takes, one past each end, and the negative ones
                const IDS: [i64; 8] = [0, 39, -1, -40, 40, -41, 17, 3];
                (0..count)
                    .flat_map(|i| IDS[i % IDS.len()].to_le_bytes())
                    .collect()
            } else {
                signed(500 + k as u64, count)
            };
            HostTensor {
                dtype: row.dtype,
                bytes,
                dims,
            }
        })
        .collect();
    Prepared {
        label: case.label,
        ulp: case.ulp,
        head: artifact.head().to_vec(),
        weights: artifact.weights().iter().map(|w| w.to_vec()).collect(),
        inputs,
    }
}

type Outcome = Result<Vec<Vec<u8>>, String>;

/// Loads and runs every prepared case on the session's plugin, one outcome each.
fn run_all(
    session: &mut GraphSession<'_>,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    prepared: &[Prepared],
) -> Vec<Outcome> {
    prepared
        .iter()
        .map(|case| {
            let refs: Vec<&[u8]> = case.weights.iter().map(Vec::as_slice).collect();
            let graph = session
                .load_head(source, &case.head, &refs, 1, 1)
                .map_err(|f| format!("refused at load {:?}", f.cause))?;
            let views: Vec<_> = case
                .inputs
                .iter()
                .enumerate()
                .map(|(k, t)| t.view(u32::try_from(k).expect("port")))
                .collect();
            let answer = session.run(source, &graph, 0, &views);
            session
                .release(source, graph)
                .map_err(|(_, r)| format!("release {r:?}"))?;
            let answer = answer.map_err(|r| format!("run {r:?}"))?;
            Ok(answer.outputs.into_iter().map(|t| t.bytes).collect())
        })
        .collect()
}

#[test]
#[ignore = "runs the per-operation documents on the Metal device through the plugin words"]
fn the_operations_beyond_version_one_match_the_cpu_plugin() {
    let prepared: Vec<Prepared> = cases().into_iter().map(prepare).collect();
    let mut want = Vec::new();
    with_cpu_session(|session, source, _| want = run_all(session, source, &prepared));
    let mut got = Vec::new();
    with_session(|session, source, _| got = run_all(session, source, &prepared));
    let mut failures = Vec::new();
    for ((case, want), got) in prepared.iter().zip(&want).zip(&got) {
        let want = match want {
            Ok(want) => want,
            Err(why) => {
                failures.push(format!("{}: the CPU oracle: {why}", case.label));
                continue;
            }
        };
        let got = match got {
            Ok(got) => got,
            Err(why) => {
                failures.push(format!("{}: {why}", case.label));
                continue;
            }
        };
        let (mut worst, mut identical, mut total) = (0_u64, 0_u64, 0_u64);
        for (g, w) in got
            .iter()
            .flat_map(|t| floats(t))
            .zip(want.iter().flat_map(|t| floats(t)))
        {
            total += 1;
            if g.to_bits() == w.to_bits() {
                identical += 1;
            } else if g == 0.0 && w.is_subnormal() {
            } else {
                worst = worst.max(ulps(g, w));
            }
        }
        eprintln!(
            "{}: {total} elements, {identical} bit-equal, worst {worst} ulp (bound {})",
            case.label, case.ulp
        );
        if got.len() != want.len() || worst > case.ulp {
            failures.push(format!(
                "{}: worst {worst} ulp past {}",
                case.label, case.ulp
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A pick document: `x` of `[rows, width]` into `ArgMax` (`i`, an `int64` `[rows, 1]`) and `ReduceMax` (`v`, an `f32` `[rows, 1]`) over the last axis.
fn pick_document(rows: u64, width: u64) -> Vec<u8> {
    let named = |op: &str, output: &str, attribute: Vec<u8>| {
        [
            ld(1, b"x"),
            ld(2, output.as_bytes()),
            ld(3, op.as_bytes()),
            ld(4, op.as_bytes()),
            ld(5, &attribute),
        ]
        .concat()
    };
    let graph = [
        ld(1, &named("ArgMax", "i", int_attribute("axis", -1))),
        ld(1, &named("ReduceMax", "v", ints_attribute("axes", &[-1]))),
        ld(2, b"g"),
        ld(11, &value_info("x", &[rows, width])),
        ld(12, &typed_info("i", 7, &[rows, 1])),
        ld(12, &value_info("v", &[rows, 1])),
    ]
    .concat();
    [
        vi(1, 6),
        ld(8, &[ld(1, b""), vi(2, 13)].concat()),
        ld(7, &graph),
    ]
    .concat()
}

/// Rows of `width` numbers drawn from a fixed seed: ordinary values, ties, both zeros, both infinities and NaN, and now and then a whole row of one kind.
fn pick_rows(seed: u64, rows: usize, width: usize) -> Vec<Vec<f32>> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..rows)
        .map(|row| match (seed + row as u64) % 11 {
            0 => vec![f32::NAN; width],
            1 => vec![f32::NEG_INFINITY; width],
            2 => vec![-0.0; width],
            3 => vec![1.5; width],
            _ => {
                let mut values: Vec<f32> = (0..width)
                    .map(|_| match next() % 16 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        3 => 0.0,
                        4 => -0.0,
                        5 => 2.0,
                        6 => f32::from_bits(1),
                        7 => -f32::from_bits(0x0040_0000),
                        _ => ((next() >> 40) as i64 - (1 << 23)) as f32 / 65536.0,
                    })
                    .collect();
                if next() % 3 == 0 && width > 2 {
                    // a tie of the largest value at two places
                    let high = f32::from_bits(0x4120_0000);
                    let (a, b) = (next() as usize % width, next() as usize % width);
                    values[a] = high;
                    values[b] = high;
                }
                values
            }
        })
        .collect()
}

/// The picks over `[rows, width]` loaded once on the session's plugin, to be run over any rows of that shape.
struct PickGraph {
    graph: tenta_serving::graph::LoadedGraph,
    rows: usize,
    width: usize,
}

fn load_pick(
    session: &mut GraphSession<'_>,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    rows: usize,
    width: usize,
) -> PickGraph {
    let prepared = prepare(Case {
        label: "pick",
        document: pick_document(rows as u64, width as u64),
        ulp: 0,
    });
    let graph = session
        .load_head(source, &prepared.head, &[], 1, 1)
        .unwrap_or_else(|failure| panic!("a pick of {rows} rows by {width}: {:?}", failure.cause));
    PickGraph { graph, rows, width }
}

impl PickGraph {
    /// The `int64` indices and the `f32` maxima, raw, of `rows` (as many rows as the graph was loaded for).
    fn run(
        &self,
        session: &mut GraphSession<'_>,
        source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
        rows: &[&[f32]],
    ) -> (Vec<u8>, Vec<u8>) {
        assert_eq!(rows.len(), self.rows);
        let input = HostTensor {
            dtype: 66,
            dims: vec![self.rows as u64, self.width as u64],
            bytes: rows
                .iter()
                .flat_map(|row| {
                    assert_eq!(row.len(), self.width);
                    row.iter().flat_map(|v| v.to_le_bytes())
                })
                .collect(),
        };
        let answer = session
            .run(source, &self.graph, 0, &[input.view(0)])
            .unwrap_or_else(|why| {
                panic!("a pick of {} rows by {}: {why:?}", self.rows, self.width)
            });
        let mut outputs: Vec<Vec<u8>> = answer.outputs.into_iter().map(|t| t.bytes).collect();
        let maxima = outputs.pop().expect("the maxima");
        let argmax = outputs.pop().expect("the indices");
        (argmax, maxima)
    }

    fn release(
        self,
        session: &mut GraphSession<'_>,
        source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    ) {
        session
            .release(source, self.graph)
            .map_err(|(_, why)| why)
            .expect("released");
    }
}

/// The answer the rule gives for `row` as the bytes a pick writes: the `int64` index and the `f32` bits.
fn pick_want(row: &[f32]) -> ([u8; 8], [u8; 4]) {
    let want = tenta_device::plugin::repr::GreedyPickRepr::of_row(row);
    (
        i64::from(want.token).to_le_bytes(),
        want.value.to_le_bytes(),
    )
}

/// **The picks follow the one rule on the Metal device.** `ArgMax` and `ReduceMax` over the last axis answer
/// `GreedyPickRepr::of_row` bit for bit: the conformance pack, random rows of every width from 1 to 70 and the block edges (100,
/// 255-257, 511-513, 1000) with NaN, infinities, signed zeros and ties, and the recognition head's `[160, 18385]`; each row alone
/// and among the others.
#[test]
#[ignore = "runs the pick documents on the Metal device through the plugin words"]
fn the_picks_follow_the_rule_on_the_metal_device() {
    use tenta_device::plugin::repr::GreedyPickRepr;
    with_session(|session, source, _| {
        // the conformance pack, each row alone, one load a width
        let pack = GreedyPickRepr::conformance_rows();
        let mut widths: Vec<usize> = pack.iter().map(|(row, _, _)| row.len()).collect();
        widths.sort_unstable();
        widths.dedup();
        for width in widths {
            let graph = load_pick(session, source, 1, width);
            for (row, token, value) in pack.iter().filter(|(row, _, _)| row.len() == width) {
                let (argmax, maxima) = graph.run(session, source, &[row]);
                assert_eq!(
                    (argmax, maxima),
                    (
                        i64::from(*token).to_le_bytes().to_vec(),
                        value.to_le_bytes().to_vec()
                    ),
                    "the conformance row {:?}",
                    &row[..row.len().min(8)]
                );
            }
            graph.release(session, source);
        }
    });
    // a session takes sixty-three loads: the widths go in groups, a session each
    let widths: Vec<usize> = (1..=70)
        .chain([100, 255, 256, 257, 511, 512, 513, 1000])
        .collect();
    for chunk in widths.chunks(20) {
        with_session(|session, source, _| {
            for &width in chunk {
                let rows = pick_rows(width as u64, 5, width);
                let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
                let many = load_pick(session, source, refs.len(), width);
                let alone = load_pick(session, source, 1, width);
                let (argmax, maxima) = many.run(session, source, &refs);
                for (index, row) in refs.iter().enumerate() {
                    let (token, value) = pick_want(row);
                    assert_eq!(
                        argmax[index * 8..index * 8 + 8],
                        token,
                        "width {width} row {index}"
                    );
                    assert_eq!(
                        maxima[index * 4..index * 4 + 4],
                        value,
                        "width {width} row {index}"
                    );
                    let (solo_token, solo_value) = alone.run(session, source, &[row]);
                    assert_eq!(solo_token, token, "width {width} row {index} alone");
                    assert_eq!(solo_value, value, "width {width} row {index} alone");
                }
                many.release(session, source);
                alone.release(session, source);
            }
        });
    }
    with_session(|session, source, _| {
        // the recognition head's rows
        let rows = pick_rows(18_385, 160, 18_385);
        let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let head = load_pick(session, source, refs.len(), 18_385);
        let mut times: Vec<f64> = (0..21)
            .map(|_| {
                let start = std::time::Instant::now();
                head.run(session, source, &refs);
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        eprintln!(
            "the picks over [160, 18385] through the plugin words: median {:.3} ms of 21 runs (the whole call, the copy back of 160 results included)",
            times[10]
        );
        let (argmax, maxima) = head.run(session, source, &refs);
        for (index, row) in refs.iter().enumerate() {
            let (token, value) = pick_want(row);
            assert_eq!(
                argmax[index * 8..index * 8 + 8],
                token,
                "the recognition head row {index}"
            );
            assert_eq!(
                maxima[index * 4..index * 4 + 4],
                value,
                "the recognition head row {index}"
            );
        }
        head.release(session, source);
    });
}
