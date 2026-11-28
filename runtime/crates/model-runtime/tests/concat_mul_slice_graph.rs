// =============================================================================
// File: concat_mul_slice_graph.rs
// Description: The compile of the entries version 2 of the `onnx-graph` profile adds (ADR-0045 amendment of 2026-11-01):
//              a document naming Concat, Mul or Slice builds a head of profile version 2 (its schema table the version 2
//              table, its operations those entries, Slice's constant operands folded into the record), a document
//              naming none still builds the version 1 head, and each rule that refuses names its operand.
// Example: cargo test -p tenta-model-runtime --test concat_mul_slice_graph
// =============================================================================

use tenta_execution_artifact::{
    OnnxGraphField, OnnxGraphParseLimits, decode_onnx_graph_head, onnx_graph_body_hash,
};
use tenta_model_runtime::{
    OnnxGraphAllowance, build_onnx_graph, onnx_graph_profile_for, prepare_onnx_graph,
};

// ---- a minimal ONNX writer, the same field layout as the S2 generator's ------------------------------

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

fn value_info(name: &str, dims: &[u64]) -> Vec<u8> {
    let shape: Vec<u8> = dims.iter().flat_map(|d| ld(1, &vi(1, *d))).collect();
    let tensor_type = [vi(1, DTYPE_F32), ld(2, &shape)].concat();
    [ld(1, name.as_bytes()), ld(2, &ld(1, &tensor_type))].concat()
}

fn int_attribute(name: &str, value: i64) -> Vec<u8> {
    [ld(1, name.as_bytes()), vi(3, value as u64), vi(20, 2)].concat()
}

fn node(op: &str, inputs: &[&str], outputs: &[&str], attributes: &[Vec<u8>]) -> Vec<u8> {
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

fn int64s(name: &str, values: &[i64]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(name, DTYPE_I64, &[values.len() as u64], &raw)
}

fn floats(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(name, DTYPE_F32, dims, &raw)
}

fn model(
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

/// A built document: the head, its profile version and its decode under that profile.
#[derive(Debug)]
struct Built {
    profile_version: u32,
    head: tenta_execution_artifact::OnnxGraphHead,
}

fn build(bytes: &[u8]) -> Result<Built, String> {
    let mut construction = prepare_onnx_graph(bytes, Vec::new(), &OnnxGraphAllowance::DEFAULT)
        .map_err(|e| format!("{e:?}"))?;
    build_onnx_graph(&mut construction)
        .map_err(|stop| format!("{stop:?} {:?}", construction.cause()))?;
    let artifact = construction.result().expect("the artifact");
    let profile = artifact.profile().clone();
    // the head decodes under the profile its artifact names, and only under it
    let (head, _) = decode_onnx_graph_head(artifact.head(), &profile, &OnnxGraphParseLimits::FIXED)
        .map_err(|e| format!("decode: {e:?}"))?;
    assert_eq!(profile.body_hash, onnx_graph_body_hash().expect("body"));
    assert_eq!(
        profile,
        onnx_graph_profile_for(profile.version).expect("the profile of its version")
    );
    Ok(Built {
        profile_version: profile.version,
        head,
    })
}

fn operations(built: &Built) -> Vec<(String, u32)> {
    built
        .head
        .operations
        .iter()
        .map(|o| (o.name.clone(), o.version))
        .collect()
}

/// **A document naming Mul builds a version 2 head**: the entry Mul-7, the broadcast result `[1,2,3,4]`.
#[test]
fn mul_builds_a_version_two_head() {
    let bytes = model(
        &[node("Mul", &["x", "w"], &["y"], &[])],
        &[floats("w", &[1, 2, 1, 1], &[2.0, 3.0])],
        &[value_info("x", &[1, 2, 3, 4])],
        &value_info("y", &[1, 2, 3, 4]),
        11,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 2);
    assert_eq!(operations(&built), [("Mul".to_owned(), 7)]);
}

/// **Concat joins two inputs and a weight along `axis`, a negative axis counted from the end**.
#[test]
fn concat_builds_with_its_axis_in_the_record() {
    let bytes = model(
        &[node(
            "Concat",
            &["a", "b", "w"],
            &["y"],
            &[int_attribute("axis", -3)],
        )],
        &[floats("w", &[1, 1, 3, 4], &[0.0; 12])],
        &[
            value_info("a", &[1, 2, 3, 4]),
            value_info("b", &[1, 3, 3, 4]),
        ],
        &value_info("y", &[1, 6, 3, 4]),
        11,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 2);
    assert_eq!(operations(&built), [("Concat".to_owned(), 11)]);
    assert_eq!(built.head.records[0].fields, [OnnxGraphField::Int(-3)]);
}

/// **Slice folds its four constant operands into the record**, absent `axes` and `steps` defaulted to `0..n` and ones.
#[test]
fn slice_folds_its_operands_into_the_record() {
    let bytes = model(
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
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 2);
    assert_eq!(operations(&built), [("Slice".to_owned(), 11)]);
    assert_eq!(
        built.head.records[0].fields,
        [
            OnnxGraphField::Ints(vec![0, 1]),
            OnnxGraphField::Ints(vec![i64::MAX, 7]),
            OnnxGraphField::Ints(vec![2, -1]),
            OnnxGraphField::Ints(vec![2, 3]),
        ]
    );
    // only `starts` and `ends` given: the axes are 0..n and the steps ones
    let bytes = model(
        &[node("Slice", &["x", "s", "e"], &["y"], &[])],
        &[int64s("s", &[1]), int64s("e", &[3])],
        &[value_info("x", &[4, 5])],
        &value_info("y", &[2, 5]),
        11,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(
        built.head.records[0].fields,
        [
            OnnxGraphField::Ints(vec![1]),
            OnnxGraphField::Ints(vec![3]),
            OnnxGraphField::Ints(vec![0]),
            OnnxGraphField::Ints(vec![1]),
        ]
    );
}

/// **A document naming none of the three builds the version 1 head**, with the version 1 profile, as before.
/// **Mutation caught:** a version 2 table used for every document.
#[test]
fn a_document_without_them_stays_version_one() {
    let bytes = model(
        &[node("Add", &["x", "w"], &["y"], &[])],
        &[floats("w", &[1, 4], &[1.0; 4])],
        &[value_info("x", &[1, 4])],
        &value_info("y", &[1, 4]),
        11,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 1);
    assert_eq!(operations(&built), [("Add".to_owned(), 7)]);
}

/// **A Slice whose operand is not constant, a Mul that does not broadcast and a Concat whose other extents differ are
/// refused, each naming what broke.**
#[test]
fn the_rules_refuse_by_name() {
    let not_constant = model(
        &[node("Slice", &["x", "s", "e"], &["y"], &[])],
        &[int64s("e", &[3])],
        &[value_info("x", &[4, 5]), value_info("s", &[1])],
        &value_info("y", &[2, 5]),
        11,
    );
    let refused = build(&not_constant).expect_err("refused");
    assert!(refused.contains("ShapeOperandNotConstant"), "{refused}");
    assert!(refused.contains("starts"), "{refused}");
    let bad_broadcast = model(
        &[node("Mul", &["x", "w"], &["y"], &[])],
        &[floats("w", &[1, 4], &[1.0; 4])],
        &[value_info("x", &[3, 5])],
        &value_info("y", &[3, 5]),
        11,
    );
    let refused = build(&bad_broadcast).expect_err("refused");
    assert!(refused.contains("OperandShape"), "{refused}");
    let bad_concat = model(
        &[node(
            "Concat",
            &["a", "b"],
            &["y"],
            &[int_attribute("axis", 0)],
        )],
        &[],
        &[value_info("a", &[2, 3]), value_info("b", &[2, 4])],
        &value_info("y", &[4, 3]),
        11,
    );
    let refused = build(&bad_concat).expect_err("refused");
    assert!(refused.contains("OperandShape"), "{refused}");
    let empty = model(
        &[node("Slice", &["x", "s", "e"], &["y"], &[])],
        &[int64s("s", &[3]), int64s("e", &[1])],
        &[value_info("x", &[4, 5])],
        &value_info("y", &[1, 5]),
        11,
    );
    let refused = build(&empty).expect_err("refused");
    assert!(refused.contains("ResultExtent"), "{refused}");
    // Identity-13 is neither an entry nor a version alias (the table pins version 1 for it)
    let thirteen = model(
        &[node("Identity", &["a"], &["y"], &[])],
        &[],
        &[value_info("a", &[2, 3])],
        &value_info("y", &[2, 3]),
        13,
    );
    let refused = build(&thirteen).expect_err("refused");
    assert!(refused.contains("Unregistered"), "{refused}");
}
