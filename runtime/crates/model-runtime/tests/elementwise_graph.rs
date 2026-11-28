// =============================================================================
// File: elementwise_graph.rs
// Description: The compile of what profile version 6 adds (ADR-0045 amendments of 2026-11-01, Supertonic-3): the twelve elementwise operators, the bool byte, the wider Conv-11 and the folds of Cast, Clip, Equal and Where on shape values.
// Example: cargo test -p tenta-model-runtime --test elementwise_graph
// =============================================================================

use tenta_execution_artifact::{
    OnnxGraphParseLimits, decode_onnx_graph_head, onnx_graph_body_hash,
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

fn value_info(name: &str, dims: &[u64]) -> Vec<u8> {
    let shape: Vec<u8> = dims.iter().flat_map(|d| ld(1, &vi(1, *d))).collect();
    let tensor_type = [vi(1, DTYPE_F32), ld(2, &shape)].concat();
    [ld(1, name.as_bytes()), ld(2, &ld(1, &tensor_type))].concat()
}

fn node(op: &str, inputs: &[&str], outputs: &[&str], attributes: &[Vec<u8>]) -> Vec<u8> {
    let mut body: Vec<u8> = inputs.iter().flat_map(|i| ld(1, i.as_bytes())).collect();
    body.extend(outputs.iter().flat_map(|o| ld(2, o.as_bytes())));
    body.extend(ld(3, b"n0"));
    body.extend(ld(4, op.as_bytes()));
    body.extend(attributes.iter().flat_map(|a| ld(5, a)));
    body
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

fn int_attribute(name: &str, value: i64) -> Vec<u8> {
    [ld(1, name.as_bytes()), vi(3, value as u64), vi(20, 2)].concat()
}

fn ints_attribute(name: &str, values: &[i64]) -> Vec<u8> {
    let mut body = ld(1, name.as_bytes());
    body.extend(values.iter().flat_map(|v| vi(8, *v as u64)));
    body.extend(vi(20, 7));
    body
}

fn tensor(name: &str, dtype: u64, dims: &[u64], raw: &[u8]) -> Vec<u8> {
    let mut body: Vec<u8> = dims.iter().flat_map(|d| vi(1, *d)).collect();
    body.extend(vi(2, dtype));
    body.extend(ld(8, name.as_bytes()));
    body.extend(ld(9, raw));
    body
}

const DTYPE_I64: u64 = 7;

fn int64s(name: &str, dims: &[u64], values: &[i64]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(name, DTYPE_I64, dims, &raw)
}

fn floats(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(name, DTYPE_F32, dims, &raw)
}

fn operations(built: &Built) -> Vec<(String, u32)> {
    built
        .head
        .operations
        .iter()
        .map(|o| (o.name.clone(), o.version))
        .collect()
}

fn conv_attributes(kernel: &[i64], dilations: &[i64], pads: &[i64], group: i64) -> Vec<Vec<u8>> {
    vec![
        ints_attribute("kernel_shape", kernel),
        ints_attribute("dilations", dilations),
        ints_attribute("pads", pads),
        int_attribute("group", group),
    ]
}

/// **The twelve elementwise operators build one version 6 head**: GELU is `x * (erf(x / sqrt 2) + 1) / 2`, and a time embedding is
/// `Sin`, `Cos`, `Softplus`, `Tanh`, `Exp`, `Reciprocal`, a `PRelu`, a `Clip`, and a comparison that picks with `Where` through a `Cast`.
/// **Mutation caught:** a version 5 head for a version 6 document; a bool value written under the f32 code.
#[test]
fn the_elementwise_set_builds_a_version_six_head() {
    let bytes = model(
        &[
            node("Erf", &["x"], &["e"], &[]),
            node("Tanh", &["e"], &["t"], &[]),
            node("Sin", &["t"], &["s"], &[]),
            node("Cos", &["s"], &["c"], &[]),
            node("Softplus", &["c"], &["p"], &[]),
            node("Exp", &["p"], &["x2"], &[]),
            node("Reciprocal", &["x2"], &["r"], &[]),
            node("PRelu", &["r", "slope"], &["pr"], &[]),
            node("Clip", &["pr", "lo", "hi"], &["cl"], &[]),
            node("Equal", &["cl", "x"], &["same"], &[]),
            node("Cast", &["same"], &["flag"], &[int_attribute("to", 9)]),
            node("Where", &["flag", "cl", "x"], &["y"], &[]),
        ],
        &[
            floats("slope", &[1], &[0.25]),
            floats("lo", &[], &[-2.0]),
            floats("hi", &[], &[3.0]),
        ],
        &[value_info("x", &[1, 4, 6])],
        &value_info("y", &[1, 4, 6]),
        19,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 6);
    let names: Vec<String> = operations(&built).into_iter().map(|(n, _)| n).collect();
    for want in [
        "Cast",
        "Clip",
        "Cos",
        "Equal",
        "Erf",
        "Exp",
        "PRelu",
        "Reciprocal",
        "Sin",
        "Softplus",
        "Tanh",
        "Where",
    ] {
        assert!(names.iter().any(|n| n == want), "{want}: {names:?}");
    }
    // the comparison's result and the cast's are the bool byte, under the uint8 code
    let equal = built
        .head
        .nodes
        .iter()
        .find(|n| built.head.operations[n.operation as usize].name == "Equal")
        .expect("equal");
    assert_eq!(built.head.values[equal.results[0] as usize].dtype, 100);
    let clip = built
        .head
        .nodes
        .iter()
        .find(|n| built.head.operations[n.operation as usize].name == "Clip")
        .expect("clip");
    assert_eq!(
        built.head.records[clip.record as usize].fields,
        [
            tenta_execution_artifact::OnnxGraphField::Floats(vec![(-2.0_f32).to_bits()]),
            tenta_execution_artifact::OnnxGraphField::Floats(vec![3.0_f32.to_bits()]),
        ]
    );
    // an absent bound is the empty list
    let one_sided = model(
        &[node("Clip", &["x", "", "hi"], &["y"], &[])],
        &[floats("hi", &[], &[1.0])],
        &[value_info("x", &[1, 4])],
        &value_info("y", &[1, 4]),
        19,
    );
    let built = build(&one_sided).expect("builds");
    assert_eq!(
        built.head.records[0].fields,
        [
            tenta_execution_artifact::OnnxGraphField::Floats(vec![]),
            tenta_execution_artifact::OnnxGraphField::Floats(vec![1.0_f32.to_bits()]),
        ]
    );
}

/// **A Cast to anything but f32 and bool is refused on an activation, and a bool port is refused**: the other targets are shape
/// arithmetic the load folds, and a bool exists only inside a graph.
#[test]
fn the_bool_byte_stays_inside_the_graph() {
    let to_int = model(
        &[node("Cast", &["x"], &["y"], &[int_attribute("to", 7)])],
        &[],
        &[value_info("x", &[1, 4])],
        &value_info("y", &[1, 4]),
        19,
    );
    assert!(build(&to_int).is_err());
    // a graph whose output is the comparison itself: the bool is not a port
    let bool_port = model(
        &[node("Equal", &["x", "x"], &["y"], &[])],
        &[],
        &[value_info("x", &[1, 4])],
        &value_info("y", &[1, 4]),
        19,
    );
    assert!(build(&bool_port).is_err());
}

/// **A one-dimensional dilated depthwise Conv builds a version 6 head naming the wider Conv-11; a plain two-dimensional one stays a
/// version 1 head**, byte for byte as before (the narrowest entry that holds the node).
#[test]
fn conv_1d_and_dilated_need_version_six_and_plain_conv_does_not() {
    let depthwise = model(
        &[node(
            "Conv",
            &["x", "w", "b"],
            &["y"],
            &conv_attributes(&[5], &[2], &[4, 4], 4),
        )],
        &[
            floats("w", &[4, 1, 5], &[0.1; 20]),
            floats("b", &[4], &[0.0; 4]),
        ],
        &[value_info("x", &[1, 4, 32])],
        &value_info("y", &[1, 4, 32]),
        19,
    );
    let built = build(&depthwise).expect("builds");
    assert_eq!(built.profile_version, 6);
    assert_eq!(operations(&built), [("Conv".to_owned(), 11)]);
    let wide = tenta_ir::onnx_schema::conv_s2_entry().canonical_text();
    let narrow = tenta_ir::onnx_schema::conv_s1_entry().canonical_text();
    assert_ne!(wide, narrow);
    use sha2::{Digest, Sha256};
    let digest = |text: &str| -> [u8; 32] { Sha256::digest(text.as_bytes()).into() };
    assert_eq!(built.head.operations[0].schema, digest(&wide));

    // pointwise, one axis: the same wide entry
    let pointwise = model(
        &[node(
            "Conv",
            &["x", "w"],
            &["y"],
            &conv_attributes(&[1], &[1], &[0, 0], 1),
        )],
        &[floats("w", &[6, 4, 1], &[0.1; 24])],
        &[value_info("x", &[1, 4, 32])],
        &value_info("y", &[1, 6, 32]),
        19,
    );
    assert_eq!(build(&pointwise).expect("builds").profile_version, 6);

    // a plain 2-D Conv with unit dilations is a version 1 head naming the narrow entry
    let plain = model(
        &[node(
            "Conv",
            &["x", "w"],
            &["y"],
            &conv_attributes(&[3, 3], &[1, 1], &[1, 1, 1, 1], 1),
        )],
        &[floats("w", &[2, 3, 3, 3], &[0.1; 54])],
        &[value_info("x", &[1, 3, 8, 8])],
        &value_info("y", &[1, 2, 8, 8]),
        11,
    );
    let built = build(&plain).expect("builds");
    assert_eq!(built.profile_version, 1);
    assert_eq!(built.head.operations[0].schema, digest(&narrow));

    // a 2-D Conv with a dilation is version 6
    let dilated = model(
        &[node(
            "Conv",
            &["x", "w"],
            &["y"],
            &conv_attributes(&[3, 3], &[2, 2], &[2, 2, 2, 2], 1),
        )],
        &[floats("w", &[2, 3, 3, 3], &[0.1; 54])],
        &[value_info("x", &[1, 3, 8, 8])],
        &value_info("y", &[1, 2, 8, 8]),
        11,
    );
    assert_eq!(build(&dilated).expect("builds").profile_version, 6);

    // a one-axis Conv at opset 11 resolves the same way
    let at_11 = model(
        &[node(
            "Conv",
            &["x", "w"],
            &["y"],
            &conv_attributes(&[5], &[1], &[2, 2], 1),
        )],
        &[floats("w", &[3, 3, 5], &[0.1; 45])],
        &[value_info("x", &[1, 3, 16])],
        &value_info("y", &[1, 3, 16]),
        11,
    );
    assert_eq!(build(&at_11).expect("builds").profile_version, 6);

    // the lists must match the spatial rank
    let mismatched = model(
        &[node(
            "Conv",
            &["x", "w"],
            &["y"],
            &conv_attributes(&[5], &[1, 1], &[2, 2], 1),
        )],
        &[floats("w", &[3, 3, 5], &[0.1; 45])],
        &[value_info("x", &[1, 3, 16])],
        &value_info("y", &[1, 3, 16]),
        11,
    );
    let refused = build(&mismatched).expect_err("refused");
    assert!(refused.contains("dilations"), "{refused}");
}

/// **Cast, Clip, Equal and Where fold on shape values**: the index arithmetic of an attention head is `Shape`, `Gather`, `Clip`,
/// `Equal`, `Cast` to bool and `Where` over int64 vectors, and what remains is a Slice with its constants.
#[test]
fn index_arithmetic_folds_through_cast_clip_equal_and_where() {
    let bytes = model(
        &[
            node("Shape", &["x"], &["dims"], &[]),
            node("Gather", &["dims", "one"], &["g"], &[]),
            node("Clip", &["g", "zero", "cap"], &["c"], &[]),
            node("Equal", &["c", "cap"], &["hit"], &[]),
            node("Cast", &["hit"], &["flag"], &[int_attribute("to", 9)]),
            node("Where", &["flag", "five", "three"], &["end"], &[]),
            node("Cast", &["end"], &["end64"], &[int_attribute("to", 7)]),
            node("Slice", &["x", "start", "end64", "axis"], &["y"], &[]),
        ],
        &[
            int64s("one", &[1], &[1]),
            int64s("zero", &[], &[0]),
            int64s("start", &[1], &[0]),
            int64s("cap", &[], &[8]),
            int64s("five", &[1], &[5]),
            int64s("three", &[1], &[3]),
            int64s("axis", &[1], &[1]),
        ],
        &[value_info("x", &[1, 8, 6])],
        &value_info("y", &[1, 5, 6]),
        19,
    );
    let built = build(&bytes).expect("builds");
    // dims[1] = 8, clipped to [0, 8] is 8, equals the cap, so the flag is 1 and Where picks 5
    let slice = built
        .head
        .nodes
        .iter()
        .find(|n| built.head.operations[n.operation as usize].name == "Slice")
        .expect("slice");
    assert!(
        built.head.records[slice.record as usize]
            .fields
            .contains(&tenta_execution_artifact::OnnxGraphField::Ints(vec![5])),
        "{:?}",
        built.head.records[slice.record as usize].fields
    );
    assert!(
        built
            .head
            .operations
            .iter()
            .all(|o| !matches!(o.name.as_str(), "Cast" | "Clip" | "Equal" | "Where"))
    );
}
