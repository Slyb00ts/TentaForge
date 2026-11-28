// =============================================================================
// File: split_softmax_graph.rs
// Description: The compile of what profile version 5 adds (ADR-0045 amendment of 2026-11-01, opset 13 and later): Split, Softmax-13 over any axis, an optional Resize roi, integer arithmetic on shape values.
// Example: cargo test -p tenta-model-runtime --test split_softmax_graph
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

fn tensor(name: &str, dtype: u64, dims: &[u64], raw: &[u8]) -> Vec<u8> {
    let mut body: Vec<u8> = dims.iter().flat_map(|d| vi(1, *d)).collect();
    body.extend(vi(2, dtype));
    body.extend(ld(8, name.as_bytes()));
    body.extend(ld(9, raw));
    body
}

const DTYPE_I64: u64 = 7;

fn int64s(name: &str, values: &[i64]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(name, DTYPE_I64, &[values.len() as u64], &raw)
}

fn floats(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(name, DTYPE_F32, dims, &raw)
}

fn text_attribute(name: &str, value: &str) -> Vec<u8> {
    [ld(1, name.as_bytes()), ld(4, value.as_bytes()), vi(20, 3)].concat()
}

fn operations(built: &Built) -> Vec<(String, u32)> {
    built
        .head
        .operations
        .iter()
        .map(|o| (o.name.clone(), o.version))
        .collect()
}

/// **Split-13 with a `split` input builds one node of several results and a record of the axis and the sizes**; Split-18 with
/// `num_outputs` builds the same record (the last part the smaller where the axis does not divide).
/// **Mutation caught:** the sizes not resolved into the record; a version 4 head for a version 5 document.
#[test]
fn split_resolves_its_sizes_into_the_record() {
    use tenta_execution_artifact::OnnxGraphField;
    let with_input = model(
        &[
            node(
                "Split",
                &["x", "sizes"],
                &["a", "b", "c"],
                &[int_attribute("axis", 1)],
            ),
            node("Add", &["a", "b"], &["s"], &[]),
            node("Add", &["s", "c"], &["y"], &[]),
        ],
        &[int64s("sizes", &[2, 2, 2])],
        &[value_info("x", &[1, 6, 4])],
        &value_info("y", &[1, 2, 4]),
        13,
    );
    let built = build(&with_input).expect("builds");
    assert_eq!(built.profile_version, 5);
    assert!(operations(&built).contains(&("Split".to_owned(), 13)));
    let split = built
        .head
        .nodes
        .iter()
        .find(|n| n.results.len() == 3)
        .expect("the split node");
    assert_eq!(
        built.head.records[split.record as usize].fields,
        [OnnxGraphField::Int(1), OnnxGraphField::Ints(vec![2, 2, 2])]
    );

    // opset 18: `num_outputs` 3 over an axis of 7 is 3, 3, 1
    let uneven = model(
        &[
            node(
                "Split",
                &["x"],
                &["a", "b", "c"],
                &[int_attribute("axis", -2), int_attribute("num_outputs", 3)],
            ),
            node("Add", &["a", "b"], &["y"], &[]),
            node("Relu", &["c"], &["z"], &[]),
        ],
        &[],
        &[value_info("x", &[1, 7, 4])],
        &value_info("y", &[1, 3, 4]),
        18,
    );
    let built = build(&uneven).expect("builds");
    assert!(operations(&built).contains(&("Split".to_owned(), 18)));
    let split = built
        .head
        .nodes
        .iter()
        .find(|n| n.results.len() == 3)
        .expect("the split node");
    assert_eq!(
        built.head.records[split.record as usize].fields,
        [OnnxGraphField::Int(1), OnnxGraphField::Ints(vec![3, 3, 1])]
    );

    // sizes that do not sum to the axis are refused by name
    let bad = model(
        &[
            node(
                "Split",
                &["x", "sizes"],
                &["a", "b"],
                &[int_attribute("axis", 1)],
            ),
            node("Add", &["a", "b"], &["y"], &[]),
        ],
        &[int64s("sizes", &[2, 3])],
        &[value_info("x", &[1, 6, 4])],
        &value_info("y", &[1, 2, 4]),
        13,
    );
    let refused = build(&bad).expect_err("refused");
    assert!(refused.contains("split"), "{refused}");
}

/// **Softmax-13 is its own entry at version 5; Softmax-11 over the last axis stays a version 4 head**, and a version 11 softmax
/// over another axis is still refused (opset 11 coerces to two dimensions).
#[test]
fn softmax_13_takes_any_axis_and_softmax_11_stays_where_it_was() {
    let one = |opset: u64, attributes: &[Vec<u8>]| {
        build(&model(
            &[node("Softmax", &["x"], &["y"], attributes)],
            &[],
            &[value_info("x", &[2, 3, 4])],
            &value_info("y", &[2, 3, 4]),
            opset,
        ))
    };
    let thirteen = one(13, &[int_attribute("axis", 1)]).expect("builds");
    assert_eq!(thirteen.profile_version, 5);
    assert_eq!(operations(&thirteen), [("Softmax".to_owned(), 13)]);
    // the default axis of opset 13 is the last
    let default = one(17, &[]).expect("builds");
    assert_eq!(default.profile_version, 5);
    assert_eq!(
        default.head.records[0].fields,
        [tenta_execution_artifact::OnnxGraphField::Int(-1)]
    );
    let eleven = one(11, &[int_attribute("axis", 2)]).expect("builds");
    assert_eq!(eleven.profile_version, 4);
    assert_eq!(operations(&eleven), [("Softmax".to_owned(), 11)]);
    let refused = one(11, &[int_attribute("axis", 1)]).expect_err("refused");
    assert!(
        refused.contains("AttributeShape") && refused.contains("axis"),
        "{refused}"
    );
    let out_of_range = one(13, &[int_attribute("axis", 3)]).expect_err("refused");
    assert!(out_of_range.contains("axis"), "{out_of_range}");
}

/// **What the exports of opset 13 and later add, at their defaults, builds the head of the earlier opset**: a Resize with no `roi`
/// (an empty name), a Reshape that states `allowzero` 0. A non-default `allowzero` is refused by name.
#[test]
fn optional_roi_and_allowzero_at_their_defaults_build() {
    let resize = |opset: u64| {
        build(&model(
            &[node(
                "Resize",
                &["x", "", "scales"],
                &["y"],
                &[
                    text_attribute("mode", "nearest"),
                    text_attribute("coordinate_transformation_mode", "asymmetric"),
                    text_attribute("nearest_mode", "floor"),
                ],
            )],
            &[floats("scales", &[4], &[1.0, 1.0, 2.0, 2.0])],
            &[value_info("x", &[1, 2, 4, 4])],
            &value_info("y", &[1, 2, 8, 8]),
            opset,
        ))
    };
    let built = resize(17).expect("builds");
    assert_eq!(built.profile_version, 1);
    assert_eq!(operations(&built), [("Resize".to_owned(), 11)]);
    // an empty roi at opset 11 is still a missing required operand
    assert!(resize(11).is_err());
    let reshape = |allowzero: i64| {
        build(&model(
            &[node(
                "Reshape",
                &["x", "shape"],
                &["y"],
                &[int_attribute("allowzero", allowzero)],
            )],
            &[int64s("shape", &[4, 6])],
            &[value_info("x", &[2, 12])],
            &value_info("y", &[4, 6]),
            17,
        ))
    };
    assert!(reshape(0).is_ok());
    let refused = reshape(1).expect_err("refused");
    assert!(refused.contains("allowzero"), "{refused}");
}

/// **Integer arithmetic on shape values folds**: the extent a detector cuts its output at is `Shape`, `Gather`, `Add`, `Div`, `Mul`
/// of int64 vectors, and the Slice that uses it carries the constant.
/// **Mutation caught:** a division that rounds toward minus infinity; an executable integer Add.
#[test]
fn shape_arithmetic_folds_into_the_slice() {
    let bytes = model(
        &[
            node("Shape", &["x"], &["dims"], &[]),
            node("Gather", &["dims", "one"], &["g"], &[]),
            node("Add", &["g", "plus"], &["a"], &[]),
            node("Div", &["a", "by"], &["d"], &[]),
            node("Mul", &["d", "times"], &["m"], &[]),
            node("Slice", &["x", "zero", "m", "axis"], &["y"], &[]),
        ],
        &[
            int64s("one", &[1]),
            int64s("plus", &[2]),
            int64s("by", &[5]),
            int64s("times", &[3]),
            int64s("zero", &[0]),
            int64s("axis", &[1]),
        ],
        &[value_info("x", &[1, 8, 6])],
        &value_info("y", &[1, 6, 6]),
        13,
    );
    let built = build(&bytes).expect("builds");
    // (8 + 2) / 5 * 3 = 6
    let slice = built
        .head
        .nodes
        .iter()
        .find(|n| built.head.operations[n.operation as usize].name == "Slice")
        .expect("slice");
    let fields = &built.head.records[slice.record as usize].fields;
    assert!(
        fields.contains(&tenta_execution_artifact::OnnxGraphField::Ints(vec![6])),
        "{fields:?}"
    );
}
