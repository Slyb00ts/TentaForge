// =============================================================================
// File: structural_graph.rs
// Description: The compile of what the structural amendment adds (ADR-0045 amendment of 2026-11-01, Supertonic-3): Squeeze-13 and Unsqueeze-13 with `axes` an input, which write the opset 11 records, and the integer ConstantOfShape fold.
// Example: cargo test -p tenta-model-runtime --test structural_graph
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

#[allow(dead_code)]
fn unused_floats() {
    let _ = floats;
}

fn tensor_attribute(name: &str, tensor_body: &[u8]) -> Vec<u8> {
    [ld(1, name.as_bytes()), ld(5, tensor_body), vi(20, 4)].concat()
}

fn operation_names(built: &Built) -> Vec<(String, u32)> {
    built
        .head
        .operations
        .iter()
        .map(|o| (o.name.clone(), o.version))
        .collect()
}

fn same_graph(a: &Built, b: &Built) -> bool {
    a.profile_version == b.profile_version
        && a.head.operations == b.head.operations
        && a.head.nodes == b.head.nodes
        && a.head.records == b.head.records
        && a.head.values == b.head.values
}

/// **Squeeze-13 and Unsqueeze-13 write the opset 11 heads**: `axes` an input, folded into the record and normalised, is the opset 11 attribute
/// form byte for byte, so the head names Squeeze-11 and Unsqueeze-11 (profile version 4) and every backend that runs those runs these.
/// **Mutation caught:** a head naming a version 7 entry; an unnormalised negative axis in the record.
#[test]
fn axes_inputs_write_the_opset_eleven_records() {
    let at_13 = model(
        &[
            node("Unsqueeze", &["x", "up"], &["u"], &[]),
            node("Squeeze", &["u", "down"], &["y"], &[]),
        ],
        &[int64s("up", &[1], &[-1]), int64s("down", &[1], &[-1])],
        &[value_info("x", &[1, 4, 6])],
        &value_info("y", &[1, 4, 6]),
        13,
    );
    let at_11 = model(
        &[
            node(
                "Unsqueeze",
                &["x"],
                &["u"],
                &[ints_attribute("axes", &[-1])],
            ),
            node("Squeeze", &["u"], &["y"], &[ints_attribute("axes", &[-1])]),
        ],
        &[],
        &[value_info("x", &[1, 4, 6])],
        &value_info("y", &[1, 4, 6]),
        11,
    );
    let (new, old) = (
        build(&at_13).expect("opset 13 builds"),
        build(&at_11).expect("opset 11 builds"),
    );
    assert_eq!(new.profile_version, 4);
    assert_eq!(
        operation_names(&new),
        [("Squeeze".to_owned(), 11), ("Unsqueeze".to_owned(), 11)]
    );
    assert!(same_graph(&new, &old));
}

/// **A Squeeze-13 that names no axes drops every extent of 1**, and its head is the opset 11 head with the axes listed.
#[test]
fn a_squeeze_without_axes_lists_the_unit_extents() {
    let at_13 = model(
        &[node("Squeeze", &["x"], &["y"], &[])],
        &[],
        &[value_info("x", &[1, 4, 1, 6])],
        &value_info("y", &[4, 6]),
        13,
    );
    let at_11 = model(
        &[node(
            "Squeeze",
            &["x"],
            &["y"],
            &[ints_attribute("axes", &[0, 2])],
        )],
        &[],
        &[value_info("x", &[1, 4, 1, 6])],
        &value_info("y", &[4, 6]),
        11,
    );
    assert!(same_graph(
        &build(&at_13).expect("builds"),
        &build(&at_11).expect("builds")
    ));
}

/// **Axes that are not a constant are refused**, and a duplicated axis too.
#[test]
fn bad_axes_inputs_are_refused() {
    let activation = model(
        &[node("Unsqueeze", &["x", "x"], &["y"], &[])],
        &[],
        &[value_info("x", &[1, 4])],
        &value_info("y", &[1, 1, 4]),
        13,
    );
    assert!(build(&activation).is_err());
    let twice = model(
        &[node("Unsqueeze", &["x", "up"], &["y"], &[])],
        &[int64s("up", &[2], &[0, 0])],
        &[value_info("x", &[1, 4])],
        &value_info("y", &[1, 1, 1, 4]),
        13,
    );
    assert!(build(&twice).is_err());
}

/// **An integer ConstantOfShape folds into a constant**: the filled vector feeds a Slice, whose record carries it.
/// A float fill, and a fill of more than eight elements, are refused.
#[test]
fn an_integer_constant_of_shape_folds() {
    let fill = |value: i64| tensor_attribute("value", &int64s("", &[1], &[value]));
    let model_of = |shape: &[i64], attribute: Vec<Vec<u8>>| {
        model(
            &[
                node("ConstantOfShape", &["shape"], &["ends"], &attribute),
                node("Slice", &["x", "zero", "ends", "axis"], &["y"], &[]),
            ],
            &[
                int64s("shape", &[shape.len() as u64], shape),
                int64s("zero", &[1], &[0]),
                int64s("axis", &[1], &[1]),
            ],
            &[value_info("x", &[1, 8, 6])],
            &value_info("y", &[1, 5, 6]),
            13,
        )
    };
    let built = build(&model_of(&[1], vec![fill(5)])).expect("builds");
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
            .all(|o| o.name != "ConstantOfShape")
    );
    // no `value`: a float zero, which is an executable fill this version does not carry
    assert!(build(&model_of(&[1], vec![])).is_err());
    // nine elements are no shape value
    assert!(build(&model_of(&[9], vec![fill(1)])).is_err());
}

fn string_attribute(name: &str, value: &str) -> Vec<u8> {
    [ld(1, name.as_bytes()), ld(4, value.as_bytes()), vi(20, 3)].concat()
}

fn record_of<'a>(built: &'a Built, op: &str) -> &'a [tenta_execution_artifact::OnnxGraphField] {
    let node = built
        .head
        .nodes
        .iter()
        .find(|n| built.head.operations[n.operation as usize].name == op)
        .expect(op);
    &built.head.records[node.record as usize].fields
}

/// **Pad, Expand and Tile build a version 7 head** whose records carry the folded operands: Pad the mode, the pads and the constant (an
/// absent one the empty list); Expand the result's shape; Tile the repeats.
/// **Mutation caught:** a version 6 head for a version 7 document; an Expand record that keeps the operand shape, not the result's.
#[test]
fn pad_expand_and_tile_build_a_version_seven_head() {
    use tenta_execution_artifact::OnnxGraphField::{Floats, Ints, Spelling};
    let pad = model(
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
            int64s("pads", &[6], &[0, 0, 1, 0, 0, 2]),
            floats("cv", &[], &[0.5]),
            int64s("shape", &[3], &[2, 4, 12]),
            int64s("repeats", &[3], &[1, 1, 2]),
        ],
        &[value_info("x", &[1, 4, 6])],
        &value_info("y", &[2, 4, 24]),
        19,
    );
    let built = build(&pad).expect("builds");
    assert_eq!(built.profile_version, 7);
    let names: Vec<String> = operation_names(&built)
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(names, ["Expand", "Pad", "Tile"]);
    let pad_records: Vec<_> = built
        .head
        .nodes
        .iter()
        .filter(|n| built.head.operations[n.operation as usize].name == "Pad")
        .map(|n| built.head.records[n.record as usize].fields.clone())
        .collect();
    assert_eq!(
        pad_records[0],
        [
            Spelling("constant".to_owned()),
            Ints(vec![0, 0, 1, 0, 0, 2]),
            Floats(vec![0.5_f32.to_bits()])
        ]
    );
    assert_eq!(
        pad_records[1],
        [
            Spelling("edge".to_owned()),
            Ints(vec![0, 0, 1, 0, 0, 2]),
            Floats(vec![])
        ]
    );
    assert_eq!(record_of(&built, "Expand"), [Ints(vec![2, 4, 12])]);
    assert_eq!(record_of(&built, "Tile"), [Ints(vec![1, 1, 2])]);
}

/// **Reflect Pad, a Pad with an axes input, negative pads and an Expand that does not broadcast are refused.**
#[test]
fn what_the_version_seven_copies_do_not_take_is_refused() {
    let with = |mode: &str, pads: &[i64], axes: bool| {
        let mut inputs = vec!["x", "pads"];
        let mut inits = vec![int64s("pads", &[pads.len() as u64], pads)];
        if axes {
            inputs.extend(["", "axes"]);
            inits.push(int64s("axes", &[1], &[0]));
        }
        model(
            &[node(
                "Pad",
                &inputs,
                &["y"],
                &[string_attribute("mode", mode)],
            )],
            &inits,
            &[value_info("x", &[1, 6])],
            &value_info("y", &[1, 8]),
            19,
        )
    };
    assert!(build(&with("constant", &[0, 1, 0, 1], false)).is_ok());
    assert!(build(&with("reflect", &[0, 1, 0, 1], false)).is_err());
    assert!(build(&with("constant", &[0, 1, 0, 1], true)).is_err());
    assert!(build(&with("constant", &[0, -1, 0, 1], false)).is_err());
    let bad_expand = model(
        &[node("Expand", &["x", "shape"], &["y"], &[])],
        &[int64s("shape", &[2], &[3, 5])],
        &[value_info("x", &[1, 6])],
        &value_info("y", &[3, 6]),
        19,
    );
    assert!(build(&bad_expand).is_err());
}

/// **A float ConstantOfShape is an executable fill whose record is the shape and the value**; its consumer sees an activation.
#[test]
fn a_float_constant_of_shape_is_a_fill_node() {
    use tenta_execution_artifact::OnnxGraphField::{Floats, Ints};
    let fill = tensor("", DTYPE_F32, &[1], &1.5_f32.to_le_bytes());
    let doc = model(
        &[
            node(
                "ConstantOfShape",
                &["shape"],
                &["bias"],
                &[tensor_attribute("value", &fill)],
            ),
            node("Add", &["x", "bias"], &["y"], &[]),
        ],
        &[int64s("shape", &[2], &[1, 6])],
        &[value_info("x", &[1, 6])],
        &value_info("y", &[1, 6]),
        19,
    );
    let built = build(&doc).expect("builds");
    assert_eq!(built.profile_version, 7);
    assert_eq!(
        record_of(&built, "ConstantOfShape"),
        [Ints(vec![1, 6]), Floats(vec![1.5_f32.to_bits()])]
    );
    // no `value`: the default zero
    let zero = model(
        &[
            node("ConstantOfShape", &["shape"], &["bias"], &[]),
            node("Add", &["x", "bias"], &["y"], &[]),
        ],
        &[int64s("shape", &[2], &[1, 6])],
        &[value_info("x", &[1, 6])],
        &value_info("y", &[1, 6]),
        19,
    );
    assert_eq!(
        record_of(&build(&zero).expect("builds"), "ConstantOfShape"),
        [Ints(vec![1, 6]), Floats(vec![0])]
    );
}

fn float_attribute(name: &str, value: f32) -> Vec<u8> {
    [
        ld(1, name.as_bytes()),
        varint(2 << 3 | 5),
        value.to_le_bytes().to_vec(),
        vi(20, 1),
    ]
    .concat()
}

/// **LayerNormalization, ReduceSum and Gemm build version 7 heads** whose records carry the attributes and the folded axes, normalised and
/// ascending: a ReduceSum over `[-1, 2]` of a rank 4 value is the axes `[2, 3]`.
/// **Mutation caught:** an unnormalised axis; a Gemm record that drops `transB`.
#[test]
fn layer_norm_reduce_sum_and_gemm_build_a_version_seven_head() {
    use tenta_execution_artifact::OnnxGraphField::{Float, Int, Ints};
    let doc = model(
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
            floats("scale", &[8], &[1.0; 8]),
            floats("bias", &[8], &[0.0; 8]),
            int64s("axes", &[2], &[-1, 2]),
            floats("w", &[5, 3], &[0.5; 15]),
            floats("c", &[5], &[0.0; 5]),
        ],
        &[value_info("x", &[2, 3, 4, 8])],
        &value_info("y", &[2, 5]),
        19,
    );
    let built = build(&doc).expect("builds");
    assert_eq!(built.profile_version, 7);
    let names: Vec<String> = operation_names(&built)
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(names, ["Gemm", "LayerNormalization", "ReduceSum"]);
    assert_eq!(
        record_of(&built, "LayerNormalization"),
        [Int(-1), Float(1e-6_f32.to_bits()), Int(1)]
    );
    assert_eq!(
        record_of(&built, "ReduceSum"),
        [Int(0), Int(0), Ints(vec![2, 3])]
    );
    assert_eq!(
        record_of(&built, "Gemm"),
        [
            Float(1.0_f32.to_bits()),
            Float(1.0_f32.to_bits()),
            Int(0),
            Int(1)
        ]
    );
}

/// **What the version 7 arithmetic entries do not take is refused by name**: a Gemm with `alpha` other than one or a transposed `A`, a
/// LayerNormalization over another axis, a ReduceSum with `noop_with_empty_axes` or no `axes`.
#[test]
fn what_the_version_seven_arithmetic_does_not_take_is_refused() {
    let gemm = |attributes: Vec<Vec<u8>>| {
        model(
            &[node("Gemm", &["a", "b"], &["y"], &attributes)],
            &[floats("b", &[4, 3], &[0.5; 12])],
            &[value_info("a", &[2, 4])],
            &value_info("y", &[2, 3]),
            19,
        )
    };
    assert!(build(&gemm(vec![])).is_ok());
    assert!(build(&gemm(vec![float_attribute("alpha", 2.0)])).is_err());
    assert!(build(&gemm(vec![int_attribute("transA", 1)])).is_err());
    let norm = |axis: i64| {
        model(
            &[node(
                "LayerNormalization",
                &["x", "s"],
                &["y"],
                &[int_attribute("axis", axis)],
            )],
            &[floats("s", &[6], &[1.0; 6])],
            &[value_info("x", &[2, 6])],
            &value_info("y", &[2, 6]),
            19,
        )
    };
    assert!(build(&norm(-1)).is_ok());
    assert!(build(&norm(0)).is_err());
    let reduce = |attributes: Vec<Vec<u8>>, with_axes: bool, axes: &[i64], out: &[u64]| {
        let mut inputs = vec!["x"];
        let mut inits = Vec::new();
        if with_axes {
            inputs.push("axes");
            inits.push(int64s("axes", &[axes.len() as u64], axes));
        }
        model(
            &[node("ReduceSum", &inputs, &["y"], &attributes)],
            &inits,
            &[value_info("x", &[2, 3, 4])],
            &value_info("y", out),
            19,
        )
    };
    assert!(
        build(&reduce(
            vec![int_attribute("keepdims", 0)],
            true,
            &[1],
            &[2, 4]
        ))
        .is_ok()
    );
    assert!(build(&reduce(vec![int_attribute("keepdims", 0)], false, &[], &[])).is_err());
    assert!(
        build(&reduce(
            vec![int_attribute("noop_with_empty_axes", 1)],
            true,
            &[1],
            &[2, 1, 4]
        ))
        .is_err()
    );
    assert!(build(&reduce(vec![], true, &[2], &[2, 3, 1])).is_ok());
    // an axis twice
    assert!(
        build(&reduce(
            vec![int_attribute("keepdims", 0)],
            true,
            &[1, 1],
            &[2, 4]
        ))
        .is_err()
    );
}

/// **BatchNormalization-15 and -14 are the version 3 entry at opset 9** once `training_mode` is stated at its default: the heads are the same.
#[test]
fn batch_normalization_at_opset_15_is_the_opset_9_head() {
    let doc = |opset: u64, extra: Vec<Vec<u8>>| {
        let mut attributes = vec![float_attribute("epsilon", 1e-5)];
        attributes.extend(extra);
        model(
            &[node(
                "BatchNormalization",
                &["x", "s", "b", "m", "v"],
                &["y"],
                &attributes,
            )],
            &[
                floats("s", &[3], &[1.0; 3]),
                floats("b", &[3], &[0.0; 3]),
                floats("m", &[3], &[0.1; 3]),
                floats("v", &[3], &[1.0; 3]),
            ],
            &[value_info("x", &[1, 3, 4, 4])],
            &value_info("y", &[1, 3, 4, 4]),
            opset,
        )
    };
    let old = build(&doc(9, vec![])).expect("opset 9");
    let new = build(&doc(15, vec![int_attribute("training_mode", 0)])).expect("opset 15");
    assert_eq!(new.profile_version, 3);
    assert_eq!(new.head.operations, old.head.operations);
    assert_eq!(new.head.records, old.head.records);
    // a training node is not the inference entry
    assert!(build(&doc(15, vec![int_attribute("training_mode", 1)])).is_err());
}

fn int_attribute(name: &str, value: i64) -> Vec<u8> {
    [ld(1, name.as_bytes()), vi(3, value as u64), vi(20, 2)].concat()
}

/// **The padding chain of the Supertonic vocoder folds to the pads of its Pad** (ADR-0045 amendment, static integer subgraphs): a `ConstantOfShape` of
/// zeros, a `Concat` with the torch pad list, a `Reshape` to pairs, a `Slice` with step -1, a `Transpose` and a `Reshape` to a vector, all integers of
/// at most six elements, become the six pads `[0, 0, 6, 0, 0, 0]` in the record of a version 7 `Pad`, and no integer node reaches the head.
/// **Mutation caught:** a folder without integer Reshape or Transpose (the build stops at the first); a Slice that ignores a negative step.
#[test]
fn a_static_integer_chain_folds_into_the_pads_of_a_pad() {
    use tenta_execution_artifact::OnnxGraphField::{Floats, Ints, Spelling};
    let zeros = tensor_attribute("value", &int64s("", &[1], &[0]));
    let bytes = model(
        &[
            node("ConstantOfShape", &["four"], &["zeros"], &[zeros]),
            node(
                "Concat",
                &["six", "zeros"],
                &["joined"],
                &[int_attribute("axis", 0)],
            ),
            node("Reshape", &["joined", "pairs"], &["rows"], &[]),
            node(
                "Slice",
                &["rows", "last", "floor", "zero", "back"],
                &["flipped"],
                &[],
            ),
            node("Transpose", &["flipped"], &["moved"], &[]),
            node("Reshape", &["moved", "flat"], &["list"], &[]),
            node("Cast", &["list"], &["pads"], &[int_attribute("to", 7)]),
            node(
                "Pad",
                &["x", "pads"],
                &["y"],
                &[string_attribute("mode", "constant")],
            ),
        ],
        &[
            int64s("four", &[1], &[4]),
            int64s("six", &[2], &[6, 0]),
            int64s("pairs", &[2], &[-1, 2]),
            int64s("last", &[1], &[-1]),
            int64s("floor", &[1], &[i64::MIN]),
            int64s("zero", &[1], &[0]),
            int64s("back", &[1], &[-1]),
            int64s("flat", &[1], &[-1]),
        ],
        &[value_info("x", &[1, 4, 6])],
        &value_info("y", &[1, 4, 12]),
        19,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 7);
    assert_eq!(operation_names(&built), [("Pad".to_owned(), 19)]);
    assert_eq!(
        record_of(&built, "Pad"),
        [
            Spelling("constant".to_owned()),
            Ints(vec![0, 0, 6, 0, 0, 0]),
            Floats(vec![])
        ]
    );
}

/// **The evaluator refuses by name**: an overflow, a division by zero, and a constant of more than 1,024 elements are each a refusal that names the
/// node and the operand; a constant of exactly 1,024 elements folds.
/// **Mutation caught:** a wrapping add; a division that returns zero; a limit of 1,025.
#[test]
fn the_integer_evaluator_refuses_by_name() {
    let through = |first: &[Vec<u8>], nodes: Vec<Vec<u8>>, ends: &str| {
        let mut all = vec![int64s("zero", &[1], &[0]), int64s("axis", &[1], &[1])];
        all.extend_from_slice(first);
        let mut graph = nodes;
        graph.push(node("Slice", &["x", "zero", ends, "axis"], &["y"], &[]));
        model(
            &graph,
            &all,
            &[value_info("x", &[1, 8, 6])],
            &value_info("y", &[1, 5, 6]),
            13,
        )
    };
    // 3 + 2 = 5: the ends of the slice
    let sum = through(
        &[int64s("a", &[1], &[3]), int64s("b", &[1], &[2])],
        vec![node("Add", &["a", "b"], &["e"], &[])],
        "e",
    );
    build(&sum).expect("builds");
    let overflow = through(
        &[int64s("a", &[1], &[i64::MAX]), int64s("b", &[1], &[1])],
        vec![node("Add", &["a", "b"], &["e"], &[])],
        "e",
    );
    let refused = build(&overflow).expect_err("refused");
    assert!(
        refused.contains("OperandValue") && refused.contains("\"Add\""),
        "{refused}"
    );
    let by_zero = through(
        &[int64s("a", &[1], &[10]), int64s("b", &[1], &[0])],
        vec![node("Div", &["a", "b"], &["e"], &[])],
        "e",
    );
    let refused = build(&by_zero).expect_err("refused");
    assert!(
        refused.contains("OperandValue") && refused.contains("\"Div\""),
        "{refused}"
    );
    // a slice of a constant list of 1,024 elements folds, of 1,025 is refused naming its `data`
    let list = |n: usize| {
        let values: Vec<i64> = (0..n as i64).collect();
        int64s("big", &[n as u64], &values)
    };
    let pick = |n: usize| {
        through(
            &[list(n), int64s("lo", &[1], &[5]), int64s("hi", &[1], &[6])],
            vec![node("Slice", &["big", "lo", "hi"], &["e"], &[])],
            "e",
        )
    };
    build(&pick(1024)).expect("1,024 elements fold");
    let refused = build(&pick(1025)).expect_err("refused");
    assert!(
        refused.contains("OperandValue")
            && refused.contains("\"Slice\"")
            && refused.contains("\"data\""),
        "{refused}"
    );
}

/// **A Cast to float of an integer constant is a constant list node** (ADR-0045 amendment, static integer subgraphs): the counting `int64` weight of
/// the vector estimator, sliced to the sequence length and cast, is one `Constant-11` node of a version 7 head with the record `[shape, elements]`,
/// each element the integer rounded to binary32; the Add that uses it stays an ordinary node.
/// **Mutation caught:** a version 6 head (the profile does not follow the list node); an element truncated, not rounded to nearest (16,777,217).
#[test]
fn a_cast_to_float_of_an_integer_constant_is_a_list_node() {
    use tenta_execution_artifact::OnnxGraphField::{Floats, Ints};
    let counting: Vec<i64> = vec![0, 1, 2, 3, 4, 5, 6, 16_777_217, 8, 9];
    let bytes = model(
        &[
            node("Slice", &["ids", "lo", "hi"], &["head"], &[]),
            node("Cast", &["head"], &["list"], &[int_attribute("to", 1)]),
            node("Add", &["x", "list"], &["y"], &[]),
        ],
        &[
            int64s("ids", &[10], &counting),
            int64s("lo", &[1], &[5]),
            int64s("hi", &[1], &[9]),
        ],
        &[value_info("x", &[1, 4])],
        &value_info("y", &[1, 4]),
        19,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 7);
    assert_eq!(
        operation_names(&built),
        [("Add".to_owned(), 7), ("Constant".to_owned(), 11)]
    );
    assert_eq!(
        record_of(&built, "Constant"),
        [
            Ints(vec![4]),
            Floats(vec![
                5.0_f32.to_bits(),
                6.0_f32.to_bits(),
                16_777_216.0_f32.to_bits(),
                8.0_f32.to_bits()
            ])
        ]
    );
    // no integer tensor reaches the head: the weights are the list's own record
    assert_eq!(built.head.weight_count, 0);
}

/// **The list node's bounds**: a list of more than 1,024 elements is refused where the evaluator refuses it, and a rank-zero list (a scalar cast) by
/// name.
#[test]
fn a_constant_list_stays_within_its_bounds() {
    let list_of = |n: i64| {
        let values: Vec<i64> = (0..n).collect();
        model(
            &[
                node("Cast", &["ids"], &["list"], &[int_attribute("to", 1)]),
                node("Add", &["x", "list"], &["y"], &[]),
            ],
            &[int64s("ids", &[n as u64], &values)],
            &[value_info("x", &[1, n as u64])],
            &value_info("y", &[1, n as u64]),
            19,
        )
    };
    build(&list_of(1024)).expect("1,024 elements");
    assert!(build(&list_of(1025)).is_err());
    let scalar = model(
        &[
            node("Cast", &["one"], &["list"], &[int_attribute("to", 1)]),
            node("Add", &["x", "list"], &["y"], &[]),
        ],
        &[int64s("one", &[], &[3])],
        &[value_info("x", &[1, 4])],
        &value_info("y", &[1, 4]),
        19,
    );
    let refused = build(&scalar).expect_err("refused");
    assert!(refused.contains("rank zero"), "{refused}");
}

/// **The embedding lookup is an executable Gather of a version 7 head**: a float table by an `int64` index input, axis 0, builds `Gather-11` with the record
/// `[axis]` and the result `indices.dims ++ [D]`; a Gather of an integer constant stays a fold, and another axis or `int32` indices are refused.
/// **Mutation caught:** a version 6 head for the lookup; a result without the row dimension.
#[test]
fn an_embedding_gather_builds_a_version_seven_head() {
    use tenta_execution_artifact::OnnxGraphField::Int;
    let doc = |axis: Option<i64>, ids_dtype: u64| {
        let ids_info = {
            let shape: Vec<u8> = [1_u64, 5].iter().flat_map(|d| ld(1, &vi(1, *d))).collect();
            let tensor_type = [vi(1, ids_dtype), ld(2, &shape)].concat();
            [ld(1, b"ids"), ld(2, &ld(1, &tensor_type))].concat()
        };
        let attributes: Vec<Vec<u8>> = axis.iter().map(|a| int_attribute("axis", *a)).collect();
        model(
            &[node("Gather", &["table", "ids"], &["y"], &attributes)],
            &[floats("table", &[40, 6], &vec![0.5; 240])],
            &[ids_info],
            &value_info("y", &[1, 5, 6]),
            13,
        )
    };
    let built = build(&doc(None, 7)).expect("builds");
    assert_eq!(built.profile_version, 7);
    assert_eq!(operation_names(&built), [("Gather".to_owned(), 11)]);
    assert_eq!(record_of(&built, "Gather"), [Int(0)]);
    // the second input port is int64 (the ADR code 98)
    assert_eq!(built.head.inputs.first().map(|row| row.dtype), Some(98));
    assert!(build(&doc(Some(1), 7)).is_err(), "axis 1");
    assert!(build(&doc(None, 6)).is_err(), "int32 indices");
}

fn typed_value_info(name: &str, dtype: u64, dims: &[u64]) -> Vec<u8> {
    let shape: Vec<u8> = dims.iter().flat_map(|d| ld(1, &vi(1, *d))).collect();
    let tensor_type = [vi(1, dtype), ld(2, &shape)].concat();
    [ld(1, name.as_bytes()), ld(2, &ld(1, &tensor_type))].concat()
}

/// **ArgMax and ReduceMax over the last axis build version 7 heads**: the ArgMax result is the `int64` code 98 and its record is the axis as
/// written, `keepdims` and `select_last_index`; the ReduceMax result is the operand's type and its record the normalised axes and `keepdims`.
/// **Mutation caught:** an ArgMax result typed as the float; a dropped attribute.
#[test]
fn arg_max_and_reduce_max_build_a_version_seven_head() {
    use tenta_execution_artifact::OnnxGraphField::{Int, Ints};
    const INT64: u64 = 7;
    let arg = build(&model(
        &[node("ArgMax", &["x"], &["y"], &[int_attribute("axis", -1)])],
        &[],
        &[value_info("x", &[2, 3, 8])],
        &typed_value_info("y", INT64, &[2, 3, 1]),
        13,
    ))
    .expect("an ArgMax builds");
    assert_eq!(arg.profile_version, 7);
    assert_eq!(operation_names(&arg)[0].0, "ArgMax");
    assert_eq!(record_of(&arg, "ArgMax"), [Int(-1), Int(1), Int(0)]);
    let node = &arg.head.nodes[0];
    assert_eq!(arg.head.values[node.results[0] as usize].dtype, 98);
    let max = build(&model(
        &[node_named(
            "ReduceMax",
            &["x"],
            &["y"],
            &[ints_attribute("axes", &[-1])],
        )],
        &[],
        &[value_info("x", &[2, 3, 8])],
        &value_info("y", &[2, 3, 1]),
        13,
    ))
    .expect("a ReduceMax builds");
    assert_eq!(operation_names(&max)[0].0, "ReduceMax");
    assert_eq!(record_of(&max, "ReduceMax"), [Ints(vec![2]), Int(1)]);
}

fn node_named(op: &str, inputs: &[&str], outputs: &[&str], attributes: &[Vec<u8>]) -> Vec<u8> {
    node(op, inputs, outputs, attributes)
}

/// **What the picks do not take is refused**: an ArgMax over another axis, without `keepdims`, or selecting the last index; a ReduceMax over
/// another axis or without `keepdims`.
#[test]
fn what_the_picks_do_not_take_is_refused() {
    const INT64: u64 = 7;
    let arg = |attributes: &[Vec<u8>]| {
        build(&model(
            &[node("ArgMax", &["x"], &["y"], attributes)],
            &[],
            &[value_info("x", &[2, 3, 8])],
            &typed_value_info("y", INT64, &[2, 3, 1]),
            13,
        ))
    };
    let max = |attributes: &[Vec<u8>]| {
        build(&model(
            &[node("ReduceMax", &["x"], &["y"], attributes)],
            &[],
            &[value_info("x", &[2, 3, 8])],
            &value_info("y", &[2, 3, 1]),
            13,
        ))
    };
    assert!(arg(&[int_attribute("axis", 1)]).is_err());
    assert!(arg(&[int_attribute("axis", -1), int_attribute("keepdims", 0)]).is_err());
    assert!(
        arg(&[
            int_attribute("axis", -1),
            int_attribute("select_last_index", 1)
        ])
        .is_err()
    );
    assert!(max(&[ints_attribute("axes", &[1])]).is_err());
    assert!(max(&[ints_attribute("axes", &[-1]), int_attribute("keepdims", 0)]).is_err());
    assert!(max(&[ints_attribute("axes", &[-1])]).is_ok());
}
