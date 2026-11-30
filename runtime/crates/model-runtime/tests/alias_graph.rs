// =============================================================================
// File: alias_graph.rs
// Description: Version aliases (ADR-0045 amendments of 2026-11-01 and 2026-11-30): a model at opset 13 or later builds the head of the same graph at
//              opset 11, and an operator exported below its entry's opset builds the head of the entry's.
// Example: cargo test -p tenta-model-runtime --test alias_graph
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

fn int_attribute(name: &str, value: i64) -> Vec<u8> {
    [ld(1, name.as_bytes()), vi(3, value as u64), vi(20, 2)].concat()
}

fn build_at(opset: u64, nodes: &[Vec<u8>]) -> Result<Built, String> {
    let bytes = model(
        nodes,
        &[],
        &[value_info("x", &[1, 4]), value_info("z", &[1, 4])],
        &value_info("y", &[1, 4]),
        opset,
    );
    build(&bytes)
}

/// **A later opset resolves the unchanged operators to the entries of the earlier ones**: the same graph at opset 11, 13, 17 and
/// 19 builds one head (ADR-0045 amendment of 2026-11-01, version aliases).
/// **Mutation caught:** an alias row that resolves to a different entry; a head that names the later specification version.
#[test]
fn the_same_graph_at_a_later_opset_builds_the_same_head() {
    let nodes = [
        node("Add", &["x", "z"], &["a"], &[]),
        node("Sigmoid", &["a"], &["s"], &[]),
        node("Mul", &["a", "s"], &["m"], &[]),
        node("Sub", &["m", "z"], &["d"], &[]),
        node("Div", &["d", "x"], &["y"], &[]),
    ];
    let base = build_at(11, &nodes).expect("opset 11 builds");
    for opset in [13, 14, 17, 19] {
        let later = build_at(opset, &nodes).unwrap_or_else(|e| panic!("opset {opset}: {e}"));
        assert_eq!(later.profile_version, base.profile_version, "opset {opset}");
        // everything but the source document's own hash (the opset byte differs) and what the manifest derives from it
        let same = |x: &Built, y: &Built| {
            x.head.operations == y.head.operations
                && x.head.records == y.head.records
                && x.head.nodes == y.head.nodes
                && x.head.values == y.head.values
                && x.head.signature == y.head.signature
                && x.head.schema_table == y.head.schema_table
        };
        assert!(same(&later, &base), "opset {opset}");
    }
}

/// **An alias admits no attribute the entry does not name**: Reshape-14's `allowzero` is refused by name even at its default.
/// **Mutation caught:** an alias that lets an unknown attribute through.
#[test]
fn an_added_attribute_is_refused_by_name() {
    let reshape = node(
        "Transpose",
        &["x"],
        &["y"],
        &[
            ints_attribute("perm", &[1, 0]),
            int_attribute("allowzero", 0),
        ],
    );
    let refused = build_at(17, &[reshape]).expect_err("refused");
    assert!(refused.contains("allowzero"), "{refused}");
}

/// **An operator without an alias still refuses at a later opset**: ReduceMean-13 has no alias row (its `axes` move to an input at 18).
#[test]
fn an_operator_without_an_alias_refuses_by_version() {
    let reduce = node(
        "ReduceMean",
        &["x"],
        &["y"],
        &[ints_attribute("axes", &[1])],
    );
    let refused = build_at(13, &[reduce]).expect_err("refused");
    assert!(refused.contains("UnregisteredVersion"), "{refused}");
}

const DTYPE_I64: u64 = 7;

/// A tensor of the graph's initializers: its dimensions, element type, name and little-endian bytes.
fn initializer(name: &str, dims: &[u64], dtype: u64, raw: &[u8]) -> Vec<u8> {
    let mut body: Vec<u8> = dims.iter().flat_map(|d| vi(1, *d)).collect();
    body.extend(vi(2, dtype));
    body.extend(ld(8, name.as_bytes()));
    body.extend(ld(9, raw));
    body
}

fn floats(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    initializer(name, dims, DTYPE_F32, &raw)
}

fn string_attribute(name: &str, value: &str) -> Vec<u8> {
    [ld(1, name.as_bytes()), ld(4, value.as_bytes()), vi(20, 3)].concat()
}

/// **An operator exported below its entry's opset builds the entry's head** (ADR-0045 amendment of 2026-11-30, earlier-version aliases): one graph
/// of Cast, PRelu, Clip, Pad and Gemm at the opsets 11, 12, 13, 16 and 18 builds the head it builds at 19, where every one of the five is an entry
/// or a later-version alias of one.
/// **Mutation caught:** the earlier-version lookup taken out of `resolve` (opset 11 is refused at Cast-9); a row dropped from the list (its opset is
/// refused by the operator's version).
#[test]
fn an_operator_below_its_entrys_opset_builds_the_entrys_head() {
    let nodes = [
        node("Cast", &["x"], &["c"], &[int_attribute("to", 1)]),
        node("PRelu", &["c", "slope"], &["p"], &[]),
        node("Clip", &["p", "low", "high"], &["k"], &[]),
        node(
            "Pad",
            &["k", "pads"],
            &["d"],
            &[string_attribute("mode", "constant")],
        ),
        node("Gemm", &["d", "weight", "bias"], &["y"], &[]),
    ];
    let pads: Vec<u8> = [0i64, 1, 0, 1]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let weight: Vec<f32> = (0..24).map(|i| i as f32 * 0.125 - 1.0).collect();
    let initializers = [
        floats("slope", &[4], &[0.25, 0.5, 0.75, 1.5]),
        floats("low", &[], &[-0.5]),
        floats("high", &[], &[6.0]),
        initializer("pads", &[4], DTYPE_I64, &pads),
        floats("weight", &[6, 4], &weight),
        floats("bias", &[4], &[0.5, -0.5, 0.25, -0.25]),
    ];
    let at = |opset: u64| {
        build(&model(
            &nodes,
            &initializers,
            &[value_info("x", &[1, 4])],
            &value_info("y", &[1, 4]),
            opset,
        ))
    };
    let base = at(19).expect("opset 19 builds");
    assert!(!base.head.operations.is_empty());
    for opset in [11, 12, 13, 16, 18] {
        let earlier = at(opset).unwrap_or_else(|e| panic!("opset {opset}: {e}"));
        assert_eq!(
            earlier.profile_version, base.profile_version,
            "opset {opset}"
        );
        assert!(
            earlier.head.operations == base.head.operations
                && earlier.head.records == base.head.records
                && earlier.head.nodes == base.head.nodes
                && earlier.head.values == base.head.values
                && earlier.head.signature == base.head.signature
                && earlier.head.schema_table == base.head.schema_table,
            "opset {opset}"
        );
    }
    // below the earliest row an operator is still refused by its version
    let refused = at(8).expect_err("opset 8 is refused");
    assert!(refused.contains("UnregisteredVersion"), "{refused}");
}

/// The parts of two heads a backend reads: equal when two documents are one graph to it.
fn same_head(x: &Built, y: &Built) -> bool {
    x.profile_version == y.profile_version
        && x.head.operations == y.head.operations
        && x.head.records == y.head.records
        && x.head.nodes == y.head.nodes
        && x.head.values == y.head.values
        && x.head.signature == y.head.signature
        && x.head.schema_table == y.head.schema_table
}

fn ints(name: &str, values: &[i64]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    initializer(name, &[values.len() as u64], DTYPE_I64, &raw)
}

/// **A Flatten is the Reshape to the two extents its axis cuts the shape into** (ADR-0045 amendment of 2026-11-30, Flatten and the opset
/// 11 Split): at every axis of a `[2, 3, 4]` operand, at opset 11 and 13, it builds the head of the Reshape to that shape, and an axis
/// past the rank is refused.
/// **Mutation caught:** the cut taken one axis late; the Flatten written with its `axis` in the record; the row taken out of
/// `head_equivalent`.
#[test]
fn a_flatten_builds_the_head_of_its_reshape() {
    let flatten = |opset: u64, axis: i64, out: &[u64]| {
        build(&model(
            &[node(
                "Flatten",
                &["x"],
                &["y"],
                &[int_attribute("axis", axis)],
            )],
            &[],
            &[value_info("x", &[2, 3, 4])],
            &value_info("y", out),
            opset,
        ))
    };
    for (axis, out) in [
        (0, [1_u64, 24]),
        (1, [2, 12]),
        (2, [6, 4]),
        (3, [24, 1]),
        (-1, [6, 4]),
        (-3, [1, 24]),
    ] {
        let shape = [out[0] as i64, out[1] as i64];
        let reshape = build(&model(
            &[node("Reshape", &["x", "shape"], &["y"], &[])],
            &[ints("shape", &shape)],
            &[value_info("x", &[2, 3, 4])],
            &value_info("y", &out),
            11,
        ))
        .expect("the Reshape builds");
        for opset in [11, 13] {
            let flat = flatten(opset, axis, &out).unwrap_or_else(|e| panic!("axis {axis}: {e}"));
            assert!(same_head(&flat, &reshape), "axis {axis} at opset {opset}");
        }
    }
    for axis in [4, -4] {
        let refused = flatten(11, axis, &[1, 24]).expect_err("an axis past the rank");
        assert!(refused.contains("axis"), "{refused}");
    }
}

/// **A ReduceMean over a plane is the GlobalAveragePool** (ADR-0045 amendment of 2026-11-30, the mean of a plane): over axes 2 and 3 of a
/// value of four dimensions, written in either order and from either end, keeping the dimensions, it builds the head of the
/// GlobalAveragePool of the same operand, so every backend that runs that runs this, with its sum. Over the last axis it stays a
/// ReduceMean; over any other axes, on any other rank, and as a ReduceMax, it is refused by its axes.
/// **Mutation caught:** the plane read as any two axes; the rule given to ReduceMax; the rank not asked; the node kept a ReduceMean in the
/// head (its record's two fields, its own entry).
#[test]
fn a_reduce_mean_over_a_plane_builds_the_head_of_the_global_average_pool() {
    let reduce = |op: &str, dims: &[u64], axes: &[i64], out: &[u64]| {
        build(&model(
            &[node(
                op,
                &["x"],
                &["y"],
                &[ints_attribute("axes", axes), int_attribute("keepdims", 1)],
            )],
            &[],
            &[value_info("x", dims)],
            &value_info("y", out),
            11,
        ))
    };
    let pool = build(&model(
        &[node("GlobalAveragePool", &["x"], &["y"], &[])],
        &[],
        &[value_info("x", &[2, 3, 4, 5])],
        &value_info("y", &[2, 3, 1, 1]),
        11,
    ))
    .expect("the GlobalAveragePool builds");
    for axes in [[2_i64, 3], [3, 2], [-2, -1], [-1, 2]] {
        let mean = reduce("ReduceMean", &[2, 3, 4, 5], &axes, &[2, 3, 1, 1])
            .unwrap_or_else(|e| panic!("axes {axes:?}: {e}"));
        assert!(same_head(&mean, &pool), "axes {axes:?}");
    }
    // the last axis alone is the ReduceMean it was
    let last = reduce("ReduceMean", &[2, 3, 4, 5], &[3], &[2, 3, 4, 1]).expect("the last axis");
    assert!(!same_head(&last, &pool));
    for (op, dims, axes, out) in [
        (
            "ReduceMean",
            &[2_u64, 3, 4, 5][..],
            &[1_i64, 2][..],
            &[2_u64, 1, 1, 5][..],
        ),
        ("ReduceMean", &[2, 3, 4, 5], &[1, 3], &[2, 1, 4, 1]),
        ("ReduceMean", &[2, 3, 4, 5], &[3, 3], &[2, 3, 4, 1]),
        ("ReduceMean", &[2, 3, 4, 5], &[1, 2, 3], &[2, 1, 1, 1]),
        ("ReduceMean", &[3, 4, 5], &[1, 2], &[3, 1, 1]),
        ("ReduceMean", &[1, 2, 3, 4, 5], &[2, 3], &[1, 2, 1, 1, 5]),
        ("ReduceMax", &[2, 3, 4, 5], &[2, 3], &[2, 3, 1, 1]),
    ] {
        let refused = reduce(op, dims, axes, out).expect_err("not a plane's mean");
        assert!(
            refused.contains("axes"),
            "{op} {dims:?} {axes:?}: {refused}"
        );
    }
}

/// **A Split-11 is the Split-13 of the same sizes**: its `split` attribute, or equal parts where it names none, builds the head of the
/// opset 13 node that takes the sizes as an operand.
/// **Mutation caught:** the attribute not read (the sizes `[1, 3]` become equal parts and the node is refused or differs); the row
/// taken out of `head_equivalent`.
#[test]
fn a_split_11_builds_the_head_of_the_split_13() {
    let graph = |opset: u64, split: Vec<Vec<u8>>, operand: Option<&[i64]>| {
        let mut inputs = vec!["x"];
        let mut initializers = Vec::new();
        if let Some(sizes) = operand {
            inputs.push("sizes");
            initializers.push(ints("sizes", sizes));
        }
        let mut attributes = vec![int_attribute("axis", 1)];
        attributes.extend(split);
        build(&model(
            &[
                node("Split", &inputs, &["a", "b"], &attributes),
                node("Concat", &["b", "a"], &["y"], &[int_attribute("axis", 1)]),
            ],
            &initializers,
            &[value_info("x", &[1, 4])],
            &value_info("y", &[1, 4]),
            opset,
        ))
    };
    for sizes in [[1_i64, 3], [3, 1], [2, 2]] {
        let later = graph(13, Vec::new(), Some(&sizes)).expect("the Split-13 builds");
        let earlier = graph(11, vec![ints_attribute("split", &sizes)], None)
            .unwrap_or_else(|e| panic!("sizes {sizes:?}: {e}"));
        assert!(same_head(&earlier, &later), "sizes {sizes:?}");
    }
    // no sizes named: equal parts at both
    let later = graph(13, Vec::new(), None).expect("the Split-13 builds");
    let earlier = graph(11, Vec::new(), None).expect("the Split-11 builds");
    assert!(same_head(&earlier, &later));
    // sizes that do not fill the axis are refused
    let refused = graph(11, vec![ints_attribute("split", &[1, 2])], None).expect_err("refused");
    assert!(refused.contains("split"), "{refused}");
}
