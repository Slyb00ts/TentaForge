// =============================================================================
// File: alias_graph.rs
// Description: Version aliases (ADR-0045 amendment of 2026-11-01): a model at opset 13 or later builds the head of the same graph at opset 11.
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
