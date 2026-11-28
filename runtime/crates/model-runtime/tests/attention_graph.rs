// =============================================================================
// File: attention_graph.rs
// Description: The compile of the entries version 4 of the onnx-graph profile adds (ADR-0045 amendment of 2026-11-01): the
//              layer-normalisation and attention operators of the recognition model build a head of profile version 4, and each
//              restricted subset refuses by name.
// Example: cargo test -p tenta-model-runtime --test attention_graph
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

fn tensor(name: &str, dtype: u64, dims: &[u64], raw: &[u8]) -> Vec<u8> {
    let mut body: Vec<u8> = dims.iter().flat_map(|d| vi(1, *d)).collect();
    body.extend(vi(2, dtype));
    body.extend(ld(8, name.as_bytes()));
    body.extend(ld(9, raw));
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

fn operations(built: &Built) -> Vec<(String, u32)> {
    built
        .head
        .operations
        .iter()
        .map(|o| (o.name.clone(), o.version))
        .collect()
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

fn floats(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(name, DTYPE_F32, dims, &raw)
}

/// **The layer-normalisation and attention idiom builds one version 4 head**: `x - mean(x)` divided by `sqrt(mean((x -
/// mean)^2) + eps)` (ReduceMean, Sub, Pow with the scalar exponent 2.0, Sqrt, Div), then `MatMul` with a weight, `Softmax` on
/// the last axis, `Unsqueeze` and `Squeeze`.
/// **Mutation caught:** a version 3 head for a version 4 document; the exponent not folded into the record.
#[test]
fn layer_norm_and_attention_build_a_version_four_head() {
    let bytes = model(
        &[
            node(
                "ReduceMean",
                &["x"],
                &["mu"],
                &[ints_attribute("axes", &[-1])],
            ),
            node("Sub", &["x", "mu"], &["d"], &[]),
            node("Pow", &["d", "two"], &["d2"], &[]),
            node(
                "ReduceMean",
                &["d2"],
                &["var"],
                &[ints_attribute("axes", &[-1])],
            ),
            node("Add", &["var", "eps"], &["ve"], &[]),
            node("Sqrt", &["ve"], &["sd"], &[]),
            node("Div", &["d", "sd"], &["n"], &[]),
            node("MatMul", &["n", "w"], &["h"], &[]),
            node("Softmax", &["h"], &["s"], &[int_attribute("axis", 2)]),
            node("Unsqueeze", &["s"], &["u"], &[ints_attribute("axes", &[0])]),
            node("Squeeze", &["u"], &["y"], &[ints_attribute("axes", &[0])]),
        ],
        &[
            floats("two", &[], &[2.0]),
            floats("eps", &[1], &[1e-5]),
            floats("w", &[6, 5], &[0.25; 30]),
        ],
        &[value_info("x", &[1, 4, 6])],
        &value_info("y", &[1, 4, 5]),
        11,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 4);
    let names: Vec<String> = operations(&built).into_iter().map(|(n, _)| n).collect();
    for want in [
        "Add",
        "Div",
        "MatMul",
        "Pow",
        "ReduceMean",
        "Softmax",
        "Sqrt",
        "Squeeze",
        "Sub",
        "Unsqueeze",
    ] {
        assert!(names.iter().any(|n| n == want), "{want}: {names:?}");
    }
    let pow = built
        .head
        .operations
        .iter()
        .position(|o| o.name == "Pow")
        .unwrap() as u32;
    let node = built
        .head
        .nodes
        .iter()
        .find(|n| n.operation == pow)
        .unwrap();
    assert_eq!(
        built.head.records[node.record as usize].fields,
        [OnnxGraphField::Floats(vec![2.0_f32.to_bits()])]
    );
}

/// **AveragePool and a batched MatMul build too.**
#[test]
fn average_pool_and_batched_matmul_build() {
    let bytes = model(
        &[
            node(
                "AveragePool",
                &["x"],
                &["p"],
                &[
                    ints_attribute("kernel_shape", &[3, 2]),
                    ints_attribute("strides", &[3, 2]),
                ],
            ),
            node("MatMul", &["p", "q"], &["y"], &[]),
        ],
        &[floats("q", &[4, 5], &[1.0; 20])],
        &[value_info("x", &[1, 2, 9, 8])],
        &value_info("y", &[1, 2, 3, 5]),
        11,
    );
    let built = build(&bytes);
    // [1,2,3,4] x [4,5]: the pool leaves 3 x 4, the product is [1,2,3,5]
    assert_eq!(built.expect("builds").profile_version, 4);
}

/// **The restricted subsets refuse by name**: a Pow with another exponent, a Softmax that is not on the last axis, a
/// ReduceMean over another axis, a padded AveragePool, a MatMul whose inner extents differ.
#[test]
fn the_subsets_refuse_by_name() {
    let pow = |exponent: f32| {
        model(
            &[node("Pow", &["x", "e"], &["y"], &[])],
            &[floats("e", &[], &[exponent])],
            &[value_info("x", &[1, 4])],
            &value_info("y", &[1, 4]),
            11,
        )
    };
    assert!(build(&pow(2.0)).is_ok());
    let refused = build(&pow(3.0)).expect_err("refused");
    assert!(
        refused.contains("RecordNotAdmitted")
            || refused.contains("NotAdmitted")
            || refused.contains("Pow"),
        "{refused}"
    );
    let softmax = model(
        &[node("Softmax", &["x"], &["y"], &[int_attribute("axis", 1)])],
        &[],
        &[value_info("x", &[1, 4, 6])],
        &value_info("y", &[1, 4, 6]),
        11,
    );
    let refused = build(&softmax).expect_err("refused");
    assert!(
        refused.contains("AttributeShape") && refused.contains("axis"),
        "{refused}"
    );
    let reduce = model(
        &[node(
            "ReduceMean",
            &["x"],
            &["y"],
            &[ints_attribute("axes", &[0])],
        )],
        &[],
        &[value_info("x", &[2, 4, 6])],
        &value_info("y", &[1, 4, 6]),
        11,
    );
    let refused = build(&reduce).expect_err("refused");
    assert!(
        refused.contains("AttributeShape") && refused.contains("axes"),
        "{refused}"
    );
    let padded = model(
        &[node(
            "AveragePool",
            &["x"],
            &["y"],
            &[
                ints_attribute("kernel_shape", &[2, 2]),
                ints_attribute("pads", &[1, 0, 0, 0]),
            ],
        )],
        &[],
        &[value_info("x", &[1, 1, 6, 6])],
        &value_info("y", &[1, 1, 3, 3]),
        11,
    );
    let refused = build(&padded).expect_err("refused");
    assert!(refused.contains("pads"), "{refused}");
    let matmul = model(
        &[node("MatMul", &["x", "w"], &["y"], &[])],
        &[floats("w", &[5, 3], &[1.0; 15])],
        &[value_info("x", &[2, 4])],
        &value_info("y", &[2, 3]),
        11,
    );
    let refused = build(&matmul).expect_err("refused");
    assert!(refused.contains("OperandShape"), "{refused}");
}
