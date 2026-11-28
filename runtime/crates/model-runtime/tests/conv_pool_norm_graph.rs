// =============================================================================
// File: conv_pool_norm_graph.rs
// Description: The compile of the entries version 3 of the onnx-graph profile adds (ADR-0045 amendment of 2026-11-01):
//              BatchNormalization, ConvTranspose, GlobalAveragePool and HardSigmoid build a head of profile version 3, each
//              rule that refuses names its operand or attribute, and a document without them keeps its earlier head.
// Example: cargo test -p tenta-model-runtime --test conv_pool_norm_graph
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

fn float_attribute(name: &str, value: f32) -> Vec<u8> {
    [
        ld(1, name.as_bytes()),
        varint(2 << 3 | 5),
        value.to_le_bytes().to_vec(),
        vi(20, 1),
    ]
    .concat()
}

fn floats(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(name, DTYPE_F32, dims, &raw)
}

fn batchnorm_model(channels: u64, parameter_len: u64, outputs: &[&str]) -> Vec<u8> {
    let n = parameter_len as usize;
    model(
        &[node(
            "BatchNormalization",
            &["x", "scale", "b", "mean", "var"],
            outputs,
            &[float_attribute("epsilon", 1e-3)],
        )],
        &[
            floats("scale", &[parameter_len], &vec![1.0; n]),
            floats("b", &[parameter_len], &vec![0.0; n]),
            floats("mean", &[parameter_len], &vec![0.0; n]),
            floats("var", &[parameter_len], &vec![1.0; n]),
        ],
        &[value_info("x", &[1, channels, 3, 3])],
        &value_info("y", &[1, channels, 3, 3]),
        11,
    )
}

/// **The four build one version 3 head**: BatchNormalization-9, HardSigmoid-6, ConvTranspose-11 (strides equal to the kernel,
/// the kernel read from the weight) and GlobalAveragePool-1, with the record fields the schedule layouts name.
/// **Mutation caught:** a version 2 head for a version 3 document; a missing resolved list.
#[test]
fn the_four_build_a_version_three_head() {
    let bytes = model(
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
            floats("scale", &[3], &[1.0, 2.0, 3.0]),
            floats("b", &[3], &[0.0; 3]),
            floats("mean", &[3], &[0.5; 3]),
            floats("var", &[3], &[1.0; 3]),
            floats("wt", &[3, 2, 2, 2], &[0.5; 24]),
            floats("cb", &[2], &[0.25, -0.25]),
        ],
        &[value_info("x", &[1, 3, 4, 4])],
        &value_info("y", &[1, 2, 1, 1]),
        11,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 3);
    assert_eq!(
        operations(&built),
        [
            ("BatchNormalization".to_owned(), 9),
            ("ConvTranspose".to_owned(), 11),
            ("GlobalAveragePool".to_owned(), 1),
            ("HardSigmoid".to_owned(), 6),
        ]
    );
    let by_name = |name: &str| {
        let operation = built
            .head
            .operations
            .iter()
            .position(|o| o.name == name)
            .expect("operation") as u32;
        built
            .head
            .nodes
            .iter()
            .find(|n| n.operation == operation)
            .map(|n| built.head.records[n.record as usize].fields.clone())
            .expect("node")
    };
    assert_eq!(
        by_name("BatchNormalization"),
        [
            OnnxGraphField::Float(1e-3_f32.to_bits()),
            OnnxGraphField::Float(0.9_f32.to_bits())
        ]
    );
    assert_eq!(
        by_name("HardSigmoid"),
        [
            OnnxGraphField::Float(0.25_f32.to_bits()),
            OnnxGraphField::Float(0.5_f32.to_bits())
        ]
    );
    assert_eq!(
        by_name("ConvTranspose"),
        [
            OnnxGraphField::Spelling("NOTSET".to_owned()),
            OnnxGraphField::Ints(vec![1, 1]),
            OnnxGraphField::Int(1),
            OnnxGraphField::Ints(vec![2, 2]),
            OnnxGraphField::Ints(vec![0, 0]),
            OnnxGraphField::Ints(vec![0, 0, 0, 0]),
            OnnxGraphField::Ints(vec![2, 2]),
        ]
    );
}

/// **A version 2 document keeps its version 2 head.**
#[test]
fn earlier_documents_keep_their_head() {
    let bytes = model(
        &[node("Mul", &["x", "w"], &["y"], &[])],
        &[floats("w", &[1, 2, 1, 1], &[2.0, 3.0])],
        &[value_info("x", &[1, 2, 3, 4])],
        &value_info("y", &[1, 2, 3, 4]),
        11,
    );
    assert_eq!(build(&bytes).expect("builds").profile_version, 2);
}

/// **The rules refuse by name**: a parameter of the wrong length, a second BatchNormalization output, an overlapping
/// ConvTranspose (strides not equal to the kernel), a ConvTranspose with padding, and GlobalAveragePool of a rank-3 input.
#[test]
fn the_rules_refuse_by_name() {
    let refused = build(&batchnorm_model(3, 2, &["y"])).expect_err("refused");
    assert!(
        refused.contains("OperandShape") && refused.contains("scale"),
        "{refused}"
    );
    let refused = build(&batchnorm_model(3, 3, &["y", "m"])).expect_err("refused");
    assert!(
        refused.contains("OutputNotAdmitted") && refused.contains("mean"),
        "{refused}"
    );
    let transposed = |attributes: &[Vec<u8>]| {
        model(
            &[node("ConvTranspose", &["x", "wt"], &["y"], attributes)],
            &[floats("wt", &[3, 2, 2, 2], &[0.5; 24])],
            &[value_info("x", &[1, 3, 4, 4])],
            &value_info("y", &[1, 2, 8, 8]),
            11,
        )
    };
    let refused = build(&transposed(&[])).expect_err("refused");
    assert!(
        refused.contains("AttributeShape") && refused.contains("strides"),
        "{refused}"
    );
    let refused = build(&transposed(&[
        ints_attribute("strides", &[2, 2]),
        ints_attribute("pads", &[1, 0, 0, 0]),
    ]))
    .expect_err("refused");
    assert!(refused.contains("pads"), "{refused}");
    assert!(build(&transposed(&[ints_attribute("strides", &[2, 2])])).is_ok());
    let pooled = model(
        &[node("GlobalAveragePool", &["x"], &["y"], &[])],
        &[],
        &[value_info("x", &[1, 3, 4])],
        &value_info("y", &[1, 3, 1]),
        11,
    );
    let refused = build(&pooled).expect_err("refused");
    assert!(refused.contains("OperandRank"), "{refused}");
}

/// **A fold-only document with a version 3 entry builds version 3 too**: the compile table holds every real entry.
#[test]
fn a_folded_document_with_a_version_three_entry_builds() {
    let bytes = model(
        &[
            node("Shape", &["x"], &["s"], &[]),
            node("HardSigmoid", &["x"], &["y"], &[]),
        ],
        &[],
        &[value_info("x", &[1, 2, 3, 4])],
        &value_info("y", &[1, 2, 3, 4]),
        11,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 3);
    assert_eq!(operations(&built), [("HardSigmoid".to_owned(), 6)]);
}
