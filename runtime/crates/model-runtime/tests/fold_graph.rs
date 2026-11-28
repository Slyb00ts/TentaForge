// =============================================================================
// File: fold_graph.rs
// Description: The fold-only entries (ADR-0045 amendment of 2026-11-01): Shape, Gather and Unsqueeze, and a Concat or Slice
//              over their results, fold into constants at the load. The head names none of them, its profile is the lowest
//              that holds the operations the folding keeps, and a chain that cannot fold is refused by name.
// Example: cargo test -p tenta-model-runtime --test fold_graph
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

/// A node with its own name, so a chain's nodes stay told apart.
fn named(op: &str, inputs: &[&str], outputs: &[&str], attributes: &[Vec<u8>]) -> Vec<u8> {
    node(op, inputs, outputs, attributes)
}

/// **The dynamic-shape idiom folds away**: `Shape(x)`, `Gather` of its first dimension, `Concat` with `-1` and a `Reshape`
/// whose `shape` is the result. The head holds the Reshape alone, under profile version 1, with the folded `shape` in its record.
/// **Mutation caught:** a folded value emitted as a weight; a version 2 head for a document that names Concat.
#[test]
fn the_shape_idiom_folds_into_a_version_one_head() {
    let bytes = model(
        &[
            named("Shape", &["x"], &["s"], &[]),
            named("Gather", &["s", "i"], &["d"], &[]),
            named(
                "Concat",
                &["d", "m"],
                &["target"],
                &[int_attribute("axis", 0)],
            ),
            named("Reshape", &["x", "target"], &["y"], &[]),
        ],
        &[int64s("i", &[0]), int64s("m", &[-1])],
        &[value_info("x", &[1, 3, 4, 4])],
        &value_info("y", &[1, 48]),
        11,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 1);
    assert_eq!(operations(&built), [("Reshape".to_owned(), 5)]);
    assert_eq!(
        built.head.records[0].fields,
        [OnnxGraphField::Ints(vec![1, -1])]
    );
}

/// **Unsqueeze and Slice fold too**: a scalar `Gather` made a vector by `Unsqueeze`, and a `Slice` of a shape.
#[test]
fn unsqueeze_and_slice_fold() {
    let bytes = model(
        &[
            named("Shape", &["x"], &["s"], &[]),
            named("Gather", &["s", "i"], &["d"], &[]),
            named(
                "Unsqueeze",
                &["d"],
                &["dv"],
                &[ints_attribute("axes", &[0])],
            ),
            named("Slice", &["s", "from", "to"], &["tail"], &[]),
            named(
                "Concat",
                &["dv", "tail"],
                &["target"],
                &[int_attribute("axis", 0)],
            ),
            named("Reshape", &["x", "target"], &["y"], &[]),
        ],
        &[
            tensor("i", DTYPE_I64, &[], &1_i64.to_le_bytes()),
            int64s("from", &[2]),
            int64s("to", &[4]),
        ],
        &[value_info("x", &[1, 3, 4, 4])],
        &value_info("y", &[3, 4, 4]),
        11,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 1);
    assert_eq!(operations(&built), [("Reshape".to_owned(), 5)]);
    assert_eq!(
        built.head.records[0].fields,
        [OnnxGraphField::Ints(vec![3, 4, 4])]
    );
}

/// **A negative index counts from the end; an index out of range is refused by name.**
#[test]
fn gather_wraps_a_negative_index_and_refuses_an_overrun() {
    let model_of = |index: i64| {
        model(
            &[
                named("Shape", &["x"], &["s"], &[]),
                named("Gather", &["s", "i"], &["d"], &[]),
                named(
                    "Concat",
                    &["d", "m"],
                    &["target"],
                    &[int_attribute("axis", 0)],
                ),
                named("Reshape", &["x", "target"], &["y"], &[]),
            ],
            &[int64s("i", &[index]), int64s("m", &[-1])],
            &[value_info("x", &[1, 3, 4, 4])],
            &value_info("y", &[4, 12]),
            11,
        )
    };
    let built = build(&model_of(-1)).expect("builds");
    assert_eq!(
        built.head.records[0].fields,
        [OnnxGraphField::Ints(vec![4, -1])]
    );
    let refused = build(&model_of(4)).expect_err("refused");
    assert!(
        refused.contains("OperandValue") && refused.contains("indices"),
        "{refused}"
    );
}

/// **A document naming a Slice and no fold-only entry still builds the version 2 head**, and one that keeps no version 2
/// entry beside folded ones builds version 1.
#[test]
fn the_head_profile_follows_the_kept_operations() {
    let bytes = model(
        &[
            named("Shape", &["x"], &["s"], &[]),
            named("Slice", &["x", "a", "b"], &["z"], &[]),
        ],
        &[int64s("a", &[0]), int64s("b", &[1])],
        &[value_info("x", &[2, 3])],
        &value_info("z", &[1, 3]),
        11,
    );
    let built = build(&bytes).expect("builds");
    assert_eq!(built.profile_version, 2);
    assert_eq!(operations(&built), [("Slice".to_owned(), 11)]);
}

/// **A shape value used as data, and a Reshape whose shape cannot fold, are refused by name.**
#[test]
fn an_unfoldable_chain_is_refused() {
    // the shape of a value is data for an Add: an int64 operand where a float is required
    let as_data = model(
        &[
            named("Shape", &["x"], &["s"], &[]),
            named("Add", &["s", "x"], &["y"], &[]),
        ],
        &[],
        &[value_info("x", &[1, 4])],
        &value_info("y", &[1, 4]),
        11,
    );
    let refused = build(&as_data).expect_err("refused");
    assert!(refused.contains("ElementType"), "{refused}");
    // a Gather whose indices are an input: nothing to fold
    let dynamic = model(
        &[
            named("Shape", &["x"], &["s"], &[]),
            named("Gather", &["s", "i"], &["d"], &[]),
            named(
                "Concat",
                &["d", "d"],
                &["target"],
                &[int_attribute("axis", 0)],
            ),
            named("Reshape", &["x", "target"], &["y"], &[]),
        ],
        &[],
        &[value_info("x", &[1, 4]), value_info("i", &[1])],
        &value_info("y", &[1, 4]),
        11,
    );
    let refused = build(&dynamic).expect_err("refused");
    assert!(
        refused.contains("ShapeOperandNotConstant") && refused.contains("indices"),
        "{refused}"
    );
}

fn text_attribute(name: &str, value: &str) -> Vec<u8> {
    [ld(1, name.as_bytes()), ld(4, value.as_bytes()), vi(20, 3)].concat()
}

fn resize_of(sizes: &[i64], scales: Option<&[f32]>) -> Vec<u8> {
    let mut initializers = vec![tensor("roi", DTYPE_F32, &[0], &[]), int64s("sizes", sizes)];
    initializers.push(match scales {
        Some(values) => tensor(
            "scales",
            DTYPE_F32,
            &[values.len() as u64],
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
        None => tensor("scales", DTYPE_F32, &[0], &[]),
    });
    model(
        &[
            // a fold-only entry puts the document on the compile table, where `sizes` is admitted
            node("Shape", &["x"], &["s"], &[]),
            node(
                "Resize",
                &["x", "roi", "scales", "sizes"],
                &["y"],
                &[
                    text_attribute("coordinate_transformation_mode", "asymmetric"),
                    text_attribute("mode", "nearest"),
                    text_attribute("nearest_mode", "floor"),
                ],
            ),
        ],
        &initializers,
        &[value_info("x", &[1, 2, 3, 4])],
        &value_info("y", &[1, 2, 6, 8]),
        11,
    )
}

/// **A constant `sizes` that is an integer multiple lowers to `scales`**: the head is a version 1 head holding the version 1
/// Resize with `roi` empty and `scales` `[1,1,2,2]`.
/// **Mutation caught:** the compile variant named in the head; a version 2 head.
#[test]
fn resize_sizes_lowers_to_scales() {
    let built = build(&resize_of(&[1, 2, 6, 8], None)).expect("builds");
    assert_eq!(built.profile_version, 1);
    assert_eq!(operations(&built), [("Resize".to_owned(), 11)]);
    let fields = &built.head.records[0].fields;
    assert!(
        fields.contains(&OnnxGraphField::Floats(vec![
            1.0_f32.to_bits(),
            1.0_f32.to_bits(),
            2.0_f32.to_bits(),
            2.0_f32.to_bits()
        ])),
        "{fields:?}"
    );
}

/// **A ratio that is not an integer, a down-scale, a rank mismatch and a `scales` beside `sizes` are each refused by name.**
#[test]
fn resize_sizes_refuses_what_is_not_exact() {
    for sizes in [&[1_i64, 2, 5, 8][..], &[1, 2, 3, 2][..], &[1, 2, 6][..]] {
        let refused = build(&resize_of(sizes, None)).expect_err("refused");
        assert!(
            refused.contains("OperandValue") && refused.contains("sizes"),
            "{refused}"
        );
    }
    let both = build(&resize_of(&[1, 2, 6, 8], Some(&[1.0, 1.0, 2.0, 2.0]))).expect_err("refused");
    assert!(
        both.contains("OperandValue") && both.contains("sizes"),
        "{both}"
    );
}
