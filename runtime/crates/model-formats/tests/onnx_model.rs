// =============================================================================
// File: onnx_model.rs
// Description: Literal ONNX schema wire fixtures, graph scopes, legal pending features and shared budgets.
// Example: cargo test --test onnx_model
// =============================================================================

use tenta_model_formats::onnx::{
    Dimension, ModelBudget, OnnxBudget, OnnxError, OnnxGraphLimits, OnnxLimits, OperatorCoverage,
    Payload, ScopeValidation, read_model,
};
use tenta_model_formats::onnx::{ProtoLimits, WireValue};

use tenta_model_formats::onnx::{Dtype, TypeBody, TypeDocument};

fn tensor_dtype(document: &TypeDocument<'_>) -> Dtype {
    match document.body() {
        Some(TypeBody::Tensor { dtype, .. }) => *dtype,
        other => panic!("expected tensor type, got {other:?}"),
    }
}
fn tensor_shape<'a, 'b>(document: &'b TypeDocument<'a>) -> Option<&'b [Dimension<'a>]> {
    match document.body() {
        Some(TypeBody::Tensor { shape, .. }) => shape.as_deref(),
        other => panic!("expected tensor type, got {other:?}"),
    }
}
fn varint(bytes: &mut Vec<u8>, mut value: u64) {
    while value >= 128 {
        bytes.push((value as u8 & 127) | 128);
        value >>= 7;
    }
    bytes.push(value as u8);
}
fn int(bytes: &mut Vec<u8>, field: u64, value: u64) {
    varint(bytes, field * 8);
    varint(bytes, value);
}
fn blob(bytes: &mut Vec<u8>, field: u64, value: &[u8]) {
    varint(bytes, field * 8 + 2);
    varint(bytes, value.len() as u64);
    bytes.extend(value);
}
fn value(name: &str, shape: Option<&[u64]>, include_type: bool) -> Vec<u8> {
    value_dtype(name, shape, include_type, 1)
}
fn value_dtype(name: &str, shape: Option<&[u64]>, include_type: bool, dtype: u64) -> Vec<u8> {
    let mut info = Vec::new();
    blob(&mut info, 1, name.as_bytes());
    if include_type {
        let mut tensor_type = Vec::new();
        int(&mut tensor_type, 1, dtype);
        if let Some(shape) = shape {
            let mut dims = Vec::new();
            for &extent in shape {
                let mut dim = Vec::new();
                int(&mut dim, 1, extent);
                blob(&mut dims, 1, &dim);
            }
            blob(&mut tensor_type, 2, &dims);
        }
        let mut outer_type = Vec::new();
        blob(&mut outer_type, 1, &tensor_type);
        blob(&mut info, 2, &outer_type);
    }
    info
}
fn node(inputs: &[&str], outputs: &[&str], op: &str) -> Vec<u8> {
    let mut node = Vec::new();
    for input in inputs {
        blob(&mut node, 1, input.as_bytes());
    }
    for output in outputs {
        blob(&mut node, 2, output.as_bytes());
    }
    blob(&mut node, 3, b"node-name");
    blob(&mut node, 4, op.as_bytes());
    node
}
fn graph(nodes: &[Vec<u8>], input: &str, output: &str) -> Vec<u8> {
    let mut graph = Vec::new();
    blob(&mut graph, 2, b"source-graph");
    if !input.is_empty() {
        blob(&mut graph, 11, &value(input, Some(&[]), true));
    }
    for node in nodes {
        blob(&mut graph, 1, node);
    }
    blob(&mut graph, 12, &value(output, Some(&[]), true));
    graph
}
fn model(graph: &[u8], ir: u64) -> Vec<u8> {
    let mut model = Vec::new();
    int(&mut model, 1, ir);
    if ir >= 3 {
        let mut opset = Vec::new();
        blob(&mut opset, 1, b"");
        int(&mut opset, 2, 25);
        blob(&mut model, 8, &opset);
    }
    blob(&mut model, 7, graph);
    model
}
fn budget() -> ModelBudget {
    ModelBudget::new(
        OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
        OnnxGraphLimits::default(),
    )
}
fn attribute(name: &str, kind: u64, field: u64, payload: &[u8]) -> Vec<u8> {
    let mut attr = Vec::new();
    blob(&mut attr, 1, name.as_bytes());
    int(&mut attr, 20, kind);
    blob(&mut attr, field, payload);
    attr
}

#[test]
fn actual_literal_model_node_type_metadata_and_raw_attribute_bytes_are_preserved() {
    let mut n = node(&["x", ""], &["y"], "CustomUnimplemented");
    blob(&mut n, 5, &attribute("fragment", 3, 4, &[0xff, 0, 0x80]));
    let mut integer = Vec::new();
    blob(&mut integer, 1, b"integer");
    int(&mut integer, 20, 2);
    int(&mut integer, 3, i64::MIN as u64);
    blob(&mut n, 5, &integer);
    let mut g = graph(&[n], "x", "y");
    blob(&mut g, 13, &value("y", Some(&[]), true));
    let mut annotation = Vec::new();
    blob(&mut annotation, 1, b"y");
    let mut entry = Vec::new();
    blob(&mut entry, 1, b"scale");
    blob(&mut entry, 2, b"x");
    blob(&mut annotation, 2, &entry);
    blob(&mut g, 14, &annotation);
    let mut m = model(&g, 13);
    let mut entry = Vec::new();
    blob(&mut entry, 1, b"key");
    blob(&mut entry, 2, b"value");
    blob(&mut m, 14, &entry);
    let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(parsed.ir_version(), 13);
    assert_eq!(parsed.opsets(), [("", 25)]);
    assert_eq!(parsed.metadata(), [("key", "value")]);
    assert_eq!(parsed.graph().name(), Some("source-graph"));
    assert_eq!(parsed.graph().scope_validation(), ScopeValidation::Checked);
    let node = &parsed.graph().nodes()[0];
    assert_eq!(node.inputs(), ["x", ""]);
    assert_eq!(node.outputs(), ["y"]);
    assert_eq!(node.name(), Some("node-name"));
    assert_eq!(node.op_type(), "CustomUnimplemented");
    assert_eq!(
        node.operator_coverage(),
        OperatorCoverage::PendingSchemaLoweringAndBackend
    );
    assert_eq!(node.attributes()[0].name(), "fragment");
    let field = node.attributes()[0]
        .source_fields()
        .iter()
        .find(|field| field.number() == 4)
        .unwrap();
    assert_eq!(field.value(), &WireValue::Bytes(&[0xff, 0, 0x80]));
    assert_eq!(
        tensor_shape(parsed.graph().inputs()[0].type_document().unwrap())
            .unwrap()
            .len(),
        0
    );
    assert_eq!(
        parsed.graph().annotations()[0].parameters(),
        [("scale", "x")]
    );
}

#[test]
fn nested_graph_capture_and_optional_subgraph_type_have_actual_scope() {
    let mut nested = Vec::new();
    blob(&mut nested, 12, &value("x", None, false));
    let mut branch = node(&["x"], &["y"], "If");
    blob(&mut branch, 5, &attribute("then_branch", 5, 6, &nested));
    let m = model(&graph(&[branch], "x", "y"), 13);
    let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    let child = &parsed.graph().nodes()[0].attributes()[0].graphs()[0];
    assert_eq!(child.captures(), ["x"]);
    assert!(child.outputs()[0].type_document().is_none());
    let mut shadow = Vec::new();
    blob(&mut shadow, 11, &value("x", None, false));
    blob(&mut shadow, 12, &value("x", None, false));
    let mut branch = node(&["x"], &["y"], "If");
    blob(&mut branch, 5, &attribute("then_branch", 5, 6, &shadow));
    assert_eq!(
        read_model(
            &model(&graph(&[branch], "x", "y"), 13),
            "model.onnx",
            &[],
            &mut budget()
        )
        .unwrap_err(),
        OnnxError::Conflict
    );
}

#[test]
fn initializer_alias_old_ir_rules_and_subgraph_new_ir_pending_are_distinct() {
    let mut tensor = Vec::new();
    int(&mut tensor, 2, 7);
    blob(&mut tensor, 8, b"x");
    blob(&mut tensor, 9, &i64::MIN.to_le_bytes());
    let mut g = graph(&[node(&["x"], &["y"], "Identity")], "", "y");
    blob(&mut g, 11, &value_dtype("x", Some(&[]), true, 7));
    blob(&mut g, 5, &tensor);
    for ir in [3, 4, 13] {
        let m = model(&g, ir);
        let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(parsed.graph().initializers()[0].dtype().id(), 7);
        assert_eq!(parsed.graph().initializers()[0].shape(), []);
        assert_eq!(
            parsed.graph().initializers()[0].payload(),
            Payload::Raw(&i64::MIN.to_le_bytes())
        );
    }
    let mut g = graph(&[node(&["x"], &["y"], "Identity")], "", "y");
    blob(&mut g, 5, &tensor);
    assert_eq!(
        read_model(&model(&g, 3), "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Schema("old IR initializer requires input")
    );
    assert!(read_model(&model(&g, 4), "model.onnx", &[], &mut budget()).is_ok());
    let mut nested = graph(&[node(&["x"], &["z"], "Identity")], "", "z");
    blob(&mut nested, 11, &value_dtype("x", Some(&[]), true, 7));
    blob(&mut nested, 5, &tensor);
    let mut branch = node(&[], &["y"], "If");
    blob(&mut branch, 5, &attribute("branch", 5, 6, &nested));
    let m = model(&graph(&[branch], "outer", "y"), 13);
    let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        parsed.graph().nodes()[0].attributes()[0].graphs()[0].pending()[0].feature(),
        "subgraph initializer/input alias operator semantics"
    );
}

#[test]
fn unknown_rank_unknown_extent_zero_and_scalar_do_not_alias() {
    let mut g = graph(&[node(&["x"], &["y"], "Identity")], "", "y");
    blob(&mut g, 11, &value("x", None, true));
    assert_eq!(
        read_model(&model(&g, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Schema("top-level IO type and shape")
    );
    let mut shape = Vec::new();
    blob(&mut shape, 1, &[]);
    let mut zero = Vec::new();
    int(&mut zero, 1, 0);
    blob(&mut shape, 1, &zero);
    let mut symbol = Vec::new();
    blob(&mut symbol, 2, b"batch");
    blob(&mut shape, 1, &symbol);
    let mut tensor_type = Vec::new();
    int(&mut tensor_type, 1, 1);
    blob(&mut tensor_type, 2, &shape);
    let mut type_proto = Vec::new();
    blob(&mut type_proto, 1, &tensor_type);
    let mut info = Vec::new();
    blob(&mut info, 1, b"x");
    blob(&mut info, 2, &type_proto);
    let mut g = graph(&[node(&["x"], &["y"], "Identity")], "", "y");
    blob(&mut g, 11, &info);
    let m = model(&g, 13);
    let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        tensor_shape(parsed.graph().inputs()[0].type_document().unwrap()).unwrap(),
        &[
            Dimension::Unknown { denotation: None },
            Dimension::Value {
                value: 0,
                denotation: None
            },
            Dimension::Symbol {
                name: "batch",
                denotation: None
            }
        ]
    );
}

#[test]
fn legal_proto2_last_scalar_and_merged_source_features_are_truthful() {
    let g = graph(&[node(&["x"], &["y"], "Identity")], "x", "y");
    let mut m = model(&g, 12);
    int(&mut m, 1, 13);
    blob(&mut m, 25, &[0x0a, 0]);
    let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(parsed.ir_version(), 13);
    assert_eq!(parsed.functions().len(), 1);
    assert_eq!(parsed.functions()[0].name(), Some(""));
    assert_eq!(
        parsed.functions()[0].coverage(),
        tenta_model_formats::onnx::FunctionCoverage::PendingIdentityAttributesOpsetsScopeAndBackend
    );
    assert_eq!(parsed.functions()[0].source_fields()[0].raw(), &[0x0a, 0]);
    assert!(parsed.functions()[0].source_fields()[0].raw().as_ptr() >= m.as_ptr());
    blob(&mut m, 7, &[]);
    let merged = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(merged.graph().nodes().len(), 1);
    assert_eq!(
        merged
            .source_fields()
            .iter()
            .filter(|field| field.number() == 7)
            .count(),
        2
    );
    let mut duplicate = m.clone();
    blob(&mut duplicate, 7, &g);
    assert_eq!(
        read_model(&duplicate, "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Conflict
    );
    let mut g = g.clone();
    blob(
        &mut g,
        15,
        &sparse(&[2, 3], Some(&index_raw(&[1], &[0])), 1, "s"),
    );
    let m = model(&g, 13);
    let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(parsed.graph().scope_validation(), ScopeValidation::Checked);
    assert_eq!(parsed.graph().sparse_initializers().len(), 1);
    assert_eq!(
        parsed.graph().sparse_initializers()[0].values().name(),
        Some("s")
    );
    assert_eq!(
        read_model(&model(&g, 15), "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::UnsupportedIr(15)
    );
}

#[test]
fn ssa_topology_duplicate_opsets_and_attribute_discriminator_fail_closed() {
    for nodes in [
        vec![node(&["missing"], &["y"], "Identity")],
        vec![
            node(&["later"], &["y"], "Identity"),
            node(&["x"], &["later"], "Identity"),
        ],
        vec![node(&["x"], &["x"], "Identity")],
    ] {
        assert!(
            read_model(
                &model(&graph(&nodes, "x", "y"), 13),
                "model.onnx",
                &[],
                &mut budget()
            )
            .is_err()
        );
    }
    let mut n = node(&["x"], &["y"], "Identity");
    blob(&mut n, 5, &attribute("a", 1, 4, b"not-float"));
    assert_eq!(
        read_model(
            &model(&graph(&[n], "x", "y"), 13),
            "model.onnx",
            &[],
            &mut budget()
        )
        .unwrap_err(),
        OnnxError::Conflict
    );
    let mut m = model(&graph(&[node(&["x"], &["y"], "Identity")], "x", "y"), 13);
    let mut imported = Vec::new();
    blob(&mut imported, 1, b"ai.onnx");
    int(&mut imported, 2, 25);
    blob(&mut m, 8, &imported);
    assert_eq!(
        read_model(&m, "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Conflict
    );
}

#[test]
fn original_shared_node_graph_shape_and_metadata_policies_stop_before_growth() {
    let g = graph(
        &[
            node(&["x"], &["y"], "Identity"),
            node(&["y"], &["z"], "Identity"),
        ],
        "x",
        "z",
    );
    let m = model(&g, 13);
    let mut b = budget();
    b.limits.nodes = 1;
    assert_eq!(
        read_model(&m, "model.onnx", &[], &mut b).unwrap_err(),
        OnnxError::Limit("nodes")
    );
    assert_eq!(b.usage.nodes, 1);
    let mut b = budget();
    b.limits.graphs = 0;
    assert_eq!(
        read_model(&m, "model.onnx", &[], &mut b).unwrap_err(),
        OnnxError::Limit("graphs")
    );
    assert_eq!(b.usage.graphs, 0);
    let mut b = budget();
    b.limits.semantic_work = 0;
    assert_eq!(
        read_model(&m, "model.onnx", &[], &mut b).unwrap_err(),
        OnnxError::Limit("graph semantic work")
    );
    assert_eq!(b.usage.semantic_work, 0);
    let mut b = budget();
    b.tensors.wire.limits.metadata_bytes = 8;
    assert!(read_model(&m, "model.onnx", &[], &mut b).is_err());
}

#[test]
fn long_equal_prefix_source_names_exhaust_original_comparison_byte_work() {
    let prefix = "n".repeat(4096);
    let names: Vec<String> = (0..3).map(|index| format!("{prefix}{index}")).collect();
    let mut g = Vec::new();
    for name in &names {
        blob(&mut g, 11, &value(name, Some(&[]), true));
    }
    blob(&mut g, 12, &value(&names[0], Some(&[]), true));
    let m = model(&g, 13);
    assert!(read_model(&m, "model.onnx", &[], &mut budget()).is_ok());
    let mut b = budget();
    b.limits.semantic_work = 8192;
    assert_eq!(
        read_model(&m, "model.onnx", &[], &mut b).unwrap_err(),
        OnnxError::Limit("graph semantic work")
    );
    assert!(b.usage.semantic_work > 4096 && b.usage.semantic_work <= 8192);
    assert_eq!(b.usage.nodes, 0);
}

fn tensor_raw(dtype: u64, shape: &[u64], payload: &[u8]) -> Vec<u8> {
    let mut tensor = Vec::new();
    for &extent in shape {
        int(&mut tensor, 1, extent);
    }
    int(&mut tensor, 2, dtype);
    blob(&mut tensor, 9, payload);
    tensor
}
fn tensor_type(dtype: u64) -> Vec<u8> {
    let mut tensor = Vec::new();
    int(&mut tensor, 1, dtype);
    blob(&mut tensor, 2, &[]);
    let mut outer = Vec::new();
    blob(&mut outer, 1, &tensor);
    outer
}

#[test]
fn all_fourteen_literal_attribute_discriminators_preserve_primitive_and_nested_source_bodies() {
    let literal = [
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 8),
        (8, 9),
        (9, 10),
        (10, 11),
        (11, 22),
        (12, 23),
        (13, 14),
        (14, 15),
    ];
    let mut nested = Vec::new();
    blob(&mut nested, 12, &value("x", None, false));
    let mut n = node(&["x"], &["y"], "SourceAttributeSchemaPendingOperator");
    for (kind, _) in literal {
        let mut a = Vec::new();
        blob(&mut a, 1, format!("attribute-{kind}").as_bytes());
        int(&mut a, 20, kind);
        match kind {
            1 => {
                varint(&mut a, 2 * 8 + 5);
                a.extend(0x8000_0000_u32.to_le_bytes());
            }
            2 => int(&mut a, 3, i64::MIN as u64),
            3 => blob(&mut a, 4, &[0xff, 0, 0x80]),
            4 => blob(
                &mut a,
                5,
                &tensor_raw(1, &[], &0x8000_0000_u32.to_le_bytes()),
            ),
            5 => blob(&mut a, 6, &nested),
            6 => {
                varint(&mut a, 7 * 8 + 5);
                a.extend(0x8000_0000_u32.to_le_bytes());
                let mut packed = 1.0_f32.to_bits().to_le_bytes().to_vec();
                packed.extend(f32::INFINITY.to_bits().to_le_bytes());
                blob(&mut a, 7, &packed);
            }
            7 => {
                int(&mut a, 8, i64::MIN as u64);
                let mut packed = Vec::new();
                varint(&mut packed, 1);
                varint(&mut packed, u64::MAX);
                blob(&mut a, 8, &packed);
            }
            8 => {
                blob(&mut a, 9, &[0xff, 0]);
                blob(&mut a, 9, &[0xfe, 0x80]);
            }
            9 => {
                blob(&mut a, 10, &tensor_raw(7, &[], &i64::MIN.to_le_bytes()));
                blob(
                    &mut a,
                    10,
                    &tensor_raw(11, &[], &1.0000000000000002_f64.to_bits().to_le_bytes()),
                );
                blob(&mut a, 10, &tensor_raw(1, &[0], &[]));
            }
            10 => {
                blob(&mut a, 11, &nested);
                blob(&mut a, 11, &nested);
            }
            11 => blob(&mut a, 22, &sparse(&[2, 3], None, 0, "")),
            12 => {
                blob(&mut a, 23, &sparse(&[2, 3], None, 0, ""));
                blob(&mut a, 23, &sparse(&[2, 3], None, 0, ""));
            }
            13 => blob(&mut a, 14, &tensor_type(10)),
            14 => {
                blob(&mut a, 15, &tensor_type(1));
                blob(&mut a, 15, &tensor_type(7));
            }
            _ => unreachable!(),
        }
        blob(&mut n, 5, &a);
    }
    let m = model(&graph(&[n], "x", "y"), 13);
    let mut b = budget();
    let parsed = read_model(&m, "model.onnx", &[], &mut b).unwrap();
    let attributes = parsed.graph().nodes()[0].attributes();
    for (attribute, &(_, expected_field)) in attributes.iter().zip(&literal) {
        assert!(
            attribute
                .source_fields()
                .iter()
                .any(|field| u64::from(field.number()) == expected_field)
        );
    }
    assert_eq!(
        attributes.iter().map(|a| a.kind()).collect::<Vec<_>>(),
        (1..=14).collect::<Vec<_>>()
    );
    assert_eq!(
        attributes[0]
            .source_fields()
            .iter()
            .find(|field| field.number() == 2)
            .unwrap()
            .value(),
        &WireValue::Fixed32(&0x8000_0000_u32.to_le_bytes())
    );
    assert_eq!(
        attributes[1]
            .source_fields()
            .iter()
            .find(|field| field.number() == 3)
            .unwrap()
            .value(),
        &WireValue::Varint(i64::MIN as u64)
    );
    assert_eq!(
        attributes[2]
            .source_fields()
            .iter()
            .find(|field| field.number() == 4)
            .unwrap()
            .value(),
        &WireValue::Bytes(&[0xff, 0, 0x80])
    );
    assert_eq!(
        attributes[3].tensors()[0].payload(),
        Payload::Raw(&0x8000_0000_u32.to_le_bytes())
    );
    assert_eq!(
        attributes[5]
            .source_fields()
            .iter()
            .filter(|field| field.number() == 7)
            .count(),
        2
    );
    assert_eq!(
        attributes[6]
            .source_fields()
            .iter()
            .filter(|field| field.number() == 8)
            .count(),
        2
    );
    assert_eq!(
        attributes[7]
            .source_fields()
            .iter()
            .filter(|field| field.number() == 9)
            .count(),
        2
    );
    assert_eq!(
        attributes[8]
            .tensors()
            .iter()
            .map(|tensor| tensor.dtype().id())
            .collect::<Vec<_>>(),
        [7, 11, 1]
    );
    assert_eq!(
        attributes[8].tensors()[0].payload(),
        Payload::Raw(&i64::MIN.to_le_bytes())
    );
    assert_eq!(
        attributes[8].tensors()[1].payload(),
        Payload::Raw(&1.0000000000000002_f64.to_bits().to_le_bytes())
    );
    assert_eq!(attributes[8].tensors()[2].shape(), [0]);
    assert_eq!(attributes[8].tensors()[2].payload(), Payload::Raw(&[]));
    for attribute in [&attributes[4], &attributes[9]] {
        for graph in attribute.graphs() {
            assert_eq!(graph.captures(), ["x"]);
        }
    }
    assert_eq!(attributes[10].sparse_tensors().len(), 1);
    assert_eq!(attributes[11].sparse_tensors().len(), 2);
    assert_eq!(tensor_dtype(&attributes[12].types()[0]).id(), 10);
    assert_eq!(
        attributes[13]
            .types()
            .iter()
            .map(|t| tensor_dtype(t).id())
            .collect::<Vec<_>>(),
        [1, 7]
    );
    assert_eq!(b.usage.attributes, 14);
    assert_eq!(b.usage.graphs, 4);
    assert_eq!(b.tensors.usage.tensors, 7);
}

#[test]
fn empty_repeated_attribute_bodies_and_scalar_last_do_not_become_missing_payload_errors() {
    let mut n = node(&["x"], &["y"], "SourceAttributeSchemaPendingOperator");
    for kind in [6, 7, 8, 9, 10, 12, 14] {
        let mut a = Vec::new();
        blob(&mut a, 1, format!("empty-{kind}").as_bytes());
        int(&mut a, 20, kind);
        blob(&mut n, 5, &a);
    }
    let mut last = Vec::new();
    blob(&mut last, 1, b"old");
    blob(&mut last, 1, b"last");
    int(&mut last, 20, 2);
    int(&mut last, 3, 1);
    int(&mut last, 3, i64::MAX as u64);
    blob(&mut n, 5, &last);
    let m = model(&graph(&[n], "x", "y"), 13);
    let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(parsed.graph().nodes()[0].attributes().len(), 8);
    let last = parsed.graph().nodes()[0].attributes().last().unwrap();
    assert_eq!(last.name(), "last");
    assert_eq!(
        last.source_fields()
            .iter()
            .rev()
            .find(|field| field.number() == 3)
            .unwrap()
            .value(),
        &WireValue::Varint(i64::MAX as u64)
    );
}

fn fragmented_value(name: &str, types: &[Vec<u8>]) -> Vec<u8> {
    let mut result = Vec::new();
    blob(&mut result, 1, name.as_bytes());
    for body in types {
        blob(&mut result, 2, body);
    }
    result
}
fn type_body(dtype: Option<u64>, shapes: &[&[u64]]) -> Vec<u8> {
    let mut tensor = Vec::new();
    if let Some(dtype) = dtype {
        int(&mut tensor, 1, dtype);
    }
    for shape in shapes {
        let mut body = Vec::new();
        for &extent in *shape {
            let mut dimension = Vec::new();
            int(&mut dimension, 1, extent);
            blob(&mut body, 1, &dimension);
        }
        blob(&mut tensor, 2, &body);
    }
    let mut outer = Vec::new();
    blob(&mut outer, 1, &tensor);
    outer
}

#[test]
fn discontiguous_model_graph_value_type_and_shape_messages_merge_recursively() {
    let types = [type_body(Some(1), &[]), type_body(None, &[&[2], &[3]])];
    let input = fragmented_value("x", &types);
    let mut first = Vec::new();
    blob(&mut first, 2, b"first-name");
    blob(&mut first, 11, &input);
    let mut second = Vec::new();
    blob(&mut second, 2, b"last-name");
    blob(&mut second, 1, &node(&["x"], &["y"], "Identity"));
    blob(&mut second, 12, &value("y", Some(&[]), true));
    let mut source = model(&first, 13);
    blob(&mut source, 2, b"interleaved producer");
    blob(&mut source, 7, &second);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(parsed.graph().name(), Some("last-name"));
    assert_eq!(parsed.graph().nodes().len(), 1);
    assert_eq!(parsed.graph().inputs().len(), 1);
    assert_eq!(parsed.graph().outputs().len(), 1);
    let input = &parsed.graph().inputs()[0];
    let tensor = input.type_document().unwrap();
    assert_eq!(tensor_dtype(tensor).id(), 1);
    assert_eq!(
        tensor_shape(tensor).unwrap(),
        &[
            Dimension::Value {
                value: 2,
                denotation: None
            },
            Dimension::Value {
                value: 3,
                denotation: None
            },
        ]
    );
    assert_eq!(
        input
            .source_fields()
            .iter()
            .filter(|field| field.number() == 2)
            .count(),
        2
    );
    let frames: Vec<_> = parsed
        .source_fields()
        .iter()
        .filter(|field| field.number() == 7)
        .collect();
    assert_eq!(frames.len(), 2);
    let WireValue::Bytes(first) = frames[0].value() else {
        panic!("first frame");
    };
    let WireValue::Bytes(second) = frames[1].value() else {
        panic!("second frame");
    };
    assert!(second.as_ptr() as usize > first.as_ptr() as usize + first.len());
    for field in parsed.graph().source_fields() {
        let pointer = field.raw().as_ptr() as usize;
        assert!(
            (pointer >= first.as_ptr() as usize && pointer < first.as_ptr() as usize + first.len())
                || (pointer >= second.as_ptr() as usize
                    && pointer < second.as_ptr() as usize + second.len())
        );
    }
}

#[test]
fn singular_attribute_tensors_merge_raw_last_and_typed_repeated_payloads_without_narrowing() {
    let mut raw_first = Vec::new();
    int(&mut raw_first, 1, 2);
    int(&mut raw_first, 2, 1);
    blob(&mut raw_first, 9, &[0]);
    let mut raw_last = Vec::new();
    int(&mut raw_last, 2, 11);
    let mut payload = Vec::new();
    payload.extend(f64::MIN.to_le_bytes());
    payload.extend((-0.0f64).to_le_bytes());
    blob(&mut raw_last, 9, &payload);
    let mut raw_attr = attribute("raw-merged", 4, 5, &raw_first);
    blob(&mut raw_attr, 5, &[]);
    blob(&mut raw_attr, 5, &raw_last);
    let mut typed_first = Vec::new();
    int(&mut typed_first, 1, 3);
    int(&mut typed_first, 2, 7);
    int(&mut typed_first, 7, i64::MIN as u64);
    let mut packed = Vec::new();
    varint(&mut packed, i64::MAX as u64);
    varint(&mut packed, (-1i64) as u64);
    let mut typed_last = Vec::new();
    blob(&mut typed_last, 7, &packed);
    let mut typed_attr = attribute("typed-merged", 4, 5, &typed_first);
    blob(&mut typed_attr, 5, &typed_last);
    let mut n = node(&["x"], &["y"], "SourceTensorAttributesPendingSchema");
    blob(&mut n, 5, &raw_attr);
    blob(&mut n, 5, &typed_attr);
    let source = model(&graph(&[n], "x", "y"), 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let attributes = parsed.graph().nodes()[0].attributes();
    assert_eq!(attributes[0].tensors().len(), 1);
    let tensor = &attributes[0].tensors()[0];
    assert_eq!(tensor.dtype().id(), 11);
    assert_eq!(tensor.shape(), [2]);
    let Payload::Raw(bytes) = tensor.payload() else {
        panic!("raw payload");
    };
    assert_eq!(bytes, payload);
    assert_eq!(
        tensor
            .fields()
            .iter()
            .filter(|field| field.number() == 9)
            .count(),
        2
    );
    assert_eq!(attributes[1].tensors().len(), 1);
    let tensor = &attributes[1].tensors()[0];
    assert_eq!(tensor.dtype().id(), 7);
    assert_eq!(tensor.shape(), [3]);
    let Payload::Typed { slots, .. } = tensor.payload() else {
        panic!("typed payload");
    };
    assert_eq!(slots, 3);
    assert_eq!(
        tensor
            .fields()
            .iter()
            .filter(|field| field.number() == 7)
            .count(),
        2
    );
    assert_eq!(
        tensor.fields()[2].value(),
        &WireValue::Varint(i64::MIN as u64)
    );
    assert_eq!(
        tensor.fields()[3].value(),
        &WireValue::Bytes(packed.as_slice())
    );
}

#[test]
fn singular_graph_and_type_attributes_form_one_object_from_incomplete_fragments() {
    let mut child_first = Vec::new();
    blob(
        &mut child_first,
        1,
        &node(&["x"], &["captured"], "Identity"),
    );
    let mut child_last = Vec::new();
    blob(&mut child_last, 12, &value("captured", None, false));
    let mut graph_attr = attribute("graph-merged", 5, 6, &child_first);
    blob(&mut graph_attr, 6, &child_last);
    let mut type_attr = attribute("type-merged", 13, 14, &type_body(Some(10), &[]));
    blob(&mut type_attr, 14, &type_body(None, &[&[]]));
    let mut n = node(&["x"], &["y"], "SourceNestedAttributesPendingSchema");
    blob(&mut n, 5, &graph_attr);
    blob(&mut n, 5, &type_attr);
    let source = model(&graph(&[n], "x", "y"), 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let attributes = parsed.graph().nodes()[0].attributes();
    assert_eq!(attributes[0].graphs().len(), 1);
    assert_eq!(attributes[0].graphs()[0].captures(), ["x"]);
    assert_eq!(attributes[0].graphs()[0].nodes().len(), 1);
    assert_eq!(attributes[1].types().len(), 1);
    assert_eq!(tensor_dtype(&attributes[1].types()[0]).id(), 10);
    assert_eq!(tensor_shape(&attributes[1].types()[0]).unwrap().len(), 0);
}

#[test]
fn oneof_same_case_merges_and_different_case_clears_old_shape_but_malformed_old_body_refuses() {
    let old = type_body(Some(7), &[&[9]]);
    let mut sequence = Vec::new();
    blob(&mut sequence, 4, &[]);
    let new = type_body(Some(1), &[&[]]);
    let input = fragmented_value("x", &[old.clone(), sequence.clone(), new.clone()]);
    let mut g = graph(&[node(&["x"], &["y"], "Identity")], "", "y");
    blob(&mut g, 11, &input);
    let source = model(&g, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let tensor = parsed.graph().inputs()[0].type_document().unwrap();
    assert_eq!(tensor_dtype(tensor).id(), 1);
    assert!(tensor_shape(tensor).unwrap().is_empty());
    assert!(tensor.pending().is_empty());
    for bad in [vec![128], {
        let mut shape = Vec::new();
        blob(&mut shape, 1, &[128]);
        let mut body = Vec::new();
        blob(&mut body, 2, &shape);
        body
    }] {
        let mut malformed_type = Vec::new();
        blob(&mut malformed_type, 1, &bad);
        let input = fragmented_value("x", &[malformed_type, sequence.clone(), new.clone()]);
        let mut g = graph(&[node(&["x"], &["y"], "Identity")], "", "y");
        blob(&mut g, 11, &input);
        let source = model(&g, 13);
        assert!(matches!(
            read_model(&source, "model.onnx", &[], &mut budget()),
            Err(OnnxError::Wire(_))
        ));
    }
}

#[test]
fn merged_rank_and_span_limits_stop_under_the_original_shared_policy() {
    let input = fragmented_value(
        "x",
        &[type_body(Some(1), &[&[2]]), type_body(None, &[&[3]])],
    );
    let mut g = graph(&[node(&["x"], &["y"], "Identity")], "", "y");
    blob(&mut g, 11, &input);
    let source = model(&g, 13);
    let mut exact = budget();
    exact.tensors.limits.rank = 2;
    read_model(&source, "model.onnx", &[], &mut exact).unwrap();
    let mut limited = budget();
    limited.tensors.limits.rank = 1;
    assert_eq!(
        read_model(&source, "model.onnx", &[], &mut limited).unwrap_err(),
        OnnxError::Limit("rank")
    );
    assert_eq!(limited.tensors.usage.shape_elements, 1);
    let mut hostile = model(&graph(&[node(&["x"], &["y"], "Identity")], "x", "y"), 13);
    for _ in 0..40 {
        blob(&mut hostile, 7, &[]);
    }
    let mut limited = budget();
    limited.tensors.wire.limits.spans = 10;
    assert_eq!(
        read_model(&hostile, "model.onnx", &[], &mut limited).unwrap_err(),
        OnnxError::Wire(tenta_model_formats::onnx::ProtoError::Limit(
            "message spans"
        ))
    );
    assert_eq!(limited.tensors.wire.usage.spans, 10);
}

fn core_type(field: u64, body: &[u8]) -> Vec<u8> {
    let mut output = Vec::new();
    blob(&mut output, field, body);
    output
}
fn child_type(field: u64, child: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    blob(&mut body, 1, child);
    core_type(field, &body)
}
fn map_type(key: u64, child: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    int(&mut body, 1, key);
    blob(&mut body, 2, child);
    core_type(5, &body)
}
fn sparse_type(shape: bool) -> Vec<u8> {
    let mut body = Vec::new();
    int(&mut body, 1, 1);
    if shape {
        blob(&mut body, 2, &[]);
    }
    core_type(8, &body)
}
fn typed_model(type_proto: &[u8], ir: u64) -> Vec<u8> {
    let mut g = Vec::new();
    blob(&mut g, 2, b"typed-source");
    blob(&mut g, 11, &fragmented_value("x", &[type_proto.to_vec()]));
    blob(&mut g, 1, &node(&["x"], &["y"], "SourceOnlyCustom"));
    blob(&mut g, 12, &fragmented_value("y", &[type_proto.to_vec()]));
    model(&g, ir)
}

#[test]
fn literal_five_core_types_bind_top_io_without_fabricated_recursive_tensor_shape() {
    let unknown_rank = type_body(Some(1), &[]);
    let scalar = tensor_type(1);
    let types = [
        scalar,
        child_type(4, &unknown_rank),
        map_type(8, &unknown_rank),
        sparse_type(true),
        child_type(9, &unknown_rank),
    ];
    for (index, source_type) in types.iter().enumerate() {
        let source = typed_model(source_type, 13);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        let value_type = document.graph().inputs()[0].type_document().unwrap();
        assert!(value_type.pending().is_empty());
        let expected_field = [1, 4, 5, 8, 9][index];
        assert_eq!(value_type.source_fields()[0].number(), expected_field);
        assert_eq!(value_type.source_fields()[0].raw(), source_type);
        match value_type.body() {
            Some(TypeBody::Tensor { dtype, shape, .. }) => {
                assert_eq!(dtype.id(), 1);
                assert_eq!(shape.as_ref().unwrap().len(), 0);
            }
            Some(TypeBody::SparseTensor { dtype, shape, .. }) => {
                assert_eq!(dtype.id(), 1);
                assert_eq!(shape.as_ref().unwrap().len(), 0);
            }
            Some(TypeBody::Sequence { element, .. } | TypeBody::Optional { element, .. }) => {
                assert_eq!(tensor_dtype(element).id(), 1);
                assert!(tensor_shape(element).is_none());
            }
            Some(TypeBody::Map { key, value, .. }) => {
                assert_eq!(key.id(), 8);
                assert!(tensor_shape(value).is_none());
            }
            Some(TypeBody::Opaque { .. }) => panic!("unexpected Opaque in five core type fixture"),
            None => panic!("missing source type"),
        }
        assert_eq!(
            document.graph().nodes()[0].operator_coverage(),
            OperatorCoverage::PendingSchemaLoweringAndBackend
        );
    }
    let source = typed_model(&sparse_type(false), 13);
    assert_eq!(
        read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Schema("top-level IO type and shape")
    );
}

#[test]
fn map_keys_follow_independent_literal_nine_id_allowlist() {
    let child = type_body(Some(1), &[]);
    for key in [2, 3, 4, 5, 6, 7, 8, 12, 13] {
        let source = typed_model(&map_type(key, &child), 13);
        let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        assert!(
            matches!(&parsed.graph().inputs()[0].type_document().unwrap().body(), Some(TypeBody::Map { key: dtype, .. }) if u64::from(dtype.id())==key)
        );
    }
    for key in [
        1, 9, 10, 11, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    ] {
        let source = typed_model(&map_type(key, &child), 13);
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::Schema("map key dtype")
        );
    }
    for key in [0, 29, u64::MAX] {
        let source = typed_model(&map_type(key, &child), 13);
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::UnknownDtype
        );
    }
}

#[test]
fn optional_preserves_all_five_captured_categories_including_recursive_optional() {
    let tensor = type_body(Some(1), &[]);
    let children = [
        tensor.clone(),
        sparse_type(false),
        child_type(4, &tensor),
        map_type(7, &tensor),
        child_type(9, &tensor),
    ];
    for (index, child) in children.iter().enumerate() {
        let source = typed_model(&child_type(9, child), 13);
        let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        let Some(TypeBody::Optional { element, .. }) =
            &parsed.graph().inputs()[0].type_document().unwrap().body()
        else {
            panic!("missing Optional");
        };
        assert_eq!(element.source_fields()[0].number(), [1, 8, 4, 5, 9][index]);
    }
    let source = typed_model(&child_type(4, &child_type(9, &tensor)), 13);
    assert!(read_model(&source, "model.onnx", &[], &mut budget()).is_ok());
}

#[test]
fn selected_required_core_fields_validate_after_merge_and_discarded_fragments_still_frame() {
    for field in [1, 4, 5, 8, 9] {
        let incomplete = core_type(field, &[]);
        let source = typed_model(&incomplete, 13);
        assert!(read_model(&source, "model.onnx", &[], &mut budget()).is_err());
        let mut overridden = incomplete;
        overridden.extend(tensor_type(1));
        if field != 1 {
            let source = typed_model(&overridden, 13);
            assert!(read_model(&source, "model.onnx", &[], &mut budget()).is_ok());
        }
    }
    for field in [4, 5, 9] {
        let child_field = if field == 5 { 2 } else { 1 };
        let mut body = Vec::new();
        blob(&mut body, child_field, &[128]);
        let mut overwritten = core_type(field, &body);
        overwritten.extend(tensor_type(1));
        let source = typed_model(&overwritten, 13);
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::Wire(tenta_model_formats::onnx::ProtoError::Truncated)
        );
    }
    for field in [1, 8] {
        let mut body = Vec::new();
        blob(&mut body, 1, &[1]);
        int(&mut body, 1, 1);
        let mut overwritten = core_type(field, &body);
        overwritten.extend(child_type(4, &tensor_type(1)));
        let source = typed_model(&overwritten, 13);
        assert!(matches!(
            read_model(&source, "model.onnx", &[], &mut budget()),
            Err(OnnxError::Schema(_))
        ));
    }
}

#[test]
fn recursive_singular_fragments_merge_and_oneof_reset_preserves_authentic_frames() {
    let first = child_type(4, &type_body(Some(7), &[&[2]]));
    let second = child_type(4, &type_body(None, &[&[3]]));
    let mut source_type = first.clone();
    source_type.extend(&second);
    let source = typed_model(&source_type, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let doc = parsed.graph().inputs()[0].type_document().unwrap();
    assert_eq!(doc.source_fields().len(), 2);
    assert_eq!(doc.source_fields()[0].raw(), first);
    assert_eq!(doc.source_fields()[1].raw(), second);
    let Some(TypeBody::Sequence {
        element,
        source_fields,
    }) = &doc.body()
    else {
        panic!("missing Sequence");
    };
    assert_eq!(source_fields.len(), 2);
    assert_eq!(element.source_fields().len(), 2);
    assert_eq!(tensor_dtype(element).id(), 7);
    assert_eq!(
        tensor_shape(element).unwrap(),
        [
            Dimension::Value {
                value: 2,
                denotation: None
            },
            Dimension::Value {
                value: 3,
                denotation: None
            }
        ]
    );
    let mut reset = source_type;
    reset.extend(child_type(9, &type_body(Some(1), &[])));
    reset.extend(child_type(4, &type_body(Some(10), &[])));
    let source = typed_model(&reset, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let Some(TypeBody::Sequence {
        element,
        source_fields,
    }) = &parsed.graph().inputs()[0].type_document().unwrap().body()
    else {
        panic!("missing Sequence");
    };
    assert_eq!(source_fields.len(), 1);
    assert_eq!(tensor_dtype(element).id(), 10);
    assert!(tensor_shape(element).is_none());
}

#[test]
fn historical_sparse_and_optional_type_gates_preserve_dense_binding_rules() {
    {
        let source_type = child_type(9, &tensor_type(1));
        let old = typed_model(&source_type, 7);
        assert_eq!(
            read_model(&old, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::Schema("type introduced in IR8")
        );
        let new = typed_model(&source_type, 8);
        assert!(read_model(&new, "model.onnx", &[], &mut budget()).is_ok());
    }
    for source_type in [sparse_type(true), child_type(4, &sparse_type(false))] {
        assert_eq!(
            read_model(
                &typed_model(&source_type, 3),
                "model.onnx",
                &[],
                &mut budget()
            )
            .unwrap_err(),
            OnnxError::Schema("sparse type before retained IR4 boundary")
        );
        for ir in 4..=7 {
            assert!(
                read_model(
                    &typed_model(&source_type, ir),
                    "model.onnx",
                    &[],
                    &mut budget()
                )
                .is_ok()
            );
        }
    }
    for source_type in [
        child_type(4, &tensor_type(1)),
        map_type(7, &tensor_type(1)),
        sparse_type(true),
        child_type(9, &tensor_type(1)),
    ] {
        let mut g = Vec::new();
        blob(&mut g, 2, b"typed-initializer");
        blob(&mut g, 11, &fragmented_value("x", &[source_type]));
        let mut t = Vec::new();
        int(&mut t, 2, 1);
        blob(&mut t, 8, b"x");
        blob(&mut t, 9, &1f32.to_le_bytes());
        blob(&mut g, 5, &t);
        blob(&mut g, 12, &value("x", Some(&[]), true));
        let source = model(&g, 13);
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidGeometry
        );
    }
}

#[test]
fn unknown_future_type_fields_remain_borrowed_pending_without_fabricated_core_semantics() {
    let mut future = Vec::new();
    blob(&mut future, 27, &[0xff, 0, 0x80]);
    let source = typed_model(&future, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let doc = parsed.graph().inputs()[0].type_document().unwrap();
    assert!(doc.body().is_none());
    assert_eq!(doc.pending().len(), 1);
    assert_eq!(doc.pending()[0].source_frame(), future);
    let pointer = doc.pending()[0].source_frame().as_ptr() as usize;
    assert!(
        pointer >= source.as_ptr() as usize
            && pointer + future.len() <= source.as_ptr() as usize + source.len()
    );
}

#[test]
fn discarded_numeric_semantics_are_not_selected_semantics_but_wire_fields_remain_checked() {
    for field in [1, 8] {
        for dtype in [0, 29, u64::MAX] {
            let mut body = Vec::new();
            int(&mut body, 1, dtype);
            let discarded = core_type(field, &body);
            let source = typed_model(&discarded, 13);
            assert_eq!(
                read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
                OnnxError::UnknownDtype
            );
            let mut overridden = discarded;
            overridden.extend(child_type(4, &type_body(Some(1), &[])));
            let source = typed_model(&overridden, 13);
            assert!(read_model(&source, "model.onnx", &[], &mut budget()).is_ok());
        }
        let mut dim = Vec::new();
        int(&mut dim, 1, (-1i64) as u64);
        let mut shape = Vec::new();
        blob(&mut shape, 1, &dim);
        let mut body = Vec::new();
        int(&mut body, 1, 1);
        blob(&mut body, 2, &shape);
        let discarded = core_type(field, &body);
        let source = typed_model(&discarded, 13);
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidGeometry
        );
        let mut overridden = discarded;
        overridden.extend(child_type(4, &type_body(Some(1), &[])));
        let source = typed_model(&overridden, 13);
        assert!(read_model(&source, "model.onnx", &[], &mut budget()).is_ok());
        let mut dim = Vec::new();
        blob(&mut dim, 1, &[1]);
        let mut shape = Vec::new();
        blob(&mut shape, 1, &dim);
        let mut malformed = Vec::new();
        blob(&mut malformed, 2, &shape);
        let mut overridden = core_type(field, &malformed);
        overridden.extend(child_type(4, &type_body(Some(1), &[])));
        let source = typed_model(&overridden, 13);
        assert!(matches!(
            read_model(&source, "model.onnx", &[], &mut budget()),
            Err(OnnxError::Schema(_))
        ));
    }
    for key in [0, 1, 27] {
        let discarded = map_type(key, &type_body(Some(1), &[]));
        let selected = typed_model(&discarded, 13);
        assert!(read_model(&selected, "model.onnx", &[], &mut budget()).is_err());
        let mut overridden = discarded;
        overridden.extend(tensor_type(1));
        let source = typed_model(&overridden, 13);
        assert!(read_model(&source, "model.onnx", &[], &mut budget()).is_ok());
    }
    let mut malformed_map = Vec::new();
    blob(&mut malformed_map, 1, &[1]);
    blob(&mut malformed_map, 2, &type_body(Some(1), &[]));
    let mut overridden = core_type(5, &malformed_map);
    overridden.extend(tensor_type(1));
    let source = typed_model(&overridden, 13);
    assert!(matches!(
        read_model(&source, "model.onnx", &[], &mut budget()),
        Err(OnnxError::Schema(_))
    ));
}

#[test]
fn every_known_denotation_field_validates_before_scalar_last_retention() {
    let mut source_type = tensor_type(1);
    blob(&mut source_type, 6, b"first");
    blob(&mut source_type, 6, b"last");
    let source = typed_model(&source_type, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let doc = parsed.graph().inputs()[0].type_document().unwrap();
    assert_eq!(doc.denotation(), Some("last"));
    assert_eq!(doc.source_fields().len(), 3);
    for bad_utf8 in [vec![0xff], vec![0xc0, 0x80]] {
        let mut source_type = tensor_type(1);
        blob(&mut source_type, 6, &bad_utf8);
        blob(&mut source_type, 6, b"last");
        let source = typed_model(&source_type, 13);
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidUtf8
        );
    }
    let mut source_type = tensor_type(1);
    int(&mut source_type, 6, 0);
    blob(&mut source_type, 6, b"last");
    let source = typed_model(&source_type, 13);
    assert!(matches!(
        read_model(&source, "model.onnx", &[], &mut budget()),
        Err(OnnxError::Schema(_))
    ));
}

fn index_raw(shape: &[u64], lanes: &[i64]) -> Vec<u8> {
    let bytes: Vec<u8> = lanes.iter().flat_map(|lane| lane.to_le_bytes()).collect();
    tensor_raw(7, shape, &bytes)
}
fn sparse(shape: &[u64], indices: Option<&[u8]>, nnz: u64, name: &str) -> Vec<u8> {
    let mut source = Vec::new();
    let mut values = tensor_raw(1, &[nnz], &vec![0; nnz as usize * 4]);
    blob(&mut values, 8, name.as_bytes());
    blob(&mut source, 1, &values);
    if let Some(indices) = indices {
        blob(&mut source, 2, indices);
    }
    for &extent in shape {
        int(&mut source, 3, extent);
    }
    source
}
fn sparse_model(source: &[u8], ir: u64) -> Vec<u8> {
    let mut g = graph(&[node(&["s"], &["y"], "Identity")], "", "y");
    blob(&mut g, 15, source);
    model(&g, ir)
}

#[test]
fn sparse_literal_linear_coo_raw_and_profile_pending_geometry_preserve_source() {
    use tenta_model_formats::onnx::SparseValidation;
    for (shape, lanes) in [
        (vec![3], vec![0, 2, 5]),
        (vec![3, 2], vec![0, 0, 0, 2, 1, 2]),
    ] {
        let source = sparse(&[2, 3], Some(&index_raw(&shape, &lanes)), 3, "s");
        let m = sparse_model(&source, 13);
        let mut b = budget();
        let parsed = read_model(&m, "model.onnx", &[], &mut b).unwrap();
        let tensor = &parsed.graph().sparse_initializers()[0];
        assert_eq!(tensor.shape(), [2, 3]);
        assert_eq!(tensor.values().shape(), [3]);
        assert_eq!(tensor.indices().unwrap().dtype().id(), 7);
        assert_eq!(tensor.indices().unwrap().shape(), shape);
        assert_eq!(tensor.validation(), SparseValidation::SourceProfileChecked);
        assert_eq!(b.usage.sparse_values, lanes.len() as u64);
        assert_eq!(b.usage.sparse_read_bytes, lanes.len() as u64 * 8);
        let original = tensor.source_fields()[0].raw().as_ptr() as usize;
        assert!((m.as_ptr() as usize..m.as_ptr() as usize + m.len()).contains(&original));
    }
    for shape in [vec![], vec![0], vec![2, 0]] {
        let m = sparse_model(&sparse(&shape, None, 0, "s"), 13);
        let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(
            parsed.graph().sparse_initializers()[0].validation(),
            SparseValidation::PendingScalarOrZeroDenseGeometry
        );
        assert!(parsed.graph().sparse_initializers()[0].indices().is_none());
    }
    let m = sparse_model(&sparse(&[2, 3], None, 0, "s"), 6);
    assert_eq!(
        read_model(&m, "model.onnx", &[], &mut budget())
            .unwrap()
            .graph()
            .sparse_initializers()[0]
            .validation(),
        SparseValidation::SourceProfileChecked
    );
    assert_eq!(
        read_model(
            &sparse_model(&sparse(&[2, 3], None, 0, "s"), 5),
            "model.onnx",
            &[],
            &mut budget()
        )
        .unwrap_err(),
        OnnxError::Schema("sparse constant requires IR6")
    );
}

#[test]
fn sparse_signed_order_bounds_dtype_rank_and_missing_sources_refuse() {
    for lanes in [vec![-1], vec![6], vec![i64::MIN], vec![i64::MAX]] {
        let m = sparse_model(&sparse(&[2, 3], Some(&index_raw(&[1], &lanes)), 1, "s"), 13);
        assert_eq!(
            read_model(&m, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidValue
        );
    }
    for lanes in [vec![2, 2], vec![3, 1]] {
        let m = sparse_model(&sparse(&[2, 3], Some(&index_raw(&[2], &lanes)), 2, "s"), 13);
        assert_eq!(
            read_model(&m, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidValue
        );
    }
    for lanes in [vec![0, 3], vec![2, 0], vec![-1, 0]] {
        let m = sparse_model(
            &sparse(&[2, 3], Some(&index_raw(&[1, 2], &lanes)), 1, "s"),
            13,
        );
        assert_eq!(
            read_model(&m, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidValue
        );
    }
    for lanes in [vec![0, 2, 0, 2], vec![1, 0, 0, 2]] {
        let m = sparse_model(
            &sparse(&[2, 3], Some(&index_raw(&[2, 2], &lanes)), 2, "s"),
            13,
        );
        assert_eq!(
            read_model(&m, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidValue
        );
    }
    for index in [
        tensor_raw(6, &[1], &[0; 4]),
        index_raw(&[], &[0]),
        index_raw(&[1, 1], &[0]),
        index_raw(&[1, 1, 1], &[0]),
    ] {
        let m = sparse_model(&sparse(&[2, 3], Some(&index), 1, "s"), 13);
        assert_eq!(
            read_model(&m, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidGeometry
        );
    }
    let m = sparse_model(&sparse(&[2, 3], None, 1, "s"), 13);
    assert_eq!(
        read_model(&m, "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Schema("sparse indices")
    );
    assert_eq!(
        read_model(&sparse_model(&[], 13), "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Schema("sparse values")
    );
    let m = sparse_model(&sparse(&[2, 3], None, 0, ""), 13);
    assert_eq!(
        read_model(&m, "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Schema("initializer name")
    );
    for lane in [0, 5] {
        let m = sparse_model(
            &sparse(&[2, 3], Some(&index_raw(&[1], &[lane])), 1, "s"),
            13,
        );
        read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    }
}

#[test]
fn sparse_mixed_packed_unpacked_singular_merge_external_and_raw_frames_are_authentic() {
    let mut dtype = Vec::new();
    int(&mut dtype, 2, 7);
    int(&mut dtype, 1, 3);
    let mut first = dtype.clone();
    int(&mut first, 7, 0);
    blob(&mut first, 7, &[2]);
    let mut second = Vec::new();
    blob(&mut second, 7, &[5]);
    let mut source = sparse(&[2, 3], Some(&first), 3, "s");
    blob(&mut source, 2, &second);
    let m = sparse_model(&source, 13);
    let mut b = budget();
    let parsed = read_model(&m, "model.onnx", &[], &mut b).unwrap();
    assert_eq!(
        parsed.graph().sparse_initializers()[0]
            .indices()
            .unwrap()
            .fields()
            .iter()
            .filter(|f| f.number() == 7)
            .count(),
        3
    );
    assert_eq!(b.usage.sparse_values, 3);
    assert_eq!(b.usage.sparse_read_bytes, 2);
    let mut negative = dtype.clone();
    let mut sign = Vec::new();
    varint(&mut sign, i64::MIN as u64);
    varint(&mut sign, 0);
    varint(&mut sign, 5);
    blob(&mut negative, 7, &sign);
    assert_eq!(
        read_model(
            &sparse_model(&sparse(&[2, 3], Some(&negative), 3, "s"), 13),
            "model.onnx",
            &[],
            &mut budget()
        )
        .unwrap_err(),
        OnnxError::InvalidValue
    );
    let mut external = dtype;
    int(&mut external, 14, 1);
    for (key, value) in [
        ("location", "indices.bin"),
        ("offset", "8"),
        ("length", "24"),
    ] {
        let mut entry = Vec::new();
        blob(&mut entry, 1, key.as_bytes());
        blob(&mut entry, 2, value.as_bytes());
        blob(&mut external, 13, &entry);
    }
    let data: Vec<u8> = [99_i64, 0, 2, 5, 99]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let m = sparse_model(&sparse(&[2, 3], Some(&external), 3, "s"), 13);
    let parsed = read_model(&m, "model.onnx", &[("indices.bin", &data)], &mut budget()).unwrap();
    match &parsed.graph().sparse_initializers()[0]
        .indices()
        .unwrap()
        .payload()
    {
        Payload::External {
            bytes,
            offset,
            length,
            ..
        } => {
            assert_eq!((*offset, *length), (8, 24));
            assert_eq!(bytes.as_ptr(), data[8..].as_ptr());
        }
        other => panic!("expected original external range: {other:?}"),
    }
    let mut split_values = Vec::new();
    let mut value_shape = Vec::new();
    int(&mut value_shape, 1, 0);
    blob(&mut split_values, 1, &value_shape);
    let mut value_body = Vec::new();
    int(&mut value_body, 2, 1);
    blob(&mut value_body, 8, b"s");
    blob(&mut value_body, 9, &[]);
    blob(&mut split_values, 1, &value_body);
    int(&mut split_values, 3, 6);
    let m = sparse_model(&split_values, 13);
    let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        parsed.graph().sparse_initializers()[0]
            .source_fields()
            .iter()
            .filter(|f| f.number() == 1)
            .count(),
        2
    );
    let mut malformed = Vec::new();
    blob(&mut malformed, 1, &[0x08, 0x80]);
    malformed.extend(split_values);
    assert!(matches!(
        read_model(
            &sparse_model(&malformed, 13),
            "model.onnx",
            &[],
            &mut budget()
        ),
        Err(OnnxError::Wire(_))
    ));
}

#[test]
fn sparse_graph_names_dense_collisions_attributes_and_input_alias_pending_are_checked() {
    let s = sparse(&[2, 3], None, 0, "s");
    let mut g = graph(&[node(&["s"], &["y"], "Identity")], "", "y");
    blob(&mut g, 15, &s);
    blob(&mut g, 15, &s);
    assert_eq!(
        read_model(&model(&g, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Conflict
    );
    let mut dense = tensor_raw(1, &[0], &[]);
    blob(&mut dense, 8, b"s");
    let mut g = graph(&[node(&["s"], &["y"], "Identity")], "", "y");
    blob(&mut g, 5, &dense);
    blob(&mut g, 15, &s);
    assert_eq!(
        read_model(&model(&g, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Conflict
    );
    let mut g = graph(&[node(&["s"], &["y"], "Identity")], "s", "y");
    blob(&mut g, 15, &s);
    let m = model(&g, 13);
    let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        parsed.graph().pending()[0].feature(),
        "sparse initializer/input type compatibility"
    );
    let mut n = node(&["x"], &["y"], "Identity");
    let mut singular = attribute("sparse", 11, 22, &sparse(&[2, 3], None, 0, ""));
    blob(&mut singular, 22, &[]);
    blob(&mut n, 5, &singular);
    let mut repeated = attribute("sparse-list", 12, 23, &sparse(&[2, 3], None, 0, ""));
    blob(&mut repeated, 23, &sparse(&[2, 3], None, 0, ""));
    blob(&mut n, 5, &repeated);
    let m = model(&graph(&[n], "x", "y"), 13);
    let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        parsed.graph().nodes()[0].attributes()[0]
            .sparse_tensors()
            .len(),
        1
    );
    assert_eq!(
        parsed.graph().nodes()[0].attributes()[0]
            .source_fields()
            .iter()
            .filter(|f| f.number() == 22)
            .count(),
        2
    );
    assert_eq!(
        parsed.graph().nodes()[0].attributes()[1]
            .sparse_tensors()
            .len(),
        2
    );
}

#[test]
fn sparse_shared_semantic_limits_rank_objects_and_dense_product_overflow_are_checked() {
    let source = sparse(&[2, 3], Some(&index_raw(&[3], &[0, 2, 5])), 3, "s");
    let m = sparse_model(&source, 13);
    let mut exact = budget();
    exact.limits.sparse_values = 3;
    exact.limits.sparse_read_bytes = 24;
    exact.limits.sparse_work = 27;
    read_model(&m, "model.onnx", &[], &mut exact).unwrap();
    for (values, reads, work, error) in [
        (2, 24, 27, "sparse values"),
        (3, 23, 27, "sparse read bytes"),
        (3, 24, 26, "sparse work"),
    ] {
        let mut b = budget();
        b.limits.sparse_values = values;
        b.limits.sparse_read_bytes = reads;
        b.limits.sparse_work = work;
        assert_eq!(
            read_model(&m, "model.onnx", &[], &mut b).unwrap_err(),
            OnnxError::Limit(error)
        );
        assert_eq!(b.usage.sparse_values, 2);
        assert_eq!(b.usage.sparse_read_bytes, 16);
        assert_eq!(b.usage.sparse_work, 18);
    }
    let mut n = node(&["x"], &["y"], "Identity");
    let attribute_sparse = sparse(&[2, 3], Some(&index_raw(&[1], &[0])), 1, "");
    blob(&mut n, 5, &attribute("first", 11, 22, &attribute_sparse));
    blob(&mut n, 5, &attribute("second", 11, 22, &attribute_sparse));
    let m = model(&graph(&[n], "x", "y"), 13);
    let mut b = budget();
    b.limits.sparse_values = 1;
    assert_eq!(
        read_model(&m, "model.onnx", &[], &mut b).unwrap_err(),
        OnnxError::Limit("sparse values")
    );
    assert_eq!(b.usage.sparse_values, 1);
    assert_eq!(b.usage.sparse_read_bytes, 8);
    let m = sparse_model(&source, 13);
    let mut b = budget();
    b.tensors.limits.rank = 1;
    assert_eq!(
        read_model(&m, "model.onnx", &[], &mut b).unwrap_err(),
        OnnxError::Limit("rank")
    );
    let mut b = budget();
    b.limits.retained_objects = 0;
    assert_eq!(
        read_model(&m, "model.onnx", &[], &mut b).unwrap_err(),
        OnnxError::Limit("graph objects")
    );
    let source = sparse(&[i64::MAX as u64, i64::MAX as u64], None, 0, "s");
    assert_eq!(
        read_model(&sparse_model(&source, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Overflow
    );
    let mut shape_negative = sparse(&[], None, 0, "s");
    int(&mut shape_negative, 3, u64::MAX);
    assert_eq!(
        read_model(
            &sparse_model(&shape_negative, 13),
            "model.onnx",
            &[],
            &mut budget()
        )
        .unwrap_err(),
        OnnxError::InvalidGeometry
    );
}

use tenta_model_formats::onnx::{DataDocument, DataKind, DataProfile, read_data};

fn detached_tensor(dtype: u64, shape: &[u64], raw: &[u8]) -> Vec<u8> {
    let mut source = Vec::new();
    for &extent in shape {
        int(&mut source, 1, extent);
    }
    int(&mut source, 2, dtype);
    if !raw.is_empty() {
        blob(&mut source, 9, raw);
    }
    source
}
fn detached_sequence(category: u64, field: u64, bodies: &[Vec<u8>]) -> Vec<u8> {
    let mut source = Vec::new();
    int(&mut source, 2, category);
    for body in bodies {
        blob(&mut source, field, body);
    }
    source
}
fn detached_optional(category: u64, field: u64, body: Option<&[u8]>) -> Vec<u8> {
    let mut source = Vec::new();
    int(&mut source, 2, category);
    if let Some(body) = body {
        blob(&mut source, field, body);
    }
    source
}
fn detached_budget() -> ModelBudget {
    ModelBudget::new(
        OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
        OnnxGraphLimits::default(),
    )
}
fn detached_map(key: u64, integer_keys: &[u64], string_keys: &[&[u8]], values: &[u8]) -> Vec<u8> {
    let mut source = Vec::new();
    int(&mut source, 2, key);
    for &key in integer_keys {
        int(&mut source, 3, key);
    }
    for key in string_keys {
        blob(&mut source, 4, key);
    }
    blob(&mut source, 5, values);
    source
}
fn detached_sparse() -> Vec<u8> {
    let values = detached_tensor(1, &[1], &1f32.to_le_bytes());
    let indices = detached_tensor(7, &[1], &0i64.to_le_bytes());
    let mut source = Vec::new();
    blob(&mut source, 1, &values);
    blob(&mut source, 2, &indices);
    int(&mut source, 3, 2);
    source
}
#[test]
fn detached_literal_schema_categories_route_all_five_original_source_paths() {
    let tensor = detached_tensor(1, &[1], &1f32.to_le_bytes());
    let sparse = detached_sparse();
    let sequence = detached_sequence(1, 3, std::slice::from_ref(&tensor));
    let map = detached_map(7, &[0], &[], &sequence);
    let optional = detached_optional(1, 3, Some(&tensor));
    let bodies = [tensor, sparse, sequence, map, optional];
    let kinds = [
        DataKind::Tensor,
        DataKind::SparseTensor,
        DataKind::Sequence,
        DataKind::Map,
        DataKind::Optional,
    ];
    for (index, body) in bodies.iter().enumerate() {
        let category = index as u64 + 1;
        let field = category + 2;
        let source = detached_sequence(category, field, std::slice::from_ref(body));
        let DataDocument::Sequence(document) =
            read_data(DataKind::Sequence, &source, &[], 13, &mut detached_budget()).unwrap()
        else {
            panic!("sequence expected");
        };
        assert_eq!(document.element_category(), category);
        assert_eq!(document.elements().len(), 1);
        assert_eq!(document.elements()[0].kind(), kinds[index]);
        if category == 5 {
            assert_eq!(
                document.profile(),
                DataProfile::PendingOptionalCheckerCategory
            );
        }
        let source = detached_optional(category, field, Some(body));
        let DataDocument::Optional(document) =
            read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap()
        else {
            panic!("optional expected");
        };
        assert!(document.body().is_some());
        assert_eq!(document.body().unwrap().kind(), kinds[index]);
        assert_eq!(
            document.source_fields().last().unwrap().number(),
            field as u32
        );
    }
}
#[test]
fn detached_empty_known_categories_and_undefined_optional_preserve_profile_boundaries() {
    for category in 1..=5 {
        let source = [0x10, category];
        let DataDocument::Sequence(sequence) =
            read_data(DataKind::Sequence, &source, &[], 13, &mut detached_budget()).unwrap()
        else {
            panic!("sequence expected");
        };
        assert!(sequence.elements().is_empty());
        let DataDocument::Optional(optional) =
            read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap()
        else {
            panic!("optional expected");
        };
        assert!(optional.body().is_none());
    }
    let source = [0x10, 0];
    let DataDocument::Optional(optional) =
        read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("optional expected");
    };
    assert_eq!(optional.profile(), DataProfile::SourceProfileChecked);
    let tensor = detached_tensor(1, &[1], &0f32.to_le_bytes());
    let source = detached_optional(0, 3, Some(&tensor));
    let DataDocument::Pending(optional) =
        read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("pending optional expected");
    };
    assert_eq!(optional.kind(), DataKind::Optional);
    assert_eq!(optional.declared_scalar(), Some(0));
    assert_eq!(optional.children().len(), 1);
    let source = detached_sequence(99, 3, &[tensor]);
    let DataDocument::Pending(sequence) =
        read_data(DataKind::Sequence, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("pending sequence expected");
    };
    assert_eq!(sequence.declared_scalar(), Some(99));
    assert_eq!(sequence.children().len(), 1);
    let source = detached_sequence(
        99,
        3,
        &[
            detached_tensor(1, &[1], &[0; 4]),
            detached_tensor(7, &[1], &[0; 8]),
        ],
    );
    let DataDocument::Pending(sequence) =
        read_data(DataKind::Sequence, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("pending sequence expected");
    };
    assert_eq!(sequence.children().len(), 2);
    assert_eq!(sequence.declared_scalar(), Some(99));
    for (child, expected) in sequence.children().iter().zip([1, 7]) {
        let DataDocument::Pending(tensor) = child else {
            panic!("pending tensor expected");
        };
        assert_eq!(tensor.declared_scalar(), Some(expected));
        assert_eq!(tensor.kind(), DataKind::Tensor);
    }
    assert_eq!(
        read_data(DataKind::Optional, &[], &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::Schema("detached data category")
    );
}
#[test]
fn detached_tensor_sequences_compare_literal_dtype_but_allow_distinct_shapes() {
    let scalar = detached_tensor(1, &[], &1f32.to_le_bytes());
    let vector = detached_tensor(1, &[2], &[0; 8]);
    let source = detached_sequence(1, 3, &[scalar.clone(), vector]);
    let DataDocument::Sequence(sequence) =
        read_data(DataKind::Sequence, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("sequence expected");
    };
    let DataDocument::Tensor(first) = &sequence.elements()[0] else {
        panic!("tensor expected");
    };
    let DataDocument::Tensor(second) = &sequence.elements()[1] else {
        panic!("tensor expected");
    };
    assert!(first.shape().is_empty());
    assert_eq!(second.shape(), [2]);
    let other = detached_tensor(7, &[1], &[0; 8]);
    let source = detached_sequence(1, 3, &[scalar, other]);
    assert_eq!(
        read_data(DataKind::Sequence, &source, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::Schema("sequence tensor dtype homogeneity")
    );
}
#[test]
fn detached_category_conflicts_are_logical_errors_not_invented_oneof_reset() {
    let tensor = detached_tensor(1, &[1], &[0; 4]);
    let sequence = detached_sequence(1, 3, std::slice::from_ref(&tensor));
    let mut source = detached_optional(1, 3, Some(&tensor));
    blob(&mut source, 5, &sequence);
    assert_eq!(
        read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::Schema("optional body category")
    );
    let mut source = detached_sequence(1, 3, &[tensor]);
    blob(&mut source, 5, &sequence);
    assert_eq!(
        read_data(DataKind::Sequence, &source, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::Schema("sequence body category")
    );
}
#[test]
fn detached_optional_singular_fragments_merge_without_materialized_concatenation() {
    let mut source = vec![0x10, 1];
    blob(&mut source, 3, &[0x08, 1, 0x10, 1]);
    blob(&mut source, 3, &[0x4a, 4, 0, 0, 0x80, 0x3f]);
    let DataDocument::Optional(optional) =
        read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("optional expected");
    };
    assert!(optional.body().is_some());
    let DataDocument::Tensor(tensor) = optional.body().unwrap() else {
        panic!("tensor expected");
    };
    assert_eq!(tensor.shape(), [1]);
    assert_eq!(tensor.dtype().id(), 1);
    let Payload::Raw(payload) = &tensor.payload() else {
        panic!("raw expected");
    };
    assert_eq!(*payload, 1f32.to_le_bytes());
    assert!(payload.as_ptr() >= source.as_ptr());
    assert!((payload.as_ptr() as usize) + payload.len() <= source.as_ptr() as usize + source.len());
    assert_eq!(
        optional
            .source_fields()
            .iter()
            .filter(|field| field.number() == 3)
            .count(),
        2
    );
    let mut source = vec![0x10, 3];
    blob(&mut source, 5, &[0x10, 1]);
    blob(&mut source, 5, &[0x1a, 8, 0x08, 1, 0x10, 1, 0x4a, 2, 0, 0]);
    assert!(read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).is_err());
    let mut source = vec![0x10, 3];
    blob(&mut source, 5, &[0x10, 1]);
    let tensor = detached_tensor(1, &[1], &[0; 4]);
    let mut fragment = Vec::new();
    blob(&mut fragment, 3, &tensor);
    blob(&mut source, 5, &fragment);
    let DataDocument::Optional(optional) =
        read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("optional expected");
    };
    let DataDocument::Sequence(sequence) = optional.body().unwrap() else {
        panic!("sequence expected");
    };
    assert_eq!(sequence.elements().len(), 1);
    assert_eq!(sequence.source_fields().len(), 2);
}
#[test]
fn detached_known_scalar_spellings_all_validate_before_last_value_selection() {
    for prefix in [vec![0x0a, 1, 0xff], vec![0x08, 1], vec![0x12, 0]] {
        let mut source = prefix;
        blob(&mut source, 1, b"valid");
        int(&mut source, 2, 1);
        assert!(read_data(DataKind::Sequence, &source, &[], 13, &mut detached_budget()).is_err());
    }
    let source = [0x10, 99, 0x10, 1, 0x0a, 1, b'a', 0x0a, 1, b'b'];
    let DataDocument::Sequence(sequence) =
        read_data(DataKind::Sequence, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("sequence expected");
    };
    assert_eq!(sequence.element_category(), 1);
    assert_eq!(sequence.name(), Some("b"));
    let mut source = vec![0x10, 1];
    blob(&mut source, 3, &[0x08, 0x80]);
    blob(&mut source, 3, &[0x08, 1, 0x10, 1, 0x4a, 4, 0, 0, 0, 0]);
    assert!(matches!(
        read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()),
        Err(OnnxError::Wire(_))
    ));
    let source = [0x10, 1, 0x18, 0];
    assert_eq!(
        read_data(DataKind::Sequence, &source, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::Schema("bytes required")
    );
}
#[test]
fn detached_maps_preserve_arbitrary_byte_keys_and_original_integer_spellings() {
    let tensor = detached_tensor(1, &[1], &[0; 4]);
    let sequence = detached_sequence(1, 3, &[tensor.clone(), tensor.clone()]);
    let source = detached_map(8, &[], &[&[0xff, 0, 0x80], b""], &sequence);
    let DataDocument::Map(map) =
        read_data(DataKind::Map, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("map expected");
    };
    assert_eq!(map.string_keys(), [&[0xff, 0, 0x80][..], &[]]);
    assert_eq!(map.values().elements().len(), 2);
    assert_eq!(
        map.profile(),
        DataProfile::PendingMapKeyInterpretationAndDeepTypes
    );
    assert!(map.string_keys()[0].as_ptr() >= source.as_ptr());
    let mut source = vec![0x10, 13];
    int(&mut source, 3, u64::MAX);
    blob(&mut source, 3, &[0]);
    blob(&mut source, 5, &sequence);
    let DataDocument::Map(map) =
        read_data(DataKind::Map, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("map expected");
    };
    assert_eq!(map.integer_key_count(), 2);
    assert_eq!(map.key_dtype_id(), 13);
    assert_eq!(map.source_fields()[1].value(), &WireValue::Varint(u64::MAX));
    for key in [2, 3, 4, 5, 6, 7, 8, 12, 13] {
        let empty = detached_sequence(1, 3, &[]);
        let source = detached_map(key, &[], &[], &empty);
        assert!(read_data(DataKind::Map, &source, &[], 13, &mut detached_budget()).is_ok());
    }
}
#[test]
fn detached_map_cardinality_kind_and_optional_values_profiles_are_distinct() {
    let tensor = detached_tensor(1, &[1], &[0; 4]);
    let sequence = detached_sequence(1, 3, std::slice::from_ref(&tensor));
    for source in [
        detached_map(7, &[], &[], &sequence),
        detached_map(8, &[0], &[], &sequence),
        detached_map(7, &[], &[b"x"], &sequence),
        detached_map(7, &[0], &[b"x"], &sequence),
    ] {
        assert!(read_data(DataKind::Map, &source, &[], 13, &mut detached_budget()).is_err());
    }
    let optional = detached_optional(1, 3, Some(&tensor));
    let sequence = detached_sequence(5, 7, &[optional]);
    let source = detached_map(7, &[0], &[], &sequence);
    let DataDocument::Map(map) =
        read_data(DataKind::Map, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("map expected");
    };
    assert_eq!(map.profile(), DataProfile::PendingOptionalCheckerCategory);
    let source = [0x10, 0, 0x2a, 2, 0x10, 1];
    assert_eq!(
        read_data(DataKind::Map, &source, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::UnsupportedDataKeyType(0)
    );
    let source = [0x10, 7];
    assert_eq!(
        read_data(DataKind::Map, &source, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::Schema("map values")
    );
}
#[test]
fn detached_map_values_singular_merge_and_recursive_depth_use_original_wire_budget() {
    let mut source = vec![0x10, 7, 0x18, 0];
    blob(&mut source, 5, &[0x10, 1]);
    let tensor = detached_tensor(1, &[1], &[0; 4]);
    let mut values = Vec::new();
    blob(&mut values, 3, &tensor);
    blob(&mut source, 5, &values);
    let DataDocument::Map(map) =
        read_data(DataKind::Map, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("map expected");
    };
    assert_eq!(map.values().elements().len(), 1);
    assert_eq!(map.values().source_fields().len(), 2);
    let mut source = detached_optional(0, 3, None);
    for _ in 0..4 {
        source = detached_optional(5, 7, Some(&source));
    }
    let mut budget = ModelBudget::new(
        OnnxBudget::new(
            OnnxLimits::default(),
            ProtoLimits {
                depth: 3,
                ..ProtoLimits::default()
            },
        )
        .unwrap(),
        OnnxGraphLimits::default(),
    );
    assert_eq!(
        read_data(DataKind::Optional, &source, &[], 13, &mut budget).unwrap_err(),
        OnnxError::Wire(tenta_model_formats::onnx::ProtoError::Depth)
    );
}
#[test]
fn detached_external_tensor_payload_borrows_supplied_artifact_and_unknown_frames_survive() {
    let mut tensor = vec![0x08, 1, 0x10, 1, 0x70, 1];
    let mut pair = Vec::new();
    blob(&mut pair, 1, b"location");
    blob(&mut pair, 2, b"weights.bin");
    blob(&mut tensor, 13, &pair);
    let payload = 1f32.to_le_bytes();
    let mut source = detached_sequence(1, 3, &[tensor]);
    blob(&mut source, 100, b"future");
    let DataDocument::Sequence(sequence) = read_data(
        DataKind::Sequence,
        &source,
        &[("weights.bin", &payload)],
        13,
        &mut detached_budget(),
    )
    .unwrap() else {
        panic!("sequence expected");
    };
    let DataDocument::Tensor(tensor) = &sequence.elements()[0] else {
        panic!("tensor expected");
    };
    let Payload::External { bytes, .. } = &tensor.payload() else {
        panic!("external expected");
    };
    assert_eq!(bytes.as_ptr(), payload.as_ptr());
    assert_eq!(sequence.pending().len(), 1);
    assert!(sequence.pending()[0].source_frame().ends_with(b"future"));
}
#[test]
fn detached_map_packed_key_work_and_wire_values_fail_under_shared_cumulative_limits() {
    let sequence = detached_sequence(1, 3, &[]);
    let mut source = vec![0x10, 7];
    blob(&mut source, 3, &[0; 256]);
    blob(&mut source, 5, &sequence);
    let mut budget = detached_budget();
    budget.limits.semantic_work = 20;
    assert_eq!(
        read_data(DataKind::Map, &source, &[], 13, &mut budget).unwrap_err(),
        OnnxError::Limit("graph semantic work")
    );
    assert_eq!(budget.tensors.wire.usage.values, 0);
    let mut budget = ModelBudget::new(
        OnnxBudget::new(
            OnnxLimits::default(),
            ProtoLimits {
                values: 3,
                ..ProtoLimits::default()
            },
        )
        .unwrap(),
        OnnxGraphLimits::default(),
    );
    assert!(matches!(
        read_data(DataKind::Map, &source, &[], 13, &mut budget),
        Err(OnnxError::Wire(
            tenta_model_formats::onnx::ProtoError::Limit("values")
        ))
    ));
}

#[test]
fn pending_detached_literal_empty_tensor_counterexample_and_future_categories_preserve_source() {
    for kind in [DataKind::Optional, DataKind::Sequence] {
        for category in [0, 99] {
            let source = [0x10, category, 0x1a, 0];
            let DataDocument::Pending(document) =
                read_data(kind, &source, &[], 13, &mut detached_budget()).unwrap()
            else {
                panic!("pending source expected");
            };
            assert_eq!(document.kind(), kind);
            assert_eq!(document.declared_scalar(), Some(u64::from(category)));
            assert_eq!(document.source_fields().len(), 2);
            assert_eq!(document.source_fields()[1].raw(), [0x1a, 0]);
            assert_eq!(document.children().len(), 1);
            let DataDocument::Pending(tensor) = &document.children()[0] else {
                panic!("pending Tensor source expected");
            };
            assert_eq!(tensor.kind(), DataKind::Tensor);
            assert_eq!(tensor.declared_scalar(), None);
            assert!(tensor.source_fields().is_empty());
        }
    }
    let source = [0x10, 1, 0x1a, 0];
    assert_eq!(
        read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::Schema("dtype")
    );
}
#[test]
fn pending_optional_independent_empty_bodies_keep_missing_nested_categories_none() {
    let source = [0x10, 0, 0x1a, 0, 0x22, 0, 0x2a, 0, 0x32, 0, 0x3a, 0];
    let DataDocument::Pending(document) =
        read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("pending Optional source expected");
    };
    assert_eq!(document.children().len(), 5);
    for (child, kind) in document.children().iter().zip([
        DataKind::Tensor,
        DataKind::SparseTensor,
        DataKind::Sequence,
        DataKind::Map,
        DataKind::Optional,
    ]) {
        let DataDocument::Pending(child) = child else {
            panic!("pending child expected");
        };
        assert_eq!(child.kind(), kind);
        assert_eq!(child.declared_scalar(), None);
        assert!(child.source_fields().is_empty());
        assert!(child.children().is_empty());
    }
    assert_eq!(
        document
            .source_fields()
            .iter()
            .filter(|field| (3..=7).contains(&field.number()))
            .count(),
        5
    );
}
#[test]
fn pending_ancestor_propagates_through_locally_known_nested_categories() {
    let mut child = vec![0x10, 1];
    blob(&mut child, 3, &[]);
    for kind in [DataKind::Optional, DataKind::Sequence] {
        let source = detached_optional(99, 5, Some(&child));
        let DataDocument::Pending(document) =
            read_data(kind, &source, &[], 13, &mut detached_budget()).unwrap()
        else {
            panic!("pending parent expected");
        };
        let DataDocument::Pending(sequence) = &document.children()[0] else {
            panic!("pending Sequence source expected");
        };
        assert_eq!(sequence.declared_scalar(), Some(1));
        assert!(matches!(sequence.children()[0], DataDocument::Pending(_)));
    }
    assert_eq!(
        read_data(DataKind::Sequence, &child, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::Schema("dtype")
    );
}
#[test]
fn pending_tensor_preserves_unknown_dtype_negative_shape_and_arbitrary_string_payload() {
    for dtype in [0, 999] {
        let mut tensor = Vec::new();
        int(&mut tensor, 1, u64::MAX);
        int(&mut tensor, 2, dtype);
        blob(&mut tensor, 6, &[0xff, 0, 0xef, 0xbb, 0xbf]);
        let source = detached_optional(0, 3, Some(&tensor));
        let mut budget = detached_budget();
        let DataDocument::Pending(optional) =
            read_data(DataKind::Optional, &source, &[], 13, &mut budget).unwrap()
        else {
            panic!("pending expected");
        };
        let DataDocument::Pending(tensor) = &optional.children()[0] else {
            panic!("pending Tensor expected");
        };
        assert_eq!(tensor.declared_scalar(), Some(dtype));
        assert_eq!(
            tensor.source_fields()[0].value(),
            &WireValue::Varint(u64::MAX)
        );
        assert_eq!(
            tensor.source_fields()[2].value(),
            &WireValue::Bytes(&[0xff, 0, 0xef, 0xbb, 0xbf])
        );
        assert_eq!(budget.tensors.usage.shape_elements, 1);
        assert_eq!(budget.tensors.wire.usage.payload_bytes, 5);
        assert_eq!(budget.tensors.usage.validation_bytes, 0);
    }
    let tensor = [0x10, 8, 0x32, 1, 0xff];
    let source = detached_optional(0, 3, Some(&tensor));
    assert!(read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).is_ok());
    assert_eq!(
        read_data(DataKind::Tensor, &tensor, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::InvalidUtf8
    );
}
#[test]
fn pending_known_tensor_spelling_and_overwritten_fragments_still_validate_original_wire() {
    for tensor in [
        vec![0x12, 0],
        vec![0x08, 0x80],
        vec![0x2a, 1, 0x80],
        vec![0x22, 3, 0, 0, 0],
        vec![0x0a, 1, 0x80],
    ] {
        let mut source = vec![0x10, 0];
        blob(&mut source, 3, &tensor);
        blob(&mut source, 3, &[]);
        assert!(read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).is_err());
    }
    let source = [0x10, 0, 0x1a, 2, 0x12, 0];
    assert_eq!(
        read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::Schema("varint required")
    );
    for tensor in [
        vec![0x42, 1, 0xff, 0x42, 1, b'x'],
        vec![0x60, 0, 0x62, 0],
        vec![0x70, 0, 0x70, 1, 0x72, 0],
    ] {
        let source = detached_optional(99, 3, Some(&tensor));
        assert!(read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).is_err());
    }
}
#[test]
fn pending_partial_entries_segments_and_external_facts_never_resolve_artifacts() {
    let mut tensor = vec![0x10, 1, 0x70, 1];
    blob(&mut tensor, 3, &[0x08, 0, 0x10, 1]);
    blob(
        &mut tensor,
        13,
        &[0x0a, 8, b'l', b'o', b'c', b'a', b't', b'i', b'o', b'n'],
    );
    blob(&mut tensor, 16, &[]);
    let source = detached_optional(0, 3, Some(&tensor));
    let DataDocument::Pending(document) =
        read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap()
    else {
        panic!("pending expected");
    };
    let DataDocument::Pending(child) = &document.children()[0] else {
        panic!("pending Tensor expected");
    };
    assert_eq!(child.source_fields().len(), 5);
    assert!(
        child
            .source_fields()
            .iter()
            .any(|field| field.number() == 3)
    );
    for entry in [
        vec![0x08, 1, 0x0a, 0],
        vec![0x0a, 1, 0xff, 0x0a, 0],
        vec![0x0a, 0x80],
    ] {
        let mut tensor = Vec::new();
        blob(&mut tensor, 13, &entry);
        let source = detached_optional(0, 3, Some(&tensor));
        assert!(read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).is_err());
    }
    let segment = [0x1a, 2, 0x0a, 0];
    let source = detached_optional(0, 3, Some(&segment));
    assert_eq!(
        read_data(DataKind::Optional, &source, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::Schema("varint required")
    );
}
#[test]
fn pending_map_sparse_bodies_keep_partial_source_without_key_or_nnz_authority() {
    let mut map_bytes = vec![0x10, 1];
    int(&mut map_bytes, 3, u64::MAX);
    blob(&mut map_bytes, 4, &[0xff]);
    blob(&mut map_bytes, 5, &[]);
    let mut sparse = Vec::new();
    blob(&mut sparse, 1, &[]);
    blob(&mut sparse, 2, &[]);
    int(&mut sparse, 3, u64::MAX);
    let mut source = vec![0x10, 99];
    blob(&mut source, 4, &sparse);
    blob(&mut source, 6, &map_bytes);
    let mut refused = detached_budget();
    let before = (
        refused.usage,
        refused.tensors.usage,
        refused.tensors.wire.usage,
    );
    assert_eq!(
        read_data(DataKind::Optional, &source, &[], 0, &mut refused).unwrap_err(),
        OnnxError::UnsupportedIr(0)
    );
    assert_eq!(
        (
            refused.usage,
            refused.tensors.usage,
            refused.tensors.wire.usage
        ),
        before
    );
    let DataDocument::Pending(document) =
        read_data(DataKind::Optional, &source, &[], 1, &mut detached_budget()).unwrap()
    else {
        panic!("pending expected");
    };
    assert_eq!(document.children().len(), 2);
    let DataDocument::Pending(sparse) = &document.children()[0] else {
        panic!("pending Sparse expected");
    };
    assert_eq!(sparse.children().len(), 2);
    assert_eq!(
        sparse.source_fields()[2].value(),
        &WireValue::Varint(u64::MAX)
    );
    let DataDocument::Pending(map) = &document.children()[1] else {
        panic!("pending Map expected");
    };
    assert_eq!(map.declared_scalar(), Some(1));
    assert_eq!(map.children().len(), 1);
    assert_eq!(map.source_fields()[2].value(), &WireValue::Bytes(&[0xff]));
    assert_eq!(
        read_data(DataKind::Map, &map_bytes, &[], 13, &mut detached_budget()).unwrap_err(),
        OnnxError::UnsupportedDataKeyType(1)
    );
}
#[test]
fn pending_payload_shape_value_and_depth_caps_apply_before_source_retention() {
    let tensor = [0x4a, 4, 1, 2, 3, 4, 0x4a, 4, 5, 6, 7, 8];
    let source = detached_optional(0, 3, Some(&tensor));
    let mut budget = detached_budget();
    budget.tensors.wire.limits.payload_bytes = 7;
    assert!(matches!(
        read_data(DataKind::Optional, &source, &[], 13, &mut budget),
        Err(OnnxError::Wire(
            tenta_model_formats::onnx::ProtoError::Limit("payload bytes")
        ))
    ));
    let tensor = [0x0a, 3, 1, 2, 3];
    let source = detached_optional(0, 3, Some(&tensor));
    let mut budget = detached_budget();
    budget.tensors.limits.rank = 2;
    assert_eq!(
        read_data(DataKind::Optional, &source, &[], 13, &mut budget).unwrap_err(),
        OnnxError::Limit("rank")
    );
    assert_eq!(budget.tensors.usage.shape_elements, 2);
    let mut budget = detached_budget();
    budget.tensors.wire.limits.values = 2;
    assert!(matches!(
        read_data(DataKind::Optional, &source, &[], 13, &mut budget),
        Err(OnnxError::Wire(
            tenta_model_formats::onnx::ProtoError::Limit("values")
        ))
    ));
    let mut source = vec![0x10, 0];
    for _ in 0..4 {
        source = detached_optional(0, 7, Some(&source));
    }
    let mut budget = detached_budget();
    budget.tensors.wire.limits.depth = 2;
    assert_eq!(
        read_data(DataKind::Optional, &source, &[], 13, &mut budget).unwrap_err(),
        OnnxError::Wire(tenta_model_formats::onnx::ProtoError::Depth)
    );
}

use tenta_model_formats::onnx::OpaqueBinding;

fn opaque_identity<'a>(
    document: &TypeDocument<'a>,
) -> (Option<&'a str>, Option<&'a str>, OpaqueBinding) {
    match document.body() {
        Some(TypeBody::Opaque {
            domain,
            name,
            binding,
            ..
        }) => (*domain, *name, *binding),
        other => panic!("expected source-only Opaque, got {other:?}"),
    }
}
#[test]
fn opaque_empty_optional_identity_and_model_domain_context_are_preserved_without_defaulting() {
    for (body, expected) in [
        (vec![], (None, None)),
        (vec![0x0a, 0], (Some(""), None)),
        (vec![0x12, 0], (None, Some(""))),
        (vec![0x0a, 0, 0x12, 0], (Some(""), Some(""))),
        (vec![0x12, 1, b'x'], (None, Some("x"))),
    ] {
        let mut source = typed_model(&core_type(7, &body), 13);
        blob(&mut source, 4, b"model-domain");
        let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        let document = parsed.graph().inputs()[0].type_document().unwrap();
        assert_eq!(
            opaque_identity(document),
            (
                expected.0,
                expected.1,
                OpaqueBinding::PendingLogicalRuntimeDomain
            )
        );
        assert_eq!(
            parsed
                .source_fields()
                .iter()
                .find(|field| field.number() == 4)
                .unwrap()
                .value(),
            &WireValue::Bytes(b"model-domain")
        );
        assert!(matches!(
            parsed.graph().outputs()[0].type_document().unwrap().body(),
            Some(TypeBody::Opaque { .. })
        ));
    }
}
#[test]
fn opaque_non_ascii_identity_remains_original_borrowed_source_without_tensor_shape() {
    let mut body = Vec::new();
    blob(&mut body, 1, "domain-λ".as_bytes());
    blob(&mut body, 2, "type-λ".as_bytes());
    let source = typed_model(&core_type(7, &body), 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let document = parsed.graph().inputs()[0].type_document().unwrap();
    assert_eq!(
        opaque_identity(document),
        (
            Some("domain-λ"),
            Some("type-λ"),
            OpaqueBinding::PendingLogicalRuntimeDomain
        )
    );
    let Some(TypeBody::Opaque {
        domain,
        name,
        source_fields,
        ..
    }) = &document.body()
    else {
        panic!("Opaque expected");
    };
    for text in [domain.unwrap(), name.unwrap()] {
        assert!(text.as_ptr() >= source.as_ptr());
        assert!(text.as_ptr() as usize + text.len() <= source.as_ptr() as usize + source.len());
    }
    assert_eq!(source_fields.len(), 2);
    assert_eq!(document.source_fields()[0].number(), 7);
}
#[test]
fn opaque_same_case_fragments_merge_scalar_last_and_preserve_authentic_spans() {
    let mut source_type = core_type(7, &[0x0a, 1, b'a']);
    source_type.extend(core_type(7, &[0x12, 1, b'n', 0x0a, 1, b'b']));
    source_type.extend(core_type(7, &[0x12, 0]));
    let source = typed_model(&source_type, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let document = parsed.graph().inputs()[0].type_document().unwrap();
    assert_eq!(
        opaque_identity(document),
        (
            Some("b"),
            Some(""),
            OpaqueBinding::PendingLogicalRuntimeDomain
        )
    );
    let Some(TypeBody::Opaque { source_fields, .. }) = &document.body() else {
        panic!("Opaque expected");
    };
    assert_eq!(source_fields.len(), 4);
    assert_eq!(document.source_fields().len(), 3);
    for field in document.source_fields() {
        assert_eq!(field.number(), 7);
        assert!(field.raw().as_ptr() >= source.as_ptr());
        assert!(
            field.raw().as_ptr() as usize + field.raw().len()
                <= source.as_ptr() as usize + source.len()
        );
    }
}
#[test]
fn opaque_distinct_oneof_cases_reset_prior_identity_and_tensor_body_in_place() {
    let mut source_type = core_type(7, &[0x0a, 1, b'a', 0x12, 1, b'n']);
    source_type.extend(tensor_type(1));
    let source = typed_model(&source_type, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        tensor_dtype(parsed.graph().inputs()[0].type_document().unwrap()).id(),
        1
    );
    source_type.extend(core_type(7, &[]));
    let source = typed_model(&source_type, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        opaque_identity(parsed.graph().inputs()[0].type_document().unwrap()),
        (None, None, OpaqueBinding::PendingLogicalRuntimeDomain)
    );
    let mut source_type = tensor_type(1);
    source_type.extend(core_type(7, &[0x12, 1, b'n']));
    let source = typed_model(&source_type, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        opaque_identity(parsed.graph().inputs()[0].type_document().unwrap()),
        (None, Some("n"), OpaqueBinding::PendingLogicalRuntimeDomain)
    );
}
#[test]
fn opaque_discarded_and_overwritten_known_strings_always_validate_wire_and_utf8() {
    for body in [
        vec![0x08, 1],
        vec![0x10, 1],
        vec![0x0a, 1, 0xff],
        vec![0x12, 1, 0xff],
        vec![0x0a, 0x80],
    ] {
        let mut source_type = core_type(7, &body);
        source_type.extend(tensor_type(1));
        let source = typed_model(&source_type, 13);
        assert!(read_model(&source, "model.onnx", &[], &mut budget()).is_err());
        let mut same_case = body;
        same_case.extend([0x0a, 0, 0x12, 0]);
        let source = typed_model(&core_type(7, &same_case), 13);
        assert!(read_model(&source, "model.onnx", &[], &mut budget()).is_err());
    }
    let mut malformed_outer = vec![0x38, 0];
    malformed_outer.extend(core_type(7, &[]));
    let source = typed_model(&malformed_outer, 13);
    assert_eq!(
        read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Schema("bytes required")
    );
    let mut incomplete = core_type(7, &[]);
    incomplete.extend(tensor_type(1));
    let source = typed_model(&incomplete, 13);
    assert!(read_model(&source, "model.onnx", &[], &mut budget()).is_ok());
}
#[test]
fn opaque_inactive_parameters_and_future_fields_remain_bounded_unknown_source() {
    let body = [0x1a, 1, 0xff, 0xd8, 1, 7];
    let source = typed_model(&core_type(7, &body), 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let document = parsed.graph().inputs()[0].type_document().unwrap();
    assert_eq!(
        opaque_identity(document),
        (None, None, OpaqueBinding::PendingLogicalRuntimeDomain)
    );
    assert_eq!(document.pending().len(), 2);
    assert_eq!(document.pending()[0].source_frame(), [0x1a, 1, 0xff]);
    assert_eq!(document.pending()[1].source_frame(), [0xd8, 1, 7]);
    let Some(TypeBody::Opaque { source_fields, .. }) = &document.body() else {
        panic!("Opaque expected");
    };
    assert_eq!(source_fields[0].value(), &WireValue::Bytes(&[0xff]));
    assert_eq!(source_fields[1].number(), 27);
    let mut source_type = core_type(7, &[0x18, 0x80]);
    source_type.extend(tensor_type(1));
    let source = typed_model(&source_type, 13);
    assert_eq!(
        read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Wire(tenta_model_formats::onnx::ProtoError::Truncated)
    );
}
#[test]
fn opaque_recursive_sequence_map_optional_children_keep_explicit_pending_binding() {
    let opaque = core_type(7, &[]);
    for source_type in [
        child_type(4, &opaque),
        map_type(8, &opaque),
        child_type(9, &opaque),
    ] {
        let source = typed_model(&source_type, 13);
        let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        let document = parsed.graph().inputs()[0].type_document().unwrap();
        let child = match document.body() {
            Some(TypeBody::Sequence { element, .. } | TypeBody::Optional { element, .. }) => {
                element
            }
            Some(TypeBody::Map { value, .. }) => value,
            other => panic!("recursive source type expected, got {other:?}"),
        };
        assert_eq!(
            opaque_identity(child),
            (None, None, OpaqueBinding::PendingLogicalRuntimeDomain)
        );
    }
}
#[test]
fn opaque_known_non_tensor_source_type_cannot_admit_dense_initializer() {
    for body in [vec![], vec![0x0a, 0, 0x12, 0], vec![0x12, 1, b'n']] {
        let mut g = Vec::new();
        blob(&mut g, 2, b"typed-initializer");
        blob(&mut g, 11, &fragmented_value("x", &[core_type(7, &body)]));
        let mut tensor = Vec::new();
        int(&mut tensor, 2, 1);
        blob(&mut tensor, 8, b"x");
        blob(&mut tensor, 9, &1f32.to_le_bytes());
        blob(&mut g, 5, &tensor);
        blob(&mut g, 12, &value("x", Some(&[]), true));
        let source = model(&g, 13);
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::InvalidGeometry
        );
    }
}

fn function_model(functions: &[Vec<u8>]) -> Vec<u8> {
    let mut source = model(&[], 13);
    for function in functions {
        blob(&mut source, 25, function);
    }
    source
}

#[test]
fn literal_twelve_function_fields_reuse_original_children_without_logical_admission() {
    use tenta_model_formats::onnx::FunctionCoverage;
    let mut function = Vec::new();
    blob(&mut function, 1, b"F");
    blob(&mut function, 4, b"x");
    blob(&mut function, 5, b"y");
    blob(&mut function, 6, b"beta");
    let mut n = node(&["x"], &["y"], "Identity");
    let mut reference = Vec::new();
    blob(&mut reference, 1, b"argument");
    int(&mut reference, 20, 2);
    blob(&mut reference, 21, b"beta");
    blob(&mut n, 5, &reference);
    blob(&mut function, 7, &n);
    blob(&mut function, 8, b"doc");
    blob(&mut function, 9, &[0x0a, 0, 0x10, 25]);
    blob(&mut function, 10, b"custom");
    let mut default = Vec::new();
    blob(&mut default, 1, b"alpha");
    int(&mut default, 20, 2);
    int(&mut default, 3, 1);
    blob(&mut function, 11, &default);
    blob(&mut function, 12, &value("y", None, false));
    blob(&mut function, 13, b"v1");
    blob(&mut function, 14, &[0x0a, 1, b'k', 0x12, 1, b'v']);
    let source = function_model(&[function]);
    let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let function = &document.functions()[0];
    assert_eq!(function.name(), Some("F"));
    assert_eq!(function.domain(), Some("custom"));
    assert_eq!(function.overload(), Some("v1"));
    assert_eq!(function.doc_string(), Some("doc"));
    assert_eq!(function.inputs(), ["x"]);
    assert_eq!(function.outputs(), ["y"]);
    assert_eq!(function.attributes(), ["beta"]);
    assert_eq!(function.defaults()[0].name(), "alpha");
    assert_eq!(
        function.nodes()[0].attributes()[0].pending()[0].feature(),
        "function attribute reference"
    );
    assert_eq!(function.opsets()[0].domain(), Some(""));
    assert_eq!(function.opsets()[0].version(), Some(25));
    assert_eq!(function.value_info()[0].name(), "y");
    assert!(function.value_info()[0].type_document().is_none());
    assert_eq!(function.metadata(), [("k", "v")]);
    assert_eq!(
        function.coverage(),
        FunctionCoverage::PendingIdentityAttributesOpsetsScopeAndBackend
    );
    let fields: Vec<_> = function
        .source_fields()
        .iter()
        .map(|field| field.number())
        .collect();
    assert_eq!(fields, [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
    for field in function.source_fields() {
        let start = field.raw().as_ptr() as usize;
        assert!(start >= source.as_ptr() as usize);
        assert!(start + field.raw().len() <= source.as_ptr() as usize + source.len());
    }
    assert_eq!(
        document.graph().scope_validation(),
        ScopeValidation::Checked
    );
}

#[test]
fn literal_function_option_presence_scalar_last_reserved_and_future_frames_stay_source_facts() {
    let functions = vec![
        vec![],
        vec![0x0a, 0, 0x52, 0, 0x6a, 0],
        vec![
            0x0a, 1, b'F', 0x0a, 1, b'G', 0x10, 1, 0x18, 0, 0xfa, 1, 3, 0x0a, 1, b'f',
        ],
    ];
    let source = function_model(&functions);
    let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(document.functions().len(), 3);
    assert_eq!(document.functions()[0].name(), None);
    assert_eq!(document.functions()[0].domain(), None);
    assert_eq!(document.functions()[0].overload(), None);
    assert_eq!(document.functions()[1].name(), Some(""));
    assert_eq!(document.functions()[1].domain(), Some(""));
    assert_eq!(document.functions()[1].overload(), Some(""));
    let final_function = &document.functions()[2];
    assert_eq!(final_function.name(), Some("G"));
    assert_eq!(final_function.source_fields().len(), 5);
    assert_eq!(final_function.pending().len(), 3);
    assert_eq!(final_function.pending()[0].source_frame(), &[0x10, 1]);
    assert_eq!(final_function.pending()[1].source_frame(), &[0x18, 0]);
    assert_eq!(
        final_function.pending()[2].source_frame(),
        &[0xfa, 1, 3, 0x0a, 1, b'f']
    );
    for raw in &functions {
        assert!(
            document
                .source_fields()
                .iter()
                .any(|field| field.number() == 25 && field.value() == &WireValue::Bytes(raw))
        );
    }
}

#[test]
fn function_reference_defaults_and_nested_capture_context_are_explicitly_pending() {
    let mut function = Vec::new();
    blob(&mut function, 1, b"F");
    blob(&mut function, 6, b"beta");
    let mut reference = Vec::new();
    blob(&mut reference, 1, b"beta");
    int(&mut reference, 20, 2);
    blob(&mut reference, 21, b"uncaptured_parent_parameter");
    blob(&mut function, 11, &reference);
    let mut nested = Vec::new();
    blob(
        &mut nested,
        1,
        &node(&["outer"], &["z"], "CustomDomainOperation"),
    );
    blob(&mut nested, 12, &value("z", None, false));
    blob(&mut function, 11, &attribute("context", 5, 6, &nested));
    blob(&mut function, 9, &[0x10, 0]);
    let source = function_model(&[function]);
    let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let function = &document.functions()[0];
    assert_eq!(function.attributes(), ["beta"]);
    assert_eq!(function.defaults()[0].name(), "beta");
    assert_eq!(
        function.defaults()[0].pending()[0].feature(),
        "function attribute reference"
    );
    assert_eq!(
        function.defaults()[1].graphs()[0].scope_validation(),
        ScopeValidation::Pending
    );
    assert_eq!(
        function.defaults()[1].graphs()[0].nodes()[0].inputs(),
        ["outer"]
    );
    assert!(function.defaults()[1].graphs()[0].captures().is_empty());
    assert_eq!(function.opsets()[0].domain(), None);
    assert_eq!(function.opsets()[0].version(), Some(0));
    assert_eq!(
        function.coverage(),
        tenta_model_formats::onnx::FunctionCoverage::PendingIdentityAttributesOpsetsScopeAndBackend
    );
}

#[test]
fn function_children_reuse_tensor_sparse_type_merge_and_explicit_external_artifacts() {
    let mut function = vec![0x0a, 1, b'F'];
    let external = vec![0x08, 1, 0x10, 1, 0x70, 1];
    let mut external = external;
    let mut pair = Vec::new();
    blob(&mut pair, 1, b"location");
    blob(&mut pair, 2, b"weights.bin");
    blob(&mut external, 13, &pair);
    blob(&mut function, 11, &attribute("weights", 4, 5, &external));
    let indices = index_raw(&[1], &[0]);
    blob(
        &mut function,
        11,
        &attribute("sparse", 11, 22, &sparse(&[1], Some(&indices), 1, "s")),
    );
    let sequence = child_type(4, &tensor_type(1));
    let mut type_attribute = Vec::new();
    blob(&mut type_attribute, 1, b"type");
    int(&mut type_attribute, 20, 13);
    blob(&mut type_attribute, 14, &sequence);
    blob(&mut type_attribute, 14, &child_type(9, &tensor_type(1)));
    blob(&mut function, 11, &type_attribute);
    let payload = 1f32.to_le_bytes();
    let source = function_model(&[function]);
    let document = read_model(
        &source,
        "model.onnx",
        &[("weights.bin", &payload)],
        &mut budget(),
    )
    .unwrap();
    let function = &document.functions()[0];
    let Payload::External { bytes, .. } = &function.defaults()[0].tensors()[0].payload() else {
        panic!("external source expected");
    };
    assert_eq!(bytes.as_ptr(), payload.as_ptr());
    assert_eq!(function.defaults()[1].sparse_tensors()[0].shape(), [1]);
    assert!(matches!(
        function.defaults()[2].types()[0].body(),
        Some(TypeBody::Optional { .. })
    ));
    assert_eq!(function.defaults()[2].types()[0].source_fields().len(), 2);
    let unresolved = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let tensor = &unresolved.functions()[0].defaults()[0].tensors()[0];
    assert_eq!(tensor.data_location(), Some(1));
    assert_eq!(
        tensor.payload(),
        Payload::ExternalUnresolved {
            location: "weights.bin",
            offset: None,
            length: None,
            declared_checksum: None,
        }
    );
}

#[test]
fn every_function_and_node_structural_string_occurrence_validates_before_scalar_last() {
    for field in [1, 8, 10, 13, 4, 5, 6] {
        for invalid_utf8 in [false, true] {
            let mut function = Vec::new();
            if invalid_utf8 {
                blob(&mut function, field, &[255]);
            } else {
                int(&mut function, field, 0);
            }
            blob(&mut function, field, b"valid");
            let source = function_model(&[function]);
            assert!(
                read_model(&source, "model.onnx", &[], &mut budget()).is_err(),
                "function field{field} utf8{invalid_utf8}"
            );
        }
        let mut function = Vec::new();
        blob(&mut function, field, b"earlier");
        blob(&mut function, field, b"valid");
        let source = function_model(&[function]);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        let function = &document.functions()[0];
        match field {
            1 => assert_eq!(function.name(), Some("valid")),
            8 => assert_eq!(function.doc_string(), Some("valid")),
            10 => assert_eq!(function.domain(), Some("valid")),
            13 => assert_eq!(function.overload(), Some("valid")),
            4 => assert_eq!(function.inputs(), ["earlier", "valid"]),
            5 => assert_eq!(function.outputs(), ["earlier", "valid"]),
            6 => assert_eq!(function.attributes(), ["earlier", "valid"]),
            _ => panic!("literal known field"),
        }
        assert_eq!(function.source_fields().len(), 2);
    }
    for field in [3, 4, 6, 7, 8] {
        for bad in [vec![255], vec![]] {
            let mut n = Vec::new();
            if bad.is_empty() {
                int(&mut n, field, 0);
            } else {
                blob(&mut n, field, &bad);
            }
            blob(&mut n, field, b"valid");
            if field != 4 {
                blob(&mut n, 4, b"Identity");
            }
            let mut function = Vec::new();
            blob(&mut function, 7, &n);
            assert!(
                read_model(
                    &function_model(&[function]),
                    "model.onnx",
                    &[],
                    &mut budget()
                )
                .is_err(),
                "node field{field}"
            );
        }
        let mut n = Vec::new();
        blob(&mut n, field, b"earlier");
        blob(&mut n, field, b"valid");
        if field != 4 {
            blob(&mut n, 4, b"Identity");
        }
        let mut function = Vec::new();
        blob(&mut function, 7, &n);
        let source = function_model(&[function]);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        let n = &document.functions()[0].nodes()[0];
        match field {
            3 => assert_eq!(n.name(), Some("valid")),
            4 => assert_eq!(n.op_type(), "valid"),
            7 => assert_eq!(n.domain(), "valid"),
            8 => assert_eq!(n.overload(), Some("valid")),
            6 => assert_eq!(n.source_fields()[1].value(), &WireValue::Bytes(b"valid")),
            _ => panic!("literal node field"),
        }
    }
}

#[test]
fn known_attribute_value_info_and_shared_opset_overwritten_representations_do_not_escape_validation()
 {
    for (child_field, structural_field) in [(11, 1), (12, 1), (12, 3), (9, 1)] {
        for invalid_utf8 in [false, true] {
            let mut child = Vec::new();
            if invalid_utf8 {
                blob(&mut child, structural_field, &[255]);
            } else {
                int(&mut child, structural_field, 0);
            }
            blob(&mut child, structural_field, b"valid");
            if child_field == 11 {
                int(&mut child, 20, 2);
                int(&mut child, 3, 1);
            }
            if child_field == 12 && structural_field == 3 {
                blob(&mut child, 1, b"y");
            }
            let mut function = Vec::new();
            blob(&mut function, child_field, &child);
            assert!(
                read_model(
                    &function_model(&[function]),
                    "model.onnx",
                    &[],
                    &mut budget()
                )
                .is_err(),
                "child{child_field} field{structural_field} utf8{invalid_utf8}"
            );
        }
        let mut child = Vec::new();
        blob(&mut child, structural_field, b"earlier");
        blob(&mut child, structural_field, b"valid");
        if child_field == 11 {
            int(&mut child, 20, 2);
            int(&mut child, 3, 1);
        }
        if child_field == 12 && structural_field == 3 {
            blob(&mut child, 1, b"y");
        }
        let mut function = Vec::new();
        blob(&mut function, child_field, &child);
        let source = function_model(&[function]);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        let function = &document.functions()[0];
        match child_field {
            11 => assert_eq!(function.defaults()[0].name(), "valid"),
            12 if structural_field == 1 => assert_eq!(function.value_info()[0].name(), "valid"),
            12 => assert_eq!(function.value_info()[0].doc_string(), Some("valid")),
            9 => assert_eq!(function.opsets()[0].domain(), Some("valid")),
            _ => panic!("literal child field"),
        }
    }
    for (child_field, scalar_field) in [(11, 20), (9, 2)] {
        let mut child = Vec::new();
        blob(&mut child, scalar_field, &[]);
        int(&mut child, scalar_field, 2);
        if child_field == 11 {
            blob(&mut child, 1, b"alpha");
            int(&mut child, 3, 1);
        }
        let mut function = Vec::new();
        blob(&mut function, child_field, &child);
        assert!(
            read_model(
                &function_model(&[function]),
                "model.onnx",
                &[],
                &mut budget()
            )
            .is_err()
        );
        let mut child = Vec::new();
        int(&mut child, scalar_field, 1);
        int(&mut child, scalar_field, 2);
        if child_field == 11 {
            blob(&mut child, 1, b"alpha");
            int(&mut child, 3, 1);
        }
        let mut function = Vec::new();
        blob(&mut function, child_field, &child);
        let source = function_model(&[function]);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        if child_field == 11 {
            assert_eq!(document.functions()[0].defaults()[0].kind(), 2);
        } else {
            assert_eq!(document.functions()[0].opsets()[0].version(), Some(2));
        }
    }
    for bad in [
        vec![0x0a, 1, 255, 0x0a, 0, 0x10, 25],
        vec![0x12, 0, 0x10, 25],
    ] {
        let mut source = vec![0x08, 13];
        blob(&mut source, 8, &bad);
        blob(&mut source, 7, &[]);
        assert!(read_model(&source, "model.onnx", &[], &mut budget()).is_err());
    }
    let mut function = Vec::new();
    let mut imported = vec![0x08, 0];
    int(&mut imported, 2, u64::MAX);
    blob(&mut function, 9, &imported);
    assert!(
        read_model(
            &function_model(&[function]),
            "model.onnx",
            &[],
            &mut budget()
        )
        .is_err()
    );
    let mut function = Vec::new();
    let mut imported = Vec::new();
    int(&mut imported, 2, u64::MAX);
    blob(&mut imported, 31, b"future");
    blob(&mut function, 9, &imported);
    let source = function_model(&[function]);
    let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        document.functions()[0].opsets()[0].version(),
        Some(u64::MAX)
    );
    assert_eq!(document.functions()[0].opsets()[0].pending().len(), 1);
}

#[test]
fn function_node_device_framing_is_source_pending_without_device_semantics() {
    let mut n = node(&[], &[], "Identity");
    blob(&mut n, 10, &[0x0a, 0]);
    let mut function = Vec::new();
    blob(&mut function, 7, &n);
    let source = function_model(&[function]);
    let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        document.functions()[0].nodes()[0].pending()[0].feature(),
        "node device configuration"
    );
    for framing in [vec![0x0a, 1], vec![0]] {
        let mut n = node(&[], &[], "Identity");
        blob(&mut n, 10, &framing);
        let mut function = Vec::new();
        blob(&mut function, 7, &n);
        assert!(
            read_model(
                &function_model(&[function]),
                "model.onnx",
                &[],
                &mut budget()
            )
            .is_err()
        );
    }
}

#[test]
fn function_original_attribute_value_budget_and_recursive_depth_limits_are_shared() {
    let mut function = vec![0x0a, 1, b'F'];
    blob(&mut function, 11, &attribute("values", 7, 8, &[1, 2]));
    let source = function_model(&[function]);
    let mut limited = ModelBudget::new(
        OnnxBudget::new(
            OnnxLimits::default(),
            ProtoLimits {
                values: 0,
                ..ProtoLimits::default()
            },
        )
        .unwrap(),
        OnnxGraphLimits::default(),
    );
    assert_eq!(
        read_model(&source, "model.onnx", &[], &mut limited).unwrap_err(),
        OnnxError::Wire(tenta_model_formats::onnx::ProtoError::Limit("values"))
    );
    let mut function = vec![0x0a, 1, b'F'];
    let mut recursive = tensor_type(1);
    for _ in 0..4 {
        recursive = child_type(4, &recursive);
    }
    blob(
        &mut function,
        11,
        &attribute("recursive", 13, 14, &recursive),
    );
    let source = function_model(&[function]);
    let mut limited = ModelBudget::new(
        OnnxBudget::new(
            OnnxLimits::default(),
            ProtoLimits {
                depth: 4,
                ..ProtoLimits::default()
            },
        )
        .unwrap(),
        OnnxGraphLimits::default(),
    );
    assert_eq!(
        read_model(&source, "model.onnx", &[], &mut limited).unwrap_err(),
        OnnxError::Wire(tenta_model_formats::onnx::ProtoError::Depth)
    );
}

fn logical_function(
    name: Option<&str>,
    domain: Option<&str>,
    overload: Option<&str>,
    inputs: &[&str],
    outputs: &[&str],
    nodes: &[Vec<u8>],
) -> Vec<u8> {
    let mut function = Vec::new();
    for (field, text) in [(1, name), (10, domain), (13, overload)] {
        if let Some(text) = text {
            blob(&mut function, field, text.as_bytes());
        }
    }
    for &(field, names) in &[(4, inputs), (5, outputs)] {
        for name in names {
            blob(&mut function, field, name.as_bytes());
        }
    }
    for node in nodes {
        blob(&mut function, 7, node);
    }
    function
}

#[test]
fn logical_function_report_borrows_original_source_and_names_only_checked_dimensions() {
    use tenta_model_formats::onnx::{
        FunctionLocalValidation, FunctionLogicalDimension, validate_function_locals,
    };
    let source = function_model(&[logical_function(
        Some("F"),
        Some(""),
        None,
        &["x"],
        &["y"],
        &[node(&["x", ""], &["y", ""], "UnknownOperator")],
    )]);
    let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let original_frame = document.functions()[0].source_fields()[0].raw();
    let FunctionLocalValidation::Checked(report) =
        validate_function_locals(&document, &mut budget()).unwrap()
    else {
        panic!("captured IR profile")
    };
    assert!(std::ptr::eq(report.model(), &document));
    assert_eq!(report.checked_functions(), 1);
    for checked in [
        report.effective_identity(),
        report.input_and_node_ssa(),
        report.declared_output_uniqueness(),
        report.parameter_representation(),
        report.value_info_name_references(),
    ] {
        assert_eq!(checked, FunctionLogicalDimension::Checked);
    }
    for pending in [
        report.declared_output_resolution(),
        report.nested_graph_context(),
        report.attribute_reference_and_default_binding(),
        report.operator_schema_and_import_compatibility(),
        report.call_cycles_and_expansion(),
        report.backend_execution(),
    ] {
        assert_eq!(pending, FunctionLogicalDimension::Pending);
    }
    assert_eq!(
        document.functions()[0].source_fields()[0].raw().as_ptr(),
        original_frame.as_ptr()
    );
    assert_eq!(document.functions()[0].domain(), Some(""));
    assert_eq!(document.functions()[0].overload(), None);
    assert_eq!(
        document.functions()[0].coverage(),
        tenta_model_formats::onnx::FunctionCoverage::PendingIdentityAttributesOpsetsScopeAndBackend
    );
}

#[test]
fn logical_function_required_identity_is_separate_from_legal_source_and_outside_ir_pending() {
    use tenta_model_formats::onnx::{FunctionLocalValidation, validate_function_locals};
    for (name, domain, expected) in [
        (None, Some(""), OnnxError::Schema("function name")),
        (Some(""), Some(""), OnnxError::Schema("function name")),
        (
            Some("F"),
            None,
            OnnxError::Schema("function domain presence"),
        ),
    ] {
        let source = function_model(&[logical_function(name, domain, None, &[], &[], &[])]);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(document.functions()[0].name(), name);
        assert_eq!(document.functions()[0].domain(), domain);
        assert_eq!(
            validate_function_locals(&document, &mut budget()).unwrap_err(),
            expected
        );
    }
    let mut historical_source = model(&[], 7);
    blob(
        &mut historical_source,
        25,
        &logical_function(None, None, None, &[], &[], &[]),
    );
    let document = read_model(&historical_source, "model.onnx", &[], &mut budget()).unwrap();
    let mut no_work = budget();
    no_work.limits.semantic_work = 0;
    let FunctionLocalValidation::PendingUnsupportedIr {
        model: reported,
        ir: actual,
    } = validate_function_locals(&document, &mut no_work).unwrap()
    else {
        panic!("outside captured8-14")
    };
    assert!(std::ptr::eq(reported, &document));
    assert_eq!(actual, 7);
    assert_eq!(no_work.usage.semantic_work, 0);
    let future_source = model(&[], 15);
    assert_eq!(
        read_model(&future_source, "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::UnsupportedIr(15)
    );
}

#[test]
fn logical_function_effective_tuple_aliases_refuse_and_separator_components_stay_distinct() {
    use tenta_model_formats::onnx::{FunctionLocalValidation, validate_function_locals};
    for pair in [
        [
            logical_function(Some("F"), Some("x"), None, &[], &[], &[]),
            logical_function(Some("F"), Some("x"), Some(""), &[], &[], &[]),
        ],
        [
            logical_function(Some("F"), Some(""), Some(""), &[], &[], &[]),
            logical_function(Some("F"), Some("ai.onnx"), Some(""), &[], &[], &[]),
        ],
    ] {
        let source = function_model(&pair);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(
            validate_function_locals(&document, &mut budget()).unwrap_err(),
            OnnxError::Conflict
        );
    }
    for pair in [
        [
            logical_function(Some("F"), Some("x"), Some("a"), &[], &[], &[]),
            logical_function(Some("F"), Some("x"), Some("b"), &[], &[], &[]),
        ],
        [
            logical_function(Some("F::G"), Some("x"), None, &[], &[], &[]),
            logical_function(Some("G"), Some("x::F"), None, &[], &[], &[]),
        ],
    ] {
        let source = function_model(&pair);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        let FunctionLocalValidation::Checked(report) =
            validate_function_locals(&document, &mut budget()).unwrap()
        else {
            panic!("profile")
        };
        assert_eq!(report.checked_functions(), 2);
    }
}

#[test]
fn logical_function_input_node_ssa_optional_slots_and_global_non_capture_follow_literal_rules() {
    use tenta_model_formats::onnx::validate_function_locals;
    for function in [
        logical_function(Some("F"), Some(""), None, &[""], &[], &[]),
        logical_function(
            Some("F"),
            Some(""),
            None,
            &["x"],
            &[],
            &[node(&["x", ""], &["", ""], "Identity")],
        ),
    ] {
        let source = function_model(&[function]);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        validate_function_locals(&document, &mut budget()).unwrap();
    }
    for (function, expected) in [
        (
            logical_function(Some("F"), Some(""), None, &["x", "x"], &[], &[]),
            OnnxError::Conflict,
        ),
        (
            logical_function(Some("F"), Some(""), None, &["", ""], &[], &[]),
            OnnxError::Conflict,
        ),
        (
            logical_function(
                Some("F"),
                Some(""),
                None,
                &["x"],
                &[],
                &[
                    node(&["later"], &["y"], "Identity"),
                    node(&["x"], &["later"], "Identity"),
                ],
            ),
            OnnxError::Schema("unresolved function input"),
        ),
        (
            logical_function(
                Some("F"),
                Some(""),
                None,
                &[],
                &[],
                &[node(&["global"], &["y"], "Identity")],
            ),
            OnnxError::Schema("unresolved function input"),
        ),
        (
            logical_function(
                Some("F"),
                Some(""),
                None,
                &["x"],
                &[],
                &[node(&["x"], &["x"], "Identity")],
            ),
            OnnxError::Conflict,
        ),
        (
            logical_function(
                Some("F"),
                Some(""),
                None,
                &["x"],
                &[],
                &[node(&["x"], &["y", "y"], "Identity")],
            ),
            OnnxError::Conflict,
        ),
    ] {
        let source = function_model(&[function]);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(
            validate_function_locals(&document, &mut budget()).unwrap_err(),
            expected
        );
    }
    let mut global = tensor_raw(1, &[], &[0, 0, 0, 0]);
    blob(&mut global, 8, b"global");
    let mut main_graph = Vec::new();
    blob(&mut main_graph, 5, &global);
    let mut source = model(&main_graph, 13);
    blob(
        &mut source,
        25,
        &logical_function(
            Some("F"),
            Some(""),
            None,
            &[],
            &[],
            &[node(&["global"], &["y"], "Identity")],
        ),
    );
    let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(document.graph().initializers()[0].name(), Some("global"));
    assert_eq!(
        validate_function_locals(&document, &mut budget()).unwrap_err(),
        OnnxError::Schema("unresolved function input")
    );
}

#[test]
fn logical_function_declared_output_and_value_info_names_keep_resolution_dimension_pending() {
    use tenta_model_formats::onnx::{
        FunctionLocalValidation, FunctionLogicalDimension, validate_function_locals,
    };
    let mut function = logical_function(Some("F"), Some(""), None, &[], &["not-defined"], &[]);
    blob(&mut function, 12, &value("not-defined", None, false));
    let source = function_model(&[function]);
    let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let FunctionLocalValidation::Checked(report) =
        validate_function_locals(&document, &mut budget()).unwrap()
    else {
        panic!("profile")
    };
    assert_eq!(
        report.value_info_name_references(),
        FunctionLogicalDimension::Checked
    );
    assert_eq!(
        report.declared_output_resolution(),
        FunctionLogicalDimension::Pending
    );
    for (outputs, infos, expected) in [
        (&["y", "y"][..], &[][..], OnnxError::Conflict),
        (&[][..], &["x", "x"][..], OnnxError::Conflict),
        (
            &[][..],
            &["unknown"][..],
            OnnxError::Schema("unresolved function value_info"),
        ),
    ] {
        let mut function = logical_function(Some("F"), Some(""), None, &["x"], outputs, &[]);
        for name in infos {
            blob(&mut function, 12, &value(name, None, false));
        }
        let source = function_model(&[function]);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(
            validate_function_locals(&document, &mut budget()).unwrap_err(),
            expected
        );
    }
}

#[test]
fn logical_function_parameter_required_and_default_representations_are_disjoint_and_unique() {
    use tenta_model_formats::onnx::validate_function_locals;
    for (required, defaults, expected) in [
        (&["a"][..], &["a"][..], Some(OnnxError::Conflict)),
        (&[][..], &["a", "a"][..], Some(OnnxError::Conflict)),
        (&["a", "a"][..], &[][..], Some(OnnxError::Conflict)),
        (&[""][..], &["a"][..], None),
    ] {
        let mut function = logical_function(Some("F"), Some(""), None, &[], &[], &[]);
        for name in required {
            blob(&mut function, 6, name.as_bytes());
        }
        for name in defaults {
            let mut default = Vec::new();
            blob(&mut default, 1, name.as_bytes());
            int(&mut default, 20, 2);
            int(&mut default, 3, 7);
            blob(&mut function, 11, &default);
        }
        let source = function_model(&[function]);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        match expected {
            Some(error) => assert_eq!(
                validate_function_locals(&document, &mut budget()).unwrap_err(),
                error
            ),
            None => {
                validate_function_locals(&document, &mut budget()).unwrap();
            }
        }
    }
}

#[test]
fn logical_function_unknown_references_nested_context_and_source_coverage_stay_pending() {
    use tenta_model_formats::onnx::{
        FunctionLocalValidation, FunctionLogicalDimension, validate_function_locals,
    };
    let mut function = logical_function(Some("F"), Some(""), None, &["x"], &[], &[]);
    blob(&mut function, 6, b"a");
    let mut reference = Vec::new();
    blob(&mut reference, 1, b"ref");
    int(&mut reference, 20, 2);
    blob(&mut reference, 21, b"unknown");
    blob(&mut function, 11, &reference);
    let mut nested = Vec::new();
    blob(&mut nested, 1, &node(&["x"], &["z"], "UnknownOperator"));
    blob(&mut nested, 12, &value("z", None, false));
    blob(&mut function, 11, &attribute("context", 5, 6, &nested));
    let source = function_model(&[function]);
    let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let FunctionLocalValidation::Checked(report) =
        validate_function_locals(&document, &mut budget()).unwrap()
    else {
        panic!("profile")
    };
    assert_eq!(
        report.attribute_reference_and_default_binding(),
        FunctionLogicalDimension::Pending
    );
    assert_eq!(
        report.nested_graph_context(),
        FunctionLogicalDimension::Pending
    );
    assert_eq!(
        document.functions()[0].defaults()[1].graphs()[0].scope_validation(),
        ScopeValidation::Pending
    );
    assert!(
        document.functions()[0].defaults()[1].graphs()[0]
            .captures()
            .is_empty()
    );
}

#[test]
fn logical_function_cumulative_byte_work_bounds_long_prefixes_and_normalization_before_growth() {
    use tenta_model_formats::onnx::validate_function_locals;
    let first = "a".repeat(4096) + "0";
    let second = "a".repeat(4096) + "1";
    let source = function_model(&[logical_function(
        Some("F"),
        Some(""),
        None,
        &[&first, &second],
        &[],
        &[],
    )]);
    let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let mut limited = budget();
    limited.limits.semantic_work = 128;
    assert_eq!(
        validate_function_locals(&document, &mut limited).unwrap_err(),
        OnnxError::Limit("graph semantic work")
    );
    assert_eq!(limited.usage.retained_objects, 2);
    assert!(limited.usage.semantic_work <= 128);
    let source = function_model(&[logical_function(
        Some("F"),
        Some("ai.onnx"),
        None,
        &[],
        &[],
        &[],
    )]);
    let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let mut limited = budget();
    limited.limits.semantic_work = 1;
    assert_eq!(
        validate_function_locals(&document, &mut limited).unwrap_err(),
        OnnxError::Limit("graph semantic work")
    );
    assert_eq!(limited.usage.semantic_work, 1);
    assert_eq!(limited.usage.retained_objects, 0);
}

#[test]
fn model_opset_presence_follows_actual_ir_without_fabricating_legacy_imports() {
    for ir in [3, 13] {
        let source = [8, ir, 58, 0];
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::Schema("model requires opset import")
        );
        let source = model(&[], u64::from(ir));
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(document.opsets(), [("", 25)]);
    }
    for ir in [1, 2] {
        let source = model(&graph(&[node(&["x"], &["y"], "Identity")], "x", "y"), ir);
        let document = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(document.ir_version(), ir);
        assert!(document.opsets().is_empty());
        assert!(
            document
                .source_fields()
                .iter()
                .all(|field| field.number() != 8)
        );
        let mut explicit = source.clone();
        blob(&mut explicit, 8, &[10, 0, 16, 1]);
        assert_eq!(
            read_model(&explicit, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::Schema("legacy model forbids opset import")
        );
        let mut foreign = node(&["x"], &["y"], "Foreign");
        blob(&mut foreign, 7, b"vendor");
        let source = model(&graph(&[foreign], "x", "y"), ir);
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::Schema("operator domain lacks opset import")
        );
    }
}

#[test]
fn ir14_new_dtype_predicates_preserve_predecessor_profile_and_reject_future_ir() {
    use tenta_model_formats::onnx::{DTYPES, supported_ir};
    assert!(supported_ir(14));
    assert!(!supported_ir(0));
    assert!(!supported_ir(15));
    for dtype in DTYPES {
        assert!(dtype.supports_ir(14));
        assert_eq!(dtype.supports_ir(13), dtype.id() <= 26);
        assert_eq!(
            dtype.raw_requires_zero_padding(),
            matches!(dtype.id(), 27 | 28)
        );
    }
    for ir in [0, 15] {
        assert_eq!(
            read_model(&model(&[], ir), "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::UnsupportedIr(ir)
        );
    }
}

#[test]
fn ir14_initializer_tensor_and_recursive_type_declarations_retain_actual_parent_version() {
    for dtype in [27, 28] {
        let mut tensor = tensor_raw(dtype, &[3], &[0x81, 0x30, 0x00]);
        blob(&mut tensor, 8, b"w");
        let mut g = Vec::new();
        blob(&mut g, 5, &tensor);
        let bytes = model(&g, 14);
        let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(parsed.ir_version(), 14);
        assert_eq!(parsed.graph().initializers()[0].dtype().id(), dtype as u32);
        assert_eq!(
            parsed.graph().initializers()[0].payload(),
            Payload::Raw(&[0x81, 0x30, 0x00])
        );
        for ir in [1, 3, 8, 13] {
            assert_eq!(
                read_model(&model(&g, ir), "model.onnx", &[], &mut budget()).unwrap_err(),
                OnnxError::Schema("dtype not supported in source IR")
            );
        }
        let tensor = tensor_type(dtype);
        let mut sparse_body = Vec::new();
        int(&mut sparse_body, 1, dtype);
        blob(&mut sparse_body, 2, &[]);
        for proto in [
            tensor.clone(),
            child_type(4, &tensor),
            child_type(9, &child_type(4, &tensor)),
            map_type(7, &tensor),
            core_type(8, &sparse_body),
        ] {
            let bytes = typed_model(&proto, 14);
            let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
            assert_eq!(parsed.ir_version(), 14);
            assert!(
                parsed.graph().inputs()[0]
                    .type_document()
                    .unwrap()
                    .pending()
                    .is_empty()
            );
            assert_eq!(
                read_model(&typed_model(&proto, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
                OnnxError::Schema("dtype not supported in source IR")
            );
        }
    }
}

#[test]
fn ir14_new_dtypes_propagate_through_attribute_lists_and_nested_function_defaults() {
    for dtype in [27, 28] {
        for repeated in [false, true] {
            let mut attribute = Vec::new();
            blob(&mut attribute, 1, b"value");
            int(&mut attribute, 20, if repeated { 9 } else { 4 });
            blob(
                &mut attribute,
                if repeated { 10 } else { 5 },
                &tensor_raw(dtype, &[], &[63]),
            );
            let mut n = node(&["x"], &["y"], "SourceOnlyCustom");
            blob(&mut n, 5, &attribute);
            let g = graph(&[n], "x", "y");
            assert!(read_model(&model(&g, 14), "model.onnx", &[], &mut budget()).is_ok());
            assert_eq!(
                read_model(&model(&g, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
                OnnxError::Schema("dtype not supported in source IR")
            );
            let mut function = logical_function(Some("F"), Some("local"), None, &[], &[], &[]);
            blob(&mut function, 11, &attribute);
            let mut bytes = model(&[], 14);
            blob(&mut bytes, 25, &function);
            let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
            assert_eq!(
                parsed.functions()[0].defaults()[0].tensors()[0]
                    .dtype()
                    .id(),
                dtype as u32
            );
            let mut old = model(&[], 13);
            blob(&mut old, 25, &function);
            assert_eq!(
                read_model(&old, "model.onnx", &[], &mut budget()).unwrap_err(),
                OnnxError::Schema("dtype not supported in source IR")
            );
        }
        let mut weight = tensor_raw(dtype, &[3], &[0x81, 0x30, 0]);
        blob(&mut weight, 8, b"nested");
        let mut nested = Vec::new();
        blob(&mut nested, 5, &weight);
        let mut attribute = Vec::new();
        blob(&mut attribute, 1, b"body");
        int(&mut attribute, 20, 5);
        blob(&mut attribute, 6, &nested);
        let mut function = logical_function(Some("F"), Some("local"), None, &[], &[], &[]);
        blob(&mut function, 11, &attribute);
        for (ir, accepted) in [(13, false), (14, true)] {
            let mut bytes = model(&[], ir);
            blob(&mut bytes, 25, &function);
            let result = read_model(&bytes, "model.onnx", &[], &mut budget());
            if accepted {
                assert_eq!(
                    result.unwrap().functions()[0].defaults()[0].graphs()[0].initializers()[0]
                        .dtype()
                        .id(),
                    dtype as u32
                );
            } else {
                assert_eq!(
                    result.unwrap_err(),
                    OnnxError::Schema("dtype not supported in source IR")
                );
            }
        }
    }
}

#[test]
fn ir14_sparse_values_and_detached_recursive_data_share_the_enclosing_ir() {
    use tenta_model_formats::onnx::{DataDocument, DataKind, read_data};
    for dtype in [27, 28] {
        let mut values = tensor_raw(dtype, &[1], &[63]);
        blob(&mut values, 8, b"s");
        let mut sparse = Vec::new();
        blob(&mut sparse, 1, &values);
        blob(&mut sparse, 2, &index_raw(&[1], &[0]));
        int(&mut sparse, 3, 2);
        let bytes = sparse_model(&sparse, 14);
        let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(
            parsed.graph().sparse_initializers()[0]
                .values()
                .dtype()
                .id(),
            dtype as u32
        );
        assert_eq!(
            read_model(&sparse_model(&sparse, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::Schema("dtype not supported in source IR")
        );
        let mut optional = Vec::new();
        int(&mut optional, 2, 1);
        blob(&mut optional, 3, &values);
        let mut sequence = Vec::new();
        int(&mut sequence, 2, 5);
        blob(&mut sequence, 7, &optional);
        let DataDocument::Sequence(parsed) =
            read_data(DataKind::Sequence, &sequence, &[], 14, &mut budget()).unwrap()
        else {
            panic!("sequence");
        };
        let DataDocument::Optional(parsed) = &parsed.elements()[0] else {
            panic!("optional");
        };
        let Some(DataDocument::Tensor(parsed)) = parsed.body() else {
            panic!("tensor");
        };
        assert_eq!(parsed.dtype().id(), dtype as u32);
        assert_eq!(
            read_data(DataKind::Sequence, &sequence, &[], 13, &mut budget()).unwrap_err(),
            OnnxError::Schema("dtype not supported in source IR")
        );
    }
}

#[test]
fn ir14_discarded_oneof_and_unknown_data_remain_grammar_only() {
    use tenta_model_formats::onnx::{DataDocument, DataKind, read_data};
    for dtype in [27, 28] {
        let mut proto = tensor_type(dtype);
        proto.extend(core_type(7, &[]));
        let bytes = typed_model(&proto, 13);
        let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(
            opaque_identity(parsed.graph().inputs()[0].type_document().unwrap()),
            (None, None, OpaqueBinding::PendingLogicalRuntimeDomain)
        );
        let mut malformed_tensor = Vec::new();
        int(&mut malformed_tensor, 2, dtype);
        int(&mut malformed_tensor, 1, 1);
        int(&mut malformed_tensor, 5, 64);
        let mut future = Vec::new();
        int(&mut future, 2, 99);
        blob(&mut future, 3, &malformed_tensor);
        let DataDocument::Pending(parsed) =
            read_data(DataKind::Optional, &future, &[], 13, &mut budget()).unwrap()
        else {
            panic!("pending source");
        };
        assert_eq!(parsed.children().len(), 1);
        let DataDocument::Pending(child) = &parsed.children()[0] else {
            panic!("pending tensor");
        };
        assert_eq!(child.declared_scalar(), Some(dtype));
        assert!(
            child
                .source_fields()
                .iter()
                .any(|field| field.number() == 5 && field.value() == &WireValue::Varint(64))
        );
        assert_eq!(
            read_data(DataKind::Tensor, &malformed_tensor, &[], 14, &mut budget()).unwrap_err(),
            OnnxError::InvalidValue
        );
    }
}

#[test]
fn ir14_opaque_retains_optional_identity_with_vacuous_function_local_checks() {
    use tenta_model_formats::onnx::{FunctionLocalValidation, validate_function_locals};
    for (body, expected) in [
        (vec![], (None, None)),
        (vec![0x12, 1, b'x'], (None, Some("x"))),
        (vec![0x0a, 0, 0x12, 0], (Some(""), Some(""))),
    ] {
        let bytes = typed_model(&core_type(7, &body), 14);
        let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        let document = parsed.graph().inputs()[0].type_document().unwrap();
        assert_eq!(
            opaque_identity(document),
            (
                expected.0,
                expected.1,
                OpaqueBinding::PendingLogicalRuntimeDomain
            )
        );
        for field in document.source_fields() {
            parsed.primary_range(field.raw()).unwrap();
        }
        let mut zero = budget();
        zero.limits.semantic_work = 0;
        let FunctionLocalValidation::Checked(report) =
            validate_function_locals(&parsed, &mut zero).unwrap()
        else {
            panic!("IR14 empty function list");
        };
        assert!(std::ptr::eq(report.model(), &parsed));
        assert_eq!(report.checked_functions(), 0);
        assert_eq!(zero.usage.semantic_work, 0);
    }
}

#[test]
fn ir14_recursive_float6_tail_validation_has_one_aggregate_budget() {
    use tenta_model_formats::onnx::{DataKind, read_data};
    for dtype in [27, 28] {
        let mut sequence = Vec::new();
        int(&mut sequence, 2, 1);
        blob(&mut sequence, 3, &tensor_raw(dtype, &[1], &[63]));
        blob(&mut sequence, 3, &tensor_raw(dtype, &[3], &[0x81, 0x30, 0]));
        let mut exact = budget();
        exact.tensors.limits.validation_bytes = 2;
        assert!(read_data(DataKind::Sequence, &sequence, &[], 14, &mut exact).is_ok());
        assert_eq!(exact.tensors.usage.validation_bytes, 2);
        let mut short = budget();
        short.tensors.limits.validation_bytes = 1;
        assert_eq!(
            read_data(DataKind::Sequence, &sequence, &[], 14, &mut short).unwrap_err(),
            OnnxError::Limit("validation bytes")
        );
        assert_eq!(short.tensors.usage.validation_bytes, 2);
    }
}

#[test]
fn complete_empty_shape_reaches_original_initializer_attribute_graph_function_and_data_callers() {
    use tenta_model_formats::onnx::{DataDocument, DataKind, read_data};
    let shape = [i64::MAX as u64, i64::MAX as u64, 0];
    for dtype in [1, 8, 27, 28] {
        let mut tensor = tensor_raw(dtype, &shape, &[]);
        if dtype == 8 {
            tensor = Vec::new();
            for &extent in &shape {
                int(&mut tensor, 1, extent);
            }
            int(&mut tensor, 2, dtype);
        }
        blob(&mut tensor, 8, b"w");
        let mut g = Vec::new();
        blob(&mut g, 5, &tensor);
        let bytes = model(&g, 14);
        let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(parsed.graph().initializers()[0].shape(), shape);
        for (kind, field) in [(4, 5), (9, 10)] {
            let attr = attribute("value", kind, field, &tensor);
            let mut n = node(&["x"], &["y"], "SourceOnly");
            blob(&mut n, 5, &attr);
            let bytes = model(&graph(&[n], "x", "y"), 14);
            let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
            assert_eq!(
                parsed.graph().nodes()[0].attributes()[0].tensors()[0].shape(),
                shape
            );
            let mut function = logical_function(Some("F"), Some("local"), None, &[], &[], &[]);
            blob(&mut function, 11, &attr);
            blob(&mut function, 11, &attribute("body", 5, 6, &g));
            let mut bytes = model(&[], 14);
            blob(&mut bytes, 25, &function);
            let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
            assert_eq!(
                parsed.functions()[0].defaults()[0].tensors()[0].shape(),
                shape
            );
            assert_eq!(
                parsed.functions()[0].defaults()[1].graphs()[0].initializers()[0].shape(),
                shape
            );
        }
        let mut optional = Vec::new();
        int(&mut optional, 2, 1);
        blob(&mut optional, 3, &tensor);
        let mut sequence = Vec::new();
        int(&mut sequence, 2, 5);
        blob(&mut sequence, 7, &optional);
        let DataDocument::Sequence(parsed) =
            read_data(DataKind::Sequence, &sequence, &[], 14, &mut budget()).unwrap()
        else {
            panic!("sequence")
        };
        let DataDocument::Optional(parsed) = &parsed.elements()[0] else {
            panic!("optional")
        };
        let Some(DataDocument::Tensor(parsed)) = parsed.body() else {
            panic!("tensor")
        };
        assert_eq!(parsed.shape(), shape);
        if dtype >= 27 {
            assert_eq!(
                read_data(DataKind::Sequence, &sequence, &[], 13, &mut budget()).unwrap_err(),
                OnnxError::Schema("dtype not supported in source IR")
            );
        }
    }
}

#[test]
fn complete_empty_sparse_dense_geometry_remains_pending_and_negative_extents_still_refuse() {
    use tenta_model_formats::onnx::SparseValidation;
    let maximum = i64::MAX as u64;
    for shape in [&[maximum, maximum, 0][..], &[0, maximum, maximum][..]] {
        let source = sparse(shape, Some(&index_raw(&[0, 3], &[])), 0, "s");
        let bytes = sparse_model(&source, 14);
        let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        let sparse = &parsed.graph().sparse_initializers()[0];
        assert_eq!(sparse.shape(), shape);
        assert_eq!(
            sparse.validation(),
            SparseValidation::PendingScalarOrZeroDenseGeometry
        );
        assert_eq!(sparse.values().shape(), &[0]);
        assert_eq!(sparse.indices().unwrap().shape(), &[0, 3]);
    }
    for shape in [&[0, u64::MAX][..], &[maximum, maximum, 0, 1u64 << 63][..]] {
        assert_eq!(
            read_model(
                &sparse_model(&sparse(shape, None, 0, "s"), 14),
                "model.onnx",
                &[],
                &mut budget()
            )
            .unwrap_err(),
            OnnxError::InvalidGeometry
        );
    }
}

#[test]
fn complete_empty_static_types_retain_absent_scalar_zero_symbolic_and_unknown_declarations() {
    let maximum = i64::MAX as u64;
    for shape in [None, Some(&[][..]), Some(&[maximum, maximum, 0][..])] {
        let mut g = Vec::new();
        blob(&mut g, 11, &value("x", Some(&[]), true));
        blob(&mut g, 13, &value_dtype("x", shape, true, 1));
        let bytes = model(&g, 14);
        let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        let actual = tensor_shape(parsed.graph().value_info()[0].type_document().unwrap());
        assert_eq!(actual.map(<[Dimension<'_>]>::len), shape.map(<[u64]>::len));
        if let Some(shape) = shape {
            let actual = actual.unwrap();
            for (dim, &value) in actual.iter().zip(shape) {
                assert!(matches!(dim, Dimension::Value {value: actual,..} if *actual == value));
            }
        }
    }
    let mut dims = Vec::new();
    blob(&mut dims, 1, &[]);
    let mut symbolic = Vec::new();
    blob(&mut symbolic, 2, b"N");
    blob(&mut dims, 1, &symbolic);
    blob(&mut dims, 1, &[8, 0]);
    let mut body = Vec::new();
    int(&mut body, 1, 1);
    blob(&mut body, 2, &dims);
    let bytes = typed_model(&core_type(1, &body), 14);
    let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
    let shape = tensor_shape(parsed.graph().inputs()[0].type_document().unwrap()).unwrap();
    assert!(matches!(
        shape,
        [
            Dimension::Unknown { .. },
            Dimension::Symbol { name: "N", .. },
            Dimension::Value { value: 0, .. }
        ]
    ));
}

#[test]
fn complete_shape_discarded_optional_sources_remain_grammar_only_and_keep_all_fields() {
    use tenta_model_formats::onnx::{DataDocument, DataKind, read_data};
    let mut tensor = Vec::new();
    for extent in [i64::MAX as u64, i64::MAX as u64, 0, u64::MAX] {
        int(&mut tensor, 1, extent);
    }
    int(&mut tensor, 2, 27);
    int(&mut tensor, 5, 64);
    let mut unknown = Vec::new();
    int(&mut unknown, 2, 99);
    blob(&mut unknown, 3, &tensor);
    let mut admitted = budget();
    let DataDocument::Pending(parsed) =
        read_data(DataKind::Optional, &unknown, &[], 13, &mut admitted).unwrap()
    else {
        panic!("pending")
    };
    let DataDocument::Pending(child) = &parsed.children()[0] else {
        panic!("pending tensor")
    };
    assert_eq!(
        child
            .source_fields()
            .iter()
            .filter(|field| field.number() == 1)
            .count(),
        4
    );
    assert_eq!(child.declared_scalar(), Some(27));
    assert_eq!(admitted.tensors.usage.shape_elements, 4);
    assert_eq!(
        read_data(DataKind::Tensor, &tensor, &[], 14, &mut budget()).unwrap_err(),
        OnnxError::InvalidGeometry
    );
}

#[test]
fn complete_empty_recursive_dimension_limits_share_one_original_aggregate_budget() {
    use tenta_model_formats::onnx::{DataKind, read_data};
    let tensor = tensor_raw(27, &[i64::MAX as u64, i64::MAX as u64, 0], &[]);
    let mut sequence = Vec::new();
    int(&mut sequence, 2, 1);
    blob(&mut sequence, 3, &tensor);
    blob(&mut sequence, 3, &tensor);
    let mut exact = budget();
    exact.tensors.limits.shape_elements = 6;
    exact.tensors.limits.validation_bytes = 0;
    read_data(DataKind::Sequence, &sequence, &[], 14, &mut exact).unwrap();
    assert_eq!(exact.tensors.usage.shape_elements, 6);
    assert_eq!(exact.tensors.usage.validation_bytes, 0);
    let mut short = budget();
    short.tensors.limits.shape_elements = 5;
    assert_eq!(
        read_data(DataKind::Sequence, &sequence, &[], 14, &mut short).unwrap_err(),
        OnnxError::Limit("shape elements")
    );
    assert_eq!(short.tensors.usage.shape_elements, 5);
    let mut old = budget();
    assert_eq!(
        read_data(
            DataKind::Tensor,
            &tensor_raw(27, &[i64::MAX as u64, i64::MAX as u64], &[]),
            &[],
            13,
            &mut old
        )
        .unwrap_err(),
        OnnxError::Overflow
    );
}

#[test]
fn historical_selected_types_and_detached_children_use_the_actual_ir() {
    let minimum = [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 9, 9, 9, 9, 10, 10, 11, 12, 13, 13, 14, 14,
    ];
    for (offset, minimum) in minimum.into_iter().enumerate() {
        let dtype = offset as u64 + 1;
        for ir in 1..=14 {
            let tensor = tensor_type(dtype);
            let mut sparse = Vec::new();
            int(&mut sparse, 1, dtype);
            blob(&mut sparse, 2, &[]);
            for (proto, category_minimum, category_cause) in [
                (tensor.clone(), 1, ""),
                (child_type(4, &tensor), 1, ""),
                (map_type(7, &tensor), 1, ""),
                (
                    core_type(8, &sparse),
                    4,
                    "sparse type before retained IR4 boundary",
                ),
                (child_type(9, &tensor), 8, "type introduced in IR8"),
            ] {
                let bytes = typed_model(&proto, ir);
                let result = read_model(&bytes, "model.onnx", &[], &mut budget());
                if ir < category_minimum {
                    assert_eq!(result.unwrap_err(), OnnxError::Schema(category_cause));
                } else if ir < minimum {
                    assert_eq!(
                        result.unwrap_err(),
                        OnnxError::Schema("dtype not supported in source IR")
                    );
                } else {
                    assert!(result.is_ok(), "dtype {dtype} IR{ir}");
                }
            }
            let weight = detached_tensor(dtype, &[i64::MAX as u64, i64::MAX as u64, 0], &[]);
            let optional = detached_optional(1, 3, Some(&weight));
            let sequence = detached_sequence(5, 7, &[optional]);
            let result = read_data(
                DataKind::Sequence,
                &sequence,
                &[],
                ir,
                &mut detached_budget(),
            );
            if ir < minimum {
                assert_eq!(
                    result.unwrap_err(),
                    OnnxError::Schema("dtype not supported in source IR")
                );
            } else {
                assert!(result.is_ok());
            }
            let mut discarded = tensor;
            discarded.extend(core_type(7, &[]));
            assert!(
                read_model(
                    &typed_model(&discarded, ir),
                    "model.onnx",
                    &[],
                    &mut budget()
                )
                .is_ok()
            );
            let unknown = detached_optional(99, 3, Some(&weight));
            assert!(matches!(
                read_data(
                    DataKind::Optional,
                    &unknown,
                    &[],
                    ir,
                    &mut detached_budget()
                )
                .unwrap(),
                DataDocument::Pending(_)
            ));
        }
    }
}

#[test]
fn detached_unsupported_global_ir_precedes_all_framing_and_budget_effects() {
    for kind in [
        DataKind::Tensor,
        DataKind::SparseTensor,
        DataKind::Sequence,
        DataKind::Map,
        DataKind::Optional,
    ] {
        for ir in [0, 15, u64::MAX] {
            for bytes in [vec![], vec![0x80], detached_optional(99, 3, Some(&[0x80]))] {
                let mut limited = detached_budget();
                limited.limits.retained_objects = 0;
                limited.tensors.wire.limits.fields = 0;
                let before = (
                    limited.usage,
                    limited.tensors.usage,
                    limited.tensors.wire.usage,
                );
                assert_eq!(
                    read_data(kind, &bytes, &[], ir, &mut limited).unwrap_err(),
                    OnnxError::UnsupportedIr(ir)
                );
                assert_eq!(
                    (
                        limited.usage,
                        limited.tensors.usage,
                        limited.tensors.wire.usage
                    ),
                    before
                );
            }
        }
    }
}

#[test]
fn historical_dtype_refusal_keeps_geometry_grammar_and_unknown_code_frontiers() {
    for dtype in 16..=28 {
        for (shape, expected) in [
            (vec![i64::MAX as u64, i64::MAX as u64], OnnxError::Overflow),
            (vec![0, u64::MAX], OnnxError::InvalidGeometry),
        ] {
            let bytes = detached_tensor(dtype, &shape, &[]);
            assert_eq!(
                read_data(DataKind::Tensor, &bytes, &[], 1, &mut detached_budget()).unwrap_err(),
                expected
            );
        }
        let mut future = detached_optional(99, 3, Some(&[0x80]));
        assert!(matches!(
            read_data(DataKind::Optional, &future, &[], 1, &mut detached_budget()),
            Err(OnnxError::Wire(_))
        ));
        future = detached_optional(99, 3, Some(&detached_tensor(dtype, &[0], &[])));
        let mut limited = detached_budget();
        limited.tensors.limits.shape_elements = 0;
        assert_eq!(
            read_data(DataKind::Optional, &future, &[], 1, &mut limited).unwrap_err(),
            OnnxError::Limit("shape elements")
        );
    }
    for dtype in [0, 29] {
        let bytes = detached_tensor(dtype, &[0], &[]);
        assert_eq!(
            read_data(DataKind::Tensor, &bytes, &[], 14, &mut detached_budget()).unwrap_err(),
            OnnxError::UnknownDtype
        );
    }
}

#[test]
fn historical_scalar_gates_reach_attributes_nested_graphs_and_sparse_payload_children() {
    let minimum = [4, 9, 9, 9, 9, 10, 10, 11, 12, 13, 13, 14, 14];
    let widths = [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    for (offset, (minimum, width)) in minimum.into_iter().zip(widths).enumerate() {
        let dtype = offset as u64 + 16;
        let tensor = tensor_raw(dtype, &[], &vec![0; width]);
        let tp = tensor_type(dtype);
        let mut named = tensor.clone();
        blob(&mut named, 8, b"w");
        let mut nested = Vec::new();
        blob(&mut nested, 5, &named);
        blob(
            &mut nested,
            11,
            &fragmented_value("w", std::slice::from_ref(&tp)),
        );
        for ir in 1..=14 {
            for attr in [
                attribute("tensor", 4, 5, &tensor),
                attribute("tensors", 9, 10, &tensor),
                attribute("type", 13, 14, &tp),
                attribute("types", 14, 15, &tp),
                attribute("nested", 5, 6, &nested),
            ] {
                let mut n = node(&["x"], &["y"], "SourceOnlyCustom");
                blob(&mut n, 5, &attr);
                let bytes = model(&graph(&[n], "x", "y"), ir);
                let result = read_model(&bytes, "model.onnx", &[], &mut budget());
                if ir < minimum {
                    assert_eq!(
                        result.unwrap_err(),
                        OnnxError::Schema("dtype not supported in source IR")
                    );
                } else {
                    assert!(result.is_ok(), "dtype {dtype} IR{ir}");
                }
            }
            for illegal_index in [false, true] {
                let values = tensor_raw(
                    if illegal_index { 1 } else { dtype },
                    &[1],
                    &vec![0; if illegal_index { 4 } else { width }],
                );
                let indices = if illegal_index {
                    tensor_raw(dtype, &[1], &vec![0; width])
                } else {
                    index_raw(&[1], &[0])
                };
                let mut sparse = Vec::new();
                blob(&mut sparse, 1, &values);
                blob(&mut sparse, 2, &indices);
                int(&mut sparse, 3, 2);
                let result = read_data(
                    DataKind::SparseTensor,
                    &sparse,
                    &[],
                    ir,
                    &mut detached_budget(),
                );
                if ir < 6 {
                    assert_eq!(
                        result.unwrap_err(),
                        OnnxError::Schema("sparse constant requires IR6")
                    );
                } else if ir < minimum {
                    assert_eq!(
                        result.unwrap_err(),
                        OnnxError::Schema("dtype not supported in source IR")
                    );
                } else if illegal_index {
                    assert_eq!(result.unwrap_err(), OnnxError::InvalidGeometry);
                } else {
                    assert!(result.is_ok());
                }
            }
        }
    }
}

#[test]
fn historical_dtype_refusal_preserves_typed_range_and_exact_wire_charges() {
    for dtype in 16..=28 {
        let maximum = if dtype == 16 {
            65535
        } else if dtype < 27 {
            255
        } else {
            63
        };
        let mut malformed = detached_tensor(dtype, &[1], &[]);
        int(&mut malformed, 5, maximum + 1);
        assert_eq!(
            read_data(DataKind::Tensor, &malformed, &[], 1, &mut detached_budget()).unwrap_err(),
            OnnxError::InvalidValue
        );
        let mut source = Vec::new();
        int(&mut source, 1, 0);
        int(&mut source, 2, dtype);
        blob(&mut source, 9, &[]);
        let mut exact = detached_budget();
        assert_eq!(
            read_data(DataKind::Tensor, &source, &[], 1, &mut exact).unwrap_err(),
            OnnxError::Schema("dtype not supported in source IR")
        );
        assert_eq!(
            (exact.usage.retained_objects, exact.usage.semantic_work),
            (1, 0)
        );
        assert_eq!(
            (
                exact.tensors.usage.tensors,
                exact.tensors.usage.shape_elements,
                exact.tensors.usage.validation_bytes
            ),
            (1, 1, 0)
        );
        assert_eq!(
            (
                exact.tensors.wire.usage.metadata_bytes,
                exact.tensors.wire.usage.fields,
                exact.tensors.wire.usage.spans,
                exact.tensors.wire.usage.values,
                exact.tensors.wire.usage.payload_bytes
            ),
            (6, 3, 1, 1, 0)
        );
        let mut short = detached_budget();
        short.tensors.wire.limits.fields = 2;
        assert!(matches!(
            read_data(DataKind::Tensor, &source, &[], 1, &mut short),
            Err(OnnxError::Wire(
                tenta_model_formats::onnx::ProtoError::Limit("fields")
            ))
        ));
        let mut short = detached_budget();
        short.tensors.limits.shape_elements = 0;
        assert_eq!(
            read_data(DataKind::Tensor, &source, &[], 1, &mut short).unwrap_err(),
            OnnxError::Limit("shape elements")
        );
    }
}

#[test]
fn function_ir8_through14_report_keeps_exact_dimensions_and_original_source() {
    use tenta_model_formats::onnx::{
        FunctionCoverage, FunctionLocalValidation, FunctionLogicalDimension,
        validate_function_locals,
    };
    for ir in 8..=14 {
        let mut source = model(&[], ir);
        let mut function = logical_function(
            Some("F"),
            Some(""),
            None,
            &["x"],
            &["unresolved"],
            &[node(&["x", ""], &["y", ""], "UnknownOperator")],
        );
        blob(&mut function, 12, &value("unresolved", None, false));
        blob(&mut source, 25, &function);
        let artifact = [7, 8, 9];
        let parsed = read_model(
            &source,
            "model.onnx",
            &[("weights.bin", &artifact)],
            &mut budget(),
        )
        .unwrap();
        let original_hash = parsed.sha256();
        let frame = parsed.functions()[0].source_fields()[0].raw();
        let mut shared = budget();
        for _ in 0..2 {
            let FunctionLocalValidation::Checked(report) =
                validate_function_locals(&parsed, &mut shared).unwrap()
            else {
                panic!("admitted captured profile");
            };
            assert!(std::ptr::eq(report.model(), &parsed));
            assert_eq!(report.checked_functions(), 1);
            for dimension in [
                report.effective_identity(),
                report.input_and_node_ssa(),
                report.declared_output_uniqueness(),
                report.parameter_representation(),
                report.value_info_name_references(),
            ] {
                assert_eq!(dimension, FunctionLogicalDimension::Checked);
            }
            for dimension in [
                report.declared_output_resolution(),
                report.nested_graph_context(),
                report.attribute_reference_and_default_binding(),
                report.operator_schema_and_import_compatibility(),
                report.call_cycles_and_expansion(),
                report.backend_execution(),
            ] {
                assert_eq!(dimension, FunctionLogicalDimension::Pending);
            }
            assert_eq!(parsed.sha256(), original_hash);
            assert_eq!(parsed.artifacts()[0].1.as_ptr(), artifact.as_ptr());
            assert_eq!(
                parsed.functions()[0].source_fields()[0].raw().as_ptr(),
                frame.as_ptr()
            );
            assert_eq!(
                parsed.functions()[0].coverage(),
                FunctionCoverage::PendingIdentityAttributesOpsetsScopeAndBackend
            );
            parsed.primary_range(frame).unwrap();
        }
    }
}

#[test]
fn ir14_function_local_refusals_preserve_all_five_name_frontiers() {
    use tenta_model_formats::onnx::validate_function_locals;
    let mut overlap = logical_function(Some("F"), Some(""), None, &[], &[], &[]);
    blob(&mut overlap, 6, b"a");
    let mut default = Vec::new();
    blob(&mut default, 1, b"a");
    int(&mut default, 20, 2);
    int(&mut default, 3, 7);
    blob(&mut overlap, 11, &default);
    let mut unresolved_info = logical_function(Some("F"), Some(""), None, &[], &[], &[]);
    blob(&mut unresolved_info, 12, &value("missing", None, false));
    for (functions, expected) in [
        (
            vec![logical_function(None, Some(""), None, &[], &[], &[])],
            OnnxError::Schema("function name"),
        ),
        (
            vec![logical_function(Some("F"), None, None, &[], &[], &[])],
            OnnxError::Schema("function domain presence"),
        ),
        (
            vec![
                logical_function(Some("F"), Some(""), None, &[], &[], &[]),
                logical_function(Some("F"), Some("ai.onnx"), Some(""), &[], &[], &[]),
            ],
            OnnxError::Conflict,
        ),
        (
            vec![logical_function(
                Some("F"),
                Some(""),
                None,
                &["x", "x"],
                &[],
                &[],
            )],
            OnnxError::Conflict,
        ),
        (
            vec![logical_function(
                Some("F"),
                Some(""),
                None,
                &[],
                &[],
                &[node(&["later"], &["y"], "UnknownOperator")],
            )],
            OnnxError::Schema("unresolved function input"),
        ),
        (
            vec![logical_function(
                Some("F"),
                Some(""),
                None,
                &[],
                &["y", "y"],
                &[],
            )],
            OnnxError::Conflict,
        ),
        (vec![overlap], OnnxError::Conflict),
        (
            vec![unresolved_info],
            OnnxError::Schema("unresolved function value_info"),
        ),
    ] {
        let mut source = model(&[], 14);
        for function in functions {
            blob(&mut source, 25, &function);
        }
        let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(
            validate_function_locals(&parsed, &mut budget()).unwrap_err(),
            expected
        );
    }
}

#[test]
fn ir14_function_work_and_object_caps_are_exact_and_do_not_commit_refused_admission() {
    use tenta_model_formats::onnx::validate_function_locals;
    let mut source = model(&[], 14);
    blob(
        &mut source,
        25,
        &logical_function(
            Some("F"),
            Some(""),
            None,
            &["x"],
            &["y"],
            &[node(&["x"], &["y"], "UnknownOperator")],
        ),
    );
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let mut exact = budget();
    exact.limits.semantic_work = 15;
    exact.limits.retained_objects = 4;
    validate_function_locals(&parsed, &mut exact).unwrap();
    assert_eq!(
        (exact.usage.semantic_work, exact.usage.retained_objects),
        (15, 4)
    );
    let mut short_work = budget();
    short_work.limits.semantic_work = 14;
    assert_eq!(
        validate_function_locals(&parsed, &mut short_work).unwrap_err(),
        OnnxError::Limit("graph semantic work")
    );
    assert_eq!(
        (
            short_work.usage.semantic_work,
            short_work.usage.retained_objects
        ),
        (14, 3)
    );
    let mut short_objects = budget();
    short_objects.limits.retained_objects = 3;
    assert_eq!(
        validate_function_locals(&parsed, &mut short_objects).unwrap_err(),
        OnnxError::Limit("graph objects")
    );
    assert_eq!(
        (
            short_objects.usage.semantic_work,
            short_objects.usage.retained_objects
        ),
        (15, 3)
    );
    let mut aggregate = budget();
    let parsed = read_model(&source, "model.onnx", &[], &mut aggregate).unwrap();
    let prior = aggregate.usage;
    aggregate.limits.semantic_work = prior.semantic_work + 30;
    aggregate.limits.retained_objects = prior.retained_objects + 8;
    for _ in 0..2 {
        validate_function_locals(&parsed, &mut aggregate).unwrap();
    }
    assert_eq!(aggregate.usage.semantic_work, prior.semantic_work + 30);
    assert_eq!(aggregate.usage.retained_objects, prior.retained_objects + 8);
    let committed = aggregate.usage;
    assert_eq!(
        validate_function_locals(&parsed, &mut aggregate).unwrap_err(),
        OnnxError::Limit("graph semantic work")
    );
    assert_eq!(aggregate.usage, committed);
}

#[test]
fn ir14_function_entry_normalization_and_long_prefix_limits_precede_storage() {
    use tenta_model_formats::onnx::validate_function_locals;
    for (name, domain, cap, expected_work) in
        [(None, None, 0, 0), (Some("F"), Some("ai.onnx"), 8, 1)]
    {
        let mut source = model(&[], 14);
        blob(
            &mut source,
            25,
            &logical_function(name, domain, None, &[], &[], &[]),
        );
        let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        let mut limited = budget();
        limited.limits.semantic_work = cap;
        assert_eq!(
            validate_function_locals(&parsed, &mut limited).unwrap_err(),
            OnnxError::Limit("graph semantic work")
        );
        assert_eq!(
            (limited.usage.semantic_work, limited.usage.retained_objects),
            (expected_work, 0)
        );
    }
    let first = "a".repeat(4096) + "0";
    let second = "a".repeat(4096) + "1";
    let mut source = model(&[], 14);
    blob(
        &mut source,
        25,
        &logical_function(Some("F"), Some(""), None, &[&first, &second], &[], &[]),
    );
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let mut limited = budget();
    limited.limits.semantic_work = 128;
    assert_eq!(
        validate_function_locals(&parsed, &mut limited).unwrap_err(),
        OnnxError::Limit("graph semantic work")
    );
    assert_eq!(
        (limited.usage.semantic_work, limited.usage.retained_objects),
        (5, 2)
    );
    let mut empty = model(&[], 14);
    blob(
        &mut empty,
        25,
        &logical_function(Some("F"), Some(""), None, &[], &[], &[]),
    );
    let parsed = read_model(&empty, "model.onnx", &[], &mut budget()).unwrap();
    let mut zero_objects = budget();
    zero_objects.limits.retained_objects = 0;
    assert_eq!(
        validate_function_locals(&parsed, &mut zero_objects).unwrap_err(),
        OnnxError::Limit("graph objects")
    );
    assert_eq!(
        (
            zero_objects.usage.semantic_work,
            zero_objects.usage.retained_objects
        ),
        (2, 0)
    );
}

#[test]
fn historical_function_profiles_remain_pending_before_missing_identity_and_all_budget_work() {
    use tenta_model_formats::onnx::{FunctionLocalValidation, validate_function_locals};
    for ir in 1..=7 {
        let mut source = model(&[], ir);
        blob(
            &mut source,
            25,
            &logical_function(None, None, None, &[], &[], &[]),
        );
        let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
        let mut zero = budget();
        zero.limits.semantic_work = 0;
        zero.limits.retained_objects = 0;
        let before = zero.usage;
        let FunctionLocalValidation::PendingUnsupportedIr {
            model: same,
            ir: reported,
        } = validate_function_locals(&parsed, &mut zero).unwrap()
        else {
            panic!("historical pending profile");
        };
        assert!(std::ptr::eq(same, &parsed));
        assert_eq!(reported, ir);
        assert_eq!(zero.usage, before);
    }
}

/// A `ValueInfoProto` whose `type` field is present but whose `TypeProto.value` oneof is unset
/// (`type {}` in text form).
fn empty_typed_value(name: &str) -> Vec<u8> {
    let mut info = Vec::new();
    blob(&mut info, 1, name.as_bytes());
    blob(&mut info, 2, &[]);
    info
}
fn if_node(then_branch: &[u8]) -> Vec<u8> {
    let mut branch = node(&["x"], &["y"], "If");
    blob(&mut branch, 5, &attribute("then_branch", 5, 6, then_branch));
    branch
}
fn pending_features<'a>(graph: &tenta_model_formats::onnx::GraphDocument<'a>) -> Vec<&'static str> {
    graph
        .pending()
        .iter()
        .map(|pending| pending.feature())
        .collect()
}

#[test]
fn empty_type_proto_is_legal_outside_top_level_io_and_still_refused_there() {
    // Nested graph output and input with `type {}` (Silero VAD v5.1 shape of the defect).
    let mut nested = Vec::new();
    blob(&mut nested, 11, &empty_typed_value("inner"));
    blob(&mut nested, 1, &node(&["inner", "x"], &["w"], "Add"));
    blob(&mut nested, 1, &node(&["w", "x"], &["z"], "Add"));
    blob(&mut nested, 12, &empty_typed_value("z"));
    blob(&mut nested, 12, &empty_typed_value("x"));
    let m = model(&graph(&[if_node(&nested)], "x", "y"), 13);
    let parsed = read_model(&m, "model.onnx", &[], &mut budget()).unwrap();
    let child = &parsed.graph().nodes()[0].attributes()[0].graphs()[0];
    for value in [&child.inputs()[0], &child.outputs()[0]] {
        let document = value
            .type_document()
            .expect("present type field is retained");
        assert!(document.body().is_none());
        assert!(document.pending().is_empty());
    }
    assert_eq!(child.captures(), ["x"]);
    // Top-level value_info with `type {}`.
    let mut g = graph(&[node(&["x"], &["y"], "Relu")], "x", "y");
    blob(&mut g, 13, &empty_typed_value("y"));
    let source = model(&g, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert!(
        parsed.graph().value_info()[0]
            .type_document()
            .unwrap()
            .body()
            .is_none()
    );
    // Top-level input and output keep the original refusal.
    let mut g = Vec::new();
    blob(&mut g, 11, &empty_typed_value("x"));
    blob(&mut g, 1, &node(&["x"], &["y"], "Relu"));
    blob(&mut g, 12, &value("y", Some(&[]), true));
    assert_eq!(
        read_model(&model(&g, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Schema("type body")
    );
    let mut g = Vec::new();
    blob(&mut g, 11, &value("x", Some(&[]), true));
    blob(&mut g, 1, &node(&["x"], &["y"], "Relu"));
    blob(&mut g, 12, &empty_typed_value("y"));
    assert_eq!(
        read_model(&model(&g, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Schema("type body")
    );
    // An unset recursive element type stays refused even in a nested graph: only the outer
    // optional `ValueInfoProto.type` is relaxed.
    let mut sequence = Vec::new();
    blob(&mut sequence, 1, &[]);
    let mut type_proto = Vec::new();
    blob(&mut type_proto, 4, &sequence);
    let mut info = Vec::new();
    blob(&mut info, 1, b"x");
    blob(&mut info, 2, &type_proto);
    let mut nested = Vec::new();
    blob(&mut nested, 12, &info);
    assert_eq!(
        read_model(
            &model(&graph(&[if_node(&nested)], "x", "y"), 13),
            "model.onnx",
            &[],
            &mut budget()
        )
        .unwrap_err(),
        OnnxError::Schema("type body")
    );
}

#[test]
fn value_info_naming_no_value_is_a_pending_source_fact() {
    let mut g = graph(&[node(&["x"], &["y"], "Relu")], "x", "y");
    blob(&mut g, 13, &value("removed_split_output", Some(&[2]), true));
    blob(&mut g, 13, &value("y", Some(&[]), true));
    let source = model(&g, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let top = parsed.graph();
    assert_eq!(top.value_info().len(), 2);
    assert_eq!(top.scope_validation(), ScopeValidation::Checked);
    assert_eq!(
        pending_features(top),
        ["value_info names no value in scope"]
    );
    assert!(
        top.pending()[0]
            .source_frame()
            .ends_with(b"removed_split_output")
    );
    // In a nested graph a value_info naming an enclosing-scope value resolves; one naming nothing
    // anywhere is pending in the nested graph.
    let mut nested = Vec::new();
    blob(&mut nested, 1, &node(&["x"], &["z"], "Relu"));
    blob(&mut nested, 12, &value("z", None, false));
    blob(&mut nested, 13, &value("x", Some(&[]), true));
    blob(&mut nested, 13, &value("ghost", Some(&[]), true));
    let source = model(&graph(&[if_node(&nested)], "x", "y"), 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let child = &parsed.graph().nodes()[0].attributes()[0].graphs()[0];
    assert_eq!(
        pending_features(child),
        ["value_info names no value in scope"]
    );
    assert!(child.pending()[0].source_frame().ends_with(b"ghost"));
    assert!(parsed.graph().pending().is_empty());
}

#[test]
fn repeated_value_info_is_kept_when_identical_and_refused_when_it_differs() {
    let mut g = graph(&[node(&["x"], &["y"], "Relu")], "x", "y");
    blob(&mut g, 13, &value("y", Some(&[3]), true));
    blob(&mut g, 13, &value("y", Some(&[3]), true));
    let source = model(&g, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(parsed.graph().value_info().len(), 2);
    assert_eq!(
        pending_features(parsed.graph()),
        ["repeated identical value_info"]
    );
    // A repeat of a dangling name is both facts, each once.
    let mut g = graph(&[node(&["x"], &["y"], "Relu")], "x", "y");
    blob(&mut g, 13, &value("gone", None, true));
    blob(&mut g, 13, &value("gone", None, true));
    let source = model(&g, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        pending_features(parsed.graph()),
        [
            "value_info names no value in scope",
            "repeated identical value_info"
        ]
    );
    // Contradictions: a different shape, a different dtype, a typed and an untyped entry, and an
    // extra doc string all change the retained source fact and stay a Conflict.
    let variants: [(Vec<u8>, Vec<u8>); 4] = [
        (value("y", Some(&[3]), true), value("y", Some(&[4]), true)),
        (
            value_dtype("y", Some(&[3]), true, 1),
            value_dtype("y", Some(&[3]), true, 10),
        ),
        (value("y", Some(&[3]), true), value("y", None, false)),
        (value("y", None, false), {
            let mut documented = value("y", None, false);
            blob(&mut documented, 3, b"note");
            documented
        }),
    ];
    for (first, second) in variants {
        let mut g = graph(&[node(&["x"], &["y"], "Relu")], "x", "y");
        blob(&mut g, 13, &first);
        blob(&mut g, 13, &second);
        assert_eq!(
            read_model(&model(&g, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::Conflict
        );
    }
}

#[test]
fn graph_scope_work_grows_log_linearly_with_node_count() {
    fn chain(nodes: usize) -> Vec<u8> {
        let names: Vec<String> = (0..=nodes)
            .map(|index| format!("/encoder/layers.{index}/Relu_output_0"))
            .collect();
        let mut g = Vec::new();
        blob(&mut g, 11, &value(&names[0], Some(&[]), true));
        for index in 0..nodes {
            blob(
                &mut g,
                1,
                &node(&[&names[index]], &[&names[index + 1]], "Relu"),
            );
            blob(&mut g, 13, &value(&names[index + 1], Some(&[]), true));
        }
        blob(&mut g, 12, &value(&names[nodes], Some(&[]), true));
        model(&g, 13)
    }
    let mut work = Vec::new();
    for nodes in [1_000, 2_000, 4_000] {
        let mut b = budget();
        read_model(&chain(nodes), "model.onnx", &[], &mut b).unwrap();
        work.push(b.usage.semantic_work);
    }
    // A linear scan made doubling the graph roughly quadruple the work (4,000 nodes needed far
    // more than the 20,000,000 default). Indexed lookups grow by log n: at most 2.3x per doubling.
    for pair in work.windows(2) {
        assert!(pair[1] * 10 < pair[0] * 23, "{work:?}");
    }
    assert!(work[2] < 12_000_000, "{work:?}");
}

#[test]
fn indexed_graph_scope_keeps_every_ssa_conflict() {
    let cases = [
        // Two nodes produce `y`.
        graph(
            &[node(&["x"], &["y"], "Relu"), node(&["x"], &["y"], "Relu")],
            "x",
            "y",
        ),
        // A node output redefines the graph input.
        graph(
            &[node(&["x"], &["x"], "Relu"), node(&["x"], &["y"], "Relu")],
            "x",
            "y",
        ),
        // The graph output is listed twice.
        {
            let mut g = graph(&[node(&["x"], &["y"], "Relu")], "x", "y");
            blob(&mut g, 12, &value("y", Some(&[]), true));
            g
        },
        // A nested node output shadows an enclosing-scope name.
        {
            let mut nested = Vec::new();
            blob(&mut nested, 1, &node(&["x"], &["x"], "Relu"));
            blob(&mut nested, 12, &value("x", None, false));
            graph(&[if_node(&nested)], "x", "y")
        },
    ];
    for g in cases {
        assert_eq!(
            read_model(&model(&g, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
            OnnxError::Conflict
        );
    }
}

#[test]
fn enclosing_names_resolve_level_by_level_across_two_nestings() {
    // Top graph defines `x`; graph A (an If branch) uses `x` and holds graph B, which uses `x`
    // two levels up and annotates it with value_info.
    let mut inner = Vec::new();
    blob(&mut inner, 1, &node(&["x"], &["w"], "Relu"));
    blob(&mut inner, 12, &value("w", None, false));
    blob(&mut inner, 13, &value("x", Some(&[]), true));
    let mut middle = Vec::new();
    let mut branch = node(&["x"], &["a"], "If");
    blob(&mut branch, 5, &attribute("then_branch", 5, 6, &inner));
    blob(&mut middle, 1, &branch);
    blob(&mut middle, 12, &value("a", None, false));
    let source = model(&graph(&[if_node(&middle)], "x", "y"), 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    let a = &parsed.graph().nodes()[0].attributes()[0].graphs()[0];
    let b = &a.nodes()[0].attributes()[0].graphs()[0];
    assert_eq!(a.captures(), ["x"]);
    assert_eq!(b.captures(), ["x"]);
    assert!(b.pending().is_empty());
    assert_eq!(b.scope_validation(), ScopeValidation::Checked);
    // Defining `x` two levels down shadows the top-level name and refuses.
    let mut inner = Vec::new();
    blob(&mut inner, 1, &node(&["a0"], &["x"], "Relu"));
    blob(&mut inner, 12, &value("x", None, false));
    let mut middle = Vec::new();
    blob(&mut middle, 1, &node(&["x"], &["a0"], "Relu"));
    let mut branch = node(&["a0"], &["a"], "If");
    blob(&mut branch, 5, &attribute("then_branch", 5, 6, &inner));
    blob(&mut middle, 1, &branch);
    blob(&mut middle, 12, &value("a", None, false));
    assert_eq!(
        read_model(
            &model(&graph(&[if_node(&middle)], "x", "y"), 13),
            "model.onnx",
            &[],
            &mut budget()
        )
        .unwrap_err(),
        OnnxError::Conflict
    );
}

#[test]
fn repeated_value_info_differing_only_in_doc_string_content_refuses() {
    let documented = |text: &[u8]| {
        let mut info = value("y", Some(&[3]), true);
        blob(&mut info, 3, text);
        info
    };
    let mut g = graph(&[node(&["x"], &["y"], "Relu")], "x", "y");
    blob(&mut g, 13, &documented(b"aaaa"));
    blob(&mut g, 13, &documented(b"bbbb"));
    assert_eq!(
        read_model(&model(&g, 13), "model.onnx", &[], &mut budget()).unwrap_err(),
        OnnxError::Conflict
    );
    let mut g = graph(&[node(&["x"], &["y"], "Relu")], "x", "y");
    blob(&mut g, 13, &documented(b"aaaa"));
    blob(&mut g, 13, &documented(b"aaaa"));
    let source = model(&g, 13);
    let parsed = read_model(&source, "model.onnx", &[], &mut budget()).unwrap();
    assert_eq!(
        pending_features(parsed.graph()),
        ["repeated identical value_info"]
    );
}
