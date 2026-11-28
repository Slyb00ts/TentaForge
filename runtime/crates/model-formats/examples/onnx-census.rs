// =============================================================================
// File: onnx-census.rs
// Description: Reads ONNX files through this crate's own reader and prints an operator, attribute, initializer and interface census of each.
// Example: cargo run -p tenta-model-formats --release --example onnx-census -- [--relaxed] <model.onnx>...
// =============================================================================

//! TF-P02-080 needs the exact operator set of the inventory's ONNX graphs before any executor is
//! designed. This example answers that from the bytes, through `onnx::read_model` with the same
//! default limits the model-runtime tests pass, so a file this reader refuses is reported with the
//! reader's own error rather than with what some other parser thinks of it.
//!
//! With `--relaxed`, a file the default limits refuse is read a second time with every count limit
//! raised; both outcomes are printed, so the refusal stays a finding and the census still exists.
//!
//! Nothing here interprets an operator. Attribute values are decoded from the retained wire fields
//! only to print them; the reader leaves operator schemas pending, and so does this report.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use sha2::Digest;
use tenta_model_formats::onnx::{
    Attribute, Dimension, GraphDocument, ModelBudget, ModelDocument, NodeDocument, OnnxBudget,
    OnnxGraphLimits, OnnxLimits, Payload, ProtoLimits, TensorDocument, TypeBody, ValueInfo,
    WireValue, read_model,
};

/// The longest list attribute printed in full; a longer one is summarised by its length.
const LIST_LIMIT: usize = 16;

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Escapes a name out of an untrusted file so it cannot forge a line of this report.
fn safe(text: &str) -> String {
    text.chars()
        .flat_map(|character| {
            if character.is_control() || character == ' ' {
                character.escape_unicode().collect::<Vec<_>>()
            } else {
                vec![character]
            }
        })
        .collect()
}

fn default_budget() -> io::Result<ModelBudget> {
    let tensors = OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default())
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    Ok(ModelBudget::new(tensors, OnnxGraphLimits::default()))
}

fn relaxed_budget() -> io::Result<ModelBudget> {
    let limits = OnnxLimits {
        rank: 64,
        shape_elements: u64::MAX / 4,
        string_bytes: 1 << 30,
        artifacts: 1024,
        validation_bytes: 1 << 40,
        tensors: 1 << 24,
    };
    let wire = ProtoLimits {
        source_bytes: 1 << 40,
        metadata_bytes: 1 << 32,
        payload_bytes: 1 << 40,
        fields: 1 << 32,
        spans: 1 << 32,
        values: 1 << 32,
        depth: 64,
    };
    let graph = OnnxGraphLimits {
        functions: 1 << 24,
        graphs: 1 << 24,
        nodes: 1 << 24,
        attributes: 1 << 26,
        retained_objects: 1 << 32,
        semantic_work: 1 << 40,
        sparse_values: 1 << 32,
        sparse_read_bytes: 1 << 40,
        sparse_work: 1 << 40,
    };
    let tensors =
        OnnxBudget::new(limits, wire).map_err(|error| io::Error::other(format!("{error:?}")))?;
    Ok(ModelBudget::new(tensors, graph))
}

/// Decodes one unsigned varint, the way protobuf packs repeated integers.
fn varint(bytes: &[u8], position: &mut usize) -> Option<u64> {
    let mut value = 0u64;
    for lane in 0..10 {
        let byte = *bytes.get(*position)?;
        *position += 1;
        value |= u64::from(byte & 127) << (7 * lane);
        if byte & 128 == 0 {
            return Some(value);
        }
    }
    None
}

/// Every integer of a repeated or scalar integer field, packed or not, as signed values.
fn integers(attribute: &Attribute<'_>, number: u32) -> Vec<i64> {
    let mut values = Vec::new();
    for field in attribute.source_fields() {
        if field.number() != number {
            continue;
        }
        match field.value() {
            WireValue::Varint(value) => values.push(*value as i64),
            WireValue::Bytes(packed) => {
                let mut position = 0;
                while position < packed.len() {
                    match varint(packed, &mut position) {
                        Some(value) => values.push(value as i64),
                        None => break,
                    }
                }
            }
            _ => {}
        }
    }
    values
}

/// Every float of a repeated or scalar float field, packed or not.
fn floats(attribute: &Attribute<'_>, number: u32) -> Vec<f32> {
    let mut values = Vec::new();
    for field in attribute.source_fields() {
        if field.number() != number {
            continue;
        }
        let bytes = match field.value() {
            WireValue::Fixed32(bytes) | WireValue::Bytes(bytes) => *bytes,
            _ => continue,
        };
        for chunk in bytes.as_chunks::<4>().0 {
            values.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
    }
    values
}

fn strings(attribute: &Attribute<'_>, number: u32) -> Vec<String> {
    attribute
        .source_fields()
        .iter()
        .filter(|field| field.number() == number)
        .filter_map(|field| match field.value() {
            WireValue::Bytes(bytes) => Some(safe(&String::from_utf8_lossy(bytes))),
            _ => None,
        })
        .collect()
}

fn list<T: std::fmt::Display>(values: &[T]) -> String {
    if values.len() > LIST_LIMIT {
        return format!("[len={}]", values.len());
    }
    let parts: Vec<String> = values.iter().map(ToString::to_string).collect();
    format!("[{}]", parts.join(","))
}

fn tensor_summary(tensor: &TensorDocument<'_>) -> String {
    let dims: Vec<String> = tensor.shape().iter().map(ToString::to_string).collect();
    let elements: u128 = tensor.shape().iter().map(|&dim| u128::from(dim)).product();
    // A small constant is a parameter (a shape, an axis list, a scale), so its value is printed.
    if elements <= 8
        && let Payload::Raw(bytes) = tensor.payload()
    {
        let rendered = match tensor.dtype().name() {
            "INT64" => list(
                &bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let mut lanes = [0u8; 8];
                        lanes.copy_from_slice(chunk);
                        i64::from_le_bytes(lanes)
                    })
                    .collect::<Vec<_>>(),
            ),
            "INT32" => list(
                &bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect::<Vec<_>>(),
            ),
            "FLOAT" => list(
                &bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect::<Vec<_>>(),
            ),
            _ => String::from("?"),
        };
        return format!("{}[{}]={rendered}", tensor.dtype().name(), dims.join("x"));
    }
    format!("{}[{}]", tensor.dtype().name(), dims.join("x"))
}

/// One attribute rendered as `name=value`, decoded by its declared kind.
fn render_attribute(attribute: &Attribute<'_>) -> String {
    let value = match attribute.kind() {
        1 => list(&floats(attribute, 2))
            .trim_matches(['[', ']'])
            .to_string(),
        2 => list(&integers(attribute, 3))
            .trim_matches(['[', ']'])
            .to_string(),
        3 => strings(attribute, 4).join(","),
        4 => attribute
            .tensors()
            .first()
            .map_or_else(|| String::from("<tensor>"), tensor_summary),
        5 => String::from("<graph>"),
        6 => list(&floats(attribute, 7)),
        7 => list(&integers(attribute, 8)),
        8 => list(&strings(attribute, 9)),
        9 => format!("<tensors:{}>", attribute.tensors().len()),
        10 => format!("<graphs:{}>", attribute.graphs().len()),
        11 | 12 => String::from("<sparse>"),
        13 | 14 => String::from("<type>"),
        kind => format!("<kind {kind}>"),
    };
    format!("{}={value}", safe(attribute.name()))
}

fn operator_key(node: &NodeDocument<'_>) -> String {
    let domain = if node.domain().is_empty() || node.domain() == "ai.onnx" {
        String::from("ai.onnx")
    } else {
        safe(node.domain())
    };
    format!("{domain}::{}", safe(node.op_type()))
}

#[derive(Default)]
struct Census {
    operators: BTreeMap<String, u64>,
    signatures: BTreeMap<String, BTreeMap<String, u64>>,
    subgraph_operators: BTreeMap<String, u64>,
    control_flow: Vec<String>,
    subgraphs: u64,
    constant_tensors: BTreeMap<String, (u64, u128)>,
    pending: BTreeMap<&'static str, u64>,
}

impl Census {
    fn graph(&mut self, graph: &GraphDocument<'_>, depth: usize, path: &str) {
        for pending in graph.pending() {
            *self.pending.entry(pending.feature()).or_default() += 1;
        }
        for node in graph.nodes() {
            let key = operator_key(node);
            if depth == 0 {
                *self.operators.entry(key.clone()).or_default() += 1;
            } else {
                *self.subgraph_operators.entry(key.clone()).or_default() += 1;
            }
            for pending in node.pending() {
                *self.pending.entry(pending.feature()).or_default() += 1;
            }
            let mut rendered: Vec<String> =
                node.attributes().iter().map(render_attribute).collect();
            rendered.sort();
            if node.op_type() == "Constant" {
                // A Constant's value is data, not a configuration; count its dtype and rank only.
                for attribute in node.attributes() {
                    for tensor in attribute.tensors() {
                        let class =
                            format!("{}/rank{}", tensor.dtype().name(), tensor.shape().len());
                        let entry = self.constant_tensors.entry(class).or_default();
                        entry.0 += 1;
                        entry.1 += logical_bytes(tensor).unwrap_or(0);
                    }
                }
                rendered.clear();
            }
            *self
                .signatures
                .entry(key.clone())
                .or_default()
                .entry(rendered.join(" "))
                .or_default() += 1;
            if matches!(node.op_type(), "If" | "Loop" | "Scan") {
                let name = node.name().map_or_else(|| String::from("<unnamed>"), safe);
                self.control_flow
                    .push(format!("{path}/{key} name={name} depth={depth}"));
            }
            for attribute in node.attributes() {
                for (index, child) in attribute.graphs().iter().enumerate() {
                    self.subgraphs += 1;
                    let child_path = format!(
                        "{path}/{}.{}#{index}",
                        safe(node.op_type()),
                        safe(attribute.name())
                    );
                    self.graph(child, depth + 1, &child_path);
                }
            }
        }
    }
}

fn dims(value: &ValueInfo<'_>) -> (String, bool) {
    let Some(body) = value.type_document().and_then(|document| document.body()) else {
        return (String::from("<untyped>"), true);
    };
    match body {
        TypeBody::Tensor { dtype, shape, .. } => match shape {
            None => (format!("{}[<unranked>]", dtype.name()), true),
            Some(shape) => {
                let mut dynamic = false;
                let parts: Vec<String> = shape
                    .iter()
                    .map(|dimension| match dimension {
                        Dimension::Value { value, .. } => value.to_string(),
                        Dimension::Symbol { name, .. } => {
                            dynamic = true;
                            format!("'{}'", safe(name))
                        }
                        Dimension::Unknown { .. } => {
                            dynamic = true;
                            String::from("?")
                        }
                    })
                    .collect();
                (format!("{}[{}]", dtype.name(), parts.join(",")), dynamic)
            }
        },
        TypeBody::SparseTensor { dtype, .. } => (format!("sparse {}", dtype.name()), true),
        TypeBody::Sequence { .. } => (String::from("<sequence>"), true),
        TypeBody::Map { .. } => (String::from("<map>"), true),
        TypeBody::Optional { .. } => (String::from("<optional>"), true),
        TypeBody::Opaque { .. } => (String::from("<opaque>"), true),
    }
}

/// The bytes a tensor's elements occupy, from its dtype width and shape; `None` for strings.
fn logical_bytes(tensor: &TensorDocument<'_>) -> Option<u128> {
    let bits = u128::from(tensor.dtype().bits()?);
    let elements: u128 = tensor.shape().iter().map(|&dim| u128::from(dim)).product();
    let components = u128::from(tensor.dtype().components_per_element());
    Some((elements * bits * components).div_ceil(8))
}

fn report(document: &ModelDocument<'_>) {
    println!("ir_version={}", document.ir_version());
    for (domain, version) in document.opsets() {
        let domain = if domain.is_empty() { "ai.onnx" } else { domain };
        println!("opset domain={} version={version}", safe(domain));
    }
    println!("local_functions={}", document.functions().len());
    for function in document.functions() {
        let ops: BTreeSet<String> = function.nodes().iter().map(operator_key).collect();
        println!(
            "function name={} domain={} nodes={} ops={}",
            safe(function.name().unwrap_or("<unnamed>")),
            safe(function.domain().unwrap_or("")),
            function.nodes().len(),
            ops.into_iter().collect::<Vec<_>>().join(",")
        );
    }
    for pending in document.pending() {
        println!("model_pending feature={}", pending.feature());
    }

    let graph = document.graph();
    let initializer_names: BTreeSet<&str> = graph
        .initializers()
        .iter()
        .filter_map(TensorDocument::name)
        .collect();
    for input in graph.inputs() {
        let (shape, dynamic) = dims(input);
        let role = if initializer_names.contains(input.name()) {
            "initializer-input"
        } else {
            "input"
        };
        println!(
            "{role} name={} type={shape} dynamic={dynamic}",
            safe(input.name())
        );
    }
    for output in graph.outputs() {
        let (shape, dynamic) = dims(output);
        println!(
            "output name={} type={shape} dynamic={dynamic}",
            safe(output.name())
        );
    }
    println!("value_info={}", graph.value_info().len());

    let mut by_dtype: BTreeMap<&str, (u64, u128)> = BTreeMap::new();
    let mut external = 0u64;
    let mut external_unresolved = 0u64;
    let mut locations = BTreeSet::new();
    let mut typed = 0u64;
    for tensor in graph.initializers() {
        let entry = by_dtype.entry(tensor.dtype().name()).or_default();
        entry.0 += 1;
        entry.1 += logical_bytes(tensor).unwrap_or(0);
        match tensor.payload() {
            Payload::External { location, .. } => {
                external += 1;
                locations.insert(safe(location));
            }
            Payload::ExternalUnresolved { location, .. } => {
                external_unresolved += 1;
                locations.insert(safe(location));
            }
            Payload::Typed { .. } => typed += 1,
            Payload::Raw(_) => {}
        }
    }
    let total: u128 = by_dtype.values().map(|(_, bytes)| bytes).sum();
    println!(
        "initializers count={} bytes={total} typed_payloads={typed} sparse={}",
        graph.initializers().len(),
        graph.sparse_initializers().len()
    );
    for (dtype, (count, bytes)) in &by_dtype {
        println!("initializer_dtype {dtype} count={count} bytes={bytes}");
    }
    println!(
        "external_data resolved={external} unresolved={external_unresolved} locations={}",
        locations.into_iter().collect::<Vec<_>>().join(",")
    );

    let mut census = Census::default();
    census.graph(graph, 0, "main");
    let nodes: u64 = census.operators.values().sum();
    println!("nodes={nodes} distinct_ops={}", census.operators.len());
    for (key, count) in &census.operators {
        println!("op {key} count={count}");
    }
    println!("subgraphs={}", census.subgraphs);
    for (key, count) in &census.subgraph_operators {
        println!("subgraph_op {key} count={count}");
    }
    for line in &census.control_flow {
        println!("control_flow {line}");
    }
    for (class, (count, bytes)) in &census.constant_tensors {
        println!("constant_value {class} count={count} bytes={bytes}");
    }
    for (feature, count) in &census.pending {
        println!("pending feature={feature} count={count}");
    }
    for (key, signatures) in &census.signatures {
        for (signature, count) in signatures {
            let signature = if signature.is_empty() {
                "<none>"
            } else {
                signature
            };
            println!("attrs {key} count={count} {signature}");
        }
    }
}

/// What the read charged, against the default limits, so a refusal's margin is visible.
fn usage(budget: &ModelBudget) {
    let graph = OnnxGraphLimits::default();
    println!(
        "usage nodes={} attributes={} graphs={} retained_objects={} semantic_work={} (default limit {})",
        budget.usage.nodes,
        budget.usage.attributes,
        budget.usage.graphs,
        budget.usage.retained_objects,
        budget.usage.semantic_work,
        graph.semantic_work
    );
}

fn census(path: &str, relaxed: bool) -> io::Result<()> {
    let bytes = std::fs::read(path)?;
    println!("== file={}", safe(path));
    println!(
        "bytes={} sha256={}",
        bytes.len(),
        hex(&sha2::Sha256::digest(&bytes))
    );
    let mut budget = default_budget()?;
    match read_model(&bytes, "model.onnx", &[], &mut budget) {
        Ok(document) => {
            println!("read default=Ok");
            usage(&budget);
            report(&document);
        }
        Err(error) => {
            println!("read default=Err({error:?})");
            if relaxed {
                let mut budget = relaxed_budget()?;
                match read_model(&bytes, "model.onnx", &[], &mut budget) {
                    Ok(document) => {
                        println!("read relaxed=Ok");
                        usage(&budget);
                        report(&document);
                    }
                    Err(error) => println!("read relaxed=Err({error:?})"),
                }
            }
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let relaxed = arguments.iter().any(|argument| argument == "--relaxed");
    let paths: Vec<&String> = arguments
        .iter()
        .filter(|argument| !argument.starts_with("--"))
        .collect();
    if paths.is_empty() {
        return Err(io::Error::other(
            "usage: onnx-census [--relaxed] <model.onnx>...",
        ));
    }
    for path in paths {
        census(path, relaxed)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(number: u32, wire: u32) -> Vec<u8> {
        encode_varint(u64::from(number << 3 | wire))
    }
    fn encode_varint(mut value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let byte = (value & 127) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                return out;
            }
            out.push(byte | 128);
        }
    }
    fn bytes_field(number: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = key(number, 2);
        out.extend(encode_varint(payload.len() as u64));
        out.extend_from_slice(payload);
        out
    }
    fn varint_field(number: u32, value: u64) -> Vec<u8> {
        let mut out = key(number, 0);
        out.extend(encode_varint(value));
        out
    }
    fn tensor_value(name: &str) -> Vec<u8> {
        // ValueInfoProto { name, type { tensor_type { elem_type FLOAT, shape [1, 'n'] } } }
        let dim_fixed = bytes_field(1, &varint_field(1, 1));
        let dim_symbol = bytes_field(1, &bytes_field(2, b"n"));
        let shape = [dim_fixed, dim_symbol].concat();
        let tensor_type = [varint_field(1, 1), bytes_field(2, &shape)].concat();
        let type_proto = bytes_field(1, &tensor_type);
        [bytes_field(1, name.as_bytes()), bytes_field(2, &type_proto)].concat()
    }

    /// One Conv node with a scalar, a packed and an unpacked integer list, read through the reader.
    fn model() -> Vec<u8> {
        let group = [
            bytes_field(1, b"group"),
            varint_field(20, 2),
            varint_field(3, 2),
        ]
        .concat();
        let packed: Vec<u8> = [1u64, 1, 1, 1]
            .iter()
            .flat_map(|&value| encode_varint(value))
            .collect();
        let pads = [
            bytes_field(1, b"pads"),
            varint_field(20, 7),
            bytes_field(8, &packed),
        ]
        .concat();
        let strides = [
            bytes_field(1, b"strides"),
            varint_field(20, 7),
            varint_field(8, 2),
            varint_field(8, 2),
        ]
        .concat();
        let node = [
            bytes_field(1, b"x"),
            bytes_field(1, b"w"),
            bytes_field(2, b"y"),
            bytes_field(4, b"Conv"),
            bytes_field(5, &group),
            bytes_field(5, &pads),
            bytes_field(5, &strides),
        ]
        .concat();
        let graph = [
            bytes_field(1, &node),
            bytes_field(2, b"g"),
            bytes_field(11, &tensor_value("x")),
            bytes_field(11, &tensor_value("w")),
            bytes_field(12, &tensor_value("y")),
        ]
        .concat();
        let opset = [bytes_field(1, b""), varint_field(2, 17)].concat();
        [
            varint_field(1, 8),
            bytes_field(8, &opset),
            bytes_field(7, &graph),
        ]
        .concat()
    }

    #[test]
    fn integer_lists_decode_packed_and_unpacked_alike() {
        let bytes = model();
        let mut budget = default_budget().unwrap();
        let document = read_model(&bytes, "model.onnx", &[], &mut budget).unwrap();
        let node = &document.graph().nodes()[0];
        let mut rendered: Vec<String> = node.attributes().iter().map(render_attribute).collect();
        rendered.sort();
        assert_eq!(rendered, ["group=2", "pads=[1,1,1,1]", "strides=[2,2]"]);
        assert_eq!(operator_key(node), "ai.onnx::Conv");
    }

    #[test]
    fn a_symbolic_dimension_marks_the_input_dynamic() {
        let bytes = model();
        let mut budget = default_budget().unwrap();
        let document = read_model(&bytes, "model.onnx", &[], &mut budget).unwrap();
        assert_eq!(
            dims(&document.graph().inputs()[0]),
            (String::from("FLOAT[1,'n']"), true)
        );
    }

    #[test]
    fn a_census_counts_each_operator_and_signature() {
        let bytes = model();
        let mut budget = default_budget().unwrap();
        let document = read_model(&bytes, "model.onnx", &[], &mut budget).unwrap();
        let mut census = Census::default();
        census.graph(document.graph(), 0, "main");
        assert_eq!(census.operators.get("ai.onnx::Conv"), Some(&1));
        assert_eq!(census.signatures["ai.onnx::Conv"].len(), 1);
        assert!(census.control_flow.is_empty());
    }

    #[test]
    fn a_control_byte_in_a_name_cannot_start_a_new_line() {
        assert_eq!(safe("a\nb c"), "a\\u{a}b\\u{20}c");
    }
}
