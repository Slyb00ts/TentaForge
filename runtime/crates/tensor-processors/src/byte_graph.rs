// =============================================================================
// File: byte_graph.rs
// Description: Gives an image model a byte input: its one input port becomes uint8 and the profile's normalisation becomes the graph's first four nodes.
// Example: let patched = with_byte_input(&onnx, &profile.normalise)?;
// =============================================================================

//! **The profile's normalisation as part of the model's graph** (TF-P02-104; the contract is
//! `decisions/ADR-0045-amendment-2026-11-30-byte-input.md`). An image is bytes until the profile's `normalise` stage, which makes every byte a
//! binary32 value: four times the bytes a device then has to be handed. [`with_byte_input`] edits the model's protobuf so that the device is handed
//! the bytes: the graph's one input port becomes `uint8` under the name [`BYTE_INPUT_PORT`], with the shape it had, and four nodes are put before
//! the model's own, `Cast` (to `float`), `Div` by the divisor, `Sub` of the mean a channel and `Div` by the standard deviation a channel, the
//! last one's result under the name the model's input had. That is the stage's own definition, `((p / divisor) − mean[c]) / std[c]` in binary32,
//! operation for operation, so the model's nodes read the values they read before. Nothing else changes: the weights, the nodes and the opset are
//! the file's, which must be one the four nodes are valid in ([`BYTE_INPUT_OPSETS`]). The file's identity changes with the bytes, and so does
//! everything derived from it.

use crate::normalise::NormaliseSpec;
use crate::onnx_edit::{
    GRAPH_NODE, MODEL_GRAPH, ModelField, default_opset, fields, length_delimited, varint,
    varint_field, varint_of,
};
use crate::refusal::TensorProcessorRefusal;

const GRAPH_INITIALIZER: u64 = 5;
const GRAPH_INPUT: u64 = 11;
const GRAPH_OUTPUT: u64 = 12;
const GRAPH_VALUE_INFO: u64 = 13;
/// `TensorProto.DataType` of the input the model's own nodes read (float) and of the port the edit writes (uint8).
const STAGE_ELEMENT: u64 = 1;
const BYTE_ELEMENT: u64 = 2;

/// The name of the byte input port.
pub const BYTE_INPUT_PORT: &str = "tenta_image_bytes";
const VALUES: &str = "tenta_image_values";
const SCALED: &str = "tenta_image_scaled";
const CENTRED: &str = "tenta_image_centred";
const DIVISOR: &str = "tenta_image_divisor";
const MEAN: &str = "tenta_image_mean";
const STD: &str = "tenta_image_std";
/// Every name the edit adds: a model that already has one of them is refused.
const NAMES: [&str; 7] = [BYTE_INPUT_PORT, VALUES, SCALED, CENTRED, DIVISOR, MEAN, STD];

/// **The operator sets of the model's default domain the byte input can be given in.** `Cast` takes its target as the integer attribute `to`
/// and `Div` and `Sub` broadcast their operands in every one of them; the `tenta-ir` registry resolves the three at each. The range is the one
/// the served detectors are tested at (11, 17 and 19), and a model outside it is refused here, by name.
pub const BYTE_INPUT_OPSETS: core::ops::RangeInclusive<u64> = 11..=19;

/// The payload of the first length-delimited field `number` of `message`.
fn part(message: &[u8], number: u64) -> Option<&[u8]> {
    fields(message)?
        .into_iter()
        .find(|f| f.number == number && f.wire == 2)
        .map(|f| f.bytes)
}

/// The `TensorShapeProto` bytes of a `ValueInfoProto` that is a `float` tensor of four dimensions whose second is the extent 3.
fn image_shape(value_info: &[u8]) -> Option<&[u8]> {
    let tensor = part(part(value_info, 2)?, 1)?;
    let parts = fields(tensor)?;
    let element = parts.iter().find(|f| f.number == 1 && f.wire == 0)?;
    if varint_of(element)? != STAGE_ELEMENT {
        return None;
    }
    let shape = parts.iter().find(|f| f.number == 2 && f.wire == 2)?.bytes;
    let dims: Vec<ModelField<'_>> = fields(shape)?
        .into_iter()
        .filter(|f| f.number == 1 && f.wire == 2)
        .collect();
    let channels = fields(dims.get(1)?.bytes)?;
    let extent = channels.iter().find(|f| f.number == 1 && f.wire == 0)?;
    (dims.len() == 4 && varint_of(extent)? == 3).then_some(shape)
}

/// A `NodeProto`: `op` over `inputs` giving `output` (also its name), with one `attribute` or none.
fn node(op: &str, inputs: &[&[u8]], output: &[u8], attribute: Option<&[u8]>) -> Vec<u8> {
    let mut out = Vec::new();
    for input in inputs {
        length_delimited(1, input, &mut out);
    }
    length_delimited(2, output, &mut out);
    length_delimited(3, output, &mut out);
    length_delimited(4, op.as_bytes(), &mut out);
    if let Some(attribute) = attribute {
        length_delimited(5, attribute, &mut out);
    }
    out
}

/// A `float` `TensorProto` named `name` of shape `[1, values.len(), 1, 1]`, its values as raw little-endian bytes.
fn weight(name: &str, values: &[f32]) -> Vec<u8> {
    let mut dims = Vec::new();
    for extent in [1, values.len() as u64, 1, 1] {
        varint(extent, &mut dims);
    }
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut out = Vec::new();
    length_delimited(1, &dims, &mut out);
    varint_field(2, STAGE_ELEMENT, &mut out);
    length_delimited(8, name.as_bytes(), &mut out);
    length_delimited(9, &raw, &mut out);
    out
}

/// Whether `graph` already holds one of the edit's names: as a node's input or output, a weight, or a declared value.
fn names_taken(graph: &[ModelField<'_>]) -> Option<bool> {
    let taken = |name: &[u8]| NAMES.iter().any(|own| own.as_bytes() == name);
    for field in graph.iter().filter(|f| f.wire == 2) {
        let found = match field.number {
            GRAPH_NODE => fields(field.bytes)?
                .iter()
                .any(|f| f.wire == 2 && (f.number == 1 || f.number == 2) && taken(f.bytes)),
            GRAPH_INITIALIZER => part(field.bytes, 8).is_some_and(taken),
            GRAPH_INPUT | GRAPH_OUTPUT | GRAPH_VALUE_INFO => {
                part(field.bytes, 1).is_some_and(taken)
            }
            _ => false,
        };
        if found {
            return Some(true);
        }
    }
    Some(false)
}

/// **The model with its image input handed as bytes and `normalise` as its first four nodes.**
///
/// The byte port keeps the shape the model's input had: `[N, 3, H, W]`, planes in the profile's channel order.
///
/// # Errors
/// `ByteGraphOpset` for a model whose default operator set is not one of [`BYTE_INPUT_OPSETS`] (or states none), checked before the graph is
/// read; `ByteGraph` for bytes that are not an ONNX model with one graph, a graph that does not have exactly one input that is not a weight, an
/// input that is not a `float` tensor of four dimensions with three channels, or a graph that already holds one of the edit's names.
pub fn with_byte_input(
    onnx: &[u8],
    normalise: &NormaliseSpec,
) -> Result<Vec<u8>, TensorProcessorRefusal> {
    let refusal = TensorProcessorRefusal::ByteGraph;
    let model = fields(onnx).ok_or(refusal)?;
    if !default_opset(&model).is_some_and(|opset| BYTE_INPUT_OPSETS.contains(&opset)) {
        return Err(TensorProcessorRefusal::ByteGraphOpset);
    }
    let graph = model
        .iter()
        .find(|f| f.number == MODEL_GRAPH && f.wire == 2)
        .ok_or(refusal)?;
    let parts = fields(graph.bytes).ok_or(refusal)?;
    if names_taken(&parts).ok_or(refusal)? {
        return Err(refusal);
    }
    // An exporter of an early IR version lists its weights among the inputs: those are no ports.
    let weights: Vec<&[u8]> = parts
        .iter()
        .filter(|f| f.number == GRAPH_INITIALIZER && f.wire == 2)
        .filter_map(|f| part(f.bytes, 8))
        .collect();
    let mut port = None;
    for field in parts
        .iter()
        .filter(|f| f.number == GRAPH_INPUT && f.wire == 2)
    {
        let name = part(field.bytes, 1).ok_or(refusal)?;
        if !weights.contains(&name) && port.replace((field, name)).is_some() {
            return Err(refusal);
        }
    }
    let (port, name) = port.ok_or(refusal)?;
    let shape = image_shape(port.bytes).ok_or(refusal)?;

    let mut rebuilt = Vec::with_capacity(graph.bytes.len() + 1024);
    let mut to = Vec::new();
    length_delimited(1, b"to", &mut to);
    varint_field(3, STAGE_ELEMENT, &mut to);
    varint_field(20, 2, &mut to);
    let nodes = [
        node(
            "Cast",
            &[BYTE_INPUT_PORT.as_bytes()],
            VALUES.as_bytes(),
            Some(&to),
        ),
        node(
            "Div",
            &[VALUES.as_bytes(), DIVISOR.as_bytes()],
            SCALED.as_bytes(),
            None,
        ),
        node(
            "Sub",
            &[SCALED.as_bytes(), MEAN.as_bytes()],
            CENTRED.as_bytes(),
            None,
        ),
        node("Div", &[CENTRED.as_bytes(), STD.as_bytes()], name, None),
    ];
    for node in &nodes {
        length_delimited(GRAPH_NODE, node, &mut rebuilt);
    }
    for field in &parts {
        if std::ptr::eq(field, port) {
            let mut tensor = Vec::new();
            varint_field(1, BYTE_ELEMENT, &mut tensor);
            length_delimited(2, shape, &mut tensor);
            let mut type_proto = Vec::new();
            length_delimited(1, &tensor, &mut type_proto);
            let mut info = Vec::new();
            length_delimited(1, BYTE_INPUT_PORT.as_bytes(), &mut info);
            length_delimited(2, &type_proto, &mut info);
            length_delimited(GRAPH_INPUT, &info, &mut rebuilt);
        } else {
            rebuilt.extend_from_slice(field.whole);
        }
    }
    for (name, values) in [
        (DIVISOR, &[normalise.divisor][..]),
        (MEAN, &normalise.mean[..]),
        (STD, &normalise.std[..]),
    ] {
        length_delimited(GRAPH_INITIALIZER, &weight(name, values), &mut rebuilt);
    }
    let mut out = Vec::with_capacity(onnx.len() + 1024);
    for field in &model {
        if std::ptr::eq(field, graph) {
            length_delimited(MODEL_GRAPH, &rebuilt, &mut out);
        } else {
            out.extend_from_slice(field.whole);
        }
    }
    Ok(out)
}
