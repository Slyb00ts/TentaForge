// =============================================================================
// File: pick_graph.rs
// Description: Appends the device pick to a recognizer ONNX model: an ArgMax and a ReduceMax over the last axis of its output, declared as its outputs in place of it.
// Example: let patched = with_device_pick(&onnx, "fetch_name_0")?;
// =============================================================================

//! **The recognizer's CTC pick as part of its graph** (TF-P02-104; the contract is `decisions/ADR-0045-amendment-2026-11-04-argmax-reducemax.md`).
//! The model's output is a softmax `[batch, steps, classes]`; the CTC decoder needs, for each step, the index and value of the largest class.
//! [`with_device_pick`] edits the model's protobuf: two nodes are appended, `ArgMax` (`axis` -1) to `ctc_pick_ids` and `ReduceMax` (`axes` [-1])
//! to `ctc_pick_values`, and those two become the graph's outputs in place of the softmax, whose shape they copy with the last extent 1. Nothing
//! else changes: the weights, the nodes and the opset are the file's, which must be one the nodes are valid in ([`PICK_OPSETS`]). The file's identity changes with the bytes, and so does everything
//! derived from it.

use crate::ctc::{PICK_IDS_PORT, PICK_VALUES_PORT};
use crate::refusal::TensorProcessorRefusal;

const MODEL_GRAPH: u64 = 7;
const MODEL_OPSET_IMPORT: u64 = 8;
const GRAPH_NODE: u64 = 1;
const GRAPH_OUTPUT: u64 = 12;
const PICK_VALUES_ELEMENT: u64 = 1;
const PICK_IDS_ELEMENT: u64 = 7;

/// **The operator sets of the model's default domain the pick can be appended in.** `ArgMax` takes a negative `axis` from opset 11 and
/// `ReduceMax` takes its `axes` as an attribute up to opset 17 (from 18 it is an input, which the appended node does not state). The `tenta-ir`
/// registry resolves both operators at 11 to 17 (`since` 11, aliases 12 and 13, 14 to 17 the 13 text); the pick is appended at 11 to 13, the range the
/// recognizer is tested at, and a model outside it is refused here, by name, and not built into a graph the registry reads differently.
pub const PICK_OPSETS: core::ops::RangeInclusive<u64> = 11..=13;

/// The version of the model's default-domain (`""` or `ai.onnx`) operator set import: `None` for none, for more than one (the model says two
/// things), and for an import that does not parse.
fn default_opset(model: &[Field<'_>]) -> Option<u64> {
    let mut found = None;
    for import in model
        .iter()
        .filter(|f| f.number == MODEL_OPSET_IMPORT && f.wire == 2)
    {
        let parts = fields(import.bytes)?;
        let domain = parts.iter().find(|f| f.number == 1 && f.wire == 2);
        if domain.is_some_and(|d| !d.bytes.is_empty() && d.bytes != b"ai.onnx") {
            continue;
        }
        let version = parts.iter().find(|f| f.number == 2 && f.wire == 0)?;
        let mut at = 0;
        read_varint(version.whole, &mut at)?;
        let version = read_varint(version.whole, &mut at)?;
        if found.replace(version).is_some() {
            return None;
        }
    }
    found
}

fn varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn read_varint(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let mut value = 0_u64;
    for shift in (0..70).step_by(7) {
        let byte = *bytes.get(*at)?;
        *at += 1;
        let part = u64::from(byte & 0x7f);
        if shift == 63 && part > 1 {
            return None;
        }
        value |= part.checked_shl(shift)?;
        if byte < 0x80 {
            return Some(value);
        }
    }
    None
}

/// One protobuf field: its number, wire type, payload (a length-delimited field's bytes) and its whole encoding.
struct Field<'a> {
    number: u64,
    wire: u64,
    bytes: &'a [u8],
    whole: &'a [u8],
}

fn fields(bytes: &[u8]) -> Option<Vec<Field<'_>>> {
    let mut at = 0;
    let mut out = Vec::new();
    while at < bytes.len() {
        let start = at;
        let key = read_varint(bytes, &mut at)?;
        let (number, wire) = (key >> 3, key & 7);
        let mut payload: &[u8] = &[];
        match wire {
            0 => {
                read_varint(bytes, &mut at)?;
            }
            1 => {
                payload = bytes.get(at..at.checked_add(8)?)?;
                at += 8;
            }
            2 => {
                let length = usize::try_from(read_varint(bytes, &mut at)?).ok()?;
                payload = bytes.get(at..at.checked_add(length)?)?;
                at += length;
            }
            5 => {
                payload = bytes.get(at..at.checked_add(4)?)?;
                at += 4;
            }
            _ => return None,
        }
        out.push(Field {
            number,
            wire,
            bytes: payload,
            whole: bytes.get(start..at)?,
        });
    }
    Some(out)
}

fn length_delimited(number: u64, payload: &[u8], out: &mut Vec<u8>) {
    varint(number << 3 | 2, out);
    varint(payload.len() as u64, out);
    out.extend_from_slice(payload);
}

fn varint_field(number: u64, value: u64, out: &mut Vec<u8>) {
    varint(number << 3, out);
    varint(value, out);
}

fn attribute(name: &str, value: u64, ints: bool) -> Vec<u8> {
    let mut out = Vec::new();
    length_delimited(1, name.as_bytes(), &mut out);
    // AttributeProto: i (3) with type INT (2), or ints (8) with type INTS (7)
    varint_field(if ints { 8 } else { 3 }, value, &mut out);
    varint_field(20, if ints { 7 } else { 2 }, &mut out);
    out
}

fn node(op: &str, input: &str, output: &str, attribute: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    length_delimited(1, input.as_bytes(), &mut out);
    length_delimited(2, output.as_bytes(), &mut out);
    length_delimited(3, output.as_bytes(), &mut out);
    length_delimited(4, op.as_bytes(), &mut out);
    length_delimited(5, attribute, &mut out);
    out
}

/// The `ValueInfoProto` named `name` of element type `element` whose shape is `dims` (each a `DimensionProto`'s bytes) with the last one
/// replaced by the extent 1.
fn value_info(name: &str, element: u64, dims: &[&[u8]]) -> Vec<u8> {
    let mut shape = Vec::new();
    for dim in dims.iter().take(dims.len().saturating_sub(1)) {
        length_delimited(1, dim, &mut shape);
    }
    let mut one = Vec::new();
    varint_field(1, 1, &mut one);
    length_delimited(1, &one, &mut shape);
    let mut tensor = Vec::new();
    varint_field(1, element, &mut tensor);
    length_delimited(2, &shape, &mut tensor);
    let mut type_proto = Vec::new();
    length_delimited(1, &tensor, &mut type_proto);
    let mut out = Vec::new();
    length_delimited(1, name.as_bytes(), &mut out);
    length_delimited(2, &type_proto, &mut out);
    out
}

/// The dimensions of a `ValueInfoProto`'s tensor shape, each as its `DimensionProto` bytes.
fn dimensions(value_info: &[u8]) -> Option<Vec<&[u8]>> {
    let type_proto = fields(value_info)?
        .into_iter()
        .find(|f| f.number == 2 && f.wire == 2)?;
    let tensor = fields(type_proto.bytes)?
        .into_iter()
        .find(|f| f.number == 1 && f.wire == 2)?;
    let shape = fields(tensor.bytes)?
        .into_iter()
        .find(|f| f.number == 2 && f.wire == 2)?;
    Some(
        fields(shape.bytes)?
            .into_iter()
            .filter(|f| f.number == 1 && f.wire == 2)
            .map(|f| f.bytes)
            .collect(),
    )
}

/// **The model with its output `output` replaced by `ctc_pick_ids` and `ctc_pick_values`.**
///
/// # Errors
/// `PickGraph` for bytes that are not an ONNX model with one graph, a graph whose outputs do not include `output` (with a tensor shape of at
/// least one dimension), or one that already has an output of a pick's name; `PickGraphOpset` for a model whose default operator set is not
/// one of [`PICK_OPSETS`] (or states none), checked before the graph is read.
pub fn with_device_pick(onnx: &[u8], output: &str) -> Result<Vec<u8>, TensorProcessorRefusal> {
    let refusal = TensorProcessorRefusal::PickGraph;
    let model = fields(onnx).ok_or(refusal)?;
    if !default_opset(&model).is_some_and(|opset| PICK_OPSETS.contains(&opset)) {
        return Err(TensorProcessorRefusal::PickGraphOpset);
    }
    let graph = model
        .iter()
        .find(|f| f.number == MODEL_GRAPH && f.wire == 2)
        .ok_or(refusal)?;
    let mut rebuilt = Vec::with_capacity(graph.bytes.len() + 512);
    let mut shape: Option<Vec<&[u8]>> = None;
    for field in fields(graph.bytes).ok_or(refusal)? {
        if field.number == GRAPH_OUTPUT && field.wire == 2 {
            let name = fields(field.bytes)
                .ok_or(refusal)?
                .into_iter()
                .find(|f| f.number == 1 && f.wire == 2)
                .map(|f| f.bytes)
                .ok_or(refusal)?;
            if name == output.as_bytes() {
                if shape.is_some() {
                    return Err(refusal);
                }
                shape = Some(dimensions(field.bytes).ok_or(refusal)?);
                continue;
            }
            if name == PICK_IDS_PORT.as_bytes() || name == PICK_VALUES_PORT.as_bytes() {
                return Err(refusal);
            }
        }
        rebuilt.extend_from_slice(field.whole);
    }
    let dims = shape.filter(|d| !d.is_empty()).ok_or(refusal)?;
    length_delimited(
        GRAPH_NODE,
        &node(
            "ArgMax",
            output,
            PICK_IDS_PORT,
            &attribute("axis", u64::MAX, false),
        ),
        &mut rebuilt,
    );
    length_delimited(
        GRAPH_NODE,
        &node(
            "ReduceMax",
            output,
            PICK_VALUES_PORT,
            &attribute("axes", u64::MAX, true),
        ),
        &mut rebuilt,
    );
    length_delimited(
        GRAPH_OUTPUT,
        &value_info(PICK_IDS_PORT, PICK_IDS_ELEMENT, &dims),
        &mut rebuilt,
    );
    length_delimited(
        GRAPH_OUTPUT,
        &value_info(PICK_VALUES_PORT, PICK_VALUES_ELEMENT, &dims),
        &mut rebuilt,
    );
    let mut out = Vec::with_capacity(onnx.len() + 512);
    for field in &model {
        if std::ptr::eq(field, graph) {
            length_delimited(MODEL_GRAPH, &rebuilt, &mut out);
        } else {
            out.extend_from_slice(field.whole);
        }
    }
    Ok(out)
}
