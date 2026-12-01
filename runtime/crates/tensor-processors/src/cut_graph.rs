// =============================================================================
// File: cut_graph.rs
// Description: Cuts a model's graph to the nodes between one named value and named values: that value becomes the input port, those the outputs.
// Example: let cut = with_cut(&onnx, &MOVENET_CUT)?;
// =============================================================================

//! **A profile's cut of a model's graph** (TF-P02-104; the contract is `decisions/ADR-0045-amendment-2026-12-01-graph-cut.md`). Some
//! exports carry their own input stage and their own decode as nodes: integer casts, an `ArgMax` over a flattened map, gathers by computed
//! indices. Those are a profile's stages here, computed on the host by one definition for every backend, so the device is handed the part
//! between them. [`with_cut`] edits the model's protobuf: the value [`GraphCut::input`] names becomes the graph's one input port, the values
//! [`GraphCut::outputs`] names become its outputs in that order, each a `float` tensor of the dimensions the cut states, and only the nodes
//! those outputs are computed from, up to the input, are kept, in the file's order, with the weights they read. No node is added or
//! changed, so the operator sets are the file's. The file's identity changes with the bytes, and so does everything derived from it.

use crate::onnx_edit::{
    GRAPH_NODE, MODEL_GRAPH, ModelField, fields, length_delimited, varint_field,
};
use crate::profile::PortSpec;
use crate::refusal::TensorProcessorRefusal;

const GRAPH_INITIALIZER: u64 = 5;
const GRAPH_INPUT: u64 = 11;
const GRAPH_OUTPUT: u64 = 12;
const GRAPH_VALUE_INFO: u64 = 13;
/// `TensorProto.DataType` of every port the cut declares (float).
const PORT_ELEMENT: u64 = 1;

/// **A cut of a model's graph**: the files it is made in, the value that becomes the input port and the values that become the outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphCut {
    /// The SHA-256 of every model file this cut is checked for: only a listed file is cut.
    pub sources: &'static [[u8; 32]],
    /// The value the kept nodes read in place of the model's own input stage, and its dimensions.
    pub input: PortSpec,
    /// The values the kept nodes end in, in port order, and their dimensions.
    pub outputs: &'static [PortSpec],
}

/// The payload of the first length-delimited field `number` of `message`.
fn part(message: &[u8], number: u64) -> Option<&[u8]> {
    fields(message)?
        .into_iter()
        .find(|f| f.number == number && f.wire == 2)
        .map(|f| f.bytes)
}

/// The names a node reads (field 1) or writes (field 2).
fn names(node: &[u8], number: u64) -> Option<Vec<&[u8]>> {
    Some(
        fields(node)?
            .into_iter()
            .filter(|f| f.number == number && f.wire == 2)
            .map(|f| f.bytes)
            .collect(),
    )
}

/// A `ValueInfoProto`: a `float` tensor named `port.name` of `port.dims`.
fn value_info(port: &PortSpec) -> Vec<u8> {
    let mut shape = Vec::new();
    for extent in port.dims {
        let mut dim = Vec::new();
        varint_field(1, *extent, &mut dim);
        length_delimited(1, &dim, &mut shape);
    }
    let mut tensor = Vec::new();
    varint_field(1, PORT_ELEMENT, &mut tensor);
    length_delimited(2, &shape, &mut tensor);
    let mut type_proto = Vec::new();
    length_delimited(1, &tensor, &mut type_proto);
    let mut info = Vec::new();
    length_delimited(1, port.name.as_bytes(), &mut info);
    length_delimited(2, &type_proto, &mut info);
    info
}

/// **The model cut to the nodes between `cut.input` and `cut.outputs`.**
///
/// # Errors
/// `CutGraph` for bytes that are not an ONNX model with one graph, a cut that names no output, a named value no node writes, an output
/// that is not computed from the input value, and a kept node that reads one of the model's own input ports (the cut does not part the
/// outputs from the model's input stage).
pub fn with_cut(onnx: &[u8], cut: &GraphCut) -> Result<Vec<u8>, TensorProcessorRefusal> {
    let refusal = TensorProcessorRefusal::CutGraph;
    let model = fields(onnx).ok_or(refusal)?;
    let graph = model
        .iter()
        .find(|f| f.number == MODEL_GRAPH && f.wire == 2)
        .ok_or(refusal)?;
    let parts = fields(graph.bytes).ok_or(refusal)?;
    if cut.outputs.is_empty() {
        return Err(refusal);
    }
    let nodes: Vec<&ModelField<'_>> = parts
        .iter()
        .filter(|f| f.number == GRAPH_NODE && f.wire == 2)
        .collect();
    let mut reads = Vec::with_capacity(nodes.len());
    let mut writes = Vec::with_capacity(nodes.len());
    for node in &nodes {
        reads.push(names(node.bytes, 1).ok_or(refusal)?);
        writes.push(names(node.bytes, 2).ok_or(refusal)?);
    }
    let writer = |name: &[u8]| writes.iter().position(|outputs| outputs.contains(&name));
    let weights: Vec<&[u8]> = parts
        .iter()
        .filter(|f| f.number == GRAPH_INITIALIZER && f.wire == 2)
        .filter_map(|f| part(f.bytes, 8))
        .collect();
    let input = cut.input.name.as_bytes();
    if writer(input).is_none() {
        return Err(refusal);
    }
    // Back from the outputs: every node an output is computed from, up to the input value.
    let mut kept = vec![false; nodes.len()];
    let mut read: Vec<&[u8]> = Vec::new();
    let mut pending: Vec<&[u8]> = Vec::new();
    for output in cut.outputs {
        let name = output.name.as_bytes();
        if name == input || writer(name).is_none() {
            return Err(refusal);
        }
        // each output's own walk says whether it is computed from the input; a node kept by an earlier output is walked again
        let mut seen = vec![false; nodes.len()];
        let mut reaches_input = false;
        pending.push(name);
        while let Some(name) = pending.pop() {
            if name == input {
                reaches_input = true;
                continue;
            }
            // an omitted optional input is the empty name
            if name.is_empty() {
                continue;
            }
            let Some(node) = writer(name) else {
                if !weights.contains(&name) {
                    // one of the model's own input ports, or a value nothing writes
                    return Err(refusal);
                }
                if !read.contains(&name) {
                    read.push(name);
                }
                continue;
            };
            if let (Some(seen), Some(kept), Some(reads)) =
                (seen.get_mut(node), kept.get_mut(node), reads.get(node))
                && !*seen
            {
                *seen = true;
                *kept = true;
                pending.extend(reads.iter().copied());
            }
        }
        if !reaches_input {
            return Err(refusal);
        }
    }
    let ports = |name: &[u8]| {
        name == input
            || cut
                .outputs
                .iter()
                .any(|output| output.name.as_bytes() == name)
    };
    let mut rebuilt = Vec::with_capacity(graph.bytes.len());
    let mut node_kept = kept.iter().copied();
    for field in &parts {
        let keep = match (field.number, field.wire) {
            (GRAPH_NODE, 2) => node_kept.next().unwrap_or(false),
            (GRAPH_INITIALIZER, 2) => part(field.bytes, 8).is_some_and(|name| read.contains(&name)),
            // an exporter of an early IR version lists its weights among the inputs: a kept weight stays listed
            (GRAPH_INPUT, 2) => part(field.bytes, 1).is_some_and(|name| read.contains(&name)),
            (GRAPH_OUTPUT, 2) => false,
            // a declared value stays where a kept node writes it and the cut does not declare it itself
            (GRAPH_VALUE_INFO, 2) => part(field.bytes, 1).is_some_and(|name| {
                !ports(name)
                    && writer(name).is_some_and(|node| kept.get(node).copied().unwrap_or(false))
            }),
            _ => true,
        };
        if keep {
            rebuilt.extend_from_slice(field.whole);
        }
    }
    length_delimited(GRAPH_INPUT, &value_info(&cut.input), &mut rebuilt);
    for output in cut.outputs {
        length_delimited(GRAPH_OUTPUT, &value_info(output), &mut rebuilt);
    }
    let mut out = Vec::with_capacity(onnx.len());
    for field in &model {
        if std::ptr::eq(field, graph) {
            length_delimited(MODEL_GRAPH, &rebuilt, &mut out);
        } else {
            out.extend_from_slice(field.whole);
        }
    }
    Ok(out)
}
