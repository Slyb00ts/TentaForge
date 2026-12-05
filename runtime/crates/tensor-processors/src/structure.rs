// =============================================================================
// File: structure.rs
// Description: An ONNX graph recognised by its structure (ADR-0070 extended to `onnx-graph`): the canonical text of a graph's
//              computation, blind to its weights' values, its value names and its node order, the SHA-256 of that text, and the
//              class rules a graph is recognised by.
// Example: let structure = GraphStructure::read(onnx)?; let class = recognise(&structure, rules)?;
// =============================================================================

//! **A re-trained export of a supported architecture is the same architecture.** A graph's class is a function of what it
//! computes, never of its file's bytes: [`GraphStructure::read`] writes the graph's canonical text and [`GraphStructure::digest`]
//! is its SHA-256, and [`recognise`] matches it against a [`ClassRule`]'s opset range, operators, ports and listed digests.
//!
//! **The canonical text**, one line a node, in an order fixed by the computation alone:
//! - **Values are ordinals.** The graph's inputs are `i0`, `i1`, … in port order; every node's results are numbered `%0`, `%1`, …
//!   as the nodes are written; an absent optional operand or result is `_`, and one left out at the end is the same as one named
//!   empty. No name of the file reaches the text, and a name given twice is refused.
//! - **The order** is a topological order whose ties are broken by the node's line itself (operator, attributes, operands):
//!   every node ready at once is written in the order of its line, so the file's own node order does not matter. Two ready
//!   nodes of one line read different weights of one shape; they are written in the order of their downstream signatures (a
//!   hash of what reads their results, at which operand, up to the output ports), and two that agree there too are symmetric:
//!   either order writes the same text.
//! - **A float weight is numbered** at its first written use (`#k` after its type and dimensions), so a weight two nodes share
//!   is one number and two weights of one shape are two.
//!   A value computed twice is written twice: an export that repeats a computation and one that shares it are two texts.
//! - **An initializer is written where it is read**, inline, by its element type and dimensions: `w<type>[dims]`. Its values are
//!   written only where they are structure:
//!   - at a shape-bearing operand (a `Reshape`'s shape, a `Slice`'s starts, ends, axes and steps, a `Resize`'s region, scales
//!     and sizes, an `Expand`'s shape, a `Pad`'s pads and constant, a `Tile`'s repeats, a `ConstantOfShape`'s shape), of any
//!     type, up to [`VALUE_BEARING_LIMIT`] values (a longer one is refused);
//!   - a small integer or boolean initializer (rank at most one, at most [`SMALL_INTEGER_LIMIT`] values: axes, indices, split
//!     sizes), so a quantized weight is no value of the text;
//!   - a single-element constant of any type (a `Clip`'s bounds, a `Pow`'s exponent, a decode's scale), except where an
//!     operator whose weights are trained reads it ([`TRAINED_OPERATORS`]: a `PRelu`'s slope, a `Conv`'s bias).
//!
//!   A trained weight's values never reach the text, so re-trained weights keep the digest. Raw bytes and typed fields are read
//!   to the same values, and a count that is not the dimensions' is not read.
//! - **A `Constant` node is an initializer**, and an `Identity` is dropped (its result is its operand).
//! - **Attributes** are written sorted by name, each with its own value; a tensor attribute with its values.
//! - **The ports**: each input's element type and dimensions (a named dimension is `?`, its name dropped), and each output's
//!   operand.
//! - **The opset** heads the digest (an operator's defaults are its opset's), never a line: an export read at another opset
//!   shares every line with its class's and is told its opset.
//!
//! A graph attribute (`If`, `Loop`, `Scan`) and external data read at a value-bearing operand are not read yet: such a graph is
//! refused by name.

use crate::onnx_edit::{ModelField, fields, read_varint, varint_of};
use sha2::{Digest as _, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::ops::RangeInclusive;

/// `ModelProto.graph`.
const MODEL_GRAPH: u64 = 7;
/// `GraphProto` fields.
const GRAPH_NODE: u64 = 1;
const GRAPH_INITIALIZER: u64 = 5;
const GRAPH_INPUT: u64 = 11;
const GRAPH_OUTPUT: u64 = 12;
const GRAPH_SPARSE_INITIALIZER: u64 = 15;
/// `NodeProto` fields.
const NODE_INPUT: u64 = 1;
const NODE_OUTPUT: u64 = 2;
const NODE_OP_TYPE: u64 = 4;
const NODE_ATTRIBUTE: u64 = 5;
const NODE_DOMAIN: u64 = 7;
/// `AttributeProto` fields.
const ATTRIBUTE_NAME: u64 = 1;
const ATTRIBUTE_F: u64 = 2;
const ATTRIBUTE_I: u64 = 3;
const ATTRIBUTE_S: u64 = 4;
const ATTRIBUTE_T: u64 = 5;
const ATTRIBUTE_G: u64 = 6;
const ATTRIBUTE_FLOATS: u64 = 7;
const ATTRIBUTE_INTS: u64 = 8;
const ATTRIBUTE_STRINGS: u64 = 9;
const ATTRIBUTE_TENSORS: u64 = 10;
const ATTRIBUTE_GRAPHS: u64 = 11;
/// `TensorProto` fields.
const TENSOR_DIMS: u64 = 1;
const TENSOR_DATA_TYPE: u64 = 2;
const TENSOR_FLOAT_DATA: u64 = 4;
const TENSOR_INT32_DATA: u64 = 5;
const TENSOR_INT64_DATA: u64 = 7;
const TENSOR_NAME: u64 = 8;
const TENSOR_RAW_DATA: u64 = 9;
const TENSOR_DOUBLE_DATA: u64 = 10;
const TENSOR_UINT64_DATA: u64 = 11;
const TENSOR_DATA_LOCATION: u64 = 14;
/// `ValueInfoProto` and `TypeProto` fields.
const VALUE_NAME: u64 = 1;
const VALUE_INFO_TYPE: u64 = 2;
const TYPE_TENSOR: u64 = 1;
const TENSOR_TYPE_ELEMENT: u64 = 1;
const TENSOR_TYPE_SHAPE: u64 = 2;
const SHAPE_DIM: u64 = 1;
const DIM_VALUE: u64 = 1;

/// ONNX element types.
pub(crate) const FLOAT: u64 = 1;
const UINT8: u64 = 2;
const INT8: u64 = 3;
const UINT16: u64 = 4;
const INT16: u64 = 5;
pub(crate) const INT32: u64 = 6;
pub(crate) const INT64: u64 = 7;
const BOOL: u64 = 9;
const FLOAT16: u64 = 10;
const DOUBLE: u64 = 11;
const UINT32: u64 = 12;
const UINT64: u64 = 13;
const BFLOAT16: u64 = 16;

/// **Why a graph's structure was not read**, each naming what it met.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StructureRefusal {
    /// The bytes are not a model of one graph the reader parses; the text says where.
    Malformed(String),
    /// A part of the graph the canonical text does not write yet (a graph attribute, a sparse initializer, external data read at
    /// a value-bearing operand); the text names it.
    NotRead(String),
    /// A node reads a value no input, initializer or earlier node gives, or the nodes form a cycle; the text names the node.
    Unordered(String),
    /// The read would hold more than its bound ([`GraphStructure::read_within`]): what the reader was funded for, not what the
    /// graph is.
    Bound,
}

impl std::fmt::Display for StructureRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Malformed(what) => write!(f, "the graph does not parse: {what}"),
            Self::NotRead(what) => write!(f, "the graph's structure is not read: {what}"),
            Self::Unordered(what) => write!(f, "the graph has no order: {what}"),
            Self::Bound => write!(f, "the graph's structure passes the read's bound"),
        }
    }
}

impl std::error::Error for StructureRefusal {}

/// **One input port as the canonical text writes it**: its element type and its dimensions, `None` for a named one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortShape {
    pub element: u64,
    pub dims: Vec<Option<u64>>,
}

/// **A graph's structure**: its canonical text, one line a node in the canonical order, and what the class rules read.
#[derive(Clone, Debug)]
pub struct GraphStructure {
    /// The default-domain operator set the model imports, `None` for none.
    pub opset: Option<u64>,
    /// The input ports, in port order.
    pub inputs: Vec<PortShape>,
    /// The number of output ports.
    pub outputs: usize,
    /// Every operator the nodes run (an `Identity` and a `Constant` are not nodes of the text), with its domain where it has one
    /// (`domain::op`).
    pub operators: BTreeSet<String>,
    /// The canonical lines: the ports first, then one a node, then the outputs.
    pub lines: Vec<String>,
}

/// The bytes a read charges a value it writes as text: the decoded word, a `String`'s header and its at most 21 characters and
/// separator, rounded up.
const VALUE_TEXT_BYTES: u64 = 64;

/// The bytes a read charges a name beyond its own length: it is held as a key of the read's maps, at most four copies.
const NAME_BYTES: u64 = 4 * 32;

/// **What a read may hold**, in bytes ([`GraphStructure::read_within`]): every name, value list and line is charged before it is
/// materialised (a list from its count), so a document whose text would pass the bound is refused by name before it is held.
struct Spend {
    left: std::cell::Cell<u64>,
}

impl Spend {
    fn new(bytes: u64) -> Self {
        Self {
            left: std::cell::Cell::new(bytes),
        }
    }

    /// Charges `bytes`, or refuses the read where they pass what is left.
    fn take(&self, bytes: u64) -> Result<(), StructureRefusal> {
        let left = self
            .left
            .get()
            .checked_sub(bytes)
            .ok_or(StructureRefusal::Bound)?;
        self.left.set(left);
        Ok(())
    }

    /// Charges `count` values written as text.
    fn values(&self, count: u64) -> Result<(), StructureRefusal> {
        self.take(count.saturating_mul(VALUE_TEXT_BYTES))
    }
}

/// How many values a varint field's parts hold (a packed part's count is its bytes that end a varint), counted without
/// materialising them.
fn varint_count(parts: &[ModelField<'_>], number: u64) -> u64 {
    parts
        .iter()
        .filter(|p| p.number == number)
        .map(|p| match p.wire {
            2 => p.bytes.iter().filter(|byte| **byte < 0x80).count() as u64,
            _ => 1,
        })
        .sum()
}

/// How many values a 32-bit fixed field's parts hold, counted without materialising them.
fn fixed32_count(parts: &[ModelField<'_>], number: u64) -> u64 {
    parts
        .iter()
        .filter(|p| p.number == number)
        .map(|p| match p.wire {
            2 => p.bytes.len() as u64 / 4,
            _ => 1,
        })
        .sum()
}

/// How many values a 64-bit fixed field's parts hold, counted without materialising them.
fn fixed64_count(parts: &[ModelField<'_>], number: u64) -> u64 {
    parts
        .iter()
        .filter(|p| p.number == number)
        .map(|p| match p.wire {
            2 => p.bytes.len() as u64 / 8,
            _ => 1,
        })
        .sum()
}

/// A value as a node reads it.
#[derive(Clone)]
enum Source {
    /// The `k`-th input port.
    Input(usize),
    /// An initializer (or a `Constant`'s value), its index in `tensors`.
    Tensor(usize),
    /// The `k`-th result written, set once its node is written.
    Result(usize),
    /// A node's result not written yet.
    Pending,
}

/// An initializer as read: its element type, dimensions and where its values are, read to text only where the text writes them.
struct Tensor<'a> {
    element: u64,
    dims: Vec<u64>,
    values: Values<'a>,
}

/// Where a tensor's values are.
enum Values<'a> {
    /// A `Constant`'s scalar or list attribute, as text.
    Text(String),
    /// The `TensorProto`'s own bytes.
    Proto(&'a [u8]),
    /// External data.
    External,
}

impl Tensor<'_> {
    /// The values as text, charged to `spend` before they are read: `None` where they are external, or of an element type the
    /// text does not write.
    fn values_text(&self, spend: &Spend) -> Result<Option<String>, StructureRefusal> {
        match &self.values {
            Values::Text(text) => {
                spend.take(text.len() as u64)?;
                Ok(Some(text.clone()))
            }
            Values::Proto(bytes) => {
                let Some(count) = elements(&self.dims) else {
                    return Ok(None);
                };
                spend.values(count)?;
                Ok(fields(bytes).and_then(|parts| tensor_values(&parts, self.element, count)))
            }
            Values::External => Ok(None),
        }
    }
}

/// A node as read.
struct Node {
    op: String,
    attributes: String,
    operands: Vec<String>,
    results: Vec<String>,
}

impl GraphStructure {
    /// **Reads an ONNX model's structure**, with no bound on what the read holds: a tool's read of a file it trusts. A host that
    /// reads a document it has not admitted reads it [`Self::read_within`] what it funded.
    ///
    /// # Errors
    /// [`StructureRefusal`] naming what was not read.
    pub fn read(onnx: &[u8]) -> Result<Self, StructureRefusal> {
        Self::read_within(onnx, u64::MAX)
    }

    /// **Reads an ONNX model's structure holding at most `bytes` of text**: its names, the values it writes and its lines, each
    /// charged before it is materialised (a value list from its count). Beside them the read holds each message's field list
    /// while it reads the message, and the maps of the nodes, a few dozen bytes a wire field.
    ///
    /// # Errors
    /// [`StructureRefusal`] naming what was not read; [`StructureRefusal::Bound`] for a text past `bytes`.
    #[allow(clippy::indexing_slicing)] // every index is a node's, below the node count the vectors are made with
    pub fn read_within(onnx: &[u8], bytes: u64) -> Result<Self, StructureRefusal> {
        let spend = Spend::new(bytes);
        let spend = &spend;
        let malformed = |what: &str| StructureRefusal::Malformed(what.to_owned());
        let model = fields(onnx).ok_or_else(|| malformed("the model's fields"))?;
        let opset = crate::onnx_edit::default_opset(&model);
        let mut graphs = model
            .iter()
            .filter(|field| field.number == MODEL_GRAPH && field.wire == 2);
        let graph = graphs.next().ok_or_else(|| malformed("no graph"))?;
        if graphs.next().is_some() {
            return Err(malformed("two graphs"));
        }
        let graph = fields(graph.bytes).ok_or_else(|| malformed("the graph's fields"))?;
        if graph
            .iter()
            .any(|field| field.number == GRAPH_SPARSE_INITIALIZER)
        {
            return Err(StructureRefusal::NotRead("a sparse initializer".to_owned()));
        }
        // the values a name stands for
        let mut named: BTreeMap<String, Source> = BTreeMap::new();
        let mut tensors: Vec<Tensor<'_>> = Vec::new();
        for field in graph
            .iter()
            .filter(|f| f.number == GRAPH_INITIALIZER && f.wire == 2)
        {
            let (name, tensor) = read_tensor(field.bytes, spend)?;
            named.insert(name, Source::Tensor(tensors.len()));
            tensors.push(tensor);
        }
        // the inputs that are not initializers (an older export lists its initializers among its inputs)
        let mut inputs = Vec::new();
        for field in graph
            .iter()
            .filter(|f| f.number == GRAPH_INPUT && f.wire == 2)
        {
            let (name, port) = read_value_info(field.bytes, spend)?;
            if named.contains_key(&name) {
                continue;
            }
            named.insert(name, Source::Input(inputs.len()));
            inputs.push(port);
        }
        let output_names: Vec<String> = graph
            .iter()
            .filter(|f| f.number == GRAPH_OUTPUT && f.wire == 2)
            .map(|field| read_value_info(field.bytes, spend).map(|(name, _)| name))
            .collect::<Result<_, _>>()?;
        // the nodes, a Constant read as an initializer and an Identity as an alias of its operand
        let mut nodes: Vec<Node> = Vec::new();
        let mut aliases: BTreeMap<String, String> = BTreeMap::new();
        for field in graph
            .iter()
            .filter(|f| f.number == GRAPH_NODE && f.wire == 2)
        {
            let node = read_node(field.bytes, spend)?;
            if node.op == "Constant" {
                let [result] = node.results.as_slice() else {
                    return Err(malformed("a Constant of other than one result"));
                };
                let tensor = constant_tensor(field.bytes, spend)?;
                given_once(result, &named, &aliases)?;
                named.insert(result.clone(), Source::Tensor(tensors.len()));
                tensors.push(tensor);
                continue;
            }
            if node.op == "Identity" {
                let ([operand], [result]) = (node.operands.as_slice(), node.results.as_slice())
                else {
                    return Err(malformed(
                        "an Identity of other than one operand and result",
                    ));
                };
                given_once(result, &named, &aliases)?;
                aliases.insert(result.clone(), operand.clone());
                continue;
            }
            for result in &node.results {
                if !result.is_empty() {
                    given_once(result, &named, &aliases)?;
                    named.insert(result.clone(), Source::Pending);
                }
            }
            nodes.push(node);
        }
        // every alias followed to its end once (each name walked once), so a chain of Identities costs its length
        let mut flat: BTreeMap<String, String> = BTreeMap::new();
        for start in aliases.keys() {
            let mut path = Vec::new();
            let mut name = start.clone();
            loop {
                if let Some(end) = flat.get(&name) {
                    name.clone_from(end);
                    break;
                }
                match aliases.get(&name) {
                    Some(next) if path.len() <= aliases.len() => {
                        path.push(name);
                        name = next.clone();
                    }
                    _ => break,
                }
            }
            for step in path {
                flat.insert(step, name.clone());
            }
        }
        let resolve =
            |name: &str| -> String { flat.get(name).cloned().unwrap_or_else(|| name.to_owned()) };
        let operators: BTreeSet<String> = nodes.iter().map(|node| node.op.clone()).collect();
        // Kahn's order, ties broken by the line
        let mut lines: Vec<String> = Vec::with_capacity(inputs.len());
        for (k, port) in inputs.iter().enumerate() {
            // a port's text is a value a dimension, charged before it is written
            spend.values(port.dims.len() as u64 + 1)?;
            lines.push(format!("input i{k} {}", port_text(port)));
        }
        // each node's operands still to be written, and the nodes that read each pending value (once an operand slot)
        let mut waiting = vec![0_usize; nodes.len()];
        let mut readers: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (index, node) in nodes.iter().enumerate() {
            for operand in &node.operands {
                let operand = resolve(operand);
                if matches!(named.get(&operand), Some(Source::Pending)) {
                    waiting[index] += 1;
                    readers.entry(operand).or_default().push(index);
                }
            }
        }
        let signature =
            downstream_signatures(&nodes, &output_names, &named, &tensors, &resolve, spend)?;
        let mut ready: BTreeSet<(String, [u8; 32], usize)> = BTreeSet::new();
        for (index, node) in nodes.iter().enumerate() {
            if waiting[index] == 0
                && let Some(line) = node_line(node, index, &named, &tensors, &resolve, None, spend)?
            {
                ready.insert((line, signature[index], index));
            }
        }
        // each float weight's number, given at its first written use
        let mut weights: BTreeMap<usize, usize> = BTreeMap::new();
        let mut written = vec![false; nodes.len()];
        let mut results_written = 0_usize;
        // write the first ready line; its results may make others ready, which compete again by their lines
        while let Some((_, _, index)) = ready.pop_first() {
            written[index] = true;
            let line = node_line(
                &nodes[index],
                index,
                &named,
                &tensors,
                &resolve,
                Some(&mut weights),
                spend,
            )?
            .ok_or_else(|| malformed("a ready node's operand"))?;
            let results = &nodes[index].results;
            let mut numbered = Vec::with_capacity(results.len());
            for result in results {
                if result.is_empty() {
                    numbered.push("_".to_owned());
                    continue;
                }
                named.insert(result.clone(), Source::Result(results_written));
                numbered.push(format!("%{results_written}"));
                results_written += 1;
            }
            // the line is charged from its parts before it is made: the line itself and the numbered results' join
            let length = line.len() + 4 + numbered.iter().map(|n| n.len() + 1).sum::<usize>();
            spend.take(2 * length as u64)?;
            let line = format!("{line} -> {}", numbered.join(" "));
            lines.push(line);
            for result in results.iter().filter(|result| !result.is_empty()) {
                for &reader in readers.get(result).map_or(&[][..], Vec::as_slice) {
                    waiting[reader] -= 1;
                    if waiting[reader] == 0
                        && let Some(line) = node_line(
                            &nodes[reader],
                            reader,
                            &named,
                            &tensors,
                            &resolve,
                            None,
                            spend,
                        )?
                    {
                        ready.insert((line, signature[reader], reader));
                    }
                }
            }
        }
        if let Some(index) = written.iter().position(|done| !done) {
            return Err(StructureRefusal::Unordered(format!(
                "node {index} (`{}`) reads a value nothing gives before it",
                nodes[index].op
            )));
        }
        for (k, name) in output_names.iter().enumerate() {
            let operand = source_text(&resolve(name), &named, &tensors, None, None, spend)?
                .ok_or_else(|| {
                    StructureRefusal::Unordered(format!("output {k} is given by nothing"))
                })?;
            spend.take(operand.len() as u64 + 16)?;
            lines.push(format!("output o{k} {operand}"));
        }
        Ok(Self {
            opset,
            inputs,
            outputs: output_names.len(),
            operators,
            lines,
        })
    }

    /// **The structure digest**: the SHA-256 of the opset's line (`opset <n>`: an operator's defaults are its opset's) and the
    /// canonical text, every line ended by a newline.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(format!("opset {}\n", self.opset.unwrap_or(0)).as_bytes());
        for line in &self.lines {
            hash.update(line.as_bytes());
            hash.update(b"\n");
        }
        hash.finalize().into()
    }

    /// **Each canonical line's fingerprint**: the first eight bytes of its SHA-256, big-endian. A class lists an export by these, so
    /// a graph that is not the export is refused at its first differing line.
    #[must_use]
    pub fn line_fingerprints(&self) -> Vec<u64> {
        self.lines
            .iter()
            .map(|line| {
                let hash: [u8; 32] = Sha256::digest(line.as_bytes()).into();
                u64::from_be_bytes([
                    hash[0], hash[1], hash[2], hash[3], hash[4], hash[5], hash[6], hash[7],
                ])
            })
            .collect()
    }

    /// **How many `Conv` nodes the graph runs**: its canonical lines that are a default-domain `Conv` (each node is one line).
    #[must_use]
    pub fn convs(&self) -> usize {
        self.lines
            .iter()
            .filter(|line| line.starts_with("Conv("))
            .count()
    }

    /// **The listing of this graph as a class's export**: `digest <hex>`, then one line a canonical line, its fingerprint in
    /// sixteen hexadecimal digits. A [`ClassRule`] lists exports in this text (an asset of the crate).
    #[must_use]
    pub fn export_listing(&self) -> String {
        let mut text = String::from("digest ");
        for byte in self.digest() {
            write!(text, "{byte:02x}").ok();
        }
        text.push('\n');
        for fingerprint in self.line_fingerprints() {
            writeln!(text, "{fingerprint:016x}").ok();
        }
        text
    }
}

/// **A structure digest written as 64 hexadecimal digits**, read at compile time: a profile lists the forms the host makes of
/// its export by these ([`crate::profile::Profile::byte_structure`]). A text that is not 64 hexadecimal digits does not compile.
#[must_use]
#[allow(clippy::indexing_slicing)] // every index is below 64, the length checked first, or below 32
pub const fn listed_digest(hex: &str) -> [u8; 32] {
    const fn nibble(digit: u8) -> u8 {
        let value = match digit {
            b'0'..=b'9' => digit - b'0',
            b'a'..=b'f' => digit - b'a' + 10,
            _ => 16,
        };
        assert!(value < 16, "a structure digest is lower-case hexadecimal");
        value
    }
    let text = hex.as_bytes();
    assert!(
        text.len() == 64,
        "a structure digest is 64 hexadecimal digits"
    );
    let mut digest = [0_u8; 32];
    let mut k = 0;
    while k < 32 {
        digest[k] = nibble(text[2 * k]) << 4 | nibble(text[2 * k + 1]);
        k += 1;
    }
    digest
}

/// An export listing read back: its digest and its line fingerprints; `None` for a listing that does not parse.
fn read_listing(listing: &str) -> Option<([u8; 32], Vec<u64>)> {
    let mut lines = listing.lines();
    let hex = lines.next()?.strip_prefix("digest ")?;
    if hex.len() != 64 {
        return None;
    }
    let mut digest = [0_u8; 32];
    for (k, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(hex.get(2 * k..2 * k + 2)?, 16).ok()?;
    }
    let fingerprints = lines
        .map(|line| u64::from_str_radix(line, 16).ok())
        .collect::<Option<Vec<_>>>()?;
    Some((digest, fingerprints))
}

/// The text of a port: `t<element>[d0,d1,…]`, `?` for a named dimension.
fn port_text(port: &PortShape) -> String {
    let dims: Vec<String> = port
        .dims
        .iter()
        .map(|dim| dim.map_or_else(|| "?".to_owned(), |value| value.to_string()))
        .collect();
    format!("t{}[{}]", port.element, dims.join(","))
}

/// **Each node's downstream signature**: the SHA-256 of its operator, attributes and operand kinds (a weight by its type and
/// dimensions, an integer by its values, a value as `v`), the output ports its results are, and its readers' signatures with
/// the operand slot and result each reads, sorted. Computed in a reverse topological order, so it is a function of the
/// computation below the node alone, never of a name or of the file's order.
#[allow(clippy::indexing_slicing)] // every index is a node's, below the node count the vectors are made with
fn downstream_signatures(
    nodes: &[Node],
    output_names: &[String],
    named: &BTreeMap<String, Source>,
    tensors: &[Tensor<'_>],
    resolve: &dyn Fn(&str) -> String,
    spend: &Spend,
) -> Result<Vec<[u8; 32]>, StructureRefusal> {
    let mut producer: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
        for (slot, result) in node.results.iter().enumerate() {
            if !result.is_empty() {
                producer.insert(result.clone(), (index, slot));
            }
        }
    }
    // (reader, its operand slot, the result it reads) for each node, and each node's output ports by result
    let mut readers: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); nodes.len()];
    let mut waiting = vec![0_usize; nodes.len()];
    for (index, node) in nodes.iter().enumerate() {
        for (slot, operand) in node.operands.iter().enumerate() {
            if let Some(&(before, result)) = producer.get(&resolve(operand)) {
                readers[before].push((index, slot, result));
                waiting[index] += 1;
            }
        }
    }
    let mut ports: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nodes.len()];
    for (port, name) in output_names.iter().enumerate() {
        if let Some(&(index, result)) = producer.get(&resolve(name)) {
            ports[index].push((result, port));
        }
    }
    // any topological order (Kahn by index), then the signatures in its reverse
    let mut order = Vec::with_capacity(nodes.len());
    let mut queue: Vec<usize> = (0..nodes.len()).filter(|&k| waiting[k] == 0).collect();
    while let Some(index) = queue.pop() {
        order.push(index);
        for &(reader, _, _) in &readers[index] {
            waiting[reader] -= 1;
            if waiting[reader] == 0 {
                queue.push(reader);
            }
        }
    }
    if order.len() != nodes.len() {
        return Err(StructureRefusal::Unordered(
            "the nodes form a cycle".to_owned(),
        ));
    }
    let mut signature = vec![[0_u8; 32]; nodes.len()];
    for &index in order.iter().rev() {
        let node = &nodes[index];
        let mut hash = Sha256::new();
        hash.update(node.op.as_bytes());
        hash.update(b"(");
        hash.update(node.attributes.as_bytes());
        hash.update(b")");
        for (slot, operand) in node.operands.iter().enumerate() {
            let operand = resolve(operand);
            let kind = match named.get(&operand) {
                Some(Source::Tensor(_)) => source_text(
                    &operand,
                    named,
                    tensors,
                    Some((&node.op, slot)),
                    None,
                    spend,
                )?
                .unwrap_or_default(),
                _ if operand.is_empty() => "_".to_owned(),
                _ => "v".to_owned(),
            };
            hash.update(b" ");
            hash.update(kind.as_bytes());
        }
        let mut below: Vec<(usize, usize, [u8; 32])> = readers[index]
            .iter()
            .map(|&(reader, slot, result)| (result, slot, signature[reader]))
            .collect();
        below.sort_unstable();
        let mut outputs = ports[index].clone();
        outputs.sort_unstable();
        for (result, port) in outputs {
            hash.update(format!(" o{result}:{port}").as_bytes());
        }
        for (result, slot, reader) in below {
            hash.update(format!(" r{result}:{slot}:").as_bytes());
            hash.update(reader);
        }
        signature[index] = hash.finalize().into();
    }
    Ok(signature)
}

/// **Refuses a name given twice** (two nodes, a node and an initializer, or an input): a graph whose values are named once.
fn given_once(
    name: &str,
    named: &BTreeMap<String, Source>,
    aliases: &BTreeMap<String, String>,
) -> Result<(), StructureRefusal> {
    if named.contains_key(name) || aliases.contains_key(name) {
        return Err(StructureRefusal::Malformed(format!(
            "the value `{name}` is given twice"
        )));
    }
    Ok(())
}

/// The operators whose every weight operand is trained: a single-element weight they read is a parameter, never a constant.
const TRAINED_OPERATORS: &[&str] = &[
    "BatchNormalization",
    "Conv",
    "ConvTranspose",
    "Gemm",
    "InstanceNormalization",
    "LayerNormalization",
    "MatMul",
    "PRelu",
];

/// The most values a value-bearing operand's initializer is written with; a larger one is refused (no shape is that long).
const VALUE_BEARING_LIMIT: u64 = 4096;

/// The most values a small integer initializer (rank at most one) is written with: a shape, axes, indices or split sizes.
const SMALL_INTEGER_LIMIT: u64 = 64;

/// The element count of `dims`, `None` past `u64`.
fn elements(dims: &[u64]) -> Option<u64> {
    dims.iter()
        .try_fold(1_u64, |count, dim| count.checked_mul(*dim))
}

/// The operand slots whose initializer's values are structure for any element type (the shape-bearing operands).
fn value_bearing(op: &str, slot: usize) -> bool {
    match op {
        "Reshape" | "Expand" | "Tile" => slot == 1,
        "Slice" => (1..=4).contains(&slot),
        "Resize" | "Pad" => (1..=3).contains(&slot),
        "ConstantOfShape" => slot == 0,
        _ => false,
    }
}

/// Whether an element type is an integer or a boolean.
fn integral(element: u64) -> bool {
    matches!(
        element,
        UINT8 | INT8 | UINT16 | INT16 | INT32 | INT64 | BOOL | UINT32 | UINT64
    )
}

/// The text of a value as an operand: an input `i<k>`, a written result `%<k>`, an initializer inline. `None` for a value not
/// given yet (a node's result not written). `slot` is the reading node's operator and operand slot.
fn source_text(
    name: &str,
    named: &BTreeMap<String, Source>,
    tensors: &[Tensor<'_>],
    slot: Option<(&str, usize)>,
    weights: Option<&mut BTreeMap<usize, usize>>,
    spend: &Spend,
) -> Result<Option<String>, StructureRefusal> {
    if name.is_empty() {
        return Ok(Some("_".to_owned()));
    }
    let Some(source) = named.get(name) else {
        return Ok(None);
    };
    match source {
        Source::Input(k) => Ok(Some(format!("i{k}"))),
        Source::Result(k) => Ok(Some(format!("%{k}"))),
        Source::Pending => Ok(None),
        Source::Tensor(index) => {
            let Some(tensor) = tensors.get(*index) else {
                return Ok(None);
            };
            // the operand's text is made for every reference to the tensor: charged here, before it is made, at a value a
            // dimension (each a word, its text and the join's copy)
            spend.values(tensor.dims.len() as u64 + 1)?;
            let dims: Vec<String> = tensor.dims.iter().map(u64::to_string).collect();
            let mut text = format!("w{}[{}]", tensor.element, dims.join(","));
            let count = elements(&tensor.dims);
            let bearing = slot.is_some_and(|(op, at)| value_bearing(op, at));
            let small_integer = integral(tensor.element)
                && tensor.dims.len() <= 1
                && count.is_some_and(|count| count <= SMALL_INTEGER_LIMIT);
            let constant =
                count == Some(1) && !slot.is_some_and(|(op, _)| TRAINED_OPERATORS.contains(&op));
            if bearing && count.is_none_or(|count| count > VALUE_BEARING_LIMIT) {
                text.push_str("{unread}");
            } else if bearing || small_integer || constant {
                match tensor.values_text(spend)? {
                    Some(values) => write!(text, "{{{values}}}").ok().unwrap_or_default(),
                    None => text.push_str("{unread}"),
                }
            } else if let Some(weights) = weights {
                let next = weights.len();
                let number = *weights.entry(*index).or_insert(next);
                write!(text, "#{number}").ok().unwrap_or_default();
            }
            Ok(Some(text))
        }
    }
}

/// The line of a node whose every operand is given, `None` while one is not; a refusal for an operand nothing names. With
/// `weights`, each float weight it reads is written with its number, given here at its first use.
fn node_line(
    node: &Node,
    index: usize,
    named: &BTreeMap<String, Source>,
    tensors: &[Tensor<'_>],
    resolve: &dyn Fn(&str) -> String,
    mut weights: Option<&mut BTreeMap<usize, usize>>,
    spend: &Spend,
) -> Result<Option<String>, StructureRefusal> {
    let mut operands = Vec::with_capacity(node.operands.len());
    for (slot, operand) in node.operands.iter().enumerate() {
        let operand = resolve(operand);
        if !operand.is_empty() && !named.contains_key(&operand) {
            return Err(StructureRefusal::Unordered(format!(
                "node {index} (`{}`) reads a value nothing gives",
                node.op
            )));
        }
        match source_text(
            &operand,
            named,
            tensors,
            Some((&node.op, slot)),
            weights.as_deref_mut(),
            spend,
        )? {
            Some(text) => {
                if text.ends_with("{unread}") {
                    return Err(StructureRefusal::NotRead(format!(
                        "node {index} (`{}`) reads values at operand {slot} the text does not read (external data, an \
                         element type it does not write, a count other than the dimensions' or past {VALUE_BEARING_LIMIT})",
                        node.op
                    )));
                }
                operands.push(text);
            }
            None => return Ok(None),
        }
    }
    // the line is charged from its parts before it is made: the operands' join and the line itself
    let length = node.op.len()
        + node.attributes.len()
        + 3
        + operands
            .iter()
            .map(|operand| operand.len() + 1)
            .sum::<usize>();
    spend.take(2 * length as u64)?;
    let line = format!("{}({}) {}", node.op, node.attributes, operands.join(" "));
    Ok(Some(line))
}

/// A name, charged to `spend` with its copies in the read's maps.
fn text_of(bytes: &[u8], spend: &Spend) -> Result<String, StructureRefusal> {
    spend.take(
        (bytes.len() as u64)
            .saturating_mul(4)
            .saturating_add(NAME_BYTES),
    )?;
    String::from_utf8(bytes.to_vec())
        .map_err(|_| StructureRefusal::Malformed("a name that is not UTF-8".to_owned()))
}

/// Reads a `NodeProto`: its operator (with its domain), its attributes' text, and its operand and result names.
fn read_node(bytes: &[u8], spend: &Spend) -> Result<Node, StructureRefusal> {
    let parts =
        fields(bytes).ok_or_else(|| StructureRefusal::Malformed("a node's fields".to_owned()))?;
    let mut op = String::new();
    let mut domain = String::new();
    let mut operands = Vec::new();
    let mut results = Vec::new();
    let mut attributes: Vec<(String, String)> = Vec::new();
    for part in &parts {
        match (part.number, part.wire) {
            (NODE_INPUT, 2) => operands.push(text_of(part.bytes, spend)?),
            (NODE_OUTPUT, 2) => results.push(text_of(part.bytes, spend)?),
            (NODE_OP_TYPE, 2) => op = text_of(part.bytes, spend)?,
            (NODE_DOMAIN, 2) => domain = text_of(part.bytes, spend)?,
            (NODE_ATTRIBUTE, 2) => attributes.push(read_attribute(part.bytes, spend)?),
            _ => {}
        }
    }
    if op.is_empty() {
        return Err(StructureRefusal::Malformed(
            "a node with no operator".to_owned(),
        ));
    }
    // an optional operand or result left out at the end is the same node as one named empty
    while operands.last().is_some_and(String::is_empty) {
        operands.pop();
    }
    while results.last().is_some_and(String::is_empty) {
        results.pop();
    }
    let op = if domain.is_empty() || domain == "ai.onnx" {
        op
    } else {
        format!("{domain}::{op}")
    };
    attributes.sort();
    // the joined text is a second copy of the attributes' text
    spend.take(
        attributes
            .iter()
            .map(|(name, value)| (name.len() + value.len() + 2) as u64)
            .sum(),
    )?;
    let attributes = attributes
        .into_iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join(",");
    Ok(Node {
        op,
        attributes,
        operands,
        results,
    })
}

/// The packed or repeated values of a varint field.
fn varints(parts: &[ModelField<'_>], number: u64) -> Option<Vec<u64>> {
    let mut out = Vec::new();
    for part in parts.iter().filter(|p| p.number == number) {
        match part.wire {
            0 => out.push(varint_of(part)?),
            2 => {
                let mut at = 0;
                while at < part.bytes.len() {
                    out.push(read_varint(part.bytes, &mut at)?);
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

/// The packed or repeated values of a 32-bit field, as bits.
fn fixed32s(parts: &[ModelField<'_>], number: u64) -> Option<Vec<u32>> {
    let mut out = Vec::new();
    for part in parts.iter().filter(|p| p.number == number) {
        match part.wire {
            5 | 2 if part.bytes.len() % 4 == 0 => {
                out.extend(
                    part.bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| u32::from_le_bytes(*c)),
                );
            }
            _ => return None,
        }
    }
    Some(out)
}

/// The packed or repeated values of a 64-bit field, as bits.
fn fixed64s(parts: &[ModelField<'_>], number: u64) -> Option<Vec<u64>> {
    let mut out = Vec::new();
    for part in parts.iter().filter(|p| p.number == number) {
        match part.wire {
            1 | 2 if part.bytes.len() % 8 == 0 => {
                out.extend(
                    part.bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| u64::from_le_bytes(*c)),
                );
            }
            _ => return None,
        }
    }
    Some(out)
}

/// Reads an `AttributeProto` to its name and its value's text.
fn read_attribute(bytes: &[u8], spend: &Spend) -> Result<(String, String), StructureRefusal> {
    let malformed = || StructureRefusal::Malformed("an attribute's fields".to_owned());
    let parts = fields(bytes).ok_or_else(malformed)?;
    let name = parts
        .iter()
        .find(|p| p.number == ATTRIBUTE_NAME && p.wire == 2)
        .map(|p| text_of(p.bytes, spend))
        .transpose()?
        .ok_or_else(malformed)?;
    // every list and byte string the value writes, charged before any of it is read
    let strings: u64 = parts
        .iter()
        .filter(|p| matches!(p.number, ATTRIBUTE_S | ATTRIBUTE_STRINGS) && p.wire == 2)
        .map(|p| 2 * p.bytes.len() as u64 + 2)
        .sum();
    spend.take(strings)?;
    spend.values(fixed32_count(&parts, ATTRIBUTE_FLOATS) + varint_count(&parts, ATTRIBUTE_INTS))?;
    if parts
        .iter()
        .any(|p| matches!(p.number, ATTRIBUTE_G | ATTRIBUTE_GRAPHS))
    {
        return Err(StructureRefusal::NotRead(format!(
            "the graph attribute `{name}`"
        )));
    }
    let mut value = String::new();
    if let Some(part) = parts
        .iter()
        .find(|p| p.number == ATTRIBUTE_F && p.wire == 5)
    {
        let bits = fixed32s(std::slice::from_ref(part), ATTRIBUTE_F).ok_or_else(malformed)?;
        write!(value, "f{:08x}", bits.first().copied().unwrap_or(0)).ok();
    }
    if let Some(part) = parts
        .iter()
        .find(|p| p.number == ATTRIBUTE_I && p.wire == 0)
    {
        write!(value, "i{}", varint_of(part).ok_or_else(malformed)? as i64).ok();
    }
    if let Some(part) = parts
        .iter()
        .find(|p| p.number == ATTRIBUTE_S && p.wire == 2)
    {
        value.push('s');
        for byte in part.bytes {
            write!(value, "{byte:02x}").ok();
        }
    }
    if let Some(part) = parts
        .iter()
        .find(|p| p.number == ATTRIBUTE_T && p.wire == 2)
    {
        let (_, tensor) = read_tensor(part.bytes, spend)?;
        value.push_str(&tensor_with_values(&tensor, spend)?);
    }
    let floats = fixed32s(&parts, ATTRIBUTE_FLOATS).ok_or_else(malformed)?;
    if !floats.is_empty() {
        let list: Vec<String> = floats.iter().map(|bits| format!("{bits:08x}")).collect();
        write!(value, "F[{}]", list.join(",")).ok();
    }
    let ints = varints(&parts, ATTRIBUTE_INTS).ok_or_else(malformed)?;
    if !ints.is_empty() {
        let list: Vec<String> = ints.iter().map(|v| (*v as i64).to_string()).collect();
        write!(value, "I[{}]", list.join(",")).ok();
    }
    for part in parts
        .iter()
        .filter(|p| p.number == ATTRIBUTE_STRINGS && p.wire == 2)
    {
        value.push_str("S:");
        for byte in part.bytes {
            write!(value, "{byte:02x}").ok();
        }
    }
    for part in parts
        .iter()
        .filter(|p| p.number == ATTRIBUTE_TENSORS && p.wire == 2)
    {
        let (_, tensor) = read_tensor(part.bytes, spend)?;
        value.push_str(&tensor_with_values(&tensor, spend)?);
    }
    Ok((name, value))
}

/// A tensor's text with its values (an attribute's tensor).
fn tensor_with_values(tensor: &Tensor<'_>, spend: &Spend) -> Result<String, StructureRefusal> {
    let dims: Vec<String> = tensor.dims.iter().map(u64::to_string).collect();
    Ok(format!(
        "T{}[{}]{{{}}}",
        tensor.element,
        dims.join(","),
        tensor.values_text(spend)?.as_deref().unwrap_or("external")
    ))
}

/// Reads a `TensorProto` to its name and its element type, dimensions and values' text. Raw bytes and the typed fields read to
/// the same text: an integer as its decimal value, a float as its bits in hexadecimal at its own width.
fn read_tensor<'a>(
    bytes: &'a [u8],
    spend: &Spend,
) -> Result<(String, Tensor<'a>), StructureRefusal> {
    let malformed = |what: &str| StructureRefusal::Malformed(format!("a tensor's {what}"));
    let parts = fields(bytes).ok_or_else(|| malformed("fields"))?;
    let name = parts
        .iter()
        .find(|p| p.number == TENSOR_NAME && p.wire == 2)
        .map(|p| text_of(p.bytes, spend))
        .transpose()?
        .unwrap_or_default();
    spend.values(varint_count(&parts, TENSOR_DIMS))?;
    let dims = varints(&parts, TENSOR_DIMS).ok_or_else(|| malformed("dimensions"))?;
    let element = parts
        .iter()
        .find(|p| p.number == TENSOR_DATA_TYPE && p.wire == 0)
        .and_then(varint_of)
        .ok_or_else(|| malformed("element type"))?;
    let external = parts
        .iter()
        .find(|p| p.number == TENSOR_DATA_LOCATION && p.wire == 0)
        .and_then(varint_of)
        == Some(1);
    let values = if external {
        Values::External
    } else {
        Values::Proto(bytes)
    };
    Ok((
        name,
        Tensor {
            element,
            dims,
            values,
        },
    ))
}

/// A tensor's values as text, from its raw bytes or its typed field; `None` for an element type the text does not write.
fn tensor_values(parts: &[ModelField<'_>], element: u64, count: u64) -> Option<String> {
    let raw = parts
        .iter()
        .find(|p| p.number == TENSOR_RAW_DATA && p.wire == 2)
        .map(|p| p.bytes);
    let width: u64 = match element {
        INT64 | UINT64 | DOUBLE => 8,
        INT32 | UINT32 | FLOAT => 4,
        INT16 | UINT16 | FLOAT16 | BFLOAT16 => 2,
        INT8 | UINT8 | BOOL => 1,
        _ => return None,
    };
    if raw.is_some_and(|raw| Some(raw.len() as u64) != count.checked_mul(width)) {
        return None;
    }
    // a typed field's values are counted before they are read, as the raw bytes' length is: a packed field of any length is
    // one wire field, so a count it does not hold is refused before a value of it is made (its text is charged at `count`)
    if raw.is_none() {
        let held = match element {
            INT64 => varint_count(parts, TENSOR_INT64_DATA),
            UINT64 | UINT32 => varint_count(parts, TENSOR_UINT64_DATA),
            INT32 | INT16 | INT8 | UINT16 | UINT8 | BOOL | FLOAT16 | BFLOAT16 => {
                varint_count(parts, TENSOR_INT32_DATA)
            }
            FLOAT => fixed32_count(parts, TENSOR_FLOAT_DATA),
            _ => fixed64_count(parts, TENSOR_DOUBLE_DATA),
        };
        if held != count {
            return None;
        }
    }
    let list: Vec<String> = match element {
        INT64 => match raw {
            Some(raw) => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c).to_string())
                .collect(),
            None => varints(parts, TENSOR_INT64_DATA)?
                .into_iter()
                .map(|v| (v as i64).to_string())
                .collect(),
        },
        UINT64 => match raw {
            Some(raw) => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c).to_string())
                .collect(),
            None => varints(parts, TENSOR_UINT64_DATA)?
                .into_iter()
                .map(|v| v.to_string())
                .collect(),
        },
        INT32 | INT16 | INT8 | UINT16 | UINT8 | BOOL | UINT32 => {
            let width = match element {
                INT32 | UINT32 => 4,
                INT16 | UINT16 => 2,
                _ => 1,
            };
            match raw {
                Some(raw) => raw
                    .chunks_exact(width)
                    .map(|c| {
                        let mut bytes = [0_u8; 4];
                        for (to, from) in bytes.iter_mut().zip(c) {
                            *to = *from;
                        }
                        let unsigned = u32::from_le_bytes(bytes);
                        if matches!(element, INT32 | INT16 | INT8) {
                            let shift = 32 - 8 * width as u32;
                            (((unsigned << shift) as i32) >> shift).to_string()
                        } else {
                            unsigned.to_string()
                        }
                    })
                    .collect(),
                // the typed field keeps every one of these as an int32 varint (UINT32 too, as its value)
                None => {
                    let field = if element == UINT32 {
                        TENSOR_UINT64_DATA
                    } else {
                        TENSOR_INT32_DATA
                    };
                    varints(parts, field)?
                        .into_iter()
                        .map(|v| {
                            if matches!(element, INT32 | INT16 | INT8) {
                                (v as i64 as i32).to_string()
                            } else {
                                (v as u32).to_string()
                            }
                        })
                        .collect()
                }
            }
        }
        FLOAT => match raw {
            Some(raw) => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| format!("{:08x}", u32::from_le_bytes(*c)))
                .collect(),
            None => fixed32s(parts, TENSOR_FLOAT_DATA)?
                .into_iter()
                .map(|bits| format!("{bits:08x}"))
                .collect(),
        },
        DOUBLE => match raw {
            Some(raw) => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| format!("{:016x}", u64::from_le_bytes(*c)))
                .collect(),
            None => fixed64s(parts, TENSOR_DOUBLE_DATA)?
                .into_iter()
                .map(|bits| format!("{bits:016x}"))
                .collect(),
        },
        FLOAT16 | BFLOAT16 => match raw {
            Some(raw) => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| format!("{:04x}", u16::from_le_bytes(*c)))
                .collect(),
            // the typed field keeps a half as its bits in an int32 varint
            None => varints(parts, TENSOR_INT32_DATA)?
                .into_iter()
                .map(|v| format!("{:04x}", v as u16))
                .collect(),
        },
        _ => return None,
    };
    (list.len() as u64 == count).then(|| list.join(","))
}

/// Reads a `Constant` node's value to a tensor: `value` (a tensor), or `value_int(s)` and `value_float(s)`.
fn constant_tensor<'a>(node: &'a [u8], spend: &Spend) -> Result<Tensor<'a>, StructureRefusal> {
    let malformed = |what: &str| StructureRefusal::Malformed(format!("a Constant's {what}"));
    let parts = fields(node).ok_or_else(|| malformed("fields"))?;
    let attribute = parts
        .iter()
        .find(|p| p.number == NODE_ATTRIBUTE && p.wire == 2)
        .ok_or_else(|| malformed("value"))?;
    let attribute = fields(attribute.bytes).ok_or_else(|| malformed("value"))?;
    let name = attribute
        .iter()
        .find(|p| p.number == ATTRIBUTE_NAME && p.wire == 2)
        .map(|p| p.bytes)
        .ok_or_else(|| malformed("value"))?;
    match name {
        b"value" => {
            let tensor = attribute
                .iter()
                .find(|p| p.number == ATTRIBUTE_T && p.wire == 2)
                .ok_or_else(|| malformed("tensor"))?;
            read_tensor(tensor.bytes, spend).map(|(_, tensor)| tensor)
        }
        b"value_int" => {
            let value = attribute
                .iter()
                .find(|p| p.number == ATTRIBUTE_I && p.wire == 0)
                .and_then(varint_of)
                .ok_or_else(|| malformed("integer"))?;
            Ok(Tensor {
                element: INT64,
                dims: Vec::new(),
                values: Values::Text((value as i64).to_string()),
            })
        }
        b"value_ints" => {
            spend.values(varint_count(&attribute, ATTRIBUTE_INTS))?;
            let values =
                varints(&attribute, ATTRIBUTE_INTS).ok_or_else(|| malformed("integers"))?;
            Ok(Tensor {
                element: INT64,
                dims: vec![values.len() as u64],
                values: Values::Text(
                    values
                        .iter()
                        .map(|v| (*v as i64).to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                ),
            })
        }
        b"value_float" | b"value_floats" => {
            spend.values(
                fixed32_count(&attribute, ATTRIBUTE_F)
                    + fixed32_count(&attribute, ATTRIBUTE_FLOATS),
            )?;
            let values = fixed32s(
                &attribute,
                if name == b"value_float" {
                    ATTRIBUTE_F
                } else {
                    ATTRIBUTE_FLOATS
                },
            )
            .ok_or_else(|| malformed("floats"))?;
            Ok(Tensor {
                element: FLOAT,
                dims: if name == b"value_float" {
                    Vec::new()
                } else {
                    vec![values.len() as u64]
                },
                values: Values::Text(
                    values
                        .iter()
                        .map(|bits| format!("{bits:08x}"))
                        .collect::<Vec<_>>()
                        .join(","),
                ),
            })
        }
        other => Err(StructureRefusal::NotRead(format!(
            "a Constant's `{}`",
            String::from_utf8_lossy(other)
        ))),
    }
}

/// Reads a `ValueInfoProto` to its name and its tensor type (element and dimensions, a named one `None`).
fn read_value_info(bytes: &[u8], spend: &Spend) -> Result<(String, PortShape), StructureRefusal> {
    let malformed = |what: &str| StructureRefusal::Malformed(format!("a port's {what}"));
    let parts = fields(bytes).ok_or_else(|| malformed("fields"))?;
    let name = parts
        .iter()
        .find(|p| p.number == VALUE_NAME && p.wire == 2)
        .map(|p| text_of(p.bytes, spend))
        .transpose()?
        .ok_or_else(|| malformed("name"))?;
    let mut port = PortShape {
        element: 0,
        dims: Vec::new(),
    };
    let tensor_type = parts
        .iter()
        .find(|p| p.number == VALUE_INFO_TYPE && p.wire == 2)
        .and_then(|p| fields(p.bytes))
        .and_then(|type_parts| {
            type_parts
                .iter()
                .find(|p| p.number == TYPE_TENSOR && p.wire == 2)
                .and_then(|p| fields(p.bytes))
        });
    if let Some(tensor_type) = tensor_type {
        port.element = tensor_type
            .iter()
            .find(|p| p.number == TENSOR_TYPE_ELEMENT && p.wire == 0)
            .and_then(varint_of)
            .unwrap_or(0);
        if let Some(shape) = tensor_type
            .iter()
            .find(|p| p.number == TENSOR_TYPE_SHAPE && p.wire == 2)
        {
            let shape = fields(shape.bytes).ok_or_else(|| malformed("shape"))?;
            for dim in shape
                .iter()
                .filter(|p| p.number == SHAPE_DIM && p.wire == 2)
            {
                let dim = fields(dim.bytes).ok_or_else(|| malformed("dimension"))?;
                port.dims.push(
                    dim.iter()
                        .find(|p| p.number == DIM_VALUE && p.wire == 0)
                        .and_then(varint_of),
                );
            }
        }
    }
    Ok((name, port))
}

/// **A graph's class**: the family a rule names and the rule's revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphClass {
    pub family: &'static str,
    pub revision: u32,
}

/// **One input port a class requires**: its element type and its dimensions, `None` where the export names the dimension (the
/// digest writes every fixed dimension, so a graph of another fixed size is another digest).
#[derive(Clone, Copy, Debug)]
pub struct PortRule {
    pub element: u64,
    pub dims: &'static [Option<u64>],
}

/// **A class rule**: what a graph of the class is. A graph is of the class where its opset lies in the range, it runs every
/// required operator and no operator outside the allowed ones, its input ports are the rule's (rank, element type and every
/// fixed dimension), it has the rule's number of outputs, and its structure digest is one of an export the rule lists (one a
/// converter's export of the architecture: canonicalisation makes every re-training of an export the same digest). Each export
/// is listed by [`GraphStructure::export_listing`], so a graph that is none of them is refused at its first differing line.
#[derive(Clone, Debug)]
pub struct ClassRule {
    pub class: GraphClass,
    pub opsets: RangeInclusive<u64>,
    pub required: &'static [&'static str],
    pub allowed: &'static [&'static str],
    pub inputs: &'static [PortRule],
    pub outputs: usize,
    /// The number of `Conv` nodes every graph of the class runs ([`GraphStructure::convs`]): structure, so every re-training of
    /// an export holds it. A plan that names a Conv of the class (half storage from a Conv) is held to `1..=convs` by it.
    pub convs: usize,
    /// The listed exports, each an [`GraphStructure::export_listing`].
    pub exports: &'static [&'static str],
}

/// **Why a graph is of no class**: the rule nearest to it (the one that held the longest) and the first thing of it that does
/// not hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassRefusal {
    /// The nearest class, `None` where no rule was given.
    pub nearest: Option<GraphClass>,
    /// What of that rule the graph breaks first.
    pub difference: String,
}

impl std::fmt::Display for ClassRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.nearest {
            Some(class) => write!(
                f,
                "the graph is of no known class; nearest {} revision {}: {}",
                class.family, class.revision, self.difference
            ),
            None => write!(f, "the graph is of no known class: {}", self.difference),
        }
    }
}

impl std::error::Error for ClassRefusal {}

impl ClassRule {
    /// **How near a graph is to this rule, and the first thing of it that does not hold** (`None` where every check holds).
    /// Nearness is first the canonical lines the graph shares with the nearest listed export, then how many of the rule's checks
    /// held in order (opset, required operators, allowed operators, input count, inputs, outputs), so an export of the class
    /// at another opset is nearest to its own class and is told its opset.
    fn first_difference(
        &self,
        structure: &GraphStructure,
        digest: &[u8; 32],
    ) -> ((usize, usize), Option<String>) {
        let listed: Vec<([u8; 32], Vec<u64>)> = self
            .exports
            .iter()
            .filter_map(|listing| read_listing(listing))
            .collect();
        let ours = structure.line_fingerprints();
        let (common, export_lines) = listed
            .iter()
            .map(|(_, lines)| {
                let common = ours.iter().zip(lines).take_while(|(a, b)| a == b).count();
                (common, lines.len())
            })
            .max_by_key(|(common, _)| *common)
            .unwrap_or((0, 0));
        let opset = structure.opset.unwrap_or(0);
        let mut held = 0;
        let mut check = |difference: Option<String>| {
            if difference.is_none() {
                held += 1;
            }
            difference
        };
        let difference = check((!self.opsets.contains(&opset)).then(|| {
            format!(
                "opset {opset} outside {}..={}",
                self.opsets.start(),
                self.opsets.end()
            )
        }))
        .or_else(|| {
            check(
                self.required
                    .iter()
                    .find(|op| !structure.operators.contains(**op))
                    .map(|missing| format!("no `{missing}` node")),
            )
        })
        .or_else(|| {
            check(
                structure
                    .operators
                    .iter()
                    .find(|op| !self.allowed.contains(&op.as_str()))
                    .map(|foreign| format!("a `{foreign}` node the class does not run")),
            )
        })
        .or_else(|| {
            check((structure.inputs.len() != self.inputs.len()).then(|| {
                format!(
                    "{} inputs where the class has {}",
                    structure.inputs.len(),
                    self.inputs.len()
                )
            }))
        })
        .or_else(|| {
            check(
                structure
                    .inputs
                    .iter()
                    .zip(self.inputs)
                    .position(|(port, rule)| {
                        port.element != rule.element
                            || port.dims.len() != rule.dims.len()
                            || port
                                .dims
                                .iter()
                                .zip(rule.dims)
                                .any(|(dim, want)| want.is_some() && dim != want)
                    })
                    .and_then(|k| {
                        let port = structure.inputs.get(k)?;
                        Some(format!("input {k} is {}", port_text(port)))
                    }),
            )
        })
        .or_else(|| {
            check((structure.outputs != self.outputs).then(|| {
                format!(
                    "{} outputs where the class has {}",
                    structure.outputs, self.outputs
                )
            }))
        })
        .or_else(|| {
            let convs = structure.convs();
            check(
                (convs != self.convs)
                    .then(|| format!("{convs} Conv nodes where the class has {}", self.convs)),
            )
        })
        .or_else(|| {
            (!listed.iter().any(|(listed, _)| listed == digest)).then(|| {
                match structure.lines.get(common) {
                    Some(line) if common < export_lines => {
                        format!("line {common} `{line}` is not the listed export's")
                    }
                    Some(line) => format!(
                        "line {common} `{line}` lies past the listed export's {export_lines} lines"
                    ),
                    None if common < export_lines => format!(
                        "the graph ends at line {common} where the listed export has {export_lines}"
                    ),
                    None => "the lines are a listed export's, read at another opset".to_owned(),
                }
            })
        });
        ((common, held), difference)
    }
}

/// **The class of a graph**: the first rule every check of which holds. Where none does, the refusal names the nearest rule
/// (the most canonical lines shared with one of its listed exports, then the most of its checks held; the first such in
/// `rules`) and its first difference.
///
/// # Errors
/// [`ClassRefusal`] where no rule holds.
pub fn recognise(
    structure: &GraphStructure,
    rules: &[ClassRule],
) -> Result<GraphClass, ClassRefusal> {
    let digest = structure.digest();
    let mut nearest: Option<((usize, usize), GraphClass, String)> = None;
    for rule in rules {
        match rule.first_difference(structure, &digest) {
            (_, None) => return Ok(rule.class),
            (near, Some(difference)) => {
                if nearest.as_ref().is_none_or(|(best, _, _)| near > *best) {
                    nearest = Some((near, rule.class, difference));
                }
            }
        }
    }
    Err(nearest.map_or_else(
        || ClassRefusal {
            nearest: None,
            difference: "no class rule is given".to_owned(),
        },
        |(_, class, difference)| ClassRefusal {
            nearest: Some(class),
            difference,
        },
    ))
}
