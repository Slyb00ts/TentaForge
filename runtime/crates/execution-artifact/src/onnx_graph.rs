// =============================================================================
// File: onnx_graph.rs
// Description: The `onnx-graph` v1 artifact codec (ADR-0046, TF-P02-080 S2): the head's structure,
//              its section-ordered encoder, the fail-closed parser with its own parse budget, the
//              grammar's identity and profile hashes and the head cap derived from the worker frame.
// Example: let (head, usage) = decode_onnx_graph_head(&bytes, &profile, &OnnxGraphParseLimits::FIXED)?;
// =============================================================================

//! The normative text is `grammar/onnx-graph-v1.txt` (a byte copy of the accepted S2 packet's
//! grammar). Every rule below cites its section. The parser reserves storage only for counts it
//! first checked against their cap, against the bytes left in their section, and against the
//! parse budget, in that order (grammar 1.5), and every refusal names the rule it applies with the
//! same words the packet's oracle uses, so the packet's goldens pin the refusal text.
//!
//! The encoder writes exactly the structure it is given: it validates nothing. The producer (B3 in
//! `tenta-model-runtime`) runs this parser on every head it completes (`CheckHead`), which is what
//! makes "every completed head parses" a checked property.

use crate::{ExecutionManifest, ProfileDescriptor, TREE_CHUNK_BYTES};
use sha2::{Digest, Sha256};
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId};

/// The normative grammar text; [`onnx_graph_body_hash`] is its content hash.
pub const ONNX_GRAPH_GRAMMAR: &str = include_str!("../grammar/onnx-graph-v1.txt");
/// The profile name and version an `onnx-graph` v1 load names.
pub const ONNX_GRAPH_PROFILE_NAME: &str = "onnx-graph";
pub const ONNX_GRAPH_PROFILE_VERSION: u32 = 1;
/// ADR-0045's transport bound of one tensor and of one worker frame: 64 MiB + 4,096 bytes.
pub const ONNX_GRAPH_TRANSPORT_BOUND: u64 = 64 * 1024 * 1024 + 4096;
/// The largest `BeginGraphLoad` frame overhead (grammar 13): opcode 4, device 16, load context 96,
/// artifact hash 72, the head's length prefix 8, the graph-load message 444 and 64 ports of 192.
pub const ONNX_GRAPH_FRAME_OVERHEAD: u64 = 4 + 16 + 96 + 72 + 8 + 444 + 64 * 192;
/// The head cap (grammar 13), derived: a head that loads in process also fits the worker frame.
pub const ONNX_GRAPH_HEAD_CAP: u64 = ONNX_GRAPH_TRANSPORT_BOUND - ONNX_GRAPH_FRAME_OVERHEAD;
/// The weights arena cap (grammar 13): 64 GiB, the manifest codec's arena ceiling when grammar 13
/// was written (the codec's own ceiling rose to 128 GiB with `qwen4-exp`; the grammar is unchanged).
pub const ONNX_GRAPH_ARENA_CAP: u64 = 64 * 1024 * 1024 * 1024;
/// The v1 pass list (grammar 12), exactly.
pub const ONNX_GRAPH_PASSES: [(u32, u32); 5] = [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1)];
/// `ABSENT` (grammar 1.4).
pub const ONNX_GRAPH_ABSENT: u32 = u32::MAX;

const DOMAIN: &[u8; 24] = b"tentaforge-onnx-graph/1\0";
const MAGIC: &[u8; 8] = b"TFA-OXG1";

/// The caps of grammar 13, one constant each.
pub const CAP_OPERATIONS: u64 = 1024;
pub const CAP_RECORDS: u64 = 65_536;
pub const CAP_FIELDS: u64 = 64;
pub const CAP_ELEMENTS: u64 = 65_536;
pub const CAP_EXPRESSIONS: u64 = 65_536;
pub const CAP_VALUES: u64 = 1_048_576;
pub const CAP_NODES: u64 = 262_144;
pub const CAP_PER_NODE: u64 = 1024;
pub const CAP_STATE: u64 = 32;
pub const CAP_BUCKETS: u64 = 256;
pub const CAP_WEIGHTS: u64 = 4096;
pub const CAP_PASSES: u64 = 64;
pub const CAP_BINDINGS: u64 = 64;

/// The tensor dtypes of ADR-0045 with their widths in bytes (grammar 6).
const DTYPE_WIDTHS: [(u32, u64); 12] = [
    (66, 4),
    (98, 8),
    (80, 4),
    (100, 1),
    (68, 2),
    (70, 2),
    (64, 8),
    (82, 1),
    (96, 2),
    (102, 2),
    (104, 4),
    (106, 8),
];

/// The width in bytes of an ADR-0045 tensor dtype code, or `None` for any other code.
#[must_use]
pub fn onnx_graph_dtype_width(dtype: u32) -> Option<u64> {
    DTYPE_WIDTHS
        .iter()
        .find_map(|(code, width)| (*code == dtype).then_some(*width))
}

/// The weight encoding of a tensor dtype in the embedded manifest (grammar 11): 0 for `fp32`, 1 for
/// `bf16`, 2 for `fp16`, the dtype code itself for every other dtype.
#[must_use]
pub const fn onnx_graph_weight_encoding(dtype: u32) -> u32 {
    match dtype {
        66 => 0,
        70 => 1,
        68 => 2,
        other => other,
    }
}

// ---- the structure -----------------------------------------------------------------------------

/// One operation (grammar 4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxGraphOperation {
    pub namespace: String,
    pub name: String,
    pub version: u32,
    /// The SHA-256 of the operation's canonical schema text (`onnx-schema`/1).
    pub schema: [u8; 32],
}

/// One field of an attribute record (grammar 5). Floats are f32 bit patterns.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum OnnxGraphField {
    Int(i64),
    Float(u32),
    Spelling(String),
    Ints(Vec<i64>),
    Floats(Vec<u32>),
}

/// One attribute record (grammar 5).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OnnxGraphRecord {
    pub operation: u32,
    pub fields: Vec<OnnxGraphField>,
}

/// An expression operand (grammar 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxGraphOperand {
    Constant(u64),
    Expression(u32),
}

/// One expression of the value table (grammar 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxGraphExpression {
    Symbol(u32),
    Add(OnnxGraphOperand, OnnxGraphOperand),
    Sub(OnnxGraphOperand, OnnxGraphOperand),
    Mul(OnnxGraphOperand, OnnxGraphOperand),
    FloorDiv(OnnxGraphOperand, u64),
    CeilDiv(OnnxGraphOperand, u64),
    Max(OnnxGraphOperand, OnnxGraphOperand),
    Min(OnnxGraphOperand, OnnxGraphOperand),
}

impl OnnxGraphExpression {
    const fn op(self) -> u8 {
        match self {
            Self::Symbol(_) => 1,
            Self::Add(..) => 2,
            Self::Sub(..) => 3,
            Self::Mul(..) => 4,
            Self::FloorDiv(..) => 5,
            Self::CeilDiv(..) => 6,
            Self::Max(..) => 7,
            Self::Min(..) => 8,
        }
    }

    /// The expression operands, in operand order.
    fn children(self) -> impl Iterator<Item = u32> {
        let (a, b) = match self {
            Self::Symbol(_) => (None, None),
            Self::FloorDiv(a, _) | Self::CeilDiv(a, _) => (Some(a), None),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Max(a, b)
            | Self::Min(a, b) => (Some(a), Some(b)),
        };
        [a, b]
            .into_iter()
            .flatten()
            .filter_map(|operand| match operand {
                OnnxGraphOperand::Expression(index) => Some(index),
                OnnxGraphOperand::Constant(_) => None,
            })
    }
}

/// One dimension of a value (grammar 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxGraphDimension {
    Static(u64),
    Expression(u32),
    ValueDependent { min: u64, max: u64 },
}

/// One value (grammar 6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxGraphValue {
    pub dtype: u32,
    pub dimensions: Vec<OnnxGraphDimension>,
}

/// One node (grammar 7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxGraphNode {
    pub operation: u32,
    pub record: u32,
    pub operands: Vec<u32>,
    pub results: Vec<u32>,
}

/// One port row: the 180-byte record of ADR-0045's signature preimage (grammar 8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnnxGraphPortRow {
    pub role: u32,
    pub pair: u32,
    pub dtype: u32,
    pub rank: u32,
    pub min: [u64; 8],
    pub max: [u64; 8],
    pub symbol: [u32; 8],
    pub value_dependent: u32,
}

/// One state pair (grammar 9).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxGraphStatePair {
    pub input: u32,
    pub output: u32,
    pub initial: u32,
    pub bytes: Vec<u8>,
}

/// One shape class (grammar 10).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnnxGraphClass {
    Exact,
    Runtime,
    Bucketed {
        policy: u32,
        axes: u32,
        buckets: Vec<Vec<u64>>,
    },
    /// A kind the grammar does not define; only an encoder of a refused head writes it.
    Other(u32),
}

/// One weight binding (grammar 11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnnxGraphWeightBinding {
    pub value: u32,
    pub tensor: u32,
    pub lineage: u32,
}

/// An `onnx-graph` v1 head as a structure. [`Self::encode`] writes exactly what it holds;
/// [`decode_onnx_graph_head`] admits only what the grammar admits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxGraphHead {
    pub variant: u32,
    pub signature: ContentHash,
    pub source_sha256: [u8; 32],
    pub source_length: u64,
    pub operations: Vec<OnnxGraphOperation>,
    pub records: Vec<OnnxGraphRecord>,
    pub expressions: Vec<OnnxGraphExpression>,
    pub values: Vec<OnnxGraphValue>,
    pub input_count: u32,
    pub weight_count: u32,
    pub nodes: Vec<OnnxGraphNode>,
    pub inputs: Vec<OnnxGraphPortRow>,
    pub outputs: Vec<(OnnxGraphPortRow, u32)>,
    pub state: Vec<OnnxGraphStatePair>,
    pub classes: Vec<OnnxGraphClass>,
    pub manifest: Vec<u8>,
    pub bindings: Vec<OnnxGraphWeightBinding>,
    pub schema_table: ContentHash,
    pub passes: Vec<(u32, u32)>,
    pub specialisation: Vec<(String, u64)>,
}

/// The parse budget (grammar 14): limits, and the usage a parse reports in the same shape. Its own
/// struct, not `ConstructionBudget` (ADR-0046 §3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct OnnxGraphParseLimits {
    pub objects: u64,
    pub text_bytes: u64,
    pub work: u64,
    pub shape_slots: u64,
}

impl OnnxGraphParseLimits {
    /// The fixed limits.
    pub const FIXED: Self = Self {
        objects: 1_048_576,
        text_bytes: 1_048_576,
        work: 67_108_864,
        shape_slots: 8_388_608,
    };
}

/// Why a head is refused. `Grammar` carries the rule in the words of the packet's oracle (a grammar
/// section number and the rule); `Budget` names the parse-budget category and where it ran out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnnxGraphRefusal {
    Grammar(String),
    Budget { category: &'static str, at: String },
}

impl fmt::Display for OnnxGraphRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Grammar(rule) => formatter.write_str(rule),
            Self::Budget { category, at } => write!(formatter, "14 budget {category} in {at}"),
        }
    }
}

impl std::error::Error for OnnxGraphRefusal {}

type Parsed<T> = Result<T, OnnxGraphRefusal>;

fn rule<T>(text: &str) -> Parsed<T> {
    Err(OnnxGraphRefusal::Grammar(text.to_owned()))
}

// ---- hashes -------------------------------------------------------------------------------------

fn content_hash(
    name: &str,
    version: u32,
    digest: [u8; 32],
) -> crate::ExecutionArtifactResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::new(name, version).map_err(|_| crate::refusal("onnx-graph schema name"))?,
        digest,
    ))
}

/// `body_hash` of the `onnx-graph` v1 profile: `ContentHash("onnx-graph-grammar", 1, SHA-256 of the
/// grammar text)`.
///
/// # Errors
/// Never in practice; the schema name is a valid constant.
pub fn onnx_graph_body_hash() -> crate::ExecutionArtifactResult<ContentHash> {
    content_hash(
        "onnx-graph-grammar",
        1,
        Sha256::digest(ONNX_GRAPH_GRAMMAR.as_bytes()).into(),
    )
}

/// A head's identity (grammar 15): `ContentHash("tentaforge-onnx-graph", 1, SHA-256(head))`.
///
/// # Errors
/// Never in practice; the schema name is a valid constant.
pub fn onnx_graph_identity(head: &[u8]) -> crate::ExecutionArtifactResult<ContentHash> {
    content_hash("tentaforge-onnx-graph", 1, Sha256::digest(head).into())
}

/// The manifest's `model_snapshot_hash` (grammar 11): `ContentHash("tentaforge-onnx-source", 1,
/// the source document's SHA-256)`.
///
/// # Errors
/// Never in practice; the schema name is a valid constant.
pub fn onnx_graph_source_hash(
    source_sha256: [u8; 32],
) -> crate::ExecutionArtifactResult<ContentHash> {
    content_hash("tentaforge-onnx-source", 1, source_sha256)
}

/// ADR-0045's `signature_hash` over port rows: `ContentHash("tensor-graph-signature", 1,
/// SHA-256("TGS1" || input count || output count || every row))`.
///
/// # Errors
/// Never in practice; the schema name is a valid constant.
pub fn onnx_graph_signature(
    inputs: &[OnnxGraphPortRow],
    outputs: &[OnnxGraphPortRow],
) -> crate::ExecutionArtifactResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"TGS1");
    hasher.update((inputs.len() as u32).to_le_bytes());
    hasher.update((outputs.len() as u32).to_le_bytes());
    let mut row = Vec::with_capacity(180);
    for port in inputs.iter().chain(outputs) {
        row.clear();
        push_row(&mut row, port);
        hasher.update(&row);
    }
    content_hash("tensor-graph-signature", 1, hasher.finalize().into())
}

/// The manifest codec's 72-byte encoding of a content hash (grammar 1.2).
fn hash72(hash: &ContentHash) -> [u8; 72] {
    let mut out = [0_u8; 72];
    let name = hash.domain().name().as_bytes();
    for (slot, byte) in out.iter_mut().zip(hash.digest()) {
        *slot = *byte;
    }
    for (slot, byte) in out.iter_mut().skip(32).zip(name.iter().take(32)) {
        *slot = *byte;
    }
    for (slot, byte) in out
        .iter_mut()
        .skip(64)
        .zip(hash.domain().version().to_le_bytes())
    {
        *slot = byte;
    }
    for (slot, byte) in out
        .iter_mut()
        .skip(68)
        .zip((name.len() as u32).to_le_bytes())
    {
        *slot = byte;
    }
    out
}

// ---- the encoder --------------------------------------------------------------------------------

fn push_row(out: &mut Vec<u8>, row: &OnnxGraphPortRow) {
    for word in [row.role, row.pair, row.dtype, row.rank] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    for bound in row.min.iter().chain(&row.max) {
        out.extend_from_slice(&bound.to_le_bytes());
    }
    for symbol in &row.symbol {
        out.extend_from_slice(&symbol.to_le_bytes());
    }
    out.extend_from_slice(&row.value_dependent.to_le_bytes());
}

fn push_text(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u16).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

fn push_operand(out: &mut Vec<u8>, operand: OnnxGraphOperand) {
    match operand {
        OnnxGraphOperand::Constant(value) => {
            out.push(0);
            out.extend_from_slice(&value.to_le_bytes());
        }
        OnnxGraphOperand::Expression(index) => {
            out.push(1);
            out.extend_from_slice(&u64::from(index).to_le_bytes());
        }
    }
}

impl OnnxGraphHead {
    /// The body of section `tag` (1..=10), exactly as this structure spells it.
    #[must_use]
    pub fn section(&self, tag: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let u32s = |out: &mut Vec<u8>, value: u32| out.extend_from_slice(&value.to_le_bytes());
        match tag {
            1 => {
                out.extend_from_slice(&hash72(&self.signature));
                out.extend_from_slice(&self.source_sha256);
                out.extend_from_slice(&self.source_length.to_le_bytes());
            }
            2 => {
                u32s(&mut out, self.operations.len() as u32);
                for operation in &self.operations {
                    push_text(&mut out, &operation.namespace);
                    push_text(&mut out, &operation.name);
                    u32s(&mut out, operation.version);
                    let schema = SchemaId::new("onnx-schema", 1)
                        .map(|id| hash72(&ContentHash::new(id, operation.schema)));
                    if let Ok(schema) = schema {
                        out.extend_from_slice(&schema);
                    }
                }
            }
            3 => {
                u32s(&mut out, self.records.len() as u32);
                for record in &self.records {
                    u32s(&mut out, record.operation);
                    u32s(&mut out, record.fields.len() as u32);
                    for field in &record.fields {
                        match field {
                            OnnxGraphField::Int(value) => {
                                out.push(1);
                                out.extend_from_slice(&value.to_le_bytes());
                            }
                            OnnxGraphField::Float(bits) => {
                                out.push(2);
                                out.extend_from_slice(&bits.to_le_bytes());
                            }
                            OnnxGraphField::Spelling(text) => {
                                out.push(3);
                                push_text(&mut out, text);
                            }
                            OnnxGraphField::Ints(values) => {
                                out.push(4);
                                u32s(&mut out, values.len() as u32);
                                for value in values {
                                    out.extend_from_slice(&value.to_le_bytes());
                                }
                            }
                            OnnxGraphField::Floats(values) => {
                                out.push(5);
                                u32s(&mut out, values.len() as u32);
                                for value in values {
                                    out.extend_from_slice(&value.to_le_bytes());
                                }
                            }
                        }
                    }
                }
            }
            4 => {
                u32s(&mut out, self.expressions.len() as u32);
                for expression in &self.expressions {
                    out.push(expression.op());
                    match *expression {
                        OnnxGraphExpression::Symbol(symbol) => u32s(&mut out, symbol),
                        OnnxGraphExpression::FloorDiv(a, divisor)
                        | OnnxGraphExpression::CeilDiv(a, divisor) => {
                            push_operand(&mut out, a);
                            out.extend_from_slice(&divisor.to_le_bytes());
                        }
                        OnnxGraphExpression::Add(a, b)
                        | OnnxGraphExpression::Sub(a, b)
                        | OnnxGraphExpression::Mul(a, b)
                        | OnnxGraphExpression::Max(a, b)
                        | OnnxGraphExpression::Min(a, b) => {
                            push_operand(&mut out, a);
                            push_operand(&mut out, b);
                        }
                    }
                }
                u32s(&mut out, self.values.len() as u32);
                u32s(&mut out, self.input_count);
                u32s(&mut out, self.weight_count);
                for value in &self.values {
                    u32s(&mut out, value.dtype);
                    u32s(&mut out, value.dimensions.len() as u32);
                    for dimension in &value.dimensions {
                        match *dimension {
                            OnnxGraphDimension::Static(extent) => {
                                out.push(0);
                                out.extend_from_slice(&extent.to_le_bytes());
                            }
                            OnnxGraphDimension::Expression(index) => {
                                out.push(1);
                                out.extend_from_slice(&u64::from(index).to_le_bytes());
                            }
                            OnnxGraphDimension::ValueDependent { min, max } => {
                                out.push(2);
                                out.extend_from_slice(&min.to_le_bytes());
                                out.extend_from_slice(&max.to_le_bytes());
                            }
                        }
                    }
                }
            }
            5 => {
                u32s(&mut out, self.nodes.len() as u32);
                for node in &self.nodes {
                    u32s(&mut out, node.operation);
                    u32s(&mut out, node.record);
                    u32s(&mut out, node.operands.len() as u32);
                    for operand in &node.operands {
                        u32s(&mut out, *operand);
                    }
                    u32s(&mut out, node.results.len() as u32);
                    for result in &node.results {
                        u32s(&mut out, *result);
                    }
                }
            }
            6 => {
                u32s(&mut out, self.inputs.len() as u32);
                u32s(&mut out, self.outputs.len() as u32);
                for row in &self.inputs {
                    push_row(&mut out, row);
                }
                for (row, value) in &self.outputs {
                    push_row(&mut out, row);
                    u32s(&mut out, *value);
                }
            }
            7 => {
                u32s(&mut out, self.state.len() as u32);
                for pair in &self.state {
                    u32s(&mut out, pair.input);
                    u32s(&mut out, pair.output);
                    u32s(&mut out, pair.initial);
                    u32s(&mut out, 0);
                    out.extend_from_slice(&(pair.bytes.len() as u64).to_le_bytes());
                    out.extend_from_slice(&pair.bytes);
                }
            }
            8 => {
                for class in &self.classes {
                    match class {
                        OnnxGraphClass::Exact => u32s(&mut out, 0),
                        OnnxGraphClass::Runtime => u32s(&mut out, 1),
                        OnnxGraphClass::Bucketed {
                            policy,
                            axes,
                            buckets,
                        } => {
                            u32s(&mut out, 2);
                            u32s(&mut out, *policy);
                            u32s(&mut out, *axes);
                            u32s(&mut out, buckets.len() as u32);
                            for extent in buckets.iter().flatten() {
                                out.extend_from_slice(&extent.to_le_bytes());
                            }
                        }
                        OnnxGraphClass::Other(kind) => u32s(&mut out, *kind),
                    }
                }
            }
            9 => {
                out.extend_from_slice(&(self.manifest.len() as u64).to_le_bytes());
                out.extend_from_slice(&self.manifest);
                u32s(&mut out, self.bindings.len() as u32);
                for binding in &self.bindings {
                    u32s(&mut out, binding.value);
                    u32s(&mut out, binding.tensor);
                    u32s(&mut out, binding.lineage);
                }
            }
            10 => {
                out.extend_from_slice(&hash72(&self.schema_table));
                u32s(&mut out, self.passes.len() as u32);
                for (id, version) in &self.passes {
                    u32s(&mut out, *id);
                    u32s(&mut out, *version);
                }
                u32s(&mut out, self.specialisation.len() as u32);
                for (symbol, value) in &self.specialisation {
                    push_text(&mut out, symbol);
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
            _ => {}
        }
        out
    }

    /// The whole head, exactly as this structure spells it (no validation).
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut builder = OnnxGraphHeadBuilder::new(self.variant);
        for tag in 1..=10 {
            // The builder takes sections in order; every tag here is the next one.
            let _ = builder.push(tag, &self.section(tag));
        }
        builder.bytes
    }

    /// The parse work of grammar 14 this head costs, computed from its own counts: what `CheckHead`
    /// charges before it runs the parser, and what the parse must reproduce.
    #[must_use]
    pub fn parse_work(&self) -> u64 {
        let ports = (self.inputs.len() + self.outputs.len()) as u64;
        let mut work: u64 = 1 + 10;
        work += self.operations.len() as u64;
        for record in &self.records {
            work += 1 + record.fields.len() as u64;
            for field in &record.fields {
                work += match field {
                    OnnxGraphField::Spelling(_) => 1,
                    OnnxGraphField::Ints(values) => 1 + values.len() as u64,
                    OnnxGraphField::Floats(values) => 1 + values.len() as u64,
                    OnnxGraphField::Int(_) | OnnxGraphField::Float(_) => 0,
                };
            }
        }
        work += self.expressions.len() as u64;
        work += self
            .values
            .iter()
            .map(|value| 1 + value.dimensions.len() as u64)
            .sum::<u64>();
        work += self
            .nodes
            .iter()
            .map(|node| 1 + (node.operands.len() + node.results.len()) as u64)
            .sum::<u64>();
        work += 9 * ports + 1 + 3 * ports;
        work += self
            .state
            .iter()
            .map(|pair| 1 + (pair.bytes.len() as u64).div_ceil(64))
            .sum::<u64>();
        work += self
            .classes
            .iter()
            .map(|class| match class {
                OnnxGraphClass::Bucketed { axes, buckets, .. } => {
                    1 + buckets.len() as u64 * u64::from(axes.count_ones())
                }
                _ => 1,
            })
            .sum::<u64>();
        work += 1 + u64::from(self.weight_count) + (self.manifest.len() as u64).div_ceil(32);
        work += (self.bindings.len() + self.passes.len() + self.specialisation.len()) as u64;
        work
    }
}

/// A head written section by section (contract S2 §6: the partly built head a construction
/// retains). It takes sections only in order 1..=10, has no identity until [`Self::finish`], and
/// nothing accepts a builder as an artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxGraphHeadBuilder {
    bytes: Vec<u8>,
    next: u32,
}

impl OnnxGraphHeadBuilder {
    /// The preamble of a head of `variant`.
    #[must_use]
    pub fn new(variant: u32) -> Self {
        let mut bytes = Vec::with_capacity(64);
        bytes.extend_from_slice(DOMAIN);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&variant.to_le_bytes());
        Self { bytes, next: 1 }
    }

    /// Appends section `tag` (its frame, its body and zero pad to 8).
    ///
    /// # Errors
    /// Refuses a tag that is not the next section.
    pub fn push(&mut self, tag: u32, body: &[u8]) -> crate::ExecutionArtifactResult<()> {
        if tag != self.next || tag > 10 {
            return Err(crate::refusal("onnx-graph sections are written in order"));
        }
        self.bytes.extend_from_slice(&tag.to_le_bytes());
        self.bytes.extend_from_slice(&0_u32.to_le_bytes());
        self.bytes
            .extend_from_slice(&(body.len() as u64).to_le_bytes());
        self.bytes.extend_from_slice(body);
        let pad = (8 - self.bytes.len() % 8) % 8;
        self.bytes.resize(self.bytes.len() + pad, 0);
        self.next += 1;
        Ok(())
    }

    /// The sections written so far.
    #[must_use]
    pub const fn sections(&self) -> u32 {
        self.next - 1
    }

    /// The bytes written so far.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The finished head and its identity.
    ///
    /// # Errors
    /// Refuses a head with fewer than ten sections.
    pub fn finish(self) -> crate::ExecutionArtifactResult<(Vec<u8>, ContentHash)> {
        if self.next != 11 {
            return Err(crate::refusal(
                "onnx-graph head has fewer than ten sections",
            ));
        }
        let identity = onnx_graph_identity(&self.bytes)?;
        Ok((self.bytes, identity))
    }
}

// ---- the parser ---------------------------------------------------------------------------------

struct Reader<'a> {
    data: &'a [u8],
    position: usize,
}

const PAST_END: &str = "1.5 record past the end of its section";

impl<'a> Reader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }
    fn take(&mut self, length: u64) -> Parsed<&'a [u8]> {
        let Ok(length) = usize::try_from(length) else {
            return rule(PAST_END);
        };
        let end = self.position.checked_add(length);
        match end.and_then(|end| self.data.get(self.position..end)) {
            Some(bytes) => {
                self.position += length;
                Ok(bytes)
            }
            None => rule(PAST_END),
        }
    }
    fn array<const N: usize>(&mut self) -> Parsed<[u8; N]> {
        let bytes = self.take(N as u64)?;
        let mut out = [0_u8; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }
    fn u8(&mut self) -> Parsed<u8> {
        Ok(self.array::<1>()?[0])
    }
    fn u16(&mut self) -> Parsed<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> Parsed<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Parsed<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn i64(&mut self) -> Parsed<i64> {
        Ok(i64::from_le_bytes(self.array()?))
    }
    fn left(&self) -> u64 {
        (self.data.len() - self.position.min(self.data.len())) as u64
    }
    fn done(&self, tag: u32) -> Parsed<()> {
        if self.left() == 0 {
            Ok(())
        } else {
            Err(OnnxGraphRefusal::Grammar(format!(
                "1.5 bytes after the last record of section {tag}"
            )))
        }
    }
}

const CATEGORIES: [&str; 4] = ["objects", "text_bytes", "work", "shape_slots"];

struct Budget {
    limits: [u64; 4],
    used: [u64; 4],
}

impl Budget {
    fn charge(&mut self, bundle: [u64; 4], at: &str) -> Parsed<()> {
        for ((used, limit), (amount, category)) in self
            .used
            .iter_mut()
            .zip(self.limits)
            .zip(bundle.into_iter().zip(CATEGORIES))
        {
            *used = used.saturating_add(amount);
            if *used > limit {
                return Err(OnnxGraphRefusal::Budget {
                    category,
                    at: at.to_owned(),
                });
            }
        }
        Ok(())
    }
}

fn read_hash(reader: &mut Reader<'_>, name: &str, version: u32) -> Parsed<([u8; 72], ContentHash)> {
    let raw: [u8; 72] = reader.array()?;
    let refused = || {
        Err(OnnxGraphRefusal::Grammar(format!(
            "1.2 hash72 is not {name}/{version}"
        )))
    };
    let length = u32::from_le_bytes([raw[68], raw[69], raw[70], raw[71]]) as usize;
    let schema_version = u32::from_le_bytes([raw[64], raw[65], raw[66], raw[67]]);
    let Some(named) = raw.get(32..32 + length.min(32)) else {
        return refused();
    };
    let tail_zero = raw
        .get(32 + length.min(32)..64)
        .is_some_and(|tail| tail.iter().all(|b| *b == 0));
    if !(1..=32).contains(&length)
        || named != name.as_bytes()
        || !tail_zero
        || schema_version != version
    {
        return refused();
    }
    let mut digest = [0_u8; 32];
    digest.copy_from_slice(&raw[..32]);
    match SchemaId::new(name, version) {
        Ok(id) => Ok((raw, ContentHash::new(id, digest))),
        Err(_) => refused(),
    }
}

/// A `text16`: its length, then its text charge (and `work` units) before the bytes are taken
/// (grammar 14: a record's charge precedes the arrays it announces), then its rules.
#[allow(clippy::too_many_arguments)]
fn read_text(
    reader: &mut Reader<'_>,
    budget: &mut Budget,
    at: &str,
    work: u64,
    low: usize,
    high: usize,
    allowed: fn(u8) -> bool,
    clause: &str,
) -> Parsed<String> {
    let length = reader.u16()?;
    budget.charge([0, u64::from(length), work, 0], at)?;
    let raw = reader.take(u64::from(length))?;
    let length = usize::from(length);
    if length < low || length > high || !raw.iter().all(|byte| allowed(*byte)) {
        return rule(clause);
    }
    match std::str::from_utf8(raw) {
        Ok(text) => Ok(text.to_owned()),
        Err(_) => rule(clause),
    }
}

/// A section's record count (grammar 1.5): its cap, then the bytes left, then the budget.
fn count(
    reader: &mut Reader<'_>,
    budget: &mut Budget,
    cap: u64,
    minimum: u64,
    at: &str,
    clause: &str,
) -> Parsed<u64> {
    let count = u64::from(reader.u32()?);
    if count > cap {
        return Err(OnnxGraphRefusal::Grammar(format!(
            "{clause} count over its cap ({at})"
        )));
    }
    if count * minimum > reader.left() {
        return Err(OnnxGraphRefusal::Grammar(format!(
            "{clause} count past the remaining bytes ({at})"
        )));
    }
    budget.charge([count, 0, count, 0], at)?;
    Ok(count)
}

const fn lower(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'.'
}
const fn ident(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}
const fn printable(byte: u8) -> bool {
    byte >= 0x21 && byte < 0x7f
}
const fn is_nan_bits(bits: u32) -> bool {
    (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0
}

fn bound_of(
    expressions: &[OnnxGraphExpression],
    bounds: &[(u32, u64, u64)],
    index: u32,
    memo: &mut [Option<(i128, i128)>],
) -> Parsed<(i128, i128)> {
    if let Some(Some(known)) = memo.get(index as usize) {
        return Ok(*known);
    }
    let Some(expression) = expressions.get(index as usize).copied() else {
        return rule("6 dimension");
    };
    let operand = |operand: OnnxGraphOperand, memo: &mut [Option<(i128, i128)>]| match operand {
        OnnxGraphOperand::Constant(value) => Ok((i128::from(value), i128::from(value))),
        OnnxGraphOperand::Expression(child) => bound_of(expressions, bounds, child, memo),
    };
    let (low, high) = match expression {
        OnnxGraphExpression::Symbol(symbol) => {
            match bounds.iter().find(|(declared, _, _)| *declared == symbol) {
                Some((_, low, high)) => (i128::from(*low), i128::from(*high)),
                None => return rule("6 symbol not declared by an input port"),
            }
        }
        OnnxGraphExpression::FloorDiv(a, divisor) => {
            let (low, high) = operand(a, memo)?;
            let divisor = i128::from(divisor);
            (low.div_euclid(divisor), high.div_euclid(divisor))
        }
        OnnxGraphExpression::CeilDiv(a, divisor) => {
            let (low, high) = operand(a, memo)?;
            let divisor = i128::from(divisor);
            (
                -((-low).div_euclid(divisor)),
                -((-high).div_euclid(divisor)),
            )
        }
        OnnxGraphExpression::Add(a, b)
        | OnnxGraphExpression::Sub(a, b)
        | OnnxGraphExpression::Mul(a, b)
        | OnnxGraphExpression::Max(a, b)
        | OnnxGraphExpression::Min(a, b) => {
            let (al, ah) = operand(a, memo)?;
            let (bl, bh) = operand(b, memo)?;
            match expression {
                OnnxGraphExpression::Add(..) => (al + bl, ah + bh),
                OnnxGraphExpression::Sub(..) => (al - bh, ah - bl),
                OnnxGraphExpression::Mul(..) => (al.saturating_mul(bl), ah.saturating_mul(bh)),
                OnnxGraphExpression::Max(..) => (al.max(bl), ah.max(bh)),
                _ => (al.min(bl), ah.min(bh)),
            }
        }
    };
    if low < 1 || high > 1_i128 << 62 {
        return rule("6 expression bounds outside [1, 2^62]");
    }
    if let Some(slot) = memo.get_mut(index as usize) {
        *slot = Some((low, high));
    }
    Ok((low, high))
}

fn checked_product(values: impl IntoIterator<Item = u64>, width: u64) -> Option<u64> {
    values
        .into_iter()
        .try_fold(width, |product, value| product.checked_mul(value))
}

fn provenance_ok(provenance: &str) -> bool {
    ["onnx-initializer ", "onnx-constant "]
        .iter()
        .any(|prefix| {
            provenance.strip_prefix(prefix).is_some_and(|digits| {
                !digits.is_empty()
                    && digits.bytes().all(|byte| byte.is_ascii_digit())
                    && (digits == "0" || !digits.starts_with('0'))
            })
        })
}

fn round64(value: u64) -> u64 {
    value.div_ceil(64) * 64
}

/// Decodes and validates a head under `limits`, for the load's profile (`body_hash` and
/// `schema_ref`). Returns the structure and the parse budget's usage.
///
/// # Errors
/// The first grammar rule the head breaks, or the parse-budget category that ran out.
pub fn decode_onnx_graph_head(
    data: &[u8],
    profile: &ProfileDescriptor,
    limits: &OnnxGraphParseLimits,
) -> Result<(OnnxGraphHead, OnnxGraphParseLimits), OnnxGraphRefusal> {
    let mut budget = Budget {
        limits: [
            limits.objects,
            limits.text_bytes,
            limits.work,
            limits.shape_slots,
        ],
        used: [0; 4],
    };
    let head = decode_with(data, profile, &mut budget)?;
    let [objects, text_bytes, work, shape_slots] = budget.used;
    Ok((
        head,
        OnnxGraphParseLimits {
            objects,
            text_bytes,
            work,
            shape_slots,
        },
    ))
}

#[allow(clippy::too_many_lines)]
fn decode_with(
    data: &[u8],
    profile: &ProfileDescriptor,
    budget: &mut Budget,
) -> Parsed<OnnxGraphHead> {
    if data.len() as u64 > ONNX_GRAPH_HEAD_CAP {
        return rule("13 head bytes cap");
    }
    let mut r = Reader::new(data);
    budget.charge([1, 0, 1, 0], "preamble")?;
    if r.take(24)? != DOMAIN.as_slice() || r.take(8)? != MAGIC.as_slice() {
        return rule("2 domain or magic");
    }
    if r.u32()? != 1 {
        return rule("2 format_version");
    }
    let variant = r.u32()?;
    if variant != 0 {
        return rule("2 variant (open decision A)");
    }
    // Section 2: the frames first (grammar 1.7).
    let mut bodies: Vec<&[u8]> = Vec::with_capacity(10);
    const FRAME: &str = "2 section frame or length past the end of the head";
    for tag in 1..=10_u32 {
        budget.charge([1, 0, 1, 0], &format!("section {tag}"))?;
        let mut frame = Reader::new(r.take(16).or_else(|_| rule(FRAME))?);
        let tag_word = frame.u32()?;
        let reserved = frame.u32()?;
        let length = frame.u64()?;
        if tag_word != tag {
            return rule("2 section order");
        }
        if reserved != 0 {
            return rule("2 section reserved");
        }
        let body = r.take(length).or_else(|_| rule(FRAME))?;
        bodies.push(body);
        let pad = ((8 - r.position % 8) % 8) as u64;
        if r.take(pad)
            .or_else(|_| rule(FRAME))?
            .iter()
            .any(|byte| *byte != 0)
        {
            return rule("2 non-zero pad");
        }
    }
    if r.left() != 0 {
        return rule("2 bytes after section 10");
    }
    let body = |tag: usize| Reader::new(bodies.get(tag - 1).copied().unwrap_or(&[]));

    // Section 1, header.
    let mut b = body(1);
    let (_, signature) = read_hash(&mut b, "tensor-graph-signature", 1)?;
    let source_sha256: [u8; 32] = b.array()?;
    let source_length = b.u64()?;
    if source_length < 1 {
        return rule("3 source_length");
    }
    b.done(1)?;

    // Section 2, operations.
    let mut b = body(2);
    let n = count(&mut b, budget, CAP_OPERATIONS, 82, "operations", "4")?;
    if n < 1 {
        return rule("4 operation count");
    }
    let mut operations = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let namespace = read_text(&mut b, budget, "operations", 0, 1, 32, lower, "4 namespace")?;
        let name = read_text(&mut b, budget, "operations", 0, 1, 64, ident, "4 name")?;
        let version = b.u32()?;
        let (_, schema) = read_hash(&mut b, "onnx-schema", 1)?;
        if version < 1 {
            return rule("4 version");
        }
        operations.push(OnnxGraphOperation {
            namespace,
            name,
            version,
            schema: *schema.digest(),
        });
    }
    if operations.windows(2).any(|pair| match pair {
        [left, right] => {
            (
                left.namespace.as_bytes(),
                left.name.as_bytes(),
                left.version,
            ) >= (
                right.namespace.as_bytes(),
                right.name.as_bytes(),
                right.version,
            )
        }
        _ => false,
    }) {
        return rule("4 operations not strictly ascending");
    }
    b.done(2)?;

    // Section 3, attributes.
    let mut b = body(3);
    let n = count(&mut b, budget, CAP_RECORDS, 8, "attributes", "5")?;
    let mut records: Vec<OnnxGraphRecord> = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let operation = b.u32()?;
        let field_count = u64::from(b.u32()?);
        // A field is at least four bytes (a one-letter spelling: kind, length and one byte): the
        // reservation below is checked against the bytes left first (review L-2).
        if operation as usize >= operations.len()
            || field_count > CAP_FIELDS
            || field_count * 4 > b.left()
        {
            return rule("5 record operation or field count");
        }
        budget.charge([0, 0, field_count, 0], "attributes")?;
        let mut fields = Vec::with_capacity(field_count as usize);
        for _ in 0..field_count {
            let field = match b.u8()? {
                1 => OnnxGraphField::Int(b.i64()?),
                2 => {
                    let bits = b.u32()?;
                    if is_nan_bits(bits) {
                        return rule("5 NaN float");
                    }
                    OnnxGraphField::Float(bits)
                }
                3 => {
                    let text =
                        read_text(&mut b, budget, "attributes", 1, 1, 64, ident, "5 spelling")?;
                    OnnxGraphField::Spelling(text)
                }
                kind @ (4 | 5) => {
                    let m = u64::from(b.u32()?);
                    let width = if kind == 4 { 8 } else { 4 };
                    if m > CAP_ELEMENTS || m * width > b.left() {
                        return rule("5 list count");
                    }
                    budget.charge([0, 0, 1 + m, 0], "attributes")?;
                    if kind == 4 {
                        let mut values = Vec::with_capacity(m as usize);
                        for _ in 0..m {
                            values.push(b.i64()?);
                        }
                        OnnxGraphField::Ints(values)
                    } else {
                        let mut values = Vec::with_capacity(m as usize);
                        for _ in 0..m {
                            values.push(b.u32()?);
                        }
                        if values.iter().any(|bits| is_nan_bits(*bits)) {
                            return rule("5 NaN float");
                        }
                        OnnxGraphField::Floats(values)
                    }
                }
                _ => return rule("5 field kind"),
            };
            fields.push(field);
        }
        records.push(OnnxGraphRecord { operation, fields });
    }
    // Linear duplicate check (review M-1).
    let mut unique: std::collections::HashSet<&OnnxGraphRecord> =
        std::collections::HashSet::with_capacity(records.len());
    if !records.iter().all(|record| unique.insert(record)) {
        return rule("5 duplicate record");
    }
    b.done(3)?;

    // Section 4, values.
    let mut b = body(4);
    let n = count(&mut b, budget, CAP_EXPRESSIONS, 5, "expressions", "6")?;
    let mut expressions: Vec<OnnxGraphExpression> = Vec::with_capacity(n as usize);
    let mut raw_records: Vec<Vec<u8>> = Vec::with_capacity(n as usize);
    for index in 0..n {
        let start = b.position;
        let op = b.u8()?;
        if !(1..=8).contains(&op) {
            return rule("6 expression op");
        }
        let operand = |b: &mut Reader<'_>| -> Parsed<OnnxGraphOperand> {
            let kind = b.u8()?;
            let payload = b.u64()?;
            match kind {
                0 if payload < 1 => rule("6 constant operand below 1"),
                0 => Ok(OnnxGraphOperand::Constant(payload)),
                1 if payload >= index => rule("6 operand is not an earlier expression"),
                1 => Ok(OnnxGraphOperand::Expression(payload as u32)),
                _ => rule("6 operand kind"),
            }
        };
        let expression = match op {
            1 => {
                let symbol = b.u32()?;
                if symbol < 1 {
                    return rule("6 symbol 0");
                }
                OnnxGraphExpression::Symbol(symbol)
            }
            5 | 6 => {
                let a = operand(&mut b)?;
                let divisor = b.u64()?;
                if divisor < 1 || !matches!(a, OnnxGraphOperand::Expression(_)) {
                    return rule("6 divisor or all-constant expression");
                }
                if divisor == 1 {
                    return rule("6 identity expression form");
                }
                if op == 5 {
                    OnnxGraphExpression::FloorDiv(a, divisor)
                } else {
                    OnnxGraphExpression::CeilDiv(a, divisor)
                }
            }
            _ => {
                let a = operand(&mut b)?;
                let c = operand(&mut b)?;
                use OnnxGraphOperand::{Constant, Expression};
                if matches!((a, c), (Constant(_), Constant(_))) {
                    return rule("6 all-constant expression");
                }
                if matches!(op, 2 | 4 | 7 | 8) {
                    let canonical = match (a, c) {
                        (Constant(_), _) => false,
                        (Expression(x), Expression(y)) => x <= y,
                        (Expression(_), Constant(_)) => true,
                    };
                    if !canonical {
                        return rule("6 commutative operands not in canonical order");
                    }
                }
                let identity = match (op, a, c) {
                    (4, _, Constant(1)) => true,
                    (7 | 8, Expression(x), Expression(y)) => x == y,
                    _ => false,
                };
                if identity {
                    return rule("6 identity expression form");
                }
                match op {
                    2 => OnnxGraphExpression::Add(a, c),
                    3 => OnnxGraphExpression::Sub(a, c),
                    4 => OnnxGraphExpression::Mul(a, c),
                    7 => OnnxGraphExpression::Max(a, c),
                    _ => OnnxGraphExpression::Min(a, c),
                }
            }
        };
        expressions.push(expression);
        raw_records.push(b.data.get(start..b.position).unwrap_or(&[]).to_vec());
    }
    let value_count = u64::from(b.u32()?);
    let input_count = b.u32()?;
    let weight_count = b.u32()?;
    if value_count > CAP_VALUES {
        return rule("6 value count over its cap");
    }
    // The weights cap, as soon as section 4 states the weight count (review M-1).
    if u64::from(weight_count) > CAP_WEIGHTS {
        return rule("6 weight count over its cap");
    }
    if value_count * 8 > b.left() {
        return rule("6 value count past the remaining bytes");
    }
    if u64::from(input_count) + u64::from(weight_count) > value_count {
        return rule("6 value counts disagree");
    }
    budget.charge([value_count, 0, value_count, 0], "values")?;
    let mut values = Vec::with_capacity(value_count as usize);
    for _ in 0..value_count {
        let dtype = b.u32()?;
        let rank = b.u32()?;
        if onnx_graph_dtype_width(dtype).is_none() || rank > 8 {
            return rule("6 value dtype or rank");
        }
        budget.charge([0, 0, u64::from(rank), u64::from(rank)], "values")?;
        let mut dimensions = Vec::with_capacity(rank as usize);
        for _ in 0..rank {
            let kind = b.u8()?;
            let payload = b.u64()?;
            let dimension = match kind {
                0 if payload >= 1 => OnnxGraphDimension::Static(payload),
                1 if payload < expressions.len() as u64 => {
                    OnnxGraphDimension::Expression(payload as u32)
                }
                2 => {
                    let max = b.u64()?;
                    if !(payload <= max && max >= 1) {
                        return rule("6 dimension");
                    }
                    OnnxGraphDimension::ValueDependent { min: payload, max }
                }
                _ => return rule("6 dimension"),
            };
            dimensions.push(dimension);
        }
        values.push(OnnxGraphValue { dtype, dimensions });
    }
    b.done(4)?;
    // The canonical post-order of first reference (grammar 6); equal records are refused with it.
    {
        // Iterative and linear (review H-1): a placed expression's whole subtree is already placed,
        // so the walk never descends into it again, and an explicit stack replaces recursion.
        let mut placed: Vec<u32> = Vec::with_capacity(expressions.len());
        let mut seen = vec![false; expressions.len()];
        let mut stack: Vec<(u32, bool)> = Vec::new();
        for value in &values {
            for dimension in &value.dimensions {
                let OnnxGraphDimension::Expression(root) = dimension else {
                    continue;
                };
                stack.push((*root, false));
                while let Some((index, expanded)) = stack.pop() {
                    let at = index as usize;
                    if seen.get(at).copied().unwrap_or(true) {
                        continue;
                    }
                    if expanded {
                        if let Some(flag) = seen.get_mut(at) {
                            *flag = true;
                        }
                        placed.push(index);
                        continue;
                    }
                    stack.push((index, true));
                    if let Some(expression) = expressions.get(at) {
                        let children: Vec<u32> = expression.children().collect();
                        // the first operand is visited first, so it is pushed last
                        for child in children.into_iter().rev() {
                            if !seen.get(child as usize).copied().unwrap_or(true) {
                                stack.push((child, false));
                            }
                        }
                    }
                }
            }
        }
        let canonical = placed
            .iter()
            .enumerate()
            .all(|(at, index)| *index as usize == at)
            && placed.len() == expressions.len();
        let mut unique: std::collections::HashSet<&[u8]> =
            std::collections::HashSet::with_capacity(raw_records.len());
        let distinct = raw_records.iter().all(|raw| unique.insert(raw.as_slice()));
        if !canonical || !distinct {
            return rule("6 expressions not in canonical post-order or unreferenced or equal");
        }
    }

    // Section 6, ports (read before section 5: symbol bounds come from the input rows).
    let mut b = body(6);
    let nin = u64::from(b.u32()?);
    let nout = u64::from(b.u32()?);
    if !(1..=32).contains(&nin) || !(1..=32).contains(&nout) || (nin + nout) * 180 > b.left() {
        return rule("8 port counts");
    }
    budget.charge([nin + nout, 0, nin + nout, 0], "ports")?;
    let row = |b: &mut Reader<'_>, budget: &mut Budget| -> Parsed<OnnxGraphPortRow> {
        let role = b.u32()?;
        let pair = b.u32()?;
        let dtype = b.u32()?;
        let rank = b.u32()?;
        let mut min = [0_u64; 8];
        let mut max = [0_u64; 8];
        let mut symbol = [0_u32; 8];
        for slot in &mut min {
            *slot = b.u64()?;
        }
        for slot in &mut max {
            *slot = b.u64()?;
        }
        for slot in &mut symbol {
            *slot = b.u32()?;
        }
        let value_dependent = b.u32()?;
        budget.charge(
            [0, 0, 8, if rank <= 8 { u64::from(rank) } else { 0 }],
            "ports",
        )?;
        Ok(OnnxGraphPortRow {
            role,
            pair,
            dtype,
            rank,
            min,
            max,
            symbol,
            value_dependent,
        })
    };
    let mut inputs = Vec::with_capacity(nin as usize);
    for _ in 0..nin {
        inputs.push(row(&mut b, budget)?);
    }
    let mut outputs = Vec::with_capacity(nout as usize);
    for _ in 0..nout {
        let port = row(&mut b, budget)?;
        outputs.push((port, b.u32()?));
    }
    b.done(6)?;
    budget.charge([0, 0, 1 + 3 * (nin + nout), 0], "signature")?;
    let output_rows: Vec<OnnxGraphPortRow> = outputs.iter().map(|(row, _)| *row).collect();
    if onnx_graph_signature(&inputs, &output_rows).ok().as_ref() != Some(&signature) {
        return rule("3/8 signature differs from the port rows");
    }
    if u64::from(input_count) != nin {
        return rule("6 input_count differs from the input port count");
    }
    let mut order: Vec<u32> = Vec::new();
    for port in &inputs {
        for d in 0..(port.rank as usize).min(8) {
            let symbol = port.symbol.get(d).copied().unwrap_or(0);
            if symbol != 0 && !order.contains(&symbol) {
                order.push(symbol);
            }
        }
    }
    if order
        .iter()
        .enumerate()
        .any(|(at, symbol)| *symbol as usize != at + 1)
    {
        return rule("8 symbols not numbered in order of first appearance");
    }
    if output_rows
        .iter()
        .any(|port| port.symbol.iter().any(|s| *s != 0 && !order.contains(s)))
    {
        return rule("8 output symbol not declared by an input port");
    }
    let mut bounds: Vec<(u32, u64, u64)> = Vec::new();
    for port in &inputs {
        for d in 0..(port.rank as usize).min(8) {
            let symbol = port.symbol.get(d).copied().unwrap_or(0);
            if symbol == 0 {
                continue;
            }
            let pair = (
                port.min.get(d).copied().unwrap_or(0),
                port.max.get(d).copied().unwrap_or(0),
            );
            match bounds.iter().find(|(declared, _, _)| *declared == symbol) {
                Some((_, low, high)) if (*low, *high) != pair => {
                    return rule("8 symbol bounds differ");
                }
                Some(_) => {}
                None => bounds.push((symbol, pair.0, pair.1)),
            }
        }
    }
    let mut memo: Vec<Option<(i128, i128)>> = vec![None; expressions.len()];
    for index in 0..expressions.len() {
        bound_of(&expressions, &bounds, index as u32, &mut memo)?;
    }
    let bound = |index: u32| {
        memo.get(index as usize)
            .copied()
            .flatten()
            .unwrap_or((0, 0))
    };

    // Section 5, nodes.
    let mut b = body(5);
    let n = count(&mut b, budget, CAP_NODES, 20, "nodes", "7")?;
    if n < 1 {
        return rule("7 node count");
    }
    let mut nodes = Vec::with_capacity(n as usize);
    let mut next_result = u64::from(input_count) + u64::from(weight_count);
    let mut seen_record: i64 = -1;
    let mut used_operations = vec![false; operations.len()];
    let mut read_by_nodes = vec![false; values.len()];
    // First references of the weights, in linear time (review M-1): a bitmap of the weights seen
    // and whether every first reference so far was the next weight in order.
    let mut weight_seen = vec![false; weight_count as usize];
    let mut weights_first_referenced: u32 = 0;
    let mut weights_in_order = true;
    let is_weight = |v: u32| {
        u64::from(v) >= u64::from(input_count)
            && u64::from(v) < u64::from(input_count) + u64::from(weight_count)
    };
    for _ in 0..n {
        let operation = b.u32()?;
        let record = b.u32()?;
        let m = u64::from(b.u32()?);
        if m > CAP_PER_NODE || m * 4 > b.left() {
            return rule("7 operand count");
        }
        budget.charge([0, 0, m, 0], "nodes")?;
        let mut operands = Vec::with_capacity(m as usize);
        for _ in 0..m {
            operands.push(b.u32()?);
        }
        let rc = u64::from(b.u32()?);
        if rc > CAP_PER_NODE || rc * 4 > b.left() || rc < 1 {
            return rule("7 result count");
        }
        budget.charge([0, 0, rc, 0], "nodes")?;
        let mut results = Vec::with_capacity(rc as usize);
        for _ in 0..rc {
            results.push(b.u32()?);
        }
        if operation as usize >= operations.len()
            || records
                .get(record as usize)
                .is_none_or(|r| r.operation != operation)
        {
            return rule("7 operation or attribute record");
        }
        if i64::from(record) > seen_record + 1 {
            return rule("5 attribute records not in first-reference order");
        }
        seen_record = seen_record.max(i64::from(record));
        if let Some(flag) = used_operations.get_mut(operation as usize) {
            *flag = true;
        }
        if operands.last() == Some(&ONNX_GRAPH_ABSENT) || results.last() == Some(&ONNX_GRAPH_ABSENT)
        {
            return rule("7 trailing ABSENT");
        }
        for operand in operands.iter().copied().filter(|v| *v != ONNX_GRAPH_ABSENT) {
            if u64::from(operand) >= next_result {
                return rule("7 operand is not defined earlier");
            }
            if let Some(flag) = read_by_nodes.get_mut(operand as usize) {
                *flag = true;
            }
            if is_weight(operand)
                && let Some(seen) = weight_seen.get_mut((operand - input_count) as usize)
                && !*seen
            {
                *seen = true;
                weights_in_order &= operand == input_count + weights_first_referenced;
                weights_first_referenced += 1;
            }
        }
        for result in results.iter().copied().filter(|v| *v != ONNX_GRAPH_ABSENT) {
            if u64::from(result) != next_result {
                return rule("7 results are not the next result values");
            }
            next_result += 1;
        }
        nodes.push(OnnxGraphNode {
            operation,
            record,
            operands,
            results,
        });
    }
    if next_result != value_count {
        return rule("7 result values not all produced");
    }
    if seen_record != records.len() as i64 - 1 {
        return rule("5 unreferenced attribute record");
    }
    if used_operations.iter().any(|used| !used) {
        return rule("4 unreferenced operation");
    }
    b.done(5)?;
    for (_, value) in &outputs {
        if u64::from(*value) >= value_count {
            return rule("8 output value index");
        }
        if is_weight(*value)
            && let Some(seen) = weight_seen.get_mut((*value - input_count) as usize)
            && !*seen
        {
            *seen = true;
            weights_in_order &= *value == input_count + weights_first_referenced;
            weights_first_referenced += 1;
        }
    }
    if !weights_in_order || weights_first_referenced != weight_count {
        return rule("6 weights not in first-reference order or unreferenced");
    }
    for (index, value) in values.iter().enumerate() {
        let index = index as u32;
        let named = outputs.iter().any(|(_, v)| *v == index);
        for dimension in &value.dimensions {
            if matches!(dimension, OnnxGraphDimension::ValueDependent { .. })
                && (!named || read_by_nodes.get(index as usize).copied().unwrap_or(false))
            {
                return rule("6 value-dependent dimension off an unread output value");
            }
            if index < input_count
                && let OnnxGraphDimension::Expression(e) = dimension
                && !matches!(
                    expressions.get(*e as usize),
                    Some(OnnxGraphExpression::Symbol(_))
                )
            {
                return rule("6 input value dimension is not static or a symbol");
            }
            if is_weight(index) && !matches!(dimension, OnnxGraphDimension::Static(_)) {
                return rule("6 weight value is not static");
            }
        }
        let maxes = value.dimensions.iter().map(|dimension| match dimension {
            OnnxGraphDimension::Static(extent) => *extent,
            OnnxGraphDimension::ValueDependent { max, .. } => *max,
            OnnxGraphDimension::Expression(e) => bound(*e).1 as u64,
        });
        if checked_product(maxes, onnx_graph_dtype_width(value.dtype).unwrap_or(1)).is_none() {
            return rule("6 value byte size overflows u64");
        }
    }
    // Port rows against their values (grammar 8).
    for port in inputs.iter().chain(&output_rows) {
        if matches!(port.role, 2 | 3) && port.value_dependent != 0 {
            return rule("8 state port with a value-dependent bit");
        }
    }
    let agree = |port: &OnnxGraphPortRow, value: &OnnxGraphValue, is_input: bool| -> Parsed<()> {
        if port.dtype != value.dtype || port.rank as usize != value.dimensions.len() {
            return rule("8 port dtype or rank differs from its value");
        }
        for d in 0..8_usize {
            let min = port.min.get(d).copied().unwrap_or(0);
            let max = port.max.get(d).copied().unwrap_or(0);
            let symbol = port.symbol.get(d).copied().unwrap_or(0);
            let bit = (port.value_dependent >> d) & 1 == 1;
            let Some(dimension) = value.dimensions.get(d) else {
                if min != 0 || max != 0 || symbol != 0 || bit {
                    return rule("8 entries past rank");
                }
                continue;
            };
            let ok = match *dimension {
                OnnxGraphDimension::Static(extent) => {
                    min == extent && max == extent && symbol == 0 && !bit
                }
                OnnxGraphDimension::ValueDependent {
                    min: low,
                    max: high,
                } => !is_input && symbol == 0 && min == low && max == high && bit,
                OnnxGraphDimension::Expression(e) => {
                    let (low, high) = bound(e);
                    let range = (i128::from(min), i128::from(max)) == (low, high);
                    match expressions.get(e as usize) {
                        Some(OnnxGraphExpression::Symbol(s)) => symbol == *s && range && !bit,
                        _ => !is_input && symbol == 0 && range && !bit,
                    }
                }
            };
            if !ok {
                return rule("8 port bounds differ from its value");
            }
        }
        if port.value_dependent >> 8 != 0 {
            return rule("8 entries past rank");
        }
        Ok(())
    };
    let transport = |port: &OnnxGraphPortRow| -> Parsed<()> {
        let width = onnx_graph_dtype_width(port.dtype).unwrap_or(1);
        let maxes = port.max.iter().take(port.rank as usize).copied();
        match checked_product(maxes, width) {
            Some(bytes) if bytes <= ONNX_GRAPH_TRANSPORT_BOUND => Ok(()),
            _ => rule("8 port bytes past the transport bound"),
        }
    };
    for (k, port) in inputs.iter().enumerate() {
        if !matches!(port.role, 1 | 2) {
            return rule("8 input role");
        }
        if port.role == 1 && port.pair != 0 {
            return rule("8 data port pair not 0");
        }
        let Some(value) = values.get(k) else {
            return rule("8 port dtype or rank differs from its value");
        };
        agree(port, value, true)?;
        transport(port)?;
    }
    for (port, v) in &outputs {
        if !matches!(port.role, 1 | 3) {
            return rule("8 output role");
        }
        if port.role == 1 && port.pair != 0 {
            return rule("8 data port pair not 0");
        }
        let Some(value) = values.get(*v as usize) else {
            return rule("8 output value index");
        };
        agree(port, value, false)?;
        transport(port)?;
    }

    // Section 7, state.
    let mut b = body(7);
    let n = count(&mut b, budget, CAP_STATE, 24, "state", "9")?;
    let mut state = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let input = b.u32()?;
        let output = b.u32()?;
        let initial = b.u32()?;
        let reserved = b.u32()?;
        let length = b.u64()?;
        budget.charge([0, 0, length.div_ceil(64), 0], "state")?;
        let bytes = b.take(length)?.to_vec();
        let in_port = inputs.get(input as usize);
        let out_port = output_rows.get(output as usize);
        let paired = match (in_port, out_port) {
            (Some(i), Some(o)) => i.role == 2 && o.role == 3 && i.pair == output && o.pair == input,
            _ => false,
        };
        if reserved != 0 || !paired {
            return rule("9 state pair ports");
        }
        match initial {
            0 if length == 0 => {}
            1 => {
                let value = values.get(input as usize);
                let statics: Option<Vec<u64>> = value.map(|value| {
                    value
                        .dimensions
                        .iter()
                        .filter_map(|d| match d {
                            OnnxGraphDimension::Static(e) => Some(*e),
                            _ => None,
                        })
                        .collect()
                });
                let expected = match (value, statics) {
                    (Some(value), Some(statics)) if statics.len() == value.dimensions.len() => {
                        checked_product(statics, onnx_graph_dtype_width(value.dtype).unwrap_or(1))
                    }
                    _ => None,
                };
                if expected != Some(length) {
                    return rule("9 explicit state length");
                }
                if bytes.iter().all(|byte| *byte == 0) {
                    return rule("9 explicit state is all zero");
                }
            }
            _ => return rule("9 state initial"),
        }
        state.push(OnnxGraphStatePair {
            input,
            output,
            initial,
            bytes,
        });
    }
    let state_ins: Vec<u32> = state.iter().map(|pair| pair.input).collect();
    let role2: Vec<u32> = (0..inputs.len() as u32)
        .filter(|k| inputs.get(*k as usize).is_some_and(|p| p.role == 2))
        .collect();
    if state_ins != role2 {
        return rule("9 one pair per state-in port, ascending");
    }
    let mut state_outs: Vec<u32> = state.iter().map(|pair| pair.output).collect();
    state_outs.sort_unstable();
    let role3: Vec<u32> = (0..output_rows.len() as u32)
        .filter(|k| output_rows.get(*k as usize).is_some_and(|p| p.role == 3))
        .collect();
    if state_outs != role3 {
        return rule("8 state-out port not named by exactly one pair");
    }
    for pair in &state {
        let (Some(a), Some(c)) = (
            inputs.get(pair.input as usize),
            output_rows.get(pair.output as usize),
        ) else {
            return rule("9 state pair ports");
        };
        if (a.dtype, a.rank, a.min, a.max, a.symbol) != (c.dtype, c.rank, c.min, c.max, c.symbol) {
            return rule("8 state pair rows are not the same tensor");
        }
    }
    b.done(7)?;

    // Section 8, classes.
    let mut b = body(8);
    budget.charge([nin, 0, nin, 0], "classes")?;
    let mut classes = Vec::with_capacity(nin as usize);
    for port in &inputs {
        let rank = (port.rank as usize).min(8);
        let static_at = |d: usize| port.min.get(d) == port.max.get(d);
        let class = match b.u32()? {
            0 => {
                if !(0..rank).all(static_at) {
                    return rule("10 exact class on a bounded port");
                }
                OnnxGraphClass::Exact
            }
            1 => {
                if (0..rank).all(static_at) {
                    return rule("10 runtime class on a fully static port");
                }
                OnnxGraphClass::Runtime
            }
            2 => {
                let policy = b.u32()?;
                let axes = b.u32()?;
                let bucket_count = u64::from(b.u32()?);
                let width = u64::from(axes.count_ones());
                let header_bad = policy != 1
                    || port.role == 2
                    || axes == 0
                    || u64::from(axes) >> port.rank.min(63) != 0
                    || (0..rank).any(|d| (axes >> d) & 1 == 1 && static_at(d))
                    || !(1..=CAP_BUCKETS).contains(&bucket_count)
                    || bucket_count * width * 8 > b.left();
                if header_bad {
                    return rule("10 bucketed class header");
                }
                budget.charge(
                    [0, 0, bucket_count * width, bucket_count * width],
                    "classes",
                )?;
                let axis_list: Vec<usize> = (0..rank).filter(|d| (axes >> d) & 1 == 1).collect();
                let mut buckets = Vec::with_capacity(bucket_count as usize);
                for _ in 0..bucket_count {
                    let mut bucket = Vec::with_capacity(axis_list.len());
                    for _ in &axis_list {
                        bucket.push(b.u64()?);
                    }
                    buckets.push(bucket);
                }
                let within = buckets.iter().all(|bucket| {
                    axis_list.iter().zip(bucket).all(|(d, extent)| {
                        port.min.get(*d).is_some_and(|low| low <= extent)
                            && port.max.get(*d).is_some_and(|high| extent <= high)
                    })
                });
                let ascending = buckets.windows(2).all(|pair| match pair {
                    [left, right] => left < right,
                    _ => true,
                });
                let last_at_max = buckets.last().is_some_and(|bucket| {
                    axis_list
                        .iter()
                        .zip(bucket)
                        .all(|(d, extent)| port.max.get(*d) == Some(extent))
                });
                if !within || !ascending || !last_at_max {
                    return rule("10 buckets");
                }
                OnnxGraphClass::Bucketed {
                    policy,
                    axes,
                    buckets,
                }
            }
            _ => return rule("10 class kind"),
        };
        classes.push(class);
    }
    b.done(8)?;

    // Section 9, weights.
    let mut b = body(9);
    let manifest_length = b.u64()?;
    let manifest = b.take(manifest_length)?.to_vec();
    let tensors = u64::from(weight_count);
    budget.charge(
        [
            1 + tensors,
            0,
            1 + tensors + manifest_length.div_ceil(32),
            0,
        ],
        "manifest",
    )?;
    check_manifest(
        &manifest,
        profile,
        &signature,
        &source_sha256,
        &values,
        input_count,
        weight_count,
    )?;
    let n = count(&mut b, budget, CAP_WEIGHTS, 12, "weights", "11")?;
    let mut bindings = Vec::with_capacity(n as usize);
    for _ in 0..n {
        bindings.push(OnnxGraphWeightBinding {
            value: b.u32()?,
            tensor: b.u32()?,
            lineage: b.u32()?,
        });
    }
    if n != u64::from(weight_count)
        || bindings.iter().enumerate().any(|(k, binding)| {
            u64::from(binding.value) != u64::from(input_count) + k as u64
                || binding.tensor as usize != k
        })
    {
        return rule("11 weight bindings");
    }
    if bindings.iter().any(|binding| binding.lineage != 0) {
        return rule("11 lineage (open decision A)");
    }
    b.done(9)?;

    // Section 10, provenance.
    let mut b = body(10);
    let (_, schema_table) = read_hash(&mut b, "onnx-schema-table", profile.version)?;
    if schema_table != profile.schema_ref {
        return rule("12 schema_table differs from the profile's schema_ref");
    }
    let n = count(&mut b, budget, CAP_PASSES, 8, "passes", "12")?;
    let mut passes = Vec::with_capacity(n as usize);
    for _ in 0..n {
        passes.push((b.u32()?, b.u32()?));
    }
    if passes.as_slice() != ONNX_GRAPH_PASSES.as_slice() {
        return rule("12 passes are not the v1 pass list");
    }
    let n = count(&mut b, budget, CAP_BINDINGS, 11, "bindings", "12")?;
    let mut specialisation: Vec<(String, u64)> = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let symbol = read_text(
            &mut b,
            budget,
            "bindings",
            0,
            1,
            128,
            printable,
            "12 binding symbol",
        )?;
        let value = b.u64()?;
        if value < 1 {
            return rule("12 binding value");
        }
        specialisation.push((symbol, value));
    }
    if specialisation.windows(2).any(|pair| match pair {
        [left, right] => left.0.as_bytes() >= right.0.as_bytes(),
        _ => false,
    }) {
        return rule("12 bindings not ascending");
    }
    b.done(10)?;
    Ok(OnnxGraphHead {
        variant,
        signature,
        source_sha256,
        source_length,
        operations,
        records,
        expressions,
        values,
        input_count,
        weight_count,
        nodes,
        inputs,
        outputs,
        state,
        classes,
        manifest,
        bindings,
        schema_table,
        passes,
        specialisation,
    })
}

/// The embedded manifest against grammar 11, byte by byte in the oracle's order, then through the
/// manifest codec itself.
#[allow(clippy::too_many_arguments)]
fn check_manifest(
    manifest: &[u8],
    profile: &ProfileDescriptor,
    signature: &ContentHash,
    source_sha256: &[u8; 32],
    values: &[OnnxGraphValue],
    input_count: u32,
    weight_count: u32,
) -> Parsed<()> {
    let mut r = Reader::new(manifest);
    if r.take(31)? != b"tentaforge-execution-manifest/2".as_slice()
        || r.take(8)? != b"TFA-MAN2".as_slice()
        || r.u32()? != 2
    {
        return rule("11 manifest header");
    }
    let name: [u8; 32] = r.array()?;
    let length = r.u32()? as usize;
    let version = r.u32()?;
    let named = name.get(..length.min(32)).unwrap_or(&[]);
    let tail = name.get(length.min(32)..).unwrap_or(&[]);
    if named != ONNX_GRAPH_PROFILE_NAME.as_bytes()
        || tail.iter().any(|byte| *byte != 0)
        || version != profile.version
    {
        return rule("11 manifest profile");
    }
    if r.take(72)? != hash72(&profile.body_hash).as_slice()
        || r.take(72)? != hash72(&profile.schema_ref).as_slice()
    {
        return rule("11 manifest profile hashes");
    }
    let source = onnx_graph_source_hash(*source_sha256)
        .map_err(|_| OnnxGraphRefusal::Grammar("11 model_snapshot_hash".to_owned()))?;
    if r.take(72)? != hash72(&source).as_slice() {
        return rule("11 model_snapshot_hash");
    }
    let id_length = r.u16()?;
    if r.take(u64::from(id_length))? != b"onnx-graph-weights".as_slice()
        || r.u32()? != 1
        || r.take(72)? != hash72(signature).as_slice()
    {
        return rule("11 binding schema");
    }
    let schedule = content_hash(
        "tentaforge-execution-schedule",
        1,
        Sha256::digest(
            [
                b"tentaforge-execution-schedule/1".as_slice(),
                &0_u32.to_le_bytes(),
            ]
            .concat(),
        )
        .into(),
    )
    .map_err(|_| OnnxGraphRefusal::Grammar("11 schedule".to_owned()))?;
    if r.u32()? != 0 || r.take(72)? != hash72(&schedule).as_slice() {
        return rule("11 schedule");
    }
    let spans = r.u32()?;
    let tensors = r.u32()?;
    let sections = r.u32()?;
    let regions = r.u32()?;
    if spans != u32::from(weight_count != 0)
        || tensors != weight_count
        || sections != 0
        || regions != 0
    {
        return rule("11 manifest record counts");
    }
    let span = if spans == 1 {
        Some((
            r.u32()?,
            r.u32()?,
            r.u64()?,
            r.u64()?,
            r.u64()?,
            r.array::<72>()?,
        ))
    } else {
        None
    };
    let mut end = 0_u64;
    let mut extents: Vec<(u64, u64, [u8; 72])> = Vec::with_capacity((tensors as usize).min(4096));
    for k in 0..tensors {
        let role = r.u32()?;
        let name_length = r.u16()?;
        let tensor_name = r.take(u64::from(name_length))?;
        let rank = r.u16()?;
        if u64::from(rank) * 8 > r.left() {
            return rule(PAST_END);
        }
        let mut dims = Vec::with_capacity(usize::from(rank));
        for _ in 0..rank {
            dims.push(r.u64()?);
        }
        let encoding = r.u32()?;
        let span_index = r.u32()?;
        let offset = r.u64()?;
        let length = r.u64()?;
        let alignment = r.u64()?;
        let leaf_count = r.u32()?;
        if u64::from(leaf_count) * 32 > r.left() {
            return rule(PAST_END);
        }
        let mut leaves = Vec::with_capacity(leaf_count as usize);
        for _ in 0..leaf_count {
            leaves.push(r.array::<32>()?);
        }
        let tensor_hash: [u8; 72] = r.array()?;
        let provenance_length = r.u16()?;
        let provenance = r.take(u64::from(provenance_length))?;
        let Some(value) = values.get((input_count + k) as usize) else {
            return rule("11 manifest tensor");
        };
        let statics: Vec<u64> = value
            .dimensions
            .iter()
            .map(|d| match d {
                OnnxGraphDimension::Static(e) => *e,
                _ => 0,
            })
            .collect();
        let width = onnx_graph_dtype_width(value.dtype).unwrap_or(1);
        let expected_offset = if k == 0 { 0 } else { round64(end) };
        let expected_length = checked_product(dims.iter().copied(), width);
        let expected_hash = crate::tensor_tree_hash(length, &leaves)
            .ok()
            .map(|hash| hash72(&hash));
        let ok = role == 0
            && tensor_name == format!("w{k:08}").as_bytes()
            && dims == statics
            && encoding == onnx_graph_weight_encoding(value.dtype)
            && span_index == 0
            && offset == expected_offset
            && expected_length == Some(length)
            && alignment == 64
            && leaf_count as u64 == length.div_ceil(TREE_CHUNK_BYTES)
            && expected_hash == Some(tensor_hash)
            && std::str::from_utf8(provenance).is_ok_and(provenance_ok);
        if !ok {
            return rule("11 manifest tensor");
        }
        end = offset + length;
        extents.push((offset, length, tensor_hash));
    }
    if let Some((ordinal, kind, arena_offset, span_length, alignment, span_hash)) = span {
        extents.sort_by_key(|extent| extent.0);
        let mut hasher = Sha256::new();
        hasher.update(b"tentaforge-model-span/2\0");
        hasher.update(0_u32.to_le_bytes());
        hasher.update(round64(end).to_le_bytes());
        hasher.update((extents.len() as u64).to_le_bytes());
        for (offset, length, hash) in &extents {
            hasher.update(offset.to_le_bytes());
            hasher.update(length.to_le_bytes());
            hasher.update(hash);
        }
        let expected = content_hash("tentaforge-model-span", 2, hasher.finalize().into())
            .map(|hash| hash72(&hash))
            .ok();
        if (ordinal, kind, arena_offset, span_length, alignment) != (0, 0, 0, round64(end), 64)
            || expected != Some(span_hash)
        {
            return rule("11 manifest span");
        }
    }
    if r.left() != 0 {
        return rule("11 manifest trailing bytes");
    }
    if round64(end) > ONNX_GRAPH_ARENA_CAP {
        return rule("11 manifest arena cap");
    }
    match ExecutionManifest::decode(manifest) {
        Ok(decoded) if decoded.tensors.len() as u64 == u64::from(weight_count) => Ok(()),
        _ => rule("11 manifest codec"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_head_cap_is_derived_from_the_worker_frame() {
        assert_eq!(ONNX_GRAPH_FRAME_OVERHEAD, 12_928);
        assert_eq!(ONNX_GRAPH_HEAD_CAP, 67_100_032);
    }

    #[test]
    fn provenance_digits_have_no_leading_zero() {
        assert!(provenance_ok("onnx-initializer 0"));
        assert!(provenance_ok("onnx-constant 17"));
        assert!(!provenance_ok("onnx-initializer 00"));
        assert!(!provenance_ok("onnx-initializer "));
        assert!(!provenance_ok("onnx-weight 1"));
    }

    #[test]
    fn a_builder_takes_sections_only_in_order_and_has_no_identity_before_ten() {
        let mut builder = OnnxGraphHeadBuilder::new(0);
        assert!(builder.push(2, &[]).is_err());
        assert!(builder.push(1, &[1, 2, 3]).is_ok());
        assert_eq!(builder.sections(), 1);
        assert_eq!(builder.bytes().len() % 8, 0);
        assert!(builder.clone().finish().is_err());
    }
}
