// =============================================================================
// File: schema.rs
// Description: JSON Schema compiled to a byte-incremental recognizer, and the unsatisfiability a
//              schema is refused for before a single token is produced.
// Example: let recognizer = JsonSchema::parse(text, &limits)?.recognizer(kind, &limits)?;
// =============================================================================

//! Three of the six constrained forms of chapter 20 end up here. JSON mode is
//! [`JsonSchema::any`] — the schema that admits any JSON value — so "JSON mode" and "JSON Schema"
//! cannot disagree about what JSON is, because there is one machine and one definition. A tool
//! schema is the schema of the call object, compiled the same way; [`crate::tools`] builds the
//! document and this module compiles it.
//!
//! ## Why it is incremental
//!
//! The recognizer is asked, once per candidate token, whether that token's bytes can continue the
//! output. There are tens of thousands of candidates per step. So the machine holds a *position* —
//! a stack of open containers and a cursor inside the current scalar — and advances it one byte at
//! a time. It never re-reads what it has already accepted, and it never holds the document. Forking
//! it is cloning a small stack; the compiled schema behind it is shared.
//!
//! ## Why an unknown keyword is a refusal
//!
//! [`JsonSchema::compile`] takes a closed set of keywords and refuses anything else, including
//! `pattern`. Silently ignoring a keyword is the worst available behaviour: a caller that wrote
//! `maxLength: 40` and got a four-thousand-character answer was told their output was bounded and
//! it was not. `pattern` gets its own refusal naming [`crate::ConstraintKind::Regex`], because that
//! is the form that does implement it.
//!
//! ## What "unsatisfiable" means here
//!
//! A node that nothing satisfies is not an error by itself — `{"properties": {"x": false}}` is a
//! perfectly good schema for an object that never has an `x`. It becomes a refusal exactly where it
//! makes the *whole* schema admit nothing: at the root, under a `required` property, under `items`
//! with `minItems >= 1`, or as every branch of an `anyOf`. That is
//! [`crate::ConstraintRefusal::Unsatisfiable`], raised while compiling, which is the card's
//! `unsatisfiable_schema_is_error`: no fragment of output is produced, because compilation happens
//! before the first mask.
//!
//! ## Two deliberate narrowings
//!
//! An `enum` or `const` constrains the output to the *compact* spelling of each permitted value
//! (see [`crate::json::JsonValue::to_compact_json`]), and `type: "integer"` admits the plain-digit
//! spelling and not the exponential one. Both admit a subset of what JSON Schema admits. Narrowing
//! is safe — every output the engine allows still satisfies the schema — and it is the only
//! direction a byte-at-a-time matcher can go.

use crate::constraint::{ByteRecognizer, ConstraintKind};
use crate::error::{ConstraintRefusal, ConstraintResult};
use crate::json::{JsonValue, parse_json};
use crate::limits::{Budget, GrammarLimits, LimitKind};
use std::sync::Arc;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::canonical::CanonicalWriter;

/// The schema version of the compiled-schema encoding, which is what its digest is taken under.
pub const JSON_SCHEMA_PROGRAM_VERSION: u32 = 1;

/// The keywords this engine implements. Anything outside it is refused rather than ignored.
const SUPPORTED_KEYWORDS: &[&str] = &[
    "type",
    "enum",
    "const",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "anyOf",
    "title",
    "description",
    "$comment",
];

/// The keywords that constrain nothing and are carried for the reader.
const ANNOTATION_KEYWORDS: &[&str] = &["title", "description", "$comment"];

fn malformed(reason: &'static str) -> ConstraintRefusal {
    // The schema tree has no byte offsets once it is parsed, so the offset is the start of the
    // document and the reason names the keyword instead.
    ConstraintRefusal::Malformed {
        kind: ConstraintKind::JsonSchema,
        at: 0,
        reason,
    }
}

fn unsatisfiable(reason: &'static str) -> ConstraintRefusal {
    ConstraintRefusal::Unsatisfiable {
        kind: ConstraintKind::JsonSchema,
        reason,
    }
}

// ---- the compiled schema -----------------------------------------------------------------------

/// Which JSON types a node admits, as a bitset.
///
/// `integer` is a bit of its own rather than a flag on `number`, because `type: ["integer"]` and
/// `type: ["number"]` are different constraints and collapsing them loses the difference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TypeSet(u8);

impl TypeSet {
    const NULL: u8 = 1 << 0;
    const BOOLEAN: u8 = 1 << 1;
    const NUMBER: u8 = 1 << 2;
    const INTEGER: u8 = 1 << 3;
    const STRING: u8 = 1 << 4;
    const ARRAY: u8 = 1 << 5;
    const OBJECT: u8 = 1 << 6;
    const EVERY: u8 = 0b0111_1111;

    const fn any() -> Self {
        Self(Self::EVERY)
    }

    const fn none() -> Self {
        Self(0)
    }

    const fn has(self, bit: u8) -> bool {
        self.0 & bit != 0
    }

    const fn is_empty(self) -> bool {
        self.0 == 0
    }

    const fn allows_number(self) -> bool {
        self.0 & (Self::NUMBER | Self::INTEGER) != 0
    }

    /// Whether only whole numbers are admitted.
    const fn integers_only(self) -> bool {
        self.has(Self::INTEGER) && !self.has(Self::NUMBER)
    }

    fn bit_for(name: &str) -> Option<u8> {
        match name {
            "null" => Some(Self::NULL),
            "boolean" => Some(Self::BOOLEAN),
            "number" => Some(Self::NUMBER),
            "integer" => Some(Self::INTEGER),
            "string" => Some(Self::STRING),
            "array" => Some(Self::ARRAY),
            "object" => Some(Self::OBJECT),
            _ => None,
        }
    }

    /// Whether a whole value is of an admitted type. Used to filter `enum` members.
    fn admits(self, value: &JsonValue) -> bool {
        match value {
            JsonValue::Null => self.has(Self::NULL),
            JsonValue::Bool(_) => self.has(Self::BOOLEAN),
            JsonValue::Number(_) => {
                self.has(Self::NUMBER) || (self.has(Self::INTEGER) && value.is_integral())
            }
            JsonValue::String(_) => self.has(Self::STRING),
            JsonValue::Array(_) => self.has(Self::ARRAY),
            JsonValue::Object(_) => self.has(Self::OBJECT),
        }
    }
}

/// What an object does with a member its `properties` do not name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Additional {
    /// `additionalProperties: false`. An undeclared key is refused as it is spelled.
    Deny,
    /// `additionalProperties: true`, or absent. Any JSON value under any key.
    Any,
    /// `additionalProperties: {...}`. Any key, that schema for the value.
    Schema(u32),
}

/// One compiled schema node.
#[derive(Clone, Debug)]
struct Node {
    types: TypeSet,
    /// The compact spellings an `enum` or `const` permits. Empty means no literal constraint.
    literals: Vec<Vec<u8>>,
    min_length: Option<u64>,
    max_length: Option<u64>,
    minimum: Option<f64>,
    maximum: Option<f64>,
    items: Option<u32>,
    min_items: Option<u64>,
    max_items: Option<u64>,
    /// Declared properties, in declaration order.
    properties: Vec<(String, u32)>,
    /// Indices into [`Self::properties`] that `required` names.
    required_declared: Vec<usize>,
    /// Names `required` names that `properties` does not declare.
    required_free: Vec<String>,
    additional: Additional,
    /// The alternatives of an `anyOf`. Empty means this is not one.
    any_of: Vec<u32>,
    /// Why nothing satisfies this node, when nothing does.
    unsatisfiable: Option<&'static str>,
}

impl Node {
    fn any() -> Self {
        Self {
            types: TypeSet::any(),
            literals: Vec::new(),
            min_length: None,
            max_length: None,
            minimum: None,
            maximum: None,
            items: None,
            min_items: None,
            max_items: None,
            properties: Vec::new(),
            required_declared: Vec::new(),
            required_free: Vec::new(),
            additional: Additional::Any,
            any_of: Vec::new(),
            unsatisfiable: None,
        }
    }

    /// A node nothing satisfies. Its type set is empty, so the recognizer refuses the first byte of
    /// any value governed by it without a second rule having to say so.
    fn nothing(reason: &'static str) -> Self {
        Self {
            types: TypeSet::none(),
            unsatisfiable: Some(reason),
            ..Self::any()
        }
    }

    const fn is_unsatisfiable(&self) -> bool {
        self.unsatisfiable.is_some()
    }

    /// The schema governing the value under a key the `properties` do not declare.
    ///
    /// [`Additional::Deny`] never reaches this: a key that is not declared is refused as it is
    /// spelled, so there is no undeclared value for it to govern. It answers the any-node so the
    /// function is total, and the refusal stays where it belongs.
    const fn additional_value_node(&self, any_node: u32) -> u32 {
        match self.additional {
            Additional::Any | Additional::Deny => any_node,
            Additional::Schema(node) => node,
        }
    }
}

/// The arena of compiled nodes plus the root.
#[derive(Clone, Debug)]
struct Program {
    nodes: Vec<Node>,
    root: u32,
    /// The node that admits any JSON value, for `additionalProperties: true`.
    any_node: u32,
}

impl Program {
    fn node(&self, index: u32) -> ConstraintResult<&Node> {
        self.nodes
            .get(index as usize)
            .ok_or(malformed("names a schema node that was never compiled"))
    }
}

/// A compiled JSON Schema.
///
/// Cheap to clone: the arena is shared, and a recognizer built from it holds only its own position.
#[derive(Clone, Debug)]
pub struct JsonSchema {
    program: Arc<Program>,
}

impl JsonSchema {
    /// The schema that admits any JSON value. This is what JSON mode is.
    #[must_use]
    pub fn any() -> Self {
        Self {
            program: Arc::new(Program {
                nodes: vec![Node::any()],
                root: 0,
                any_node: 0,
            }),
        }
    }

    /// Compiles a schema document, refusing one that nothing satisfies.
    pub fn compile(document: &JsonValue, limits: &GrammarLimits) -> ConstraintResult<Self> {
        let mut nodes: Vec<Node> = Vec::new();
        let any_node = push_node(&mut nodes, Node::any(), limits)?;
        let root = compile_node(document, &mut nodes, 1, limits)?;
        let root_node = nodes
            .get(root as usize)
            .ok_or(malformed("names a schema node that was never compiled"))?;
        if let Some(reason) = root_node.unsatisfiable {
            return Err(unsatisfiable(reason));
        }
        Ok(Self {
            program: Arc::new(Program {
                nodes,
                root,
                any_node,
            }),
        })
    }

    /// Compiles a schema from its text.
    pub fn parse(text: &str, limits: &GrammarLimits) -> ConstraintResult<Self> {
        let document = parse_json(text, limits)?;
        Self::compile(&document, limits)
    }

    /// Builds the recognizer, tagged with which of the three kinds asked for it.
    ///
    /// The other three kinds are refused. A regex constraint reported as a schema recognizer would
    /// name the wrong form in every refusal it produced.
    pub fn recognizer(
        &self,
        kind: ConstraintKind,
        limits: &GrammarLimits,
    ) -> ConstraintResult<SchemaRecognizer> {
        match kind {
            ConstraintKind::JsonSchema | ConstraintKind::JsonMode | ConstraintKind::ToolSchema => {}
            ConstraintKind::Regex | ConstraintKind::ContextFreeGrammar | ConstraintKind::Ebnf => {
                return Err(malformed(
                    "asks for a schema recognizer under a form that is not a JSON one",
                ));
            }
        }
        let mut recognizer = SchemaRecognizer {
            kind,
            schema: self.clone(),
            limits: *limits,
            machines: vec![Machine::start(self.program.root)],
        };
        recognizer.normalize()?;
        Ok(recognizer)
    }

    /// The canonical digest of the compiled schema.
    ///
    /// Every field of every node enters it, so two schemas that differ anywhere — including in a
    /// bound that only shows up on the thousandth character — are two different cache entries.
    pub fn digest(&self) -> ConstraintResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(JSON_SCHEMA_PROGRAM_VERSION);
        writer.u32(self.program.root);
        writer.u32(self.program.any_node);
        writer.list(self.program.nodes.len());
        for node in &self.program.nodes {
            write_node(node, &mut writer);
        }
        let domain = SchemaId::new("structured-output-json-schema", JSON_SCHEMA_PROGRAM_VERSION)?;
        Ok(writer.hash(domain)?)
    }
}

fn write_node(node: &Node, writer: &mut CanonicalWriter) {
    writer.u32(u32::from(node.types.0));
    writer.list(node.literals.len());
    for literal in &node.literals {
        writer.bytes(literal);
    }
    write_optional_u64(node.min_length, writer);
    write_optional_u64(node.max_length, writer);
    write_optional_f64(node.minimum, writer);
    write_optional_f64(node.maximum, writer);
    match node.items {
        Some(index) => {
            writer.u32(1);
            writer.u32(index);
        }
        None => writer.u32(0),
    }
    write_optional_u64(node.min_items, writer);
    write_optional_u64(node.max_items, writer);
    writer.list(node.properties.len());
    for (name, index) in &node.properties {
        writer.text(name);
        writer.u32(*index);
    }
    writer.list(node.required_declared.len());
    for index in &node.required_declared {
        writer.u64(*index as u64);
    }
    writer.list(node.required_free.len());
    for name in &node.required_free {
        writer.text(name);
    }
    match node.additional {
        Additional::Deny => writer.u32(0),
        Additional::Any => writer.u32(1),
        Additional::Schema(index) => {
            writer.u32(2);
            writer.u32(index);
        }
    }
    writer.list(node.any_of.len());
    for index in &node.any_of {
        writer.u32(*index);
    }
    match node.unsatisfiable {
        Some(reason) => {
            writer.u32(1);
            writer.text(reason);
        }
        None => writer.u32(0),
    }
}

fn write_optional_u64(value: Option<u64>, writer: &mut CanonicalWriter) {
    match value {
        Some(value) => {
            writer.u32(1);
            writer.u64(value);
        }
        None => writer.u32(0),
    }
}

fn write_optional_f64(value: Option<f64>, writer: &mut CanonicalWriter) {
    match value {
        Some(value) => {
            writer.u32(1);
            // The bit pattern rather than a rounded decimal: a bound that differs in the last bit
            // is a different bound and must be a different digest.
            writer.u64(value.to_bits());
        }
        None => writer.u32(0),
    }
}

// ---- compilation --------------------------------------------------------------------------------

fn push_node(nodes: &mut Vec<Node>, node: Node, limits: &GrammarLimits) -> ConstraintResult<u32> {
    let next =
        (nodes.len() as u64)
            .checked_add(1)
            .ok_or(ConstraintRefusal::ArithmeticOverflow {
                subject: "a schema node count",
            })?;
    limits.admit(LimitKind::Rules, next)?;
    nodes.push(node);
    u32::try_from(nodes.len().saturating_sub(1)).map_err(|_| {
        ConstraintRefusal::ArithmeticOverflow {
            subject: "a schema node index",
        }
    })
}

fn compile_node(
    document: &JsonValue,
    nodes: &mut Vec<Node>,
    depth: u64,
    limits: &GrammarLimits,
) -> ConstraintResult<u32> {
    limits.admit(LimitKind::NestingDepth, depth)?;
    let members = match document {
        // A boolean is a schema in its own right: `true` admits everything, `false` admits nothing.
        JsonValue::Bool(true) => return push_node(nodes, Node::any(), limits),
        JsonValue::Bool(false) => {
            return push_node(
                nodes,
                Node::nothing("is written as the boolean schema `false`"),
                limits,
            );
        }
        JsonValue::Object(members) => members,
        JsonValue::Null | JsonValue::Number(_) | JsonValue::String(_) | JsonValue::Array(_) => {
            return Err(malformed(
                "spells a schema that is neither an object nor a boolean",
            ));
        }
    };

    let mut node = Node::any();
    let mut declared_type: Option<TypeSet> = None;
    let mut literal_values: Option<Vec<JsonValue>> = None;
    let mut constraining_keyword = false;
    let mut any_of_document: Option<&Vec<JsonValue>> = None;
    let mut required_names: Vec<String> = Vec::new();
    let mut properties_document: Option<&Vec<(String, JsonValue)>> = None;
    let mut items_document: Option<&JsonValue> = None;
    let mut additional_document: Option<&JsonValue> = None;

    for (name, value) in members {
        if name == "pattern" {
            return Err(malformed(
                "names `pattern`, which this engine does not implement; a regular expression is \
                 asked for as a regex constraint, not as a schema keyword",
            ));
        }
        if !SUPPORTED_KEYWORDS.contains(&name.as_str()) {
            return Err(malformed(
                "names a schema keyword this engine does not implement, and ignoring one would \
                 produce output the caller believes is constrained",
            ));
        }
        if ANNOTATION_KEYWORDS.contains(&name.as_str()) {
            continue;
        }
        if name != "anyOf" {
            constraining_keyword = true;
        }
        match name.as_str() {
            "type" => declared_type = Some(compile_type(value)?),
            "enum" => {
                let members = value
                    .as_array()
                    .ok_or(malformed("spells `enum` as something that is not an array"))?;
                limits.admit(LimitKind::Symbols, members.len() as u64)?;
                if members.is_empty() {
                    return Err(unsatisfiable("lists an empty set of permitted values"));
                }
                literal_values = Some(members.to_vec());
            }
            "const" => literal_values = Some(vec![value.clone()]),
            "properties" => {
                let JsonValue::Object(declared) = value else {
                    return Err(malformed(
                        "spells `properties` as something that is not an object",
                    ));
                };
                properties_document = Some(declared);
            }
            "required" => {
                let names = value.as_array().ok_or(malformed(
                    "spells `required` as something that is not an array",
                ))?;
                limits.admit(LimitKind::Symbols, names.len() as u64)?;
                for entry in names {
                    let name = entry
                        .as_str()
                        .ok_or(malformed("lists a `required` entry that is not a string"))?;
                    if required_names.iter().any(|seen| seen == name) {
                        return Err(malformed("lists one `required` property twice"));
                    }
                    required_names.push(name.to_owned());
                }
            }
            "additionalProperties" => additional_document = Some(value),
            "items" => items_document = Some(value),
            "minItems" => node.min_items = Some(compile_count(value, limits)?),
            "maxItems" => node.max_items = Some(compile_count(value, limits)?),
            "minLength" => node.min_length = Some(compile_count(value, limits)?),
            "maxLength" => node.max_length = Some(compile_count(value, limits)?),
            "minimum" => node.minimum = Some(compile_bound(value)?),
            "maximum" => node.maximum = Some(compile_bound(value)?),
            "anyOf" => {
                let branches = value.as_array().ok_or(malformed(
                    "spells `anyOf` as something that is not an array",
                ))?;
                limits.admit(LimitKind::Symbols, branches.len() as u64)?;
                if branches.is_empty() {
                    return Err(unsatisfiable("offers an empty choice of alternatives"));
                }
                let JsonValue::Array(alternatives) = value else {
                    return Err(malformed(
                        "spells `anyOf` as something that is not an array",
                    ));
                };
                any_of_document = Some(alternatives);
            }
            _ => {
                return Err(malformed(
                    "names a schema keyword this engine does not implement, and ignoring one would \
                     produce output the caller believes is constrained",
                ));
            }
        }
    }

    // `anyOf` is not composed with siblings. Composing it would mean intersecting a choice with a
    // constraint at every byte, and an engine that silently applied only one of the two would be
    // exactly the "constrained output that is not constrained" this crate exists to prevent.
    if let Some(branches) = any_of_document {
        if constraining_keyword {
            return Err(malformed(
                "combines `anyOf` with sibling constraints, which this engine does not compose",
            ));
        }
        let mut alternatives = Vec::new();
        for branch in branches {
            let index = compile_node(branch, nodes, depth.saturating_add(1), limits)?;
            let unsatisfiable_branch = nodes
                .get(index as usize)
                .ok_or(malformed("names a schema node that was never compiled"))?
                .is_unsatisfiable();
            if !unsatisfiable_branch {
                alternatives.push(index);
            }
        }
        if alternatives.is_empty() {
            return push_node(
                nodes,
                Node::nothing("offers only alternatives that nothing satisfies"),
                limits,
            );
        }
        let mut choice = Node::any();
        choice.any_of = alternatives;
        return push_node(nodes, choice, limits);
    }

    node.types = declared_type.unwrap_or_else(TypeSet::any);
    if node.types.is_empty() {
        return push_node(
            nodes,
            Node::nothing("lists an empty set of permitted types"),
            limits,
        );
    }

    // ---- the bounds that contradict each other ---------------------------------------------
    if let (Some(low), Some(high)) = (node.min_length, node.max_length)
        && low > high
    {
        return Err(unsatisfiable(
            "declares a minimum length above its maximum length",
        ));
    }
    if let (Some(low), Some(high)) = (node.min_items, node.max_items)
        && low > high
    {
        return Err(unsatisfiable(
            "declares a minimum item count above its maximum item count",
        ));
    }
    if let (Some(low), Some(high)) = (node.minimum, node.maximum) {
        if low > high {
            return Err(unsatisfiable("declares a minimum above its maximum"));
        }
        if node.types.integers_only() && low.ceil() > high.floor() {
            return Err(unsatisfiable(
                "permits no whole number between its minimum and its maximum",
            ));
        }
    }

    // ---- enum and const --------------------------------------------------------------------
    if let Some(values) = literal_values {
        let mut literals: Vec<Vec<u8>> = Vec::new();
        for value in &values {
            if node.types.admits(value) {
                let spelling = value.to_compact_json().into_bytes();
                if !literals.contains(&spelling) {
                    literals.push(spelling);
                }
            }
        }
        if literals.is_empty() {
            if values.len() == 1 {
                return Err(unsatisfiable(
                    "fixes a constant of a type it does not permit",
                ));
            }
            return Err(unsatisfiable(
                "lists no permitted value of a permitted type",
            ));
        }
        node.literals = literals;
    }

    // ---- items -----------------------------------------------------------------------------
    if let Some(document) = items_document {
        let index = compile_node(document, nodes, depth.saturating_add(1), limits)?;
        let item_unsatisfiable = nodes
            .get(index as usize)
            .ok_or(malformed("names a schema node that was never compiled"))?
            .is_unsatisfiable();
        if item_unsatisfiable && node.min_items.is_some_and(|count| count > 0) {
            return Err(unsatisfiable("requires array items that nothing satisfies"));
        }
        node.items = Some(index);
    }

    // ---- additionalProperties ---------------------------------------------------------------
    node.additional = match additional_document {
        None => Additional::Any,
        Some(JsonValue::Bool(true)) => Additional::Any,
        Some(JsonValue::Bool(false)) => Additional::Deny,
        Some(document) => {
            let index = compile_node(document, nodes, depth.saturating_add(1), limits)?;
            Additional::Schema(index)
        }
    };

    // ---- properties -------------------------------------------------------------------------
    if let Some(document) = properties_document {
        limits.admit(LimitKind::Symbols, document.len() as u64)?;
        for (name, value) in document {
            if node.properties.iter().any(|(seen, _)| seen == name) {
                return Err(malformed("declares one property twice"));
            }
            let index = compile_node(value, nodes, depth.saturating_add(1), limits)?;
            node.properties.push((name.clone(), index));
        }
    }

    // ---- required ------------------------------------------------------------------------------
    for name in &required_names {
        match node.properties.iter().position(|(seen, _)| seen == name) {
            Some(position) => {
                let index = node
                    .properties
                    .get(position)
                    .map(|(_, index)| *index)
                    .ok_or(malformed("names a property that was never compiled"))?;
                let property_unsatisfiable = nodes
                    .get(index as usize)
                    .ok_or(malformed("names a schema node that was never compiled"))?
                    .is_unsatisfiable();
                if property_unsatisfiable {
                    return Err(unsatisfiable("requires a property that nothing satisfies"));
                }
                node.required_declared.push(position);
            }
            None => {
                if node.additional == Additional::Deny {
                    return Err(unsatisfiable("requires a property it forbids"));
                }
                node.required_free.push(name.clone());
            }
        }
    }
    // A required property means the value has to be an object, and an object type that was not
    // permitted makes the whole node unsatisfiable rather than quietly ignoring `required`.
    if !required_names.is_empty() && !node.types.has(TypeSet::OBJECT) {
        return Err(unsatisfiable(
            "requires properties of a value it does not permit to be an object",
        ));
    }

    push_node(nodes, node, limits)
}

fn compile_type(value: &JsonValue) -> ConstraintResult<TypeSet> {
    let mut bits = 0_u8;
    match value {
        JsonValue::String(name) => {
            bits |= TypeSet::bit_for(name)
                .ok_or(malformed("names a `type` JSON Schema does not have"))?;
        }
        JsonValue::Array(names) => {
            for entry in names {
                let name = entry
                    .as_str()
                    .ok_or(malformed("lists a `type` entry that is not a string"))?;
                bits |= TypeSet::bit_for(name)
                    .ok_or(malformed("names a `type` JSON Schema does not have"))?;
            }
        }
        JsonValue::Null | JsonValue::Bool(_) | JsonValue::Number(_) | JsonValue::Object(_) => {
            return Err(malformed(
                "spells `type` as neither a string nor an array of strings",
            ));
        }
    }
    Ok(TypeSet(bits))
}

fn compile_count(value: &JsonValue, limits: &GrammarLimits) -> ConstraintResult<u64> {
    let number = value.as_number().ok_or(malformed(
        "spells a count keyword as something that is not a number",
    ))?;
    if !number.is_finite() || number < 0.0 || number.fract() != 0.0 {
        return Err(malformed(
            "spells a count keyword as something that is not a whole number of at least zero",
        ));
    }
    if number > limits.allowance(LimitKind::RepetitionCount) as f64 {
        return Err(ConstraintRefusal::LimitExceeded {
            limit: LimitKind::RepetitionCount,
            requested: number as u64,
            allowed: limits.allowance(LimitKind::RepetitionCount),
        });
    }
    Ok(number as u64)
}

fn compile_bound(value: &JsonValue) -> ConstraintResult<f64> {
    let number = value.as_number().ok_or(malformed(
        "spells a bound as something that is not a number",
    ))?;
    if !number.is_finite() {
        return Err(malformed("spells a bound that is not a finite number"));
    }
    Ok(number)
}

// ---- the machine ---------------------------------------------------------------------------------

/// Which literal word is being read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Word {
    Null,
    True,
    False,
}

impl Word {
    const fn text(self) -> &'static [u8] {
        match self {
            Self::Null => b"null",
            Self::True => b"true",
            Self::False => b"false",
        }
    }

    const fn code(self) -> u32 {
        match self {
            Self::Null => 0,
            Self::True => 1,
            Self::False => 2,
        }
    }
}

/// Where a number is, byte by byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumberState {
    /// After `-`, before any digit.
    Minus,
    /// The integer part is exactly `0`.
    Zero,
    /// Inside the digits of the integer part.
    IntDigits,
    /// After `.`, before any fraction digit.
    DotWait,
    /// Inside the fraction digits.
    FracDigits,
    /// After `e` or `E`.
    ExpStart,
    /// After the exponent sign, before any exponent digit.
    ExpDigitWait,
    /// Inside the exponent digits.
    ExpDigits,
}

impl NumberState {
    /// Whether the number could end here. `-`, `1.` and `1e` are not numbers.
    const fn can_end(self) -> bool {
        matches!(
            self,
            Self::Zero | Self::IntDigits | Self::FracDigits | Self::ExpDigits
        )
    }

    const fn code(self) -> u32 {
        match self {
            Self::Minus => 0,
            Self::Zero => 1,
            Self::IntDigits => 2,
            Self::DotWait => 3,
            Self::FracDigits => 4,
            Self::ExpStart => 5,
            Self::ExpDigitWait => 6,
            Self::ExpDigits => 7,
        }
    }

    /// The state after `byte`, or nothing when `byte` does not continue the number.
    ///
    /// Nothing is not the same as a refusal: it means the number ended and `byte` belongs to
    /// whatever comes after it. The caller decides, because only the caller knows whether the
    /// number was allowed to end.
    fn accepts(self, byte: u8, integers_only: bool) -> Option<Self> {
        let digit = byte.is_ascii_digit();
        match self {
            Self::Minus => match byte {
                b'0' => Some(Self::Zero),
                b'1'..=b'9' => Some(Self::IntDigits),
                _ => None,
            },
            Self::Zero => match byte {
                b'.' if !integers_only => Some(Self::DotWait),
                b'e' | b'E' if !integers_only => Some(Self::ExpStart),
                _ => None,
            },
            Self::IntDigits => {
                if digit {
                    Some(Self::IntDigits)
                } else {
                    match byte {
                        b'.' if !integers_only => Some(Self::DotWait),
                        b'e' | b'E' if !integers_only => Some(Self::ExpStart),
                        _ => None,
                    }
                }
            }
            Self::DotWait => digit.then_some(Self::FracDigits),
            Self::FracDigits => {
                if digit {
                    Some(Self::FracDigits)
                } else {
                    match byte {
                        b'e' | b'E' => Some(Self::ExpStart),
                        _ => None,
                    }
                }
            }
            Self::ExpStart => {
                if digit {
                    Some(Self::ExpDigits)
                } else {
                    match byte {
                        b'+' | b'-' => Some(Self::ExpDigitWait),
                        _ => None,
                    }
                }
            }
            Self::ExpDigitWait => digit.then_some(Self::ExpDigits),
            Self::ExpDigits => digit.then_some(Self::ExpDigits),
        }
    }
}

/// Where a string escape sequence is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Escape {
    /// Ordinary text.
    None,
    /// After `\`.
    Backslash,
    /// Inside `\uXXXX`: how many hex digits have been read, the value so far, and the high
    /// surrogate this is the low half of, when it is one.
    Unicode {
        digits: u8,
        value: u16,
        high: Option<u16>,
    },
    /// After a high surrogate, expecting the `\` of its low half.
    SurrogateBackslash { high: u16 },
    /// After that `\`, expecting its `u`.
    SurrogateU { high: u16 },
}

/// Where a UTF-8 sequence is, so a string cannot be closed in the middle of a character and a
/// malformed sequence cannot be accepted as text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Utf8 {
    /// Continuation bytes still expected.
    remaining: u8,
    /// The range the next byte must be in.
    low: u8,
    high: u8,
}

impl Utf8 {
    const fn idle() -> Self {
        Self {
            remaining: 0,
            low: 0,
            high: 0,
        }
    }

    const fn is_idle(self) -> bool {
        self.remaining == 0
    }

    /// The state after a lead byte, or nothing when the byte cannot lead a sequence.
    const fn lead(byte: u8) -> Option<Self> {
        match byte {
            0xC2..=0xDF => Some(Self {
                remaining: 1,
                low: 0x80,
                high: 0xBF,
            }),
            0xE0 => Some(Self {
                remaining: 2,
                low: 0xA0,
                high: 0xBF,
            }),
            0xE1..=0xEC | 0xEE..=0xEF => Some(Self {
                remaining: 2,
                low: 0x80,
                high: 0xBF,
            }),
            // Excludes the surrogate block, which UTF-8 does not encode.
            0xED => Some(Self {
                remaining: 2,
                low: 0x80,
                high: 0x9F,
            }),
            0xF0 => Some(Self {
                remaining: 3,
                low: 0x90,
                high: 0xBF,
            }),
            0xF1..=0xF3 => Some(Self {
                remaining: 3,
                low: 0x80,
                high: 0xBF,
            }),
            0xF4 => Some(Self {
                remaining: 3,
                low: 0x80,
                high: 0x8F,
            }),
            _ => None,
        }
    }

    /// The state after one continuation byte, or nothing when the byte is not one.
    const fn follow(self, byte: u8) -> Option<Self> {
        if byte < self.low || byte > self.high {
            return None;
        }
        Some(Self {
            remaining: self.remaining.saturating_sub(1),
            low: 0x80,
            high: 0xBF,
        })
    }
}

/// The state of a string body, shared by value strings and object keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StringState {
    escape: Escape,
    utf8: Utf8,
    /// Characters accepted so far, for `minLength` and `maxLength`.
    characters: u64,
}

impl StringState {
    const fn open() -> Self {
        Self {
            escape: Escape::None,
            utf8: Utf8::idle(),
            characters: 0,
        }
    }
}

/// Which property an object key matched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyBinding {
    Declared(usize),
    Free,
}

/// An open container.
#[derive(Clone, Debug, PartialEq)]
enum Container {
    Array {
        node: u32,
        /// Elements begun so far.
        count: u64,
    },
    Object {
        node: u32,
        /// Indices into the node's `properties` that have been seen.
        seen_declared: Vec<usize>,
        /// Keys seen that the node does not declare, for `required` names that are not properties.
        seen_free: Vec<Vec<u8>>,
    },
}

/// Where the machine is in the current value.
#[derive(Clone, Debug, PartialEq)]
enum Cursor {
    /// A value governed by `node` must begin. Leading whitespace is allowed.
    Value { node: u32 },
    /// The first element of an array, or its closing bracket.
    ArrayItemOrEnd { node: u32 },
    /// The first key of an object, or its closing brace.
    KeyOrEnd,
    /// A key must begin, after a comma.
    NeedKey,
    /// Inside an object key.
    Key {
        /// Declared properties whose names still have the decoded text as a prefix.
        alive: Vec<usize>,
        /// Whether an undeclared key is permitted at all.
        free: bool,
        state: StringState,
        /// The decoded key so far.
        text: Vec<u8>,
    },
    /// Between a key and its value.
    Colon { node: u32 },
    /// Inside a value the node's `enum` or `const` fixes.
    Literal {
        node: u32,
        /// Indices into the node's `literals` that still match.
        alive: Vec<usize>,
        /// Bytes matched so far.
        matched: usize,
    },
    /// Inside a string value.
    StringValue { node: u32, state: StringState },
    /// Inside a number.
    Number {
        node: u32,
        state: NumberState,
        text: Vec<u8>,
        /// The integer part so far, for the early `maximum` check. `None` once it stopped being a
        /// plain non-negative integer.
        integer: Option<u64>,
    },
    /// Inside `null`, `true` or `false`.
    Word { word: Word, matched: usize },
    /// A value has closed. The next byte separates or closes its container.
    AfterValue,
    /// The document has closed. Only whitespace may follow.
    Done,
}

/// Whether the byte is JSON whitespace.
const fn is_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

/// What one dispatch of a byte decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// The byte was consumed.
    Consumed,
    /// A lazily-ended value closed, and the byte still has to be read in the new state.
    Redispatch,
}

/// One deterministic position inside a JSON document constrained by one schema.
#[derive(Clone, Debug, PartialEq)]
struct Machine {
    stack: Vec<Container>,
    cursor: Cursor,
    /// Bytes accepted, bounded by [`LimitKind::OutputBytes`].
    bytes: u64,
}

impl Machine {
    fn start(root: u32) -> Self {
        Self {
            stack: Vec::new(),
            cursor: Cursor::Value { node: root },
            bytes: 0,
        }
    }

    fn reject(reason: &'static str) -> ConstraintRefusal {
        ConstraintRefusal::Malformed {
            kind: ConstraintKind::JsonSchema,
            at: 0,
            reason,
        }
    }

    /// The node whose value the cursor is waiting for, when it is waiting for one and that node is
    /// an `anyOf`. This is where the recognizer splits.
    fn pending_choice(&self, program: &Program) -> ConstraintResult<Option<Vec<u32>>> {
        let node = match &self.cursor {
            Cursor::Value { node } | Cursor::ArrayItemOrEnd { node } | Cursor::Colon { node } => {
                *node
            }
            Cursor::KeyOrEnd
            | Cursor::NeedKey
            | Cursor::Key { .. }
            | Cursor::Literal { .. }
            | Cursor::StringValue { .. }
            | Cursor::Number { .. }
            | Cursor::Word { .. }
            | Cursor::AfterValue
            | Cursor::Done => return Ok(None),
        };
        let branches = &program.node(node)?.any_of;
        if branches.is_empty() {
            return Ok(None);
        }
        Ok(Some(branches.clone()))
    }

    /// Replaces the node the cursor is waiting for with one alternative of its choice.
    fn take_choice(&mut self, node: u32) {
        match &mut self.cursor {
            Cursor::Value { node: slot }
            | Cursor::ArrayItemOrEnd { node: slot }
            | Cursor::Colon { node: slot } => *slot = node,
            Cursor::KeyOrEnd
            | Cursor::NeedKey
            | Cursor::Key { .. }
            | Cursor::Literal { .. }
            | Cursor::StringValue { .. }
            | Cursor::Number { .. }
            | Cursor::Word { .. }
            | Cursor::AfterValue
            | Cursor::Done => {}
        }
    }

    fn feed(
        &mut self,
        byte: u8,
        program: &Program,
        limits: &GrammarLimits,
    ) -> ConstraintResult<()> {
        self.bytes = self
            .bytes
            .checked_add(1)
            .ok_or(ConstraintRefusal::ArithmeticOverflow {
                subject: "a constrained output length",
            })?;
        limits.admit(LimitKind::OutputBytes, self.bytes)?;
        // At most two dispatches: a number or a literal can close on this byte, and the byte is
        // then read once more in the state after the value. Nothing closes twice.
        for _ in 0..2 {
            if self.step(byte, program, limits)? == Step::Consumed {
                return Ok(());
            }
        }
        Err(Self::reject("was read twice without being consumed"))
    }

    fn step(
        &mut self,
        byte: u8,
        program: &Program,
        limits: &GrammarLimits,
    ) -> ConstraintResult<Step> {
        match std::mem::replace(&mut self.cursor, Cursor::Done) {
            Cursor::Value { node } => {
                if is_whitespace(byte) {
                    self.cursor = Cursor::Value { node };
                    return Ok(Step::Consumed);
                }
                self.open_value(node, byte, program, limits)?;
                Ok(Step::Consumed)
            }
            Cursor::ArrayItemOrEnd { node } => {
                if is_whitespace(byte) {
                    self.cursor = Cursor::ArrayItemOrEnd { node };
                    return Ok(Step::Consumed);
                }
                if byte == b']' {
                    self.close_array(program)?;
                    return Ok(Step::Consumed);
                }
                self.begin_element(program)?;
                self.open_value(node, byte, program, limits)?;
                Ok(Step::Consumed)
            }
            Cursor::KeyOrEnd => {
                if is_whitespace(byte) {
                    self.cursor = Cursor::KeyOrEnd;
                    return Ok(Step::Consumed);
                }
                if byte == b'}' {
                    self.close_object(program)?;
                    return Ok(Step::Consumed);
                }
                self.open_key(byte, program)?;
                Ok(Step::Consumed)
            }
            Cursor::NeedKey => {
                if is_whitespace(byte) {
                    self.cursor = Cursor::NeedKey;
                    return Ok(Step::Consumed);
                }
                self.open_key(byte, program)?;
                Ok(Step::Consumed)
            }
            Cursor::Key {
                alive,
                free,
                state,
                text,
            } => {
                self.step_key(byte, alive, free, state, text, program, limits)?;
                Ok(Step::Consumed)
            }
            Cursor::Colon { node } => {
                if is_whitespace(byte) {
                    self.cursor = Cursor::Colon { node };
                    return Ok(Step::Consumed);
                }
                if byte != b':' {
                    return Err(Self::reject("leaves an object key without a colon"));
                }
                self.cursor = Cursor::Value { node };
                Ok(Step::Consumed)
            }
            Cursor::Literal {
                node,
                alive,
                matched,
            } => self.step_literal(byte, node, alive, matched, program),
            Cursor::StringValue { node, state } => {
                self.step_string_value(byte, node, state, program)?;
                Ok(Step::Consumed)
            }
            Cursor::Number {
                node,
                state,
                text,
                integer,
            } => self.step_number(byte, node, state, text, integer, program),
            Cursor::Word { word, matched } => {
                let expected = word
                    .text()
                    .get(matched)
                    .copied()
                    .ok_or(Self::reject("reads past the end of a literal word"))?;
                if byte != expected {
                    return Err(Self::reject(
                        "spells a literal word this schema does not have",
                    ));
                }
                let matched = matched.saturating_add(1);
                if matched == word.text().len() {
                    self.value_done();
                } else {
                    self.cursor = Cursor::Word { word, matched };
                }
                Ok(Step::Consumed)
            }
            Cursor::AfterValue => {
                if is_whitespace(byte) {
                    self.cursor = Cursor::AfterValue;
                    return Ok(Step::Consumed);
                }
                self.step_after_value(byte, program)?;
                Ok(Step::Consumed)
            }
            Cursor::Done => {
                if is_whitespace(byte) {
                    self.cursor = Cursor::Done;
                    return Ok(Step::Consumed);
                }
                Err(Self::reject(
                    "carries content after the end of the document",
                ))
            }
        }
    }

    /// Begins the value of one array element, checking `maxItems` before it starts.
    fn begin_element(&mut self, program: &Program) -> ConstraintResult<()> {
        let Some(Container::Array { node, count }) = self.stack.last_mut() else {
            return Err(Self::reject("begins an array element outside an array"));
        };
        let node = *node;
        let next = count
            .checked_add(1)
            .ok_or(ConstraintRefusal::ArithmeticOverflow {
                subject: "an array element count",
            })?;
        *count = next;
        if let Some(maximum) = program.node(node)?.max_items
            && next > maximum
        {
            return Err(Self::reject("carries more array elements than it permits"));
        }
        Ok(())
    }

    fn open_value(
        &mut self,
        node: u32,
        byte: u8,
        program: &Program,
        limits: &GrammarLimits,
    ) -> ConstraintResult<()> {
        let schema = program.node(node)?;
        if !schema.literals.is_empty() {
            let alive: Vec<usize> = schema
                .literals
                .iter()
                .enumerate()
                .filter(|(_, literal)| literal.first() == Some(&byte))
                .map(|(index, _)| index)
                .collect();
            if alive.is_empty() {
                return Err(Self::reject(
                    "begins a value that is none of the permitted ones",
                ));
            }
            self.cursor = Cursor::Literal {
                node,
                alive,
                matched: 1,
            };
            return Ok(());
        }
        let types = schema.types;
        match byte {
            b'n' if types.has(TypeSet::NULL) => {
                self.cursor = Cursor::Word {
                    word: Word::Null,
                    matched: 1,
                };
            }
            b't' if types.has(TypeSet::BOOLEAN) => {
                self.cursor = Cursor::Word {
                    word: Word::True,
                    matched: 1,
                };
            }
            b'f' if types.has(TypeSet::BOOLEAN) => {
                self.cursor = Cursor::Word {
                    word: Word::False,
                    matched: 1,
                };
            }
            b'"' if types.has(TypeSet::STRING) => {
                self.cursor = Cursor::StringValue {
                    node,
                    state: StringState::open(),
                };
            }
            b'[' if types.has(TypeSet::ARRAY) => {
                self.push_container(Container::Array { node, count: 0 }, limits)?;
                let items = schema.items.unwrap_or(program.any_node);
                self.cursor = Cursor::ArrayItemOrEnd { node: items };
            }
            b'{' if types.has(TypeSet::OBJECT) => {
                self.push_container(
                    Container::Object {
                        node,
                        seen_declared: Vec::new(),
                        seen_free: Vec::new(),
                    },
                    limits,
                )?;
                self.cursor = Cursor::KeyOrEnd;
            }
            // A negative integer is still an integer. The sign only stops the early `maximum`
            // check — appending digits to a negative number makes it smaller — which is why
            // `integer` starts as `None` here and stays there.
            b'-' if types.allows_number() => {
                self.cursor = Cursor::Number {
                    node,
                    state: NumberState::Minus,
                    text: vec![byte],
                    integer: None,
                };
            }
            b'0'..=b'9' if types.allows_number() => {
                let state = if byte == b'0' {
                    NumberState::Zero
                } else {
                    NumberState::IntDigits
                };
                self.cursor = Cursor::Number {
                    node,
                    state,
                    text: vec![byte],
                    integer: Some(u64::from(byte - b'0')),
                };
                self.check_integer_ceiling(node, program)?;
            }
            _ => {
                return Err(Self::reject(
                    "begins a value of a type this schema does not permit",
                ));
            }
        }
        Ok(())
    }

    fn push_container(
        &mut self,
        container: Container,
        limits: &GrammarLimits,
    ) -> ConstraintResult<()> {
        let depth = (self.stack.len() as u64).checked_add(1).ok_or(
            ConstraintRefusal::ArithmeticOverflow {
                subject: "a container nesting depth",
            },
        )?;
        limits.admit(LimitKind::NestingDepth, depth)?;
        self.stack.push(container);
        Ok(())
    }

    /// Which declared properties of the open object could still be named, and whether a key it
    /// does not declare is permitted at all.
    ///
    /// This is the one answer that decides both halves of an object's shape: whether a `,` may
    /// follow a member, and which names a key may be spelling. Deriving them separately is what
    /// let the machine admit a `,` that no member could follow and a key that could never
    /// complete — a mask that is wrong several bytes before anything notices.
    fn remaining_properties(&self, program: &Program) -> ConstraintResult<(Vec<usize>, bool)> {
        let Some(Container::Object {
            node,
            seen_declared,
            ..
        }) = self.stack.last()
        else {
            return Err(Self::reject("asks about an object that is not open"));
        };
        let schema = program.node(*node)?;
        let free = schema.additional != Additional::Deny;
        let remaining: Vec<usize> = (0..schema.properties.len())
            .filter(|index| !seen_declared.contains(index))
            .collect();
        Ok((remaining, free))
    }

    fn open_key(&mut self, byte: u8, program: &Program) -> ConstraintResult<()> {
        if byte != b'"' {
            return Err(Self::reject(
                "begins an object key without a quotation mark",
            ));
        }
        let (alive, free) = self.remaining_properties(program)?;
        // Every declared property is already present and the schema forbids the rest, so no key
        // can be completed. The quotation mark is refused here rather than at the byte that
        // finally has nowhere to go.
        if alive.is_empty() && !free {
            return Err(Self::reject(
                "begins a key where every property it declares is already present",
            ));
        }
        self.cursor = Cursor::Key {
            alive,
            free,
            state: StringState::open(),
            text: Vec::new(),
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn step_key(
        &mut self,
        byte: u8,
        mut alive: Vec<usize>,
        free: bool,
        mut state: StringState,
        mut text: Vec<u8>,
        program: &Program,
        limits: &GrammarLimits,
    ) -> ConstraintResult<()> {
        match Self::step_string_byte(byte, &mut state, Some(&mut text))? {
            StringStep::Continue => {
                let Some(Container::Object { node, .. }) = self.stack.last() else {
                    return Err(Self::reject("reads an object key outside an object"));
                };
                let schema = program.node(*node)?;
                alive.retain(|index| {
                    schema
                        .properties
                        .get(*index)
                        .is_some_and(|(name, _)| name.as_bytes().starts_with(&text))
                });
                if alive.is_empty() && !free {
                    return Err(Self::reject(
                        "spells an object key this schema does not declare",
                    ));
                }
                self.cursor = Cursor::Key {
                    alive,
                    free,
                    state,
                    text,
                };
                Ok(())
            }
            StringStep::Closed => self.close_key(text, free, program, limits),
        }
    }

    fn close_key(
        &mut self,
        text: Vec<u8>,
        free: bool,
        program: &Program,
        limits: &GrammarLimits,
    ) -> ConstraintResult<()> {
        let Some(Container::Object { node, .. }) = self.stack.last() else {
            return Err(Self::reject("closes an object key outside an object"));
        };
        let schema = program.node(*node)?;
        let binding = match schema
            .properties
            .iter()
            .position(|(name, _)| name.as_bytes() == text.as_slice())
        {
            Some(position) => KeyBinding::Declared(position),
            None => {
                if !free {
                    return Err(Self::reject(
                        "spells an object key this schema does not declare",
                    ));
                }
                KeyBinding::Free
            }
        };
        let value_node = match binding {
            KeyBinding::Declared(position) => schema
                .properties
                .get(position)
                .map(|(_, index)| *index)
                .ok_or(Self::reject("names a property that was never compiled"))?,
            KeyBinding::Free => schema.additional_value_node(program.any_node),
        };

        // The schema borrow ends here, so the seen-key record and the cursor can both be written.
        let Some(Container::Object {
            seen_declared,
            seen_free,
            ..
        }) = self.stack.last_mut()
        else {
            return Err(Self::reject("closes an object key outside an object"));
        };
        match binding {
            KeyBinding::Declared(position) => {
                if seen_declared.contains(&position) {
                    return Err(Self::reject("names one declared property twice"));
                }
                seen_declared.push(position);
            }
            KeyBinding::Free => {
                let next = (seen_free.len() as u64).checked_add(1).ok_or(
                    ConstraintRefusal::ArithmeticOverflow {
                        subject: "an undeclared key count",
                    },
                )?;
                limits.admit(LimitKind::Symbols, next)?;
                seen_free.push(text);
            }
        }
        self.cursor = Cursor::Colon { node: value_node };
        Ok(())
    }

    fn step_string_value(
        &mut self,
        byte: u8,
        node: u32,
        mut state: StringState,
        program: &Program,
    ) -> ConstraintResult<()> {
        let schema = program.node(node)?;
        // A value string is validated and counted, never kept: nothing downstream reads it, and
        // holding one would be an allocation whose size the model chooses.
        match Self::step_string_byte(byte, &mut state, None)? {
            StringStep::Continue => {
                if let Some(maximum) = schema.max_length
                    && state.characters > maximum
                {
                    return Err(Self::reject("carries a longer string than it permits"));
                }
                self.cursor = Cursor::StringValue { node, state };
                Ok(())
            }
            StringStep::Closed => {
                if let Some(minimum) = schema.min_length
                    && state.characters < minimum
                {
                    return Err(Self::reject("closes a string shorter than it permits"));
                }
                self.value_done();
                Ok(())
            }
        }
    }

    /// Advances one byte of a string body, appending the decoded bytes to `decoded`.
    ///
    /// The same routine reads a value string and an object key: the escape rules, the UTF-8 rules
    /// and the character count are one definition, so a key and a value cannot disagree about what
    /// a JSON string is.
    fn step_string_byte(
        byte: u8,
        state: &mut StringState,
        mut decoded: Option<&mut Vec<u8>>,
    ) -> ConstraintResult<StringStep> {
        if !state.utf8.is_idle() {
            let next = state.utf8.follow(byte).ok_or(Self::reject(
                "carries a byte that does not continue a character",
            ))?;
            state.utf8 = next;
            if let Some(sink) = decoded.as_deref_mut() {
                sink.push(byte);
            }
            return Ok(StringStep::Continue);
        }
        match state.escape {
            Escape::None => match byte {
                b'"' => Ok(StringStep::Closed),
                b'\\' => {
                    state.escape = Escape::Backslash;
                    Ok(StringStep::Continue)
                }
                control if control < 0x20 => Err(Self::reject(
                    "carries an unescaped control character inside a string",
                )),
                0x20..=0x7F => {
                    if let Some(sink) = decoded.as_deref_mut() {
                        sink.push(byte);
                    }
                    state.characters = state.characters.saturating_add(1);
                    Ok(StringStep::Continue)
                }
                lead => {
                    let sequence = Utf8::lead(lead)
                        .ok_or(Self::reject("carries a byte that begins no character"))?;
                    state.utf8 = sequence;
                    if let Some(sink) = decoded.as_deref_mut() {
                        sink.push(byte);
                    }
                    state.characters = state.characters.saturating_add(1);
                    Ok(StringStep::Continue)
                }
            },
            Escape::Backslash => {
                let decoded_character = match byte {
                    b'"' => Some('"'),
                    b'\\' => Some('\\'),
                    b'/' => Some('/'),
                    b'b' => Some('\u{8}'),
                    b'f' => Some('\u{c}'),
                    b'n' => Some('\n'),
                    b'r' => Some('\r'),
                    b't' => Some('\t'),
                    b'u' => None,
                    _ => return Err(Self::reject("spells an escape JSON does not have")),
                };
                match decoded_character {
                    Some(character) => {
                        push_character(decoded.as_deref_mut(), character);
                        state.characters = state.characters.saturating_add(1);
                        state.escape = Escape::None;
                    }
                    None => {
                        state.escape = Escape::Unicode {
                            digits: 0,
                            value: 0,
                            high: None,
                        };
                    }
                }
                Ok(StringStep::Continue)
            }
            Escape::Unicode {
                digits,
                value,
                high,
            } => {
                let digit = match byte {
                    b'0'..=b'9' => byte - b'0',
                    b'a'..=b'f' => byte - b'a' + 10,
                    b'A'..=b'F' => byte - b'A' + 10,
                    _ => {
                        return Err(Self::reject(
                            "spells a \\u escape with a byte that is not hexadecimal",
                        ));
                    }
                };
                let value = value
                    .checked_mul(16)
                    .and_then(|shifted| shifted.checked_add(u16::from(digit)))
                    .ok_or(ConstraintRefusal::ArithmeticOverflow {
                        subject: "a \\u escape",
                    })?;
                let digits = digits.saturating_add(1);
                if digits < 4 {
                    state.escape = Escape::Unicode {
                        digits,
                        value,
                        high,
                    };
                    return Ok(StringStep::Continue);
                }
                match high {
                    None => {
                        if (0xD800..=0xDBFF).contains(&value) {
                            state.escape = Escape::SurrogateBackslash { high: value };
                            return Ok(StringStep::Continue);
                        }
                        if (0xDC00..=0xDFFF).contains(&value) {
                            return Err(Self::reject(
                                "spells a low surrogate with no high surrogate before it",
                            ));
                        }
                        let character = char::from_u32(u32::from(value))
                            .ok_or(Self::reject("spells an escape that is not a code point"))?;
                        push_character(decoded.as_deref_mut(), character);
                        state.characters = state.characters.saturating_add(1);
                        state.escape = Escape::None;
                        Ok(StringStep::Continue)
                    }
                    Some(high) => {
                        if !(0xDC00..=0xDFFF).contains(&value) {
                            return Err(Self::reject(
                                "follows a high surrogate with something that is not a low surrogate",
                            ));
                        }
                        let code = 0x1_0000
                            + ((u32::from(high) - 0xD800) << 10)
                            + (u32::from(value) - 0xDC00);
                        let character = char::from_u32(code).ok_or(Self::reject(
                            "spells a surrogate pair that is not a code point",
                        ))?;
                        push_character(decoded, character);
                        // A surrogate pair is one character, counted once.
                        state.characters = state.characters.saturating_add(1);
                        state.escape = Escape::None;
                        Ok(StringStep::Continue)
                    }
                }
            }
            Escape::SurrogateBackslash { high } => {
                if byte != b'\\' {
                    return Err(Self::reject(
                        "leaves a high surrogate without the low surrogate that completes it",
                    ));
                }
                state.escape = Escape::SurrogateU { high };
                Ok(StringStep::Continue)
            }
            Escape::SurrogateU { high } => {
                if byte != b'u' {
                    return Err(Self::reject(
                        "leaves a high surrogate without the low surrogate that completes it",
                    ));
                }
                state.escape = Escape::Unicode {
                    digits: 0,
                    value: 0,
                    high: Some(high),
                };
                Ok(StringStep::Continue)
            }
        }
    }

    fn step_literal(
        &mut self,
        byte: u8,
        node: u32,
        alive: Vec<usize>,
        matched: usize,
        program: &Program,
    ) -> ConstraintResult<Step> {
        let schema = program.node(node)?;
        let extended: Vec<usize> = alive
            .iter()
            .copied()
            .filter(|index| {
                schema
                    .literals
                    .get(*index)
                    .is_some_and(|literal| literal.get(matched) == Some(&byte))
            })
            .collect();
        if !extended.is_empty() {
            self.cursor = Cursor::Literal {
                node,
                alive: extended,
                matched: matched.saturating_add(1),
            };
            return Ok(Step::Consumed);
        }
        // Nothing extends. The value is finished if some candidate is exactly what was consumed,
        // and this byte belongs to whatever comes after it.
        let complete = alive.iter().any(|index| {
            schema
                .literals
                .get(*index)
                .is_some_and(|literal| literal.len() == matched)
        });
        if !complete {
            return Err(Self::reject(
                "spells a value that is none of the permitted ones",
            ));
        }
        self.value_done();
        Ok(Step::Redispatch)
    }

    fn step_number(
        &mut self,
        byte: u8,
        node: u32,
        state: NumberState,
        mut text: Vec<u8>,
        integer: Option<u64>,
        program: &Program,
    ) -> ConstraintResult<Step> {
        let schema = program.node(node)?;
        let integers_only = schema.types.integers_only();
        match state.accepts(byte, integers_only) {
            Some(next) => {
                text.push(byte);
                let integer = match (integer, next) {
                    (Some(value), NumberState::IntDigits | NumberState::Zero)
                        if byte.is_ascii_digit() =>
                    {
                        value
                            .checked_mul(10)
                            .and_then(|shifted| shifted.checked_add(u64::from(byte - b'0')))
                    }
                    (_, _) => None,
                };
                self.cursor = Cursor::Number {
                    node,
                    state: next,
                    text,
                    integer,
                };
                self.check_integer_ceiling(node, program)?;
                Ok(Step::Consumed)
            }
            None => {
                if !state.can_end() {
                    return Err(Self::reject("stops in the middle of a number"));
                }
                Self::close_number(schema, &text)?;
                self.value_done();
                Ok(Step::Redispatch)
            }
        }
    }

    /// Rejects a non-negative integer that has already passed its `maximum`.
    ///
    /// Only for `type: "integer"`, and that is not a detail. With an exponent permitted, `999` can
    /// still become `999e-9`, and rejecting the third `9` would refuse a legal value. `integer`
    /// forbids the exponent, so appending digits can only make the value larger and the check is
    /// exact.
    fn check_integer_ceiling(&self, node: u32, program: &Program) -> ConstraintResult<()> {
        let Cursor::Number {
            integer: Some(value),
            ..
        } = &self.cursor
        else {
            return Ok(());
        };
        let schema = program.node(node)?;
        if !schema.types.integers_only() {
            return Ok(());
        }
        if let Some(maximum) = schema.maximum
            && (*value as f64) > maximum
        {
            return Err(Self::reject(
                "carries a number above the maximum it permits",
            ));
        }
        Ok(())
    }

    fn close_number(schema: &Node, text: &[u8]) -> ConstraintResult<()> {
        let spelling = std::str::from_utf8(text)
            .map_err(|_| Self::reject("spells a number with bytes that are not text"))?;
        let value: f64 = spelling
            .parse()
            .map_err(|_| Self::reject("spells a number this build cannot read"))?;
        if !value.is_finite() {
            return Err(Self::reject("spells a number that is not finite"));
        }
        if schema.types.integers_only() && value.fract() != 0.0 {
            return Err(Self::reject("spells a number that is not a whole one"));
        }
        if let Some(minimum) = schema.minimum
            && value < minimum
        {
            return Err(Self::reject(
                "carries a number below the minimum it permits",
            ));
        }
        if let Some(maximum) = schema.maximum
            && value > maximum
        {
            return Err(Self::reject(
                "carries a number above the maximum it permits",
            ));
        }
        Ok(())
    }

    fn step_after_value(&mut self, byte: u8, program: &Program) -> ConstraintResult<()> {
        let Some(container) = self.stack.last() else {
            return Err(Self::reject(
                "carries content after the end of the document",
            ));
        };
        match container {
            Container::Array { node, .. } => {
                let items = program.node(*node)?.items.unwrap_or(program.any_node);
                match byte {
                    b',' => {
                        self.begin_element(program)?;
                        self.cursor = Cursor::Value { node: items };
                        Ok(())
                    }
                    b']' => self.close_array(program),
                    _ => Err(Self::reject(
                        "leaves an array without a comma or a closing bracket",
                    )),
                }
            }
            Container::Object { .. } => match byte {
                b',' => {
                    let (remaining, free) = self.remaining_properties(program)?;
                    if remaining.is_empty() && !free {
                        return Err(Self::reject(
                            "separates a member where every property it declares is already \
                             present",
                        ));
                    }
                    self.cursor = Cursor::NeedKey;
                    Ok(())
                }
                b'}' => self.close_object(program),
                _ => Err(Self::reject(
                    "leaves an object without a comma or a closing brace",
                )),
            },
        }
    }

    fn close_array(&mut self, program: &Program) -> ConstraintResult<()> {
        let Some(Container::Array { node, count }) = self.stack.pop() else {
            return Err(Self::reject("closes an array that is not open"));
        };
        if let Some(minimum) = program.node(node)?.min_items
            && count < minimum
        {
            return Err(Self::reject("closes an array shorter than it permits"));
        }
        self.value_done();
        Ok(())
    }

    fn close_object(&mut self, program: &Program) -> ConstraintResult<()> {
        let Some(Container::Object {
            node,
            seen_declared,
            seen_free,
        }) = self.stack.pop()
        else {
            return Err(Self::reject("closes an object that is not open"));
        };
        let schema = program.node(node)?;
        for required in &schema.required_declared {
            if !seen_declared.contains(required) {
                return Err(Self::reject(
                    "closes an object without a property it requires",
                ));
            }
        }
        for required in &schema.required_free {
            if !seen_free
                .iter()
                .any(|seen| seen.as_slice() == required.as_bytes())
            {
                return Err(Self::reject(
                    "closes an object without a property it requires",
                ));
            }
        }
        self.value_done();
        Ok(())
    }

    fn value_done(&mut self) {
        self.cursor = if self.stack.is_empty() {
            Cursor::Done
        } else {
            Cursor::AfterValue
        };
    }

    fn is_accepting(&self, program: &Program) -> bool {
        if !self.stack.is_empty() {
            return false;
        }
        match &self.cursor {
            Cursor::Done => true,
            Cursor::Number {
                node, state, text, ..
            } => {
                state.can_end()
                    && program
                        .node(*node)
                        .is_ok_and(|schema| Self::close_number(schema, text).is_ok())
            }
            Cursor::Literal {
                node,
                alive,
                matched,
            } => program.node(*node).is_ok_and(|schema| {
                alive.iter().any(|index| {
                    schema
                        .literals
                        .get(*index)
                        .is_some_and(|literal| literal.len() == *matched)
                })
            }),
            Cursor::Value { .. }
            | Cursor::ArrayItemOrEnd { .. }
            | Cursor::KeyOrEnd
            | Cursor::NeedKey
            | Cursor::Key { .. }
            | Cursor::Colon { .. }
            | Cursor::StringValue { .. }
            | Cursor::Word { .. }
            | Cursor::AfterValue => false,
        }
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.bytes);
        writer.list(self.stack.len());
        for container in &self.stack {
            match container {
                Container::Array { node, count } => {
                    writer.u32(0);
                    writer.u32(*node);
                    writer.u64(*count);
                }
                Container::Object {
                    node,
                    seen_declared,
                    seen_free,
                } => {
                    writer.u32(1);
                    writer.u32(*node);
                    writer.list(seen_declared.len());
                    for index in seen_declared {
                        writer.u64(*index as u64);
                    }
                    writer.list(seen_free.len());
                    for key in seen_free {
                        writer.bytes(key);
                    }
                }
            }
        }
        write_cursor(&self.cursor, writer);
    }
}

/// What one byte of a string body did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StringStep {
    Continue,
    Closed,
}

/// Appends one decoded character to the sink, when there is one.
fn push_character(sink: Option<&mut Vec<u8>>, character: char) {
    if let Some(sink) = sink {
        let mut buffer = [0_u8; 4];
        sink.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
    }
}

fn write_string_state(state: StringState, writer: &mut CanonicalWriter) {
    writer.u64(state.characters);
    writer.u32(u32::from(state.utf8.remaining));
    writer.u32(u32::from(state.utf8.low));
    writer.u32(u32::from(state.utf8.high));
    match state.escape {
        Escape::None => writer.u32(0),
        Escape::Backslash => writer.u32(1),
        Escape::Unicode {
            digits,
            value,
            high,
        } => {
            writer.u32(2);
            writer.u32(u32::from(digits));
            writer.u32(u32::from(value));
            match high {
                Some(high) => {
                    writer.u32(1);
                    writer.u32(u32::from(high));
                }
                None => writer.u32(0),
            }
        }
        Escape::SurrogateBackslash { high } => {
            writer.u32(3);
            writer.u32(u32::from(high));
        }
        Escape::SurrogateU { high } => {
            writer.u32(4);
            writer.u32(u32::from(high));
        }
    }
}

fn write_cursor(cursor: &Cursor, writer: &mut CanonicalWriter) {
    match cursor {
        Cursor::Value { node } => {
            writer.u32(0);
            writer.u32(*node);
        }
        Cursor::ArrayItemOrEnd { node } => {
            writer.u32(1);
            writer.u32(*node);
        }
        Cursor::KeyOrEnd => writer.u32(2),
        Cursor::NeedKey => writer.u32(3),
        Cursor::Key {
            alive,
            free,
            state,
            text,
        } => {
            writer.u32(4);
            writer.list(alive.len());
            for index in alive {
                writer.u64(*index as u64);
            }
            writer.u32(u32::from(*free));
            write_string_state(*state, writer);
            writer.bytes(text);
        }
        Cursor::Colon { node } => {
            writer.u32(5);
            writer.u32(*node);
        }
        Cursor::Literal {
            node,
            alive,
            matched,
        } => {
            writer.u32(6);
            writer.u32(*node);
            writer.list(alive.len());
            for index in alive {
                writer.u64(*index as u64);
            }
            writer.u64(*matched as u64);
        }
        Cursor::StringValue { node, state } => {
            writer.u32(7);
            writer.u32(*node);
            write_string_state(*state, writer);
        }
        Cursor::Number {
            node,
            state,
            text,
            integer,
        } => {
            writer.u32(8);
            writer.u32(*node);
            writer.u32(state.code());
            writer.bytes(text);
            match integer {
                Some(value) => {
                    writer.u32(1);
                    writer.u64(*value);
                }
                None => writer.u32(0),
            }
        }
        Cursor::Word { word, matched } => {
            writer.u32(9);
            writer.u32(word.code());
            writer.u64(*matched as u64);
        }
        Cursor::AfterValue => writer.u32(10),
        Cursor::Done => writer.u32(11),
    }
}

// ---- the recognizer -------------------------------------------------------------------------------

/// A byte-incremental recognizer of one JSON document constrained by one schema.
///
/// It holds several [`Machine`]s when the schema has an `anyOf`: each alternative is followed at
/// once, and one that rejects a byte is dropped. The live set is bounded by
/// [`LimitKind::ActiveStates`], and every live machine spends from the budget on every byte, so a
/// schema whose alternatives multiply stops inside its declared budget rather than inside the
/// scheduler.
pub struct SchemaRecognizer {
    kind: ConstraintKind,
    schema: JsonSchema,
    limits: GrammarLimits,
    machines: Vec<Machine>,
}

impl SchemaRecognizer {
    /// Expands every machine waiting on an `anyOf` into one machine per alternative.
    ///
    /// It repeats because an alternative may itself be an `anyOf`. The number of rounds is bounded
    /// by the nesting depth, which was bounded when the schema was compiled.
    fn normalize(&mut self) -> ConstraintResult<()> {
        let rounds = self.limits.allowance(LimitKind::NestingDepth);
        for _ in 0..=rounds {
            let mut expanded = false;
            let mut next: Vec<Machine> = Vec::new();
            for machine in std::mem::take(&mut self.machines) {
                match machine.pending_choice(&self.schema.program)? {
                    Some(branches) => {
                        expanded = true;
                        for branch in branches {
                            let mut alternative = machine.clone();
                            alternative.take_choice(branch);
                            next.push(alternative);
                        }
                    }
                    None => next.push(machine),
                }
                self.limits
                    .admit(LimitKind::ActiveStates, next.len() as u64)?;
            }
            self.machines = next;
            if !expanded {
                return Ok(());
            }
        }
        Err(ConstraintRefusal::LimitExceeded {
            limit: LimitKind::NestingDepth,
            requested: rounds.saturating_add(1),
            allowed: rounds,
        })
    }

    /// The compiled schema behind this recognizer.
    #[must_use]
    pub const fn schema(&self) -> &JsonSchema {
        &self.schema
    }

    /// How many alternatives are still alive. Zero is impossible: the last one to die is a refusal.
    #[must_use]
    pub fn live_alternatives(&self) -> usize {
        self.machines.len()
    }
}

impl ByteRecognizer for SchemaRecognizer {
    fn feed(&mut self, byte: u8, budget: &mut Budget) -> ConstraintResult<()> {
        // One step per live alternative, so the cost of a byte is the cost the budget was told
        // about rather than the cost of however many branches the schema happens to have.
        budget.spend(self.machines.len() as u64)?;
        let mut survivors: Vec<Machine> = Vec::new();
        let mut first_refusal: Option<ConstraintRefusal> = None;
        for mut machine in std::mem::take(&mut self.machines) {
            match machine.feed(byte, &self.schema.program, &self.limits) {
                Ok(()) => survivors.push(machine),
                Err(refusal) => {
                    if first_refusal.is_none() {
                        first_refusal = Some(refusal);
                    }
                }
            }
        }
        if survivors.is_empty() {
            // Every alternative rejected. The refusal reported is the first one, which is the one
            // that names the failure of the schema as written rather than of a later alternative.
            return Err(first_refusal.unwrap_or(ConstraintRefusal::Malformed {
                kind: self.kind,
                at: 0,
                reason: "continues no alternative of the schema",
            }));
        }
        self.machines = survivors;
        self.normalize()
    }

    fn is_accepting(&self) -> bool {
        self.machines
            .iter()
            .any(|machine| machine.is_accepting(&self.schema.program))
    }

    fn fork(&self) -> Box<dyn ByteRecognizer> {
        Box::new(Self {
            kind: self.kind,
            schema: self.schema.clone(),
            limits: self.limits,
            machines: self.machines.clone(),
        })
    }

    /// The compiled schema program is behind an `Arc`. What a fork copies is the live machines and
    /// their container stacks, which is what an `anyOf` over a deep schema multiplies.
    fn fork_cost(&self) -> u64 {
        self.machines
            .iter()
            .map(|machine| (machine.stack.len() as u64).saturating_add(1))
            .fold(0_u64, u64::saturating_add)
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u32(JSON_SCHEMA_PROGRAM_VERSION);
        writer.u32(self.kind.code());
        match self.schema.digest() {
            Ok(digest) => {
                writer.u32(1);
                writer.digest(&digest);
            }
            // A schema whose digest cannot be taken is one whose domain name is not canonical, and
            // that is fixed here rather than reachable. The encoding still has to be total, so it
            // records the failure instead of standing in a value that would collide with a real
            // digest.
            Err(_) => writer.u32(0),
        }
        writer.list(self.machines.len());
        for machine in &self.machines {
            machine.write_canonical(writer);
        }
    }

    fn kind(&self) -> ConstraintKind {
        self.kind
    }
}
