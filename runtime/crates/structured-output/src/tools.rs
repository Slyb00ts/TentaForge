// =============================================================================
// File: tools.rs
// Description: Tool declarations, argument schemas, automatic and forced choice, parallel calls
//              and the model-family encodings — as typed contracts, not text matched on a name.
// Example: let spec = tools.constraint(ToolChoice::Named(name), parallel, family)?;
// =============================================================================

//! Chapter 20: *"Tool calling supports tool declarations, argument schemas, automatic and
//! forced choice, parallel calls and model family formats."*
//!
//! The card adds the part that matters: **typed contracts, not text parsed by model name.** So a
//! family here is a [`ToolCallFamily`] with a declared [`ToolCallEncoding`] — the delimiters that
//! frame a call, the field names inside it, and whether the framing can express more than one call.
//! Nothing in this module looks at a model's name, and an encoding this build does not know is
//! [`ConstraintRefusal::UnknownToolFormat`] rather than a guess at the nearest one.
//!
//! ## What the constraint actually constrains
//!
//! A tool call is a framed JSON document: some families wrap it in delimiters, some do not. The
//! constrained region is therefore *prefix, then a JSON document the schema admits, then suffix*,
//! and [`FramedRecognizer`] is that composition. The delimiters are sampled like everything else —
//! they are not emitted around a constrained region by the runtime, because a delimiter the model
//! did not produce is a call the model did not make.
//!
//! ## Choice
//!
//! [`ToolChoice::Auto`] constrains nothing here — it is the *unconstrained* case, and asking for a
//! constraint under it is a refusal rather than an all-permitting constraint, because an
//! all-permitting constraint is exactly the shape this crate refuses to have. `Required` admits any
//! declared tool; `Named` admits exactly one and pins its `name` field to a `const`.

use crate::constraint::{ByteRecognizer, ConstraintKind};
use crate::error::{ConstraintRefusal, ConstraintResult, ToolFormatName};
use crate::json::JsonValue;
use crate::limits::{Budget, GrammarLimits, LimitKind};
use crate::schema::JsonSchema;
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::canonical::CanonicalWriter;

/// The schema version of the tool contract encoding.
pub const TOOL_CONTRACT_SCHEMA_VERSION: u32 = 1;

/// The name of one tool.
///
/// Bounded and restricted to a canonical charset on the way in: a tool name reaches a `const` in a
/// generated schema and a delimiter-framed document, and neither is a place for arbitrary bytes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ToolName(String);

impl ToolName {
    /// The longest name a declaration may carry.
    pub const MAX_LEN: usize = 64;

    /// Takes a name, refusing an empty one, an over-long one and one outside `[A-Za-z0-9_.-]`.
    pub fn new(text: &str) -> ConstraintResult<Self> {
        if text.is_empty() || text.len() > Self::MAX_LEN {
            return Err(ConstraintRefusal::LimitExceeded {
                limit: LimitKind::SourceBytes,
                requested: text.len() as u64,
                allowed: Self::MAX_LEN as u64,
            });
        }
        let legal = text.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-' || byte == b'.'
        });
        if !legal {
            return Err(ConstraintRefusal::Malformed {
                kind: ConstraintKind::ToolSchema,
                at: 0,
                reason: "spells a tool name outside the canonical character set",
            });
        }
        Ok(Self(text.to_owned()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ToolName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// One declared tool: what it is called and what its arguments must be.
#[derive(Clone, Debug)]
pub struct ToolDeclaration {
    name: ToolName,
    description: String,
    /// The argument schema as it was written. Kept as the document because the tool-call schema is
    /// built by embedding it, and a compiled schema is not a document any more.
    parameters: JsonValue,
    /// The same document, compiled. Compiling it in the constructor is what makes an unsatisfiable
    /// argument schema a refusal at declaration time rather than at the first token of a call.
    compiled: JsonSchema,
}

impl ToolDeclaration {
    /// Declares a tool. The description is bounded because it is untrusted text that ends up in a
    /// prompt.
    pub fn new(
        name: ToolName,
        description: &str,
        parameters: JsonValue,
        limits: &GrammarLimits,
    ) -> ConstraintResult<Self> {
        limits.admit(LimitKind::SourceBytes, description.len() as u64)?;
        let compiled = JsonSchema::compile(&parameters, limits)?;
        Ok(Self {
            name,
            description: description.to_owned(),
            parameters,
            compiled,
        })
    }

    #[must_use]
    pub const fn name(&self) -> &ToolName {
        &self.name
    }

    #[must_use]
    pub fn description(&self) -> &str {
        &self.description
    }

    /// The argument schema document, for embedding in the call schema.
    #[must_use]
    pub const fn parameters(&self) -> &JsonValue {
        &self.parameters
    }

    /// The compiled argument schema, for its digest.
    #[must_use]
    pub const fn compiled_parameters(&self) -> &JsonSchema {
        &self.compiled
    }
}

/// How the caller wants a tool chosen.
///
/// A closed set. `Auto` is *not* "constrain to anything": it is the case where the model may answer
/// in prose, and [`ToolSet::call_schema`] refuses it rather than producing a constraint that admits
/// everything.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolChoice {
    /// The model may call a tool or answer in prose. Not a constrained region.
    Auto,
    /// The model may not call a tool. Not a constrained region either.
    None,
    /// The model must call one of the declared tools.
    Required,
    /// The model must call exactly this tool.
    Named(ToolName),
}

impl ToolChoice {
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::Required => "required",
            Self::Named(_) => "named",
        }
    }

    /// Whether this choice produces a constrained region at all.
    #[must_use]
    pub const fn is_constrained(&self) -> bool {
        matches!(self, Self::Required | Self::Named(_))
    }
}

impl fmt::Display for ToolChoice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Named(name) => write!(formatter, "named({name})"),
            Self::Auto | Self::None | Self::Required => formatter.write_str(self.as_str()),
        }
    }
}

/// Whether more than one call may appear in one message, and at most how many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParallelToolCalls {
    Disallowed,
    /// At most `max` calls. Zero is refused by [`Self::allowed`]: "at most zero parallel calls"
    /// is [`Self::Disallowed`] spelled confusingly.
    Allowed {
        max: u32,
    },
}

impl ParallelToolCalls {
    /// Builds the allowing variant, refusing zero and a count past [`LimitKind::Tools`].
    pub fn allowed(max: u32, limits: &GrammarLimits) -> ConstraintResult<Self> {
        if max == 0 {
            return Err(ConstraintRefusal::LimitExceeded {
                limit: LimitKind::Tools,
                requested: 0,
                allowed: limits.allowance(LimitKind::Tools),
            });
        }
        limits.admit(LimitKind::Tools, u64::from(max))?;
        Ok(Self::Allowed { max })
    }

    #[must_use]
    pub const fn max(self) -> u32 {
        match self {
            Self::Disallowed => 1,
            Self::Allowed { max } => max,
        }
    }
}

/// Which model family's tool-call spelling is in force.
///
/// A closed set with a wire spelling each. [`Self::parse`] answers `None` for an unknown spelling
/// and the caller turns that into [`ConstraintRefusal::UnknownToolFormat`]; there is no default
/// family, because a call framed for the wrong family is a call the model's decoder cannot read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ToolCallFamily {
    /// A bare JSON document, or an array of them for parallel calls.
    OpenAiJson,
    /// One JSON document per `<tool_call>` block.
    HermesToolCall,
    /// A JSON array after a `[TOOL_CALLS]` marker.
    MistralToolCalls,
    /// One JSON document per `<tool_call>` block, Qwen's spelling of the same idea.
    QwenToolCall,
}

impl ToolCallFamily {
    pub const ALL: &'static [Self] = &[
        Self::OpenAiJson,
        Self::HermesToolCall,
        Self::MistralToolCalls,
        Self::QwenToolCall,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiJson => "openai-json",
            Self::HermesToolCall => "hermes-tool-call",
            Self::MistralToolCalls => "mistral-tool-calls",
            Self::QwenToolCall => "qwen-tool-call",
        }
    }

    /// The family a spelling names, or nothing.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|family| family.as_str() == text)
    }

    /// The family a spelling names, refusing an unknown one.
    pub fn require(text: &str) -> ConstraintResult<Self> {
        match Self::parse(text) {
            Some(family) => Ok(family),
            None => Err(ConstraintRefusal::UnknownToolFormat {
                format: ToolFormatName::new(text)?,
            }),
        }
    }

    /// Everything the encoding declares. One table, read here and restated nowhere.
    #[must_use]
    pub const fn encoding(self) -> ToolCallEncoding {
        match self {
            Self::OpenAiJson => ToolCallEncoding {
                family: self,
                prefix: "",
                suffix: "",
                name_field: "name",
                arguments_field: "arguments",
                parallel_shape: ParallelShape::JsonArray,
            },
            Self::HermesToolCall => ToolCallEncoding {
                family: self,
                prefix: "<tool_call>\n",
                suffix: "\n</tool_call>",
                name_field: "name",
                arguments_field: "arguments",
                parallel_shape: ParallelShape::OneCallPerRegion,
            },
            Self::MistralToolCalls => ToolCallEncoding {
                family: self,
                prefix: "[TOOL_CALLS] ",
                suffix: "",
                name_field: "name",
                arguments_field: "arguments",
                parallel_shape: ParallelShape::JsonArray,
            },
            Self::QwenToolCall => ToolCallEncoding {
                family: self,
                prefix: "<tool_call>\n",
                suffix: "\n</tool_call>",
                name_field: "name",
                arguments_field: "arguments",
                parallel_shape: ParallelShape::OneCallPerRegion,
            },
        }
    }
}

impl fmt::Display for ToolCallFamily {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How a family expresses more than one call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ParallelShape {
    /// The constrained region is a JSON array of call documents.
    JsonArray,
    /// The framing carries exactly one call; more calls are more regions, which this crate does
    /// not constrain as one.
    OneCallPerRegion,
}

/// What one family's spelling of a call is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolCallEncoding {
    family: ToolCallFamily,
    prefix: &'static str,
    suffix: &'static str,
    name_field: &'static str,
    arguments_field: &'static str,
    parallel_shape: ParallelShape,
}

impl ToolCallEncoding {
    #[must_use]
    pub const fn family(&self) -> ToolCallFamily {
        self.family
    }

    #[must_use]
    pub const fn prefix(&self) -> &'static str {
        self.prefix
    }

    #[must_use]
    pub const fn suffix(&self) -> &'static str {
        self.suffix
    }

    #[must_use]
    pub const fn name_field(&self) -> &'static str {
        self.name_field
    }

    #[must_use]
    pub const fn arguments_field(&self) -> &'static str {
        self.arguments_field
    }

    #[must_use]
    pub const fn parallel_shape(&self) -> ParallelShape {
        self.parallel_shape
    }
}

/// The tools declared for one request.
#[derive(Clone, Debug)]
pub struct ToolSet {
    tools: Vec<ToolDeclaration>,
}

impl ToolSet {
    /// Builds the set, refusing a duplicate name and a count past [`LimitKind::Tools`].
    ///
    /// The count is checked before the vector is kept, so a caller cannot make the runtime hold a
    /// million declarations while the check runs.
    pub fn new(tools: Vec<ToolDeclaration>, limits: &GrammarLimits) -> ConstraintResult<Self> {
        limits.admit(LimitKind::Tools, tools.len() as u64)?;
        let mut seen: Vec<&ToolName> = Vec::with_capacity(tools.len());
        for tool in &tools {
            if seen.contains(&tool.name()) {
                return Err(ConstraintRefusal::DuplicateTool {
                    name: tool.name().as_str().to_owned(),
                });
            }
            seen.push(tool.name());
        }
        Ok(Self { tools })
    }

    #[must_use]
    pub fn tools(&self) -> &[ToolDeclaration] {
        &self.tools
    }

    /// The declaration of one tool, refusing a name that was never declared.
    pub fn require(&self, name: &ToolName) -> ConstraintResult<&ToolDeclaration> {
        self.tools
            .iter()
            .find(|tool| tool.name() == name)
            .ok_or_else(|| ConstraintRefusal::ToolNotDeclared {
                name: name.as_str().to_owned(),
            })
    }

    /// The JSON Schema of the call document this choice admits.
    ///
    /// `Auto` and `None` are refused: neither produces a constrained region, and returning a schema
    /// that admits everything would be the "constraint that is not a constraint" this crate does
    /// not have.
    pub fn call_schema(
        &self,
        choice: &ToolChoice,
        parallel: ParallelToolCalls,
        encoding: ToolCallEncoding,
        limits: &GrammarLimits,
    ) -> ConstraintResult<JsonSchema> {
        if !choice.is_constrained() {
            return Err(ConstraintRefusal::Unsatisfiable {
                kind: ConstraintKind::ToolSchema,
                reason: "asks for a constrained region under a choice that constrains nothing",
            });
        }
        if self.tools.is_empty() {
            return Err(ConstraintRefusal::NoToolAvailable);
        }
        let branches: Vec<JsonValue> = match choice {
            ToolChoice::Named(name) => vec![self.call_document_schema(self.require(name)?)],
            ToolChoice::Required => self
                .tools
                .iter()
                .map(|tool| self.call_document_schema(tool))
                .collect(),
            // `is_constrained` above already excluded these two, and the match is exhaustive rather
            // than wildcarded so a new choice cannot silently fall into one of the branches above.
            ToolChoice::Auto | ToolChoice::None => {
                return Err(ConstraintRefusal::Unsatisfiable {
                    kind: ConstraintKind::ToolSchema,
                    reason: "asks for a constrained region under a choice that constrains nothing",
                });
            }
        };
        let one_call = if branches.len() == 1 {
            branches
                .into_iter()
                .next()
                .ok_or(ConstraintRefusal::NoToolAvailable)?
        } else {
            JsonValue::Object(vec![("anyOf".to_owned(), JsonValue::Array(branches))])
        };
        let document = match (parallel, encoding.parallel_shape()) {
            (ParallelToolCalls::Disallowed, _) => one_call,
            (ParallelToolCalls::Allowed { .. }, ParallelShape::OneCallPerRegion) => {
                return Err(ConstraintRefusal::ParallelCallsUnsupported {
                    format: ToolFormatName::new(encoding.family().as_str())?,
                });
            }
            (ParallelToolCalls::Allowed { max }, ParallelShape::JsonArray) => {
                JsonValue::Object(vec![
                    ("type".to_owned(), JsonValue::String("array".to_owned())),
                    ("items".to_owned(), one_call),
                    ("minItems".to_owned(), JsonValue::Number(1.0)),
                    ("maxItems".to_owned(), JsonValue::Number(f64::from(max))),
                ])
            }
        };
        JsonSchema::compile(&document, limits)
    }

    /// The schema of one call document, under the encoding's field names.
    fn call_document_schema(&self, tool: &ToolDeclaration) -> JsonValue {
        // The name is pinned to a `const`, so the mask allows exactly the bytes of the chosen tool's
        // name and no other declared tool can be spelled instead.
        JsonValue::Object(vec![
            ("type".to_owned(), JsonValue::String("object".to_owned())),
            (
                "properties".to_owned(),
                JsonValue::Object(vec![
                    (
                        "name".to_owned(),
                        JsonValue::Object(vec![(
                            "const".to_owned(),
                            JsonValue::String(tool.name().as_str().to_owned()),
                        )]),
                    ),
                    ("arguments".to_owned(), tool.parameters().clone()),
                ]),
            ),
            (
                "required".to_owned(),
                JsonValue::Array(vec![
                    JsonValue::String("name".to_owned()),
                    JsonValue::String("arguments".to_owned()),
                ]),
            ),
            ("additionalProperties".to_owned(), JsonValue::Bool(false)),
        ])
    }

    /// The canonical digest of the whole tool contract.
    ///
    /// It covers the declarations, the choice, the parallel policy and the family, because all four
    /// change what the model is allowed to emit. A capture taken under one of them does not answer
    /// a question asked under another.
    pub fn digest(
        &self,
        choice: &ToolChoice,
        parallel: ParallelToolCalls,
        family: ToolCallFamily,
    ) -> ConstraintResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(TOOL_CONTRACT_SCHEMA_VERSION);
        writer.text(family.as_str());
        writer.text(choice.as_str());
        if let ToolChoice::Named(name) = choice {
            writer.text(name.as_str());
        }
        writer.u32(parallel.max());
        writer.u32(u32::from(matches!(parallel, ParallelToolCalls::Disallowed)));
        writer.list(self.tools.len());
        for tool in &self.tools {
            writer.text(tool.name().as_str());
            writer.text(tool.description());
            writer.digest(&tool.compiled_parameters().digest()?);
        }
        let domain = SchemaId::new(
            "structured-output-tool-contract",
            TOOL_CONTRACT_SCHEMA_VERSION,
        )?;
        Ok(writer.hash(domain)?)
    }
}

/// A recognizer framed by literal bytes on both sides.
///
/// Some families wrap a call in delimiters. The delimiters are part of what the model emits, so
/// they are part of what the constraint admits: a mask that allowed the JSON document but not the
/// `<tool_call>` that has to precede it would refuse the model's first token.
#[derive(Clone)]
pub struct FramedRecognizer {
    prefix: Vec<u8>,
    suffix: Vec<u8>,
    inner: BoxedRecognizer,
    kind: ConstraintKind,
    /// How many prefix bytes have been consumed.
    prefix_at: usize,
    /// How many suffix bytes have been consumed. Only meaningful once the inner recognizer has
    /// accepted.
    suffix_at: usize,
    /// Whether the inner recognizer has been left. Once left it is never fed again, so a suffix
    /// byte cannot be mistaken for more of the document.
    in_suffix: bool,
}

/// A `Box<dyn ByteRecognizer>` that can be cloned, because [`FramedRecognizer`] is `Clone`.
struct BoxedRecognizer(Box<dyn ByteRecognizer>);

impl Clone for BoxedRecognizer {
    fn clone(&self) -> Self {
        Self(self.0.fork())
    }
}

impl FramedRecognizer {
    /// Frames a recognizer. The delimiters come from a [`ToolCallEncoding`], which is a table in
    /// this file and not a literal at a call site.
    #[must_use]
    pub fn new(
        encoding: ToolCallEncoding,
        inner: Box<dyn ByteRecognizer>,
        kind: ConstraintKind,
    ) -> Self {
        Self {
            prefix: encoding.prefix().as_bytes().to_vec(),
            suffix: encoding.suffix().as_bytes().to_vec(),
            inner: BoxedRecognizer(inner),
            kind,
            prefix_at: 0,
            suffix_at: 0,
            in_suffix: false,
        }
    }
}

impl ByteRecognizer for FramedRecognizer {
    fn feed(&mut self, byte: u8, budget: &mut Budget) -> ConstraintResult<()> {
        budget.spend(1)?;
        if self.prefix_at < self.prefix.len() {
            let expected = self.prefix.get(self.prefix_at).copied().ok_or(
                ConstraintRefusal::ArithmeticOverflow {
                    subject: "the tool-call prefix cursor",
                },
            )?;
            if byte != expected {
                return Err(ConstraintRefusal::Malformed {
                    kind: self.kind,
                    at: self.prefix_at,
                    reason: "does not continue the tool-call framing this family declares",
                });
            }
            self.prefix_at = self.prefix_at.saturating_add(1);
            return Ok(());
        }
        if !self.in_suffix {
            // While the document could still continue, the document wins. The suffix is only
            // entered once the inner recognizer accepts and the byte is the suffix's first byte,
            // which is why a suffix beginning with a byte the document could also take would be a
            // framing this crate cannot express — and the four declared families do not have one.
            let starts_suffix = self.inner.0.is_accepting()
                && self.suffix.first().is_some_and(|first| *first == byte);
            if starts_suffix {
                self.in_suffix = true;
                self.suffix_at = 1;
                return Ok(());
            }
            return self.inner.0.feed(byte, budget);
        }
        let expected =
            self.suffix
                .get(self.suffix_at)
                .copied()
                .ok_or(ConstraintRefusal::Malformed {
                    kind: self.kind,
                    at: self.suffix_at,
                    reason: "continues past the end of the tool-call framing",
                })?;
        if byte != expected {
            return Err(ConstraintRefusal::Malformed {
                kind: self.kind,
                at: self.suffix_at,
                reason: "does not continue the tool-call framing this family declares",
            });
        }
        self.suffix_at = self.suffix_at.saturating_add(1);
        Ok(())
    }

    fn is_accepting(&self) -> bool {
        self.prefix_at == self.prefix.len()
            && self.inner.0.is_accepting()
            && self.suffix_at == self.suffix.len()
    }

    fn fork(&self) -> Box<dyn ByteRecognizer> {
        Box::new(self.clone())
    }

    /// The framing is two fixed byte strings plus whatever the framed recognizer carries.
    fn fork_cost(&self) -> u64 {
        (self.prefix.len() as u64)
            .saturating_add(self.suffix.len() as u64)
            .saturating_add(self.inner.0.fork_cost())
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("framed");
        writer.u32(self.kind.code());
        writer.bytes(&self.prefix);
        writer.bytes(&self.suffix);
        writer.u64(self.prefix_at as u64);
        writer.u64(self.suffix_at as u64);
        writer.u32(u32::from(self.in_suffix));
        self.inner.0.write_canonical(writer);
    }

    fn kind(&self) -> ConstraintKind {
        self.kind
    }
}
