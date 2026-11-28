// =============================================================================
// File: engine.rs
// Description: The six constrained forms of chapter 20 as one closed set, and the single door
//              from a form to a running constraint.
// Example: let constraint = ConstraintSpec::JsonMode.compile(vocabulary, limits)?;
// =============================================================================

//! One enum, six variants, one `compile`. That is deliberate: a caller cannot reach a recognizer
//! except through [`ConstraintSpec::compile`], so there is no path that builds a
//! [`crate::RecognizerConstraint`] without the limits table, and no path that produces a constraint
//! whose kind does not match the form it came from.
//!
//! The match in [`ConstraintSpec::compile`] is exhaustive with no wildcard arm. A seventh form
//! added to the enum stops the compilation here rather than falling into JSON mode.

use crate::constraint::{ConstraintKind, RecognizerConstraint};
use crate::error::ConstraintResult;
use crate::grammar::{Grammar, GrammarSyntax};
use crate::limits::GrammarLimits;
use crate::regex::RegexRecognizer;
use crate::schema::JsonSchema;
use crate::tools::{FramedRecognizer, ParallelToolCalls, ToolCallFamily, ToolChoice, ToolSet};
use crate::vocabulary::TokenVocabulary;
use tenta_core_types::ContentHash;

/// Which constrained form a request asked for, together with the untrusted text that defines it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ConstraintSpec {
    /// A JSON Schema document, as text.
    JsonSchema { document: String },
    /// Any JSON value. Compiled through [`JsonSchema::any`], so JSON mode and JSON Schema cannot
    /// disagree about what a JSON value is.
    JsonMode,
    /// A pattern, anchored at both ends.
    Regex { pattern: String },
    /// A grammar in BNF.
    ContextFreeGrammar { source: String },
    /// The same grammar type, spelled in EBNF.
    Ebnf { source: String },
    /// A tool call: the declarations, how a tool is chosen, whether calls may be parallel, and the
    /// family whose framing the model emits.
    ToolSchema {
        tools: ToolSet,
        choice: ToolChoice,
        parallel: ParallelToolCalls,
        family: ToolCallFamily,
    },
}

impl ConstraintSpec {
    /// Which of the six forms this is.
    #[must_use]
    pub const fn kind(&self) -> ConstraintKind {
        match self {
            Self::JsonSchema { .. } => ConstraintKind::JsonSchema,
            Self::JsonMode => ConstraintKind::JsonMode,
            Self::Regex { .. } => ConstraintKind::Regex,
            Self::ContextFreeGrammar { .. } => ConstraintKind::ContextFreeGrammar,
            Self::Ebnf { .. } => ConstraintKind::Ebnf,
            Self::ToolSchema { .. } => ConstraintKind::ToolSchema,
        }
    }

    /// Compiles the form into a running constraint.
    ///
    /// Everything untrusted is read here, under `limits`, and an unsatisfiable form is refused
    /// before the constraint exists — which is what makes `unsatisfiable_schema_is_error` an error
    /// with no output rather than an error part-way through one.
    pub fn compile(
        &self,
        vocabulary: Box<dyn TokenVocabulary + Send>,
        limits: GrammarLimits,
    ) -> ConstraintResult<RecognizerConstraint> {
        let kind = self.kind();
        let recognizer: Box<dyn crate::constraint::ByteRecognizer> = match self {
            Self::JsonSchema { document } => {
                Box::new(JsonSchema::parse(document, &limits)?.recognizer(kind, &limits)?)
            }
            Self::JsonMode => Box::new(JsonSchema::any().recognizer(kind, &limits)?),
            Self::Regex { pattern } => Box::new(RegexRecognizer::compile(pattern, &limits)?),
            Self::ContextFreeGrammar { source } => {
                Box::new(Grammar::parse(source, GrammarSyntax::Bnf, &limits)?.recognizer(&limits)?)
            }
            Self::Ebnf { source } => {
                Box::new(Grammar::parse(source, GrammarSyntax::Ebnf, &limits)?.recognizer(&limits)?)
            }
            Self::ToolSchema {
                tools,
                choice,
                parallel,
                family,
            } => {
                let encoding = family.encoding();
                let schema = tools.call_schema(choice, *parallel, encoding, &limits)?;
                let document = schema.recognizer(kind, &limits)?;
                Box::new(FramedRecognizer::new(encoding, Box::new(document), kind))
            }
        };
        RecognizerConstraint::new(recognizer, vocabulary, limits)
    }

    /// The digest of the *definition*, independent of the vocabulary it will be applied to.
    ///
    /// This is what a grammar cache entry is keyed by and what a logprob capture identity carries:
    /// two requests whose constraint definitions differ are not comparable even when their text
    /// comes out the same.
    pub fn definition_digest(&self, limits: &GrammarLimits) -> ConstraintResult<ContentHash> {
        match self {
            Self::JsonSchema { document } => JsonSchema::parse(document, limits)?.digest(),
            Self::JsonMode => JsonSchema::any().digest(),
            Self::Regex { pattern } => RegexRecognizer::compile(pattern, limits)?.digest(),
            Self::ContextFreeGrammar { source } => {
                Grammar::parse(source, GrammarSyntax::Bnf, limits)?.digest()
            }
            Self::Ebnf { source } => Grammar::parse(source, GrammarSyntax::Ebnf, limits)?.digest(),
            Self::ToolSchema {
                tools,
                choice,
                parallel,
                family,
            } => tools.digest(choice, *parallel, *family),
        }
    }
}
