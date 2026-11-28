// =============================================================================
// File: lib.rs
// Description: The constraint engine of chapter 20: one contract, six constrained forms, one byte
//              recognizer under all of them, and hard bounds on untrusted input.
// Example: let mut constraint = ConstraintSpec::JsonMode.compile(&vocabulary, limits)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! Chapter 20 asks for one interface and six forms behind it — JSON Schema, JSON mode, regex, CFG,
//! EBNF and tool schemas — with limits on memory, time and complexity so that untrusted input
//! cannot block the scheduler.
//!
//! ## The shape
//!
//! ```text
//! ConstraintSpec  ──compile──▶  Box<dyn ByteRecognizer>  ──▶  RecognizerConstraint
//!   JsonSchema ─┐                     schema.rs                (the only TokenConstraint)
//!   JsonMode  ──┤──▶ SchemaRecognizer
//!   ToolSchema ─┘
//!   Regex ─────────▶ RegexRecognizer   regex.rs
//!   Cfg  ─┐
//!   Ebnf ─┴────────▶ GrammarRecognizer grammar.rs
//! ```
//!
//! Six front ends, three recognizers, **one** rule for turning a recognizer into a token mask. That
//! rule — fork the recognizer, feed the candidate token's bytes, keep the token if every byte was
//! accepted — is [`constraint::RecognizerConstraint::allowed_tokens`] and exists once. JSON mode is
//! not a separate machine from JSON Schema: it is the schema that admits any JSON value, so the two
//! cannot disagree about what JSON is.
//!
//! ## Fail-closed, in three places
//!
//! - A schema, pattern or grammar that nothing satisfies is [`ConstraintRefusal::Unsatisfiable`],
//!   raised while compiling and before a single token exists.
//! - An empty mask is [`ConstraintRefusal::NoTokenSatisfiesConstraint`]. There is no method that
//!   removes a constraint, and no "best effort" flag anywhere in the crate.
//! - A token that the last mask did not allow is refused by
//!   [`constraint::TokenConstraint::update`], so a sampler that ignored the mask produces a refusal
//!   rather than an unconstrained token.
//!
//! ## Untrusted input
//!
//! Grammars, schemas, patterns and tool schemas arrive from a client. Every size is checked against
//! [`limits::GrammarLimits`] **before** the allocation it describes, every input-controlled loop
//! spends a [`limits::Budget`], and every arithmetic on a size read from outside is checked. There
//! is no `unwrap` on any of it.
//!
//! ## What this crate does not own
//!
//! The sampling pipeline that applies a mask, the RNG and the output transform order are
//! `tenta-processors`'. The chat template is `tenta-templates`'. The vocabulary token, the
//! canonical encoder and the constraint checkpoint slot are `tenta-request-runtime`'s: this crate
//! fills [`tenta_request_runtime::CheckpointKind::Constraint`] rather than defining a second slot.

pub mod constraint;
pub mod engine;
pub mod error;
pub mod grammar;
pub mod json;
pub mod limits;
pub mod mask;
pub mod regex;
pub mod schema;
pub mod tools;
pub mod vocabulary;

#[cfg(test)]
mod tests;

pub use constraint::{
    ByteRecognizer, CONSTRAINT_SNAPSHOT_SCHEMA_VERSION, ConstraintKind, ConstraintSnapshot,
    GenerationState, RecognizerConstraint, TokenConstraint,
};
pub use engine::ConstraintSpec;
pub use error::{ConstraintRefusal, ConstraintResult, ToolFormatName};
pub use grammar::{Grammar, GrammarRecognizer, GrammarSyntax};
pub use json::{JsonValue, parse_json};
pub use limits::{Budget, GrammarLimits, LimitKind};
pub use mask::{TOKEN_MASK_SCHEMA_VERSION, TokenMask};
pub use regex::RegexRecognizer;
pub use schema::{JsonSchema, SchemaRecognizer};
pub use tools::{
    FramedRecognizer, ParallelShape, ParallelToolCalls, TOOL_CONTRACT_SCHEMA_VERSION,
    ToolCallEncoding, ToolCallFamily, ToolChoice, ToolDeclaration, ToolName, ToolSet,
};
pub use vocabulary::{
    ByteVocabulary, TokenContentRole, TokenVocabulary, VocabularySize, content_role,
};
