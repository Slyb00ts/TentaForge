// =============================================================================
// File: lib.rs
// Description: Conversation templates as model configuration: covered by the bundle signature,
//              evaluated only inside a metered sandbox.
// Example: let prompt = template.render(&coverage, &conversation, options, &sandbox)?;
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

//! Chapter 20 puts conversation templates — Jinja, ChatML, roles, multimodal placeholders, BOS/EOS
//! and generation prompts — inside the model configuration. Not beside the model: *inside* it. Two
//! consequences follow, and this crate is shaped by both.
//!
//! ## The signature answers for provenance; the sandbox answers for consequences
//!
//! A template is part of the signed bundle body, so a template the signature does not cover is
//! **rejected, not applied with a warning**:
//! [`ConversationTemplate::render`] calls [`tenta_processors::AssertedBundleCoverage::require`] as
//! its first statement, and what it compares is the template's digest rather than its name.
//!
//! But a signed template is still a program that can loop for ever. So the rendering — Jinja and
//! ChatML alike — happens inside [`tenta_processors::Sandbox::run`], under a step, output, memory
//! and wall-clock budget. The signature says where the template came from; the sandbox says what it
//! is allowed to do.
//!
//! ## The Jinja subset is small enough to enumerate
//!
//! [`jinja`] implements a closed list of constructs — output, `if`/`elif`/`else`, `for`, `set`,
//! comments and whitespace control — with a closed filter set and no expression language beyond
//! paths, literals, equality and `not`. Everything outside the list is a refusal. An undefined
//! variable is a refusal too, where real Jinja renders the empty string: a template written against
//! a newer environment must not silently produce a prompt with a turn missing.
//!
//! ## What this crate does not own
//!
//! Building and verifying the signed bundle envelope of chapter 19 is `TF-P02-023`'s; this crate
//! consumes [`tenta_processors::AssertedBundleCoverage`], which is the result of that verification.
//! The sandbox, the modality processor contracts and the sampling pipeline are `tenta-processors`'.
//! The constraint engine and the tool-call schemas are `tenta-structured-output`'s. Tokenization is
//! `tenta-tokenizer`'s: this crate produces the prompt text and stops there.
//!
//! ## One type rule, with a compilation that must fail
//!
//! There is no unsandboxed evaluation path. The evaluator is private and takes a
//! [`tenta_processors::SandboxSession`], which only [`tenta_processors::Sandbox::run`] creates:
//!
//! ```compile_fail
//! fn unsandboxed(source: &str) -> String {
//!     // `jinja` is a private module and `evaluate` needs a session nobody outside
//!     // `tenta-processors` can build. Neither half of this line compiles.
//!     tenta_templates::jinja::evaluate(source)
//! }
//! ```

pub mod chat;
pub mod date;
pub mod error;
pub mod policy;
pub mod template;

mod chatml;
mod jinja;
pub mod mistral_tekken_v15;
mod provenance;
pub mod qwen4_chat;
mod segments;

#[cfg(test)]
mod tests;

pub use chat::{
    ChatMessage, ChatRole, Conversation, MAX_CONVERSATION_BYTES, MAX_MESSAGES,
    MAX_SEGMENTS_PER_MESSAGE, MAX_TOOL_NAME_BYTES, MessageSegment, Modality, ModalityInput,
    MultimodalPlaceholder, ResolvedPlaceholder, RoleSet, TemplateData, ToolCall,
};
pub use date::TemplateDate;
pub use error::{TemplateRefusal, TemplateResult};
/// The template engine's depth bounds: what a thread that renders a template needs its stack to hold.
pub use jinja::{MAX_CALL_DEPTH, MAX_EXPRESSION_DEPTH, MAX_NESTING_DEPTH};
pub use policy::{
    BosEosPolicy, GenerationPrompt, MAX_GENERATION_PROMPT_BYTES, MAX_TOKEN_SPELLING_BYTES,
};
pub use template::{
    CONVERSATION_TEMPLATE_SCHEMA_VERSION, ConversationTemplate, MAX_TEMPLATE_NAME_BYTES,
    MAX_TEMPLATE_SOURCE_BYTES, PromptOrigin, RenderOptions, RenderedPrompt, TemplateFormat,
    TemplateVersion,
};
