// =============================================================================
// File: error.rs
// Description: Every refusal the conversation-template path can produce, and the reason it names.
// Example: TemplateRefusal::UnknownFilter { name: "reverse".to_owned() }
// =============================================================================

//! One rule shapes this list: **a template is untrusted text, and every way of reading it wrong is
//! a refusal that says which way.**
//!
//! A template that names a variable the environment does not hold, a filter this build does not
//! have, or a block it never closes is not rendered with the offending part left out. Rendering it
//! anyway produces a prompt the model was not configured for, and the failure then shows up as a
//! bad answer rather than as an error — which is the shape this tree spends its time preventing.
//!
//! There is no `Other` and no `Unknown` variant: a refusal nobody has named must not decode as one
//! somebody already handles.

use crate::chat::{ChatRole, Modality};
use crate::template::TemplateFormat;
use std::fmt;
use tenta_core_types::CoreError;
use tenta_processors::ProcessorRefusal;
use tenta_request_runtime::StepCommitRefusal;

/// Every refusal this crate can produce.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TemplateRefusal {
    Core(CoreError),
    /// A refusal from the sandbox or from the bundle coverage. Carried rather than flattened:
    /// whether an evaluation ran out of steps or out of time is `tenta-processors`' answer to give.
    Processor(Box<ProcessorRefusal>),
    StepCommit(Box<StepCommitRefusal>),

    // ---- the template as a configured component ------------------------------------------------
    /// A template format spelling this build does not know. Never the nearest known format.
    UnknownTemplateFormat {
        spelling: String,
    },
    /// A template source longer than the bound declared for it.
    SourceTooLong {
        bytes: u64,
        allowed: u64,
    },
    /// A format whose rendering *is* the format, carrying a body anyway.
    ///
    /// ChatML is a declared rendering, not a program. A ChatML template with a body is a caller who
    /// believes the body will run, and it would not.
    FormatCarriesBody {
        format: TemplateFormat,
    },
    /// A BOS/EOS policy that contradicts itself — adding a token it has no spelling for.
    BosEosPolicyContradiction {
        subject: &'static str,
    },
    /// A generation prompt asked for by a request whose template declares none.
    GenerationPromptNotDeclared,

    // ---- the conversation ----------------------------------------------------------------------
    /// A role spelling this build does not know.
    UnknownRoleSpelling {
        spelling: String,
    },
    /// A role the template does not declare a rendering for.
    ///
    /// Dropping the message instead would send the model a conversation that is missing a turn.
    RoleNotPermitted {
        role: ChatRole,
    },
    /// A tool message with no tool name.
    ToolNameRequired,
    /// A tool name on a message whose role is not `tool`.
    ToolNameNotPermitted {
        role: ChatRole,
    },
    /// Reasoning on a message whose role is not `assistant`.
    ReasoningNotPermitted {
        role: ChatRole,
    },
    /// A tool name outside the canonical character set, or empty, or over-long.
    MalformedToolName,
    /// A conversation larger than one this crate will render.
    ConversationTooLarge {
        subject: &'static str,
        requested: u64,
        allowed: u64,
    },

    // ---- multimodal placeholders ----------------------------------------------------------------
    /// A placeholder in the conversation with no modality input to fill it.
    PlaceholderWithoutInput {
        modality: Modality,
        index: u32,
    },
    /// A modality input no placeholder refers to.
    ///
    /// Refused rather than ignored: an image the prompt never mentions is an image the caller
    /// believes the model saw.
    InputWithoutPlaceholder {
        modality: Modality,
        index: u32,
    },
    /// Two placeholders, or two inputs, for one `(modality, index)` pair.
    DuplicateModalitySlot {
        modality: Modality,
        index: u32,
    },

    // ---- reading the template --------------------------------------------------------------------
    /// Source this crate cannot read, at the byte offset where reading stopped.
    MalformedSource {
        at: usize,
        reason: &'static str,
    },
    /// A block opened and never closed, or closed by the wrong keyword.
    UnbalancedBlock {
        at: usize,
        expected: &'static str,
    },
    /// Blocks nested deeper than the crate's bound.
    ///
    /// Checked before recursing, so a template with ten thousand nested `for` blocks is a refusal
    /// and not a stack overflow.
    NestingTooDeep {
        depth: u32,
        allowed: u32,
    },
    /// A path the environment does not hold. Never an empty string.
    UnknownVariable {
        path: String,
    },
    /// A name the render environment **declares and does not supply**, used as anything other than
    /// the question "was it supplied?".
    ///
    /// This is not [`Self::UnknownVariable`] and must not be read as a softer form of it. An
    /// unknown name is a name nobody wrote down, and it is refused wherever it appears — including
    /// under `is defined`. A declared optional is a name this build knows about and cannot fill,
    /// because the capability behind it does not exist yet; `reason` says which one. `ADR-0007`
    /// carries the argument.
    OptionalNotSupplied {
        path: String,
        reason: &'static str,
    },
    /// A filter this build does not have. Never applied as identity.
    UnknownFilter {
        name: String,
    },
    /// A test this build does not have — what may follow `is`. Never answered `false`.
    ///
    /// Answering `false` would be the worse failure of the two: `{% if x is <unknown> %}` would
    /// silently take the other arm and the prompt would be a shape the template never wrote.
    UnknownTest {
        name: String,
    },
    /// A function, macro or method this build does not have. Never a no-op.
    UnknownCallable {
        name: String,
    },
    /// A filter called with the wrong number of arguments.
    FilterArity {
        name: String,
        given: usize,
        expected: usize,
    },
    /// A macro parameter with no argument and no default, or an argument the macro does not
    /// declare.
    MacroArgumentMissing {
        macro_name: String,
        parameter: String,
    },
    /// The template called `raise_exception`.
    ///
    /// **A refusal and not a rendering.** Every chat template a model file declares uses it to say
    /// "this conversation is not one I can frame" — no user turn, a system turn out of place, an
    /// image in a system message. Rendering the message into the prompt instead would send the
    /// model the complaint as if it were the conversation.
    TemplateRaised {
        message: String,
    },
    /// Integer arithmetic that does not fit. Never a wrapped result.
    ArithmeticOverflow {
        operator: &'static str,
    },
    /// A subscript outside the sequence it indexes. Never the nearest element and never nothing.
    IndexOutOfRange {
        position: i64,
        length: u64,
    },
    /// A value used as something it is not — iterating a string, taking `.role` of a number.
    ///
    /// Both sides are named: what the template needed, and what it actually had. "A type mismatch"
    /// on its own is not something the author of a template can act on.
    TypeMismatch {
        path: String,
        expected: &'static str,
        found: &'static str,
    },
    /// The rendering could not say, byte for byte, which part of the prompt is the template's and
    /// which part a client wrote.
    ///
    /// **Refused rather than encoded as markers.** Step 5 parses the model's control markers only
    /// in the template's part; a prompt whose content ranges do not describe it exactly cannot be
    /// encoded safely, and falling back to parsing markers everywhere would let a client's text
    /// open a turn.
    ContentProvenanceLost {
        reason: &'static str,
    },
}

/// The result every fallible entry point of this crate returns.
pub type TemplateResult<T> = Result<T, TemplateRefusal>;

impl From<CoreError> for TemplateRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<ProcessorRefusal> for TemplateRefusal {
    fn from(error: ProcessorRefusal) -> Self {
        Self::Processor(Box::new(error))
    }
}

impl From<StepCommitRefusal> for TemplateRefusal {
    fn from(error: StepCommitRefusal) -> Self {
        Self::StepCommit(Box::new(error))
    }
}

impl fmt::Display for TemplateRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::Processor(error) => write!(formatter, "{error}"),
            Self::StepCommit(error) => write!(formatter, "{error}"),
            Self::UnknownTemplateFormat { spelling } => write!(
                formatter,
                "`{spelling}` is not a template format this build knows, and there is no nearest \
                 one to fall back to"
            ),
            Self::SourceTooLong { bytes, allowed } => write!(
                formatter,
                "the template source is {bytes} bytes and at most {allowed} are allowed"
            ),
            Self::FormatCarriesBody { format } => write!(
                formatter,
                "the {format} format is a declared rendering rather than a program, and this \
                 template carries a body that would never run"
            ),
            Self::BosEosPolicyContradiction { subject } => write!(
                formatter,
                "the token policy adds {subject} and gives no spelling for it"
            ),
            Self::GenerationPromptNotDeclared => formatter.write_str(
                "a generation prompt was asked for and the template declares none, so there is \
                 nothing to append",
            ),
            Self::UnknownRoleSpelling { spelling } => write!(
                formatter,
                "`{spelling}` is not a conversation role this build knows"
            ),
            Self::RoleNotPermitted { role } => write!(
                formatter,
                "the template declares no rendering for the {role} role, and the message is \
                 refused rather than dropped from the conversation"
            ),
            Self::ToolNameRequired => formatter.write_str(
                "a tool message carries no tool name, and a tool result that \
                                     does not say which tool produced it is not a tool result",
            ),
            Self::ToolNameNotPermitted { role } => write!(
                formatter,
                "a {role} message carries a tool name, which only a tool message has"
            ),
            Self::ReasoningNotPermitted { role } => write!(
                formatter,
                "a {role} message carries reasoning, which only an assistant message has"
            ),
            Self::MalformedToolName => formatter.write_str(
                "the tool name is empty, over-long, or outside the canonical character set",
            ),
            Self::ConversationTooLarge {
                subject,
                requested,
                allowed,
            } => write!(
                formatter,
                "the conversation names {requested} {subject} and at most {allowed} are allowed"
            ),
            Self::PlaceholderWithoutInput { modality, index } => write!(
                formatter,
                "the conversation holds a {modality} placeholder at index {index} and no input \
                 fills it"
            ),
            Self::InputWithoutPlaceholder { modality, index } => write!(
                formatter,
                "a {modality} input at index {index} is referred to by no placeholder, and an \
                 input the prompt never mentions is one the model would not see"
            ),
            Self::DuplicateModalitySlot { modality, index } => write!(
                formatter,
                "the {modality} slot at index {index} is named twice"
            ),
            Self::MalformedSource { at, reason } => write!(
                formatter,
                "the template source is not readable at byte {at}: it {reason}"
            ),
            Self::UnbalancedBlock { at, expected } => write!(
                formatter,
                "the block at byte {at} is never closed by {expected}"
            ),
            Self::NestingTooDeep { depth, allowed } => write!(
                formatter,
                "the template nests {depth} blocks deep and at most {allowed} are allowed"
            ),
            Self::UnknownVariable { path } => write!(
                formatter,
                "the template names `{path}`, which the render environment does not hold; it is \
                 refused rather than rendered as nothing"
            ),
            Self::OptionalNotSupplied { path, reason } => write!(
                formatter,
                "the template uses `{path}`, which this deployment declares as optional and does \
                 not supply because {reason}; only `is defined`, `is undefined`, a truth test and \
                 `default(…)` may ask about it"
            ),
            Self::UnknownFilter { name } => write!(
                formatter,
                "the template applies the filter `{name}`, which this build does not have; it is \
                 refused rather than applied as identity"
            ),
            Self::UnknownTest { name } => write!(
                formatter,
                "the template asks `is {name}`, which is not a test this build has; it is refused \
                 rather than answered `false`"
            ),
            Self::UnknownCallable { name } => write!(
                formatter,
                "the template calls `{name}`, which is neither a function this build has nor a \
                 macro the template defined"
            ),
            Self::FilterArity {
                name,
                given,
                expected,
            } => write!(
                formatter,
                "the template passes {given} arguments to the filter `{name}`, which takes \
                 {expected}"
            ),
            Self::MacroArgumentMissing {
                macro_name,
                parameter,
            } => write!(
                formatter,
                "the call to the macro `{macro_name}` does not match its parameters at \
                 `{parameter}`"
            ),
            Self::TemplateRaised { message } => write!(
                formatter,
                "the template refused this conversation itself: {message}"
            ),
            Self::ArithmeticOverflow { operator } => write!(
                formatter,
                "the template's {operator} does not fit in the integer this subset holds, and the \
                 result is refused rather than wrapped"
            ),
            Self::IndexOutOfRange { position, length } => write!(
                formatter,
                "the template subscripts position {position} of a sequence of {length}, which is \
                 outside it"
            ),
            Self::TypeMismatch {
                path,
                expected,
                found,
            } => write!(
                formatter,
                "the template uses `{path}` as {expected}, and it is {found}"
            ),
            Self::ContentProvenanceLost { reason } => write!(
                formatter,
                "the rendered prompt cannot be split into the template's text and the \
                 conversation's content ({reason}), so it is refused rather than encoded with the \
                 content's markers parsed"
            ),
        }
    }
}

impl std::error::Error for TemplateRefusal {}
