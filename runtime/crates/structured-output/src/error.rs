// =============================================================================
// File: error.rs
// Description: Every refusal the constraint engine can produce, and the limit that produced it.
// Example: ConstraintRefusal::NoTokenSatisfiesConstraint { kind: ConstraintKind::JsonMode }
// =============================================================================

//! Two rules shape this list.
//!
//! **There is no "give up and let it finish".** [`ConstraintRefusal::NoTokenSatisfiesConstraint`]
//! is what a caller gets when the mask is empty, and it is the only thing a caller gets. Chapter 20
//! puts the constraint engine on the host path of every decode step, and a structured-output
//! request that ends with a completion the schema does not admit is worse than one that ends with
//! an error, because the client believes the schema held.
//!
//! **A limit says which limit.** The grammar engine reads untrusted input, so every bound it
//! enforces is named by [`LimitKind`] and carries the number that was asked for beside the number
//! that was allowed. "The grammar was rejected" is not something an operator can act on.

use crate::limits::LimitKind;
use std::fmt;
use tenta_core_types::CoreError;
use tenta_request_runtime::StepCommitRefusal;

/// Which of the six constrained forms a refusal is about.
///
/// It is the same closed set as [`crate::constraint::ConstraintKind`] because it *is* that set:
/// the refusal names the kind rather than repeating a description of it.
pub use crate::constraint::ConstraintKind;

/// Every refusal this crate can produce.
///
/// `#[non_exhaustive]` and with no `Other`: a refusal nobody has named must not decode as one
/// somebody already handles.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConstraintRefusal {
    /// A refusal from under this crate.
    Core(CoreError),
    /// A refusal from the request transaction: a vocabulary piece that cannot be read, a
    /// checkpoint slot of the wrong kind.
    StepCommit(Box<StepCommitRefusal>),

    // ---- vocabulary and mask ------------------------------------------------------------------
    /// A vocabulary with no tokens. Every mask over it would be empty, so every request would end
    /// in the refusal below and none of them would say why.
    EmptyVocabulary,
    /// A vocabulary larger than a mask can address.
    VocabularyTooLarge { tokens: u64, limit: u64 },
    /// A token outside the vocabulary the mask was built over.
    TokenOutsideVocabulary { token: u32, vocabulary: u32 },
    /// Two masks of different vocabularies combined. The result would be a mask over neither.
    MaskVocabularyMismatch { left: u32, right: u32 },
    /// A token that spells no content of its own, asked for as content.
    ///
    /// A marker — a control token, an unknown-token placeholder — decodes to its own spelling or to
    /// nothing depending on how the answer is rendered, so there is no byte string a constraint
    /// could be a statement about. `allowed_tokens` answers this refusal by leaving the token out of
    /// the mask, which is why a constrained region never emits one; every other refusal from a
    /// vocabulary stops the mask instead of narrowing it.
    TokenSpellsNoContent {
        token: u32,
        /// What kind of marker it is, in the vocabulary's own words.
        what: &'static str,
    },
    /// A vocabulary that cannot read one of its own pieces, in that vocabulary's own words.
    VocabularyPieceUnreadable { refusal: String },

    // ---- the fail-closed centre ---------------------------------------------------------------
    /// No token in the vocabulary can continue the constrained output.
    ///
    /// This is the refusal the card's `constraint_never_disabled_to_finish` is about. There is no
    /// path in this crate that answers it by widening the mask.
    NoTokenSatisfiesConstraint { kind: ConstraintKind, position: u32 },
    /// A schema, grammar or pattern that no string satisfies, found while compiling it.
    ///
    /// Found before a single token is produced, which is the point: an unsatisfiable schema must
    /// not be discovered on the last token of a half-emitted answer.
    Unsatisfiable {
        kind: ConstraintKind,
        reason: &'static str,
    },
    /// A token fed to a constraint that its own mask did not allow.
    TokenNotAllowed { kind: ConstraintKind, token: u32 },
    /// The constrained output was asked to end while the recognizer was not in an accepting state.
    NotAccepting { kind: ConstraintKind },

    // ---- untrusted input ----------------------------------------------------------------------
    /// A bound exceeded before anything was allocated.
    LimitExceeded {
        limit: LimitKind,
        requested: u64,
        allowed: u64,
    },
    /// A bound exceeded while running. The engine stopped inside its declared budget.
    BudgetExhausted {
        limit: LimitKind,
        spent: u64,
        budget: u64,
    },
    /// Input this crate cannot read, at the byte offset where reading stopped.
    Malformed {
        kind: ConstraintKind,
        at: usize,
        reason: &'static str,
    },
    /// Arithmetic that would have wrapped. Every size read from outside is checked.
    ArithmeticOverflow { subject: &'static str },

    // ---- tools --------------------------------------------------------------------------------
    /// A tool-call encoding this build does not know. Never a default encoding.
    UnknownToolFormat { format: ToolFormatName },
    /// A forced tool choice naming a tool that was not declared.
    ToolNotDeclared { name: String },
    /// Two declarations of one tool name.
    DuplicateTool { name: String },
    /// A tool set with no tools, under a choice that requires one.
    NoToolAvailable,
    /// Parallel calls asked for under an encoding that cannot express them.
    ParallelCallsUnsupported { format: ToolFormatName },
}

/// The spelling of a tool-call encoding, as it arrived from outside.
///
/// A `String` rather than a `&'static str` because it is exactly the thing that came from a
/// caller: the refusal has to be able to quote a name this build never heard of.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ToolFormatName(String);

impl ToolFormatName {
    /// Takes a spelling, bounding its length so a refusal cannot be made enormous by a caller.
    pub fn new(text: &str) -> ConstraintResult<Self> {
        if text.is_empty() || text.len() > Self::MAX_LEN {
            return Err(ConstraintRefusal::LimitExceeded {
                limit: LimitKind::ToolFormatNameBytes,
                requested: text.len() as u64,
                allowed: Self::MAX_LEN as u64,
            });
        }
        Ok(Self(text.to_owned()))
    }

    /// The longest spelling a refusal will quote.
    pub const MAX_LEN: usize = 64;

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ToolFormatName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// The result every fallible entry point of this crate returns.
pub type ConstraintResult<T> = Result<T, ConstraintRefusal>;

impl From<CoreError> for ConstraintRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<StepCommitRefusal> for ConstraintRefusal {
    fn from(error: StepCommitRefusal) -> Self {
        Self::StepCommit(Box::new(error))
    }
}

impl fmt::Display for ConstraintRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::StepCommit(error) => write!(formatter, "{error}"),
            Self::EmptyVocabulary => formatter.write_str(
                "the vocabulary holds no tokens, so no mask over it could ever allow one",
            ),
            Self::VocabularyTooLarge { tokens, limit } => write!(
                formatter,
                "the vocabulary holds {tokens} tokens and a mask addresses at most {limit}"
            ),
            Self::TokenOutsideVocabulary { token, vocabulary } => write!(
                formatter,
                "token {token} is outside the vocabulary of {vocabulary} tokens the mask was built over"
            ),
            Self::MaskVocabularyMismatch { left, right } => write!(
                formatter,
                "a mask over {left} tokens cannot be combined with one over {right}"
            ),
            Self::TokenSpellsNoContent { token, what } => write!(
                formatter,
                "token {token} is {what} and spells no content, so no constraint admits it"
            ),
            Self::VocabularyPieceUnreadable { refusal } => write!(
                formatter,
                "the vocabulary cannot read one of its own pieces: {refusal}"
            ),
            Self::NoTokenSatisfiesConstraint { kind, position } => write!(
                formatter,
                "no token continues the {kind} constraint at position {position}, and the \
                 constraint is not removed so that generation can finish"
            ),
            Self::Unsatisfiable { kind, reason } => write!(
                formatter,
                "the {kind} constraint admits no output at all: it {reason}"
            ),
            Self::TokenNotAllowed { kind, token } => write!(
                formatter,
                "token {token} was committed against the {kind} constraint, which did not allow it"
            ),
            Self::NotAccepting { kind } => write!(
                formatter,
                "the {kind} constraint was asked to end on an incomplete value"
            ),
            Self::LimitExceeded {
                limit,
                requested,
                allowed,
            } => write!(
                formatter,
                "{limit} was asked for {requested} and the engine allows {allowed}"
            ),
            Self::BudgetExhausted {
                limit,
                spent,
                budget,
            } => write!(
                formatter,
                "{limit} spent {spent} of a budget of {budget} and stopped"
            ),
            Self::Malformed { kind, at, reason } => write!(
                formatter,
                "the {kind} input is not readable at byte {at}: it {reason}"
            ),
            Self::ArithmeticOverflow { subject } => {
                write!(formatter, "{subject} would have overflowed and was refused")
            }
            Self::UnknownToolFormat { format } => write!(
                formatter,
                "`{format}` is not a tool-call encoding this build knows, and there is no default one"
            ),
            Self::ToolNotDeclared { name } => {
                write!(formatter, "tool `{name}` was chosen and never declared")
            }
            Self::DuplicateTool { name } => {
                write!(formatter, "tool `{name}` was declared twice")
            }
            Self::NoToolAvailable => {
                formatter.write_str("a tool call was required and no tool was declared")
            }
            Self::ParallelCallsUnsupported { format } => write!(
                formatter,
                "the `{format}` encoding cannot express more than one call in one message"
            ),
        }
    }
}

impl std::error::Error for ConstraintRefusal {}
