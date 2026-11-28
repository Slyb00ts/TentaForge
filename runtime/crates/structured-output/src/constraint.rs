// =============================================================================
// File: constraint.rs
// Description: The constraint contract of chapter 20 — allowed_tokens, update, snapshot — and the
//              one byte recognizer every constrained form compiles down to.
// Example: let mask = constraint.allowed_tokens(&state)?;
// =============================================================================

//! Chapter 20 gives the interface:
//!
//! ```text
//! pub trait TokenConstraint: Send {
//!     fn allowed_tokens(&mut self, state: &GenerationState) -> Result<TokenMask>;
//!     fn update(&mut self, token: TokenId) -> Result<()>;
//!     fn snapshot(&self) -> Result<ConstraintSnapshot>;
//! }
//! ```
//!
//! and six forms it has to support: JSON Schema, JSON mode, regex, CFG, EBNF and tool schemas.
//! Six front ends, **one** back end: each of them compiles to a [`ByteRecognizer`], and
//! [`RecognizerConstraint`] turns any recognizer into a `TokenConstraint`. So the rule that decides
//! whether a token may be produced — feed its bytes to a fork of the recognizer and keep it if
//! every byte was accepted — is written once, and the mask a JSON Schema produces cannot drift from
//! the mask an EBNF grammar produces.
//!
//! ## The two properties the card is about
//!
//! **The mask is computed before the draw, and a masked-out token can never be produced.**
//! [`RecognizerConstraint::update`] refuses a token its own last mask did not allow, so a sampler
//! that drew outside the mask is a refusal at the constraint rather than a token in the output. The
//! sampling pipeline in `tenta-processors` puts the constraint stage before selection by
//! construction; this is the second, independent guard.
//!
//! **The constraint is never removed to let generation finish.** An empty mask is
//! [`crate::ConstraintRefusal::NoTokenSatisfiesConstraint`]. There is no method on this trait that
//! disables it, and none of the six front ends has a "best effort" mode.
//!
//! ## What the per-mask budget covers
//!
//! Building one mask is the engine's hot path: it runs once per decode step, over the whole
//! vocabulary, on grammar text that came from outside the process. Its bound is
//! [`LimitKind::MaskSteps`], and it is charged for the work the mask *performs* — the bytes of each
//! candidate's spelling, the state each fork copies ([`ByteRecognizer::fork_cost`]) and every step
//! each fork takes ([`ByteRecognizer::feed`] spends the same counter). Charging only the spelling
//! would bound the vocabulary rather than the work: an ambiguous grammar makes one candidate byte
//! cost an Earley pass that grows quadratically in the committed prefix while the spelling stays
//! one byte long, which is `the_mask_budget_is_charged_the_work_and_not_the_spelling_length`.
//!
//! What the budget still does not cover: the memory a fork holds while it lives. The *copying* is
//! charged, the residency is not — it is bounded instead by [`LimitKind::ActiveStates`] and
//! [`LimitKind::OutputBytes`] inside each recognizer, and only one fork is alive at a time here.

use crate::error::{ConstraintRefusal, ConstraintResult};
use crate::limits::{Budget, GrammarLimits, LimitKind};
use crate::mask::TokenMask;
use crate::vocabulary::{TokenVocabulary, VocabularySize};
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::{Checkpoint, CheckpointKind, TokenId};

/// The schema version of the constraint snapshot encoding.
pub const CONSTRAINT_SNAPSHOT_SCHEMA_VERSION: u32 = 1;

/// Which constrained form a constraint is.
///
/// A closed set, and an unknown spelling of one is a refusal in [`Self::parse`] rather than a
/// nearest match: a request asking for a form this build does not have must not be answered by a
/// different form that happens to be spelled similarly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ConstraintKind {
    JsonSchema,
    JsonMode,
    Regex,
    ContextFreeGrammar,
    Ebnf,
    ToolSchema,
}

impl ConstraintKind {
    pub const ALL: &'static [Self] = &[
        Self::JsonSchema,
        Self::JsonMode,
        Self::Regex,
        Self::ContextFreeGrammar,
        Self::Ebnf,
        Self::ToolSchema,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::JsonSchema => "json-schema",
            Self::JsonMode => "json-mode",
            Self::Regex => "regex",
            Self::ContextFreeGrammar => "cfg",
            Self::Ebnf => "ebnf",
            Self::ToolSchema => "tool-schema",
        }
    }

    /// The wire code: the index in [`Self::ALL`].
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::JsonSchema => 0,
            Self::JsonMode => 1,
            Self::Regex => 2,
            Self::ContextFreeGrammar => 3,
            Self::Ebnf => 4,
            Self::ToolSchema => 5,
        }
    }

    /// The kind a wire code names, or nothing. Never a default.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// The kind a text names, or nothing.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|kind| kind.as_str() == text)
    }
}

impl fmt::Display for ConstraintKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Where a request's generation currently is, as a constraint sees it.
///
/// The committed prefix and nothing else. A constraint that could read the sampler's internals
/// would be a constraint whose answer depended on how the token was chosen, and the mask has to be
/// the same whether the token came from greedy selection, from a seeded draw or from a
/// speculative proposal being verified.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationState {
    committed: Vec<TokenId>,
    vocabulary: VocabularySize,
}

impl GenerationState {
    /// A state at the beginning of the constrained region.
    #[must_use]
    pub const fn start(vocabulary: VocabularySize) -> Self {
        Self {
            committed: Vec::new(),
            vocabulary,
        }
    }

    /// Appends one committed token, refusing one outside the vocabulary and refusing to grow past
    /// [`LimitKind::OutputBytes`] worth of tokens.
    pub fn commit(&mut self, token: TokenId, limits: &GrammarLimits) -> ConstraintResult<()> {
        self.vocabulary.admit(token)?;
        let next = (self.committed.len() as u64).checked_add(1).ok_or(
            ConstraintRefusal::ArithmeticOverflow {
                subject: "the committed token count",
            },
        )?;
        // Every token spells at least one byte — `ByteVocabulary::new` refuses one that spells
        // none — so the token count is bounded by the output byte budget and needs no second bound.
        limits.admit(LimitKind::OutputBytes, next)?;
        self.committed.push(token);
        Ok(())
    }

    #[must_use]
    pub fn committed(&self) -> &[TokenId] {
        &self.committed
    }

    /// How many tokens have been committed. The position a refusal reports.
    #[must_use]
    pub fn position(&self) -> u32 {
        u32::try_from(self.committed.len()).unwrap_or(u32::MAX)
    }

    #[must_use]
    pub const fn vocabulary(&self) -> VocabularySize {
        self.vocabulary
    }
}

/// What a constraint's position is, as a thing the request transaction can store.
///
/// The step commit carries a [`Checkpoint`] holding a kind and a content hash and nothing else;
/// what the hash is *of* belongs here. [`Self::checkpoint`] is the bridge, and it always produces
/// [`CheckpointKind::Constraint`] — there is no argument for the kind, so a constraint snapshot
/// cannot end up in the sampler slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstraintSnapshot {
    kind: ConstraintKind,
    /// How many tokens the constraint has consumed.
    consumed: u32,
    /// Whether the recognizer would accept an end here.
    accepting: bool,
    /// The digest of the recognizer's own state.
    recognizer: ContentHash,
}

impl ConstraintSnapshot {
    /// Seals a snapshot from a recognizer's own encoding of itself.
    pub fn seal(
        kind: ConstraintKind,
        consumed: u32,
        accepting: bool,
        recognizer: &dyn ByteRecognizer,
    ) -> ConstraintResult<Self> {
        let mut writer = CanonicalWriter::new();
        writer.u32(CONSTRAINT_SNAPSHOT_SCHEMA_VERSION);
        writer.u32(kind.code());
        recognizer.write_canonical(&mut writer);
        let domain = SchemaId::new(
            "structured-output-recognizer",
            CONSTRAINT_SNAPSHOT_SCHEMA_VERSION,
        )?;
        Ok(Self {
            kind,
            consumed,
            accepting,
            recognizer: writer.hash(domain)?,
        })
    }

    #[must_use]
    pub const fn kind(&self) -> ConstraintKind {
        self.kind
    }

    #[must_use]
    pub const fn consumed(&self) -> u32 {
        self.consumed
    }

    /// Whether the constrained output could legally end here.
    #[must_use]
    pub const fn is_accepting(&self) -> bool {
        self.accepting
    }

    #[must_use]
    pub const fn recognizer(&self) -> &ContentHash {
        &self.recognizer
    }

    /// The digest of the whole snapshot.
    pub fn digest(&self) -> ConstraintResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(CONSTRAINT_SNAPSHOT_SCHEMA_VERSION);
        writer.u32(self.kind.code());
        writer.u32(self.consumed);
        writer.u32(u32::from(self.accepting));
        writer.digest(&self.recognizer);
        let domain = SchemaId::new(
            "structured-output-constraint-snapshot",
            CONSTRAINT_SNAPSHOT_SCHEMA_VERSION,
        )?;
        Ok(writer.hash(domain)?)
    }

    /// The checkpoint the decode commit carries for this constraint.
    pub fn checkpoint(&self) -> ConstraintResult<Checkpoint> {
        Ok(Checkpoint::new(CheckpointKind::Constraint, self.digest()?))
    }
}

/// The contract of chapter 20.
pub trait TokenConstraint: Send {
    /// The tokens allowed at this position.
    ///
    /// An empty answer is a refusal, not an empty mask: a caller that received one would have to
    /// decide what to do, and the only correct decision is the one made here.
    fn allowed_tokens(&mut self, state: &GenerationState) -> ConstraintResult<TokenMask>;

    /// Takes one committed token.
    fn update(&mut self, token: TokenId) -> ConstraintResult<()>;

    /// The constraint's position, as the request transaction stores it.
    fn snapshot(&self) -> ConstraintResult<ConstraintSnapshot>;

    /// Which of the six forms this constraint is.
    fn kind(&self) -> ConstraintKind;

    /// Whether the constrained output could legally end here.
    fn is_accepting(&self) -> bool;
}

/// What every constrained form compiles to: something that reads bytes and says whether they are
/// still legal.
///
/// `fork` rather than `Clone` because the trait is used behind `dyn`: building a mask forks the
/// recognizer once per candidate token and throws each fork away.
pub trait ByteRecognizer: Send {
    /// Consumes one byte. `Err` means this byte cannot continue the output.
    ///
    /// `budget` is spent by every input-controlled loop inside, so a recognizer cannot run for a
    /// number of steps the caller did not agree to.
    fn feed(&mut self, byte: u8, budget: &mut Budget) -> ConstraintResult<()>;

    /// Whether the output could legally end here.
    fn is_accepting(&self) -> bool;

    /// An independent copy, for trying a candidate token.
    fn fork(&self) -> Box<dyn ByteRecognizer>;

    /// How much state [`Self::fork`] copies, in the same units [`Self::feed`] spends.
    ///
    /// Forking is not free and it is not constant: an Earley recognizer carries one item set per
    /// byte consumed, so a fork deep in a generation copies more than a fork at the start. The mask
    /// builder charges this before every fork, so the per-mask budget covers the copying as well as
    /// the stepping.
    fn fork_cost(&self) -> u64;

    /// Writes the recognizer's own state into a canonical encoding, for the snapshot.
    fn write_canonical(&self, writer: &mut CanonicalWriter);

    /// Which form compiled to this recognizer.
    fn kind(&self) -> ConstraintKind;
}

/// Turns any [`ByteRecognizer`] into the [`TokenConstraint`] of chapter 20.
///
/// This is the only implementation of `TokenConstraint` in the crate. The rule "a token is allowed
/// exactly when a fork of the recognizer accepts every one of its bytes" lives here and nowhere
/// else, so the six forms cannot disagree about it.
pub struct RecognizerConstraint {
    recognizer: Box<dyn ByteRecognizer>,
    vocabulary: Box<dyn TokenVocabulary + Send>,
    limits: GrammarLimits,
    size: VocabularySize,
    consumed: u32,
    /// The last mask handed out. [`Self::update`] refuses a token that is not in it, which is the
    /// guard that a masked-out token can never be committed even if a sampler ignored the mask.
    last_mask: Option<TokenMask>,
}

impl RecognizerConstraint {
    /// Builds the constraint, refusing a recognizer that already accepts nothing.
    ///
    /// The first mask is computed here, before any token exists. A form that no token can begin —
    /// an unsatisfiable schema, a pattern over characters the vocabulary cannot spell — is a
    /// refusal at construction and not a half-emitted answer.
    pub fn new(
        recognizer: Box<dyn ByteRecognizer>,
        vocabulary: Box<dyn TokenVocabulary + Send>,
        limits: GrammarLimits,
    ) -> ConstraintResult<Self> {
        let size = vocabulary.size(&limits)?;
        let mut constraint = Self {
            recognizer,
            vocabulary,
            limits,
            size,
            consumed: 0,
            last_mask: None,
        };
        let state = GenerationState::start(size);
        let mask = constraint.allowed_tokens(&state)?;
        constraint.last_mask = Some(mask);
        Ok(constraint)
    }

    /// The mask handed out at the current position, if one has been asked for.
    #[must_use]
    pub const fn current_mask(&self) -> Option<&TokenMask> {
        self.last_mask.as_ref()
    }

    /// The vocabulary size this constraint masks over.
    #[must_use]
    pub const fn vocabulary(&self) -> VocabularySize {
        self.size
    }
}

impl std::fmt::Debug for RecognizerConstraint {
    /// Hand-written because two fields are `Box<dyn _>`. It prints what a failing test needs — the
    /// form, how far it has got and how wide the current mask is — and never the recognizer's
    /// internals, which are a different question and are answered by [`TokenConstraint::snapshot`].
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RecognizerConstraint")
            .field("kind", &self.recognizer.kind())
            .field("vocabulary", &self.size.get())
            .field("consumed", &self.consumed)
            .field("accepting", &self.recognizer.is_accepting())
            .field(
                "allowed",
                &self.last_mask.as_ref().map(TokenMask::allowed_count),
            )
            .finish()
    }
}

impl TokenConstraint for RecognizerConstraint {
    fn allowed_tokens(&mut self, state: &GenerationState) -> ConstraintResult<TokenMask> {
        if state.vocabulary() != self.size {
            return Err(ConstraintRefusal::MaskVocabularyMismatch {
                left: self.size.get(),
                right: state.vocabulary().get(),
            });
        }
        let mut mask = TokenMask::deny_all(self.size);
        let mut mask_budget = self.limits.budget(LimitKind::MaskSteps);
        let per_candidate = self.limits.allowance(LimitKind::RecognizerSteps);
        let end_of_sequence = self.vocabulary.end_of_sequence();
        for token in self.size.tokens() {
            if token == end_of_sequence {
                // The end token is allowed exactly where the output could legally end. This is what
                // stops a constrained answer from being truncated into an invalid one.
                if self.recognizer.is_accepting() {
                    mask.allow(token)?;
                }
                continue;
            }
            let bytes = match self.vocabulary.token_bytes(token) {
                Ok(bytes) => bytes,
                // A marker spells no content, so it is left out of the mask — at every position and
                // under every one of the six forms. This is the only refusal the loop answers with
                // "not this token": it is a statement about the token and not about the grammar,
                // the budget or the input, and each of those still stops the mask below.
                Err(ConstraintRefusal::TokenSpellsNoContent { .. }) => continue,
                Err(other) => return Err(other),
            };
            // Everything this candidate costs is charged to the one per-mask budget: the bytes of
            // its spelling, the state its fork copies, and — through `feed` below — every step the
            // recognizer actually takes. A budget charged only for the spelling would be a bound on
            // the vocabulary and not on the work, and the work per byte is grammar-controlled.
            mask_budget.spend(bytes.len() as u64)?;
            mask_budget.spend(self.recognizer.fork_cost())?;
            let mut fork = self.recognizer.fork();
            let spent_before_candidate = mask_budget.spent();
            let mut survives = true;
            for byte in &bytes {
                match fork.feed(*byte, &mut mask_budget) {
                    Ok(()) => {}
                    // The byte does not continue the output. That is the ordinary answer for most
                    // of the vocabulary and it is what makes the mask a mask.
                    Err(ConstraintRefusal::Malformed { .. }) => {
                        survives = false;
                        break;
                    }
                    // A budget or a limit is *not* an answer about this token. Swallowing it here
                    // would turn a pathological grammar into `NoTokenSatisfiesConstraint`, which
                    // names the wrong cause and hides a denial-of-service input behind an ordinary
                    // structured-output error.
                    Err(other) => return Err(other),
                }
                // The per-candidate bound still applies on top of the per-mask one: one token's
                // spelling may not spend more than `LimitKind::RecognizerSteps` even when the mask
                // as a whole still has budget left. Checked after each byte rather than inside
                // `feed`, so a single byte may overshoot it — by at most what the per-mask budget
                // still allows, which is the bound this loop is here to keep.
                let spent_on_candidate = mask_budget.spent() - spent_before_candidate;
                if spent_on_candidate > per_candidate {
                    return Err(ConstraintRefusal::BudgetExhausted {
                        limit: LimitKind::RecognizerSteps,
                        spent: spent_on_candidate,
                        budget: per_candidate,
                    });
                }
            }
            if survives {
                mask.allow(token)?;
            }
        }
        if mask.is_empty() {
            return Err(ConstraintRefusal::NoTokenSatisfiesConstraint {
                kind: self.recognizer.kind(),
                position: state.position(),
            });
        }
        self.last_mask = Some(mask.clone());
        Ok(mask)
    }

    fn update(&mut self, token: TokenId) -> ConstraintResult<()> {
        self.size.admit(token)?;
        // The guard the card asks for: a token the last mask did not allow cannot be committed,
        // whatever produced it.
        match &self.last_mask {
            Some(mask) if mask.is_allowed(token)? => {}
            Some(_) => {
                return Err(ConstraintRefusal::TokenNotAllowed {
                    kind: self.recognizer.kind(),
                    token: token.get(),
                });
            }
            None => {
                return Err(ConstraintRefusal::TokenNotAllowed {
                    kind: self.recognizer.kind(),
                    token: token.get(),
                });
            }
        }
        if token == self.vocabulary.end_of_sequence() {
            if !self.recognizer.is_accepting() {
                return Err(ConstraintRefusal::NotAccepting {
                    kind: self.recognizer.kind(),
                });
            }
        } else {
            let bytes = self.vocabulary.token_bytes(token)?;
            let mut budget = self.limits.budget(LimitKind::RecognizerSteps);
            for byte in &bytes {
                self.recognizer.feed(*byte, &mut budget)?;
            }
        }
        self.consumed =
            self.consumed
                .checked_add(1)
                .ok_or(ConstraintRefusal::ArithmeticOverflow {
                    subject: "the consumed token count",
                })?;
        self.last_mask = None;
        Ok(())
    }

    fn snapshot(&self) -> ConstraintResult<ConstraintSnapshot> {
        ConstraintSnapshot::seal(
            self.recognizer.kind(),
            self.consumed,
            self.recognizer.is_accepting(),
            self.recognizer.as_ref(),
        )
    }

    fn kind(&self) -> ConstraintKind {
        self.recognizer.kind()
    }

    fn is_accepting(&self) -> bool {
        self.recognizer.is_accepting()
    }
}
