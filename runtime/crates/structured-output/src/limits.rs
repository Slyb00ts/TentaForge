// =============================================================================
// File: limits.rs
// Description: The hard bounds the grammar engine checks before allocating and enforces while
//              running, and the counter that enforces them.
// Example: let budget = limits.budget(LimitKind::RecognizerSteps);
// =============================================================================

//! Chapter 20: *"The grammar engine has memory, time and complexity limits, so that untrusted
//! input does not block the scheduler."* The engine runs on the host path of **every** decode step, so a grammar
//! with exponential behaviour is a denial of service against the scheduler and not a slow request.
//!
//! Two properties make that concrete here.
//!
//! **Checked before allocating.** [`GrammarLimits::admit`] is called with the size of the thing
//! about to be built, before the `Vec` exists. A grammar declaring a million rules is refused
//! without a million rules being allocated first.
//!
//! **Enforced while running.** [`Budget`] is a counter that a recognizer spends and that refuses at
//! zero. Every loop that could run for an input-controlled number of iterations spends from one, so
//! the engine stops inside a number of steps that was declared before the input was read.
//!
//! There is one table of limits, [`GrammarLimits`], and every bound in this crate is a field of it.
//! A bound written as a literal at a call site would be a second table.

use crate::error::{ConstraintRefusal, ConstraintResult};
use std::fmt;

/// Which bound a refusal is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum LimitKind {
    /// The length of the grammar, schema or pattern text.
    SourceBytes,
    /// The number of rules a grammar declares.
    Rules,
    /// The number of symbols on the right of all rules together.
    Symbols,
    /// The nesting depth of a schema, a pattern group or a grammar expression.
    NestingDepth,
    /// The number of NFA or Earley states alive at once.
    ActiveStates,
    /// Steps spent advancing a recognizer over one token's bytes.
    RecognizerSteps,
    /// Steps spent building one mask, over the whole vocabulary.
    MaskSteps,
    /// Bytes of output a constrained value may reach.
    OutputBytes,
    /// The number of tokens in the vocabulary a mask is built over.
    VocabularyTokens,
    /// The length of a tool-call encoding name quoted in a refusal.
    ToolFormatNameBytes,
    /// The number of tools declared for one request.
    Tools,
    /// The repetition count a bounded quantifier may name.
    RepetitionCount,
}

impl LimitKind {
    pub const ALL: &'static [Self] = &[
        Self::SourceBytes,
        Self::Rules,
        Self::Symbols,
        Self::NestingDepth,
        Self::ActiveStates,
        Self::RecognizerSteps,
        Self::MaskSteps,
        Self::OutputBytes,
        Self::VocabularyTokens,
        Self::ToolFormatNameBytes,
        Self::Tools,
        Self::RepetitionCount,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SourceBytes => "the source length",
            Self::Rules => "the rule count",
            Self::Symbols => "the symbol count",
            Self::NestingDepth => "the nesting depth",
            Self::ActiveStates => "the active state count",
            Self::RecognizerSteps => "the per-token step budget",
            Self::MaskSteps => "the per-mask step budget",
            Self::OutputBytes => "the output length",
            Self::VocabularyTokens => "the vocabulary size",
            Self::ToolFormatNameBytes => "the tool format name length",
            Self::Tools => "the tool count",
            Self::RepetitionCount => "the repetition count",
        }
    }
}

impl fmt::Display for LimitKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Every bound the engine enforces, in one table.
///
/// The fields are private and read through [`GrammarLimits::allowance`], so there is exactly one
/// way to ask what a bound is and no way for a call site to hold a second copy of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrammarLimits {
    source_bytes: u64,
    rules: u64,
    symbols: u64,
    nesting_depth: u64,
    active_states: u64,
    recognizer_steps: u64,
    mask_steps: u64,
    output_bytes: u64,
    vocabulary_tokens: u64,
    tool_format_name_bytes: u64,
    tools: u64,
    repetition_count: u64,
}

impl GrammarLimits {
    /// The bounds a request gets when it does not name its own.
    ///
    /// Deliberately a named constructor rather than `Default`: a limit table is security-relevant,
    /// and a type that produces one by being asked for "the default" is a type somebody will get
    /// one out of by accident.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            source_bytes: 64 * 1024,
            rules: 512,
            symbols: 8_192,
            nesting_depth: 32,
            active_states: 4_096,
            recognizer_steps: 65_536,
            mask_steps: 4_194_304,
            output_bytes: 1024 * 1024,
            vocabulary_tokens: 1 << 21,
            tool_format_name_bytes: crate::error::ToolFormatName::MAX_LEN as u64,
            tools: 128,
            repetition_count: 1_024,
        }
    }

    /// **The same table with the source bound a server's own request body needs.**
    ///
    /// A request body is parsed by the same JSON reader as a grammar and was therefore bounded by
    /// the same `source_bytes` — sixty-four kibibytes, chosen for a grammar and never for a prompt.
    /// A deployment cut for a long context then accepted a body at the transport and refused it at
    /// the parser: `TF-P02-066` step 7 measured a hundred and thirty-one thousand tokens of
    /// context on the device and could not ask for twenty thousand through the API.
    ///
    /// This is **not** a request raising its own budget, which [`Self::lowered`] exists to forbid.
    /// The caller is the server, the number is the transport bound the deployment already chose,
    /// and every limit the reader does not scale by the document stays where [`Self::strict`] put
    /// it — a body that parses still cannot nest deeper, name more members, or declare more rules
    /// than a grammar may.
    ///
    /// **Two bounds scale and they scale for the reader's own stated reasons.** `source_bytes` is
    /// the document's length. `recognizer_steps` is the reader's budget and `json.rs` says what
    /// spends it: *"Every byte costs. The reader spends one step of a `RecognizerSteps` budget per
    /// byte."* A budget below the length is therefore a document that cannot be read to its end,
    /// which is how a body of a hundred and eight kilobytes stopped at step sixty-five thousand
    /// five hundred and thirty-seven. The other two the reader consults — `nesting_depth` and
    /// `symbols` — do not grow with the length of a prompt: a request body is four members deep
    /// whether it carries three tokens or three hundred thousand.
    ///
    /// Neither is lowered here: `strict` is the floor, so a deployment cut for a short context
    /// keeps exactly the table it has today.
    #[must_use]
    pub const fn for_request_body(body_bytes: u64) -> Self {
        let strict = Self::strict();
        let source_bytes = if body_bytes > strict.source_bytes {
            body_bytes
        } else {
            strict.source_bytes
        };
        let recognizer_steps = if body_bytes > strict.recognizer_steps {
            body_bytes
        } else {
            strict.recognizer_steps
        };
        Self {
            source_bytes,
            recognizer_steps,
            ..strict
        }
    }

    /// The same table with one bound lowered, for a test that has to reach a limit cheaply.
    ///
    /// Lowering only: a caller cannot raise a bound past [`Self::strict`], because a request that
    /// could ask for a bigger budget is a request that can ask for the scheduler.
    pub fn lowered(mut self, limit: LimitKind, to: u64) -> ConstraintResult<Self> {
        let allowed = self.allowance(limit);
        if to == 0 || to > allowed {
            return Err(ConstraintRefusal::LimitExceeded {
                limit,
                requested: to,
                allowed,
            });
        }
        match limit {
            LimitKind::SourceBytes => self.source_bytes = to,
            LimitKind::Rules => self.rules = to,
            LimitKind::Symbols => self.symbols = to,
            LimitKind::NestingDepth => self.nesting_depth = to,
            LimitKind::ActiveStates => self.active_states = to,
            LimitKind::RecognizerSteps => self.recognizer_steps = to,
            LimitKind::MaskSteps => self.mask_steps = to,
            LimitKind::OutputBytes => self.output_bytes = to,
            LimitKind::VocabularyTokens => self.vocabulary_tokens = to,
            LimitKind::ToolFormatNameBytes => self.tool_format_name_bytes = to,
            LimitKind::Tools => self.tools = to,
            LimitKind::RepetitionCount => self.repetition_count = to,
        }
        Ok(self)
    }

    /// What one bound allows. The only reader of the fields.
    #[must_use]
    pub const fn allowance(&self, limit: LimitKind) -> u64 {
        match limit {
            LimitKind::SourceBytes => self.source_bytes,
            LimitKind::Rules => self.rules,
            LimitKind::Symbols => self.symbols,
            LimitKind::NestingDepth => self.nesting_depth,
            LimitKind::ActiveStates => self.active_states,
            LimitKind::RecognizerSteps => self.recognizer_steps,
            LimitKind::MaskSteps => self.mask_steps,
            LimitKind::OutputBytes => self.output_bytes,
            LimitKind::VocabularyTokens => self.vocabulary_tokens,
            LimitKind::ToolFormatNameBytes => self.tool_format_name_bytes,
            LimitKind::Tools => self.tools,
            LimitKind::RepetitionCount => self.repetition_count,
        }
    }

    /// Checks a size **before** the thing of that size is built.
    pub fn admit(&self, limit: LimitKind, requested: u64) -> ConstraintResult<()> {
        let allowed = self.allowance(limit);
        if requested > allowed {
            return Err(ConstraintRefusal::LimitExceeded {
                limit,
                requested,
                allowed,
            });
        }
        Ok(())
    }

    /// A counter for a bound that is spent while running.
    #[must_use]
    pub const fn budget(&self, limit: LimitKind) -> Budget {
        Budget {
            limit,
            budget: self.allowance(limit),
            spent: 0,
        }
    }
}

/// A counter that refuses instead of running forever.
///
/// Not `Copy`: a budget that could be copied is a budget a loop could reset by shadowing it, which
/// is the failure this type exists to make impossible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Budget {
    limit: LimitKind,
    budget: u64,
    spent: u64,
}

impl Budget {
    /// Spends `steps`, refusing when the budget is gone.
    ///
    /// The addition is checked. A recognizer that reported a step count read from untrusted input
    /// must not be able to wrap the counter back under the budget.
    pub fn spend(&mut self, steps: u64) -> ConstraintResult<()> {
        let spent = self
            .spent
            .checked_add(steps)
            .ok_or(ConstraintRefusal::ArithmeticOverflow {
                subject: "a recognizer step counter",
            })?;
        self.spent = spent;
        if spent > self.budget {
            return Err(ConstraintRefusal::BudgetExhausted {
                limit: self.limit,
                spent,
                budget: self.budget,
            });
        }
        Ok(())
    }

    #[must_use]
    pub const fn spent(&self) -> u64 {
        self.spent
    }

    #[must_use]
    pub const fn budget(&self) -> u64 {
        self.budget
    }

    #[must_use]
    pub const fn limit(&self) -> LimitKind {
        self.limit
    }

    /// Resets the counter for the next token, keeping the same bound.
    pub fn restart(&mut self) {
        self.spent = 0;
    }
}
