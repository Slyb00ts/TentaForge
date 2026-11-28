// =============================================================================
// File: error.rs
// Description: The one refusal vocabulary of the tensor-parallel core: a partition that has no
//              share for every card, a topology the planner cannot place, a group exchange that
//              broke. Every refusal names what was refused.
// Example: return Err(TensorParallelError::TooFewUnits { units: 3, ranks: 4 });
// =============================================================================

use std::error::Error;
use std::fmt;
use tenta_collectives::{CollectiveError, CollectiveErrorKind};

/// The result every fallible function of this crate answers.
pub type TensorParallelResult<T> = Result<T, TensorParallelError>;

/// **Why the tensor-parallel core refused.**
#[derive(Clone, Debug, PartialEq)]
pub enum TensorParallelError {
    /// A tensor group outside `1..=limit` cards.
    GroupSize { ranks: usize, limit: usize },
    /// Fewer indivisible units than cards: a card with nothing to compute would still have to
    /// meet every exchange.
    TooFewUnits { units: usize, ranks: usize },
    /// An attention split by key heads over more cards than key heads (ADR-0049 slice S24-7): a
    /// card would hold no key head of its own, which is the key-head × sequence-slice grid's
    /// (slice S24-8).
    AttentionNeedsGrid { key_heads: usize, ranks: usize },
    /// A dimension that is not whole units of its split.
    NotWholeUnits {
        what: &'static str,
        size: usize,
        unit: usize,
    },
    /// A dimension of nothing (no heads, no tile, no key heads).
    Empty { what: &'static str },
    /// A rank outside its group.
    RankOutsideGroup { rank: usize, ranks: usize },
    /// Partials of different lengths, or none.
    MismatchedPartials,
    /// Arithmetic that would overflow.
    Overflow { what: &'static str },
    /// The planner's input is malformed or names something it cannot place.
    Topology { reason: String },
    /// The model fits no composition of the described devices.
    DoesNotFit { reason: String },
    /// A tensor group wider than the serving engines run this model in (ADR-0049: a span of one
    /// backend is at most eight devices until the ABI revision, S24-12).
    NotServed { ranks: usize, served: usize },
    /// A model whose tensors a rank of a tensor group cannot hold as shards (ADR-0049 decision 6):
    /// a split tensor that is not whole rows, groups or steps, or a layer that names none.
    Residency { reason: String },
    /// A precision-plan row that is not a `tensor-parallel-exchange` this core runs.
    ExchangePrecision { reason: String },
    /// An exchange-algorithm choice that cannot be made from what it was given (ADR-0049 slice
    /// S24-9): a measurement missing a class or not finite, a forced two-shot on a pair.
    Exchange { reason: String },
    /// An exchange message that is not the one this rank waits for (wrong group, epoch, sender,
    /// exchange or length).
    ForeignMessage { reason: String },
    /// The group's meeting is broken: a rank failed, gave up or was fenced, and every waiter was
    /// released. `by` is the rank that broke it.
    GroupBroken { by: usize, cause: String },
    /// A refusal of the collectives crate the group runs on (membership, epoch, fencing,
    /// schedule, operand).
    Collective(CollectiveErrorKind),
}

impl fmt::Display for TensorParallelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GroupSize { ranks, limit } => write!(
                f,
                "a tensor-parallel group of {ranks} cards; 1 to {limit} are allowed"
            ),
            Self::TooFewUnits { units, ranks } => {
                write!(f, "{units} units do not give each of {ranks} cards one")
            }
            Self::AttentionNeedsGrid { key_heads, ranks } => write!(
                f,
                "{key_heads} key heads do not give each of {ranks} cards one: an attention split \
                 past its key heads is the key-head x sequence-slice grid (ADR-0049 slice S24-8)"
            ),
            Self::NotWholeUnits { what, size, unit } => {
                write!(f, "{what} of {size} is not whole units of {unit}")
            }
            Self::Empty { what } => write!(f, "{what} of nothing"),
            Self::RankOutsideGroup { rank, ranks } => {
                write!(f, "rank {rank} is outside a group of {ranks}")
            }
            Self::MismatchedPartials => write!(f, "no partials, or partials of different lengths"),
            Self::Overflow { what } => write!(f, "{what} overflows"),
            Self::Topology { reason } => write!(f, "topology refused: {reason}"),
            Self::DoesNotFit { reason } => write!(f, "the model does not fit: {reason}"),
            Self::NotServed { ranks, served } => write!(
                f,
                "a tensor-parallel group of {ranks} devices: the serving engines run this model in \
                 groups of at most {served} (ADR-0049)"
            ),
            Self::Residency { reason } => write!(f, "sharded residency refused: {reason}"),
            Self::ExchangePrecision { reason } => {
                write!(f, "tensor-parallel-exchange refused: {reason}")
            }
            Self::Exchange { reason } => write!(f, "exchange algorithm refused: {reason}"),
            Self::ForeignMessage { reason } => write!(f, "exchange message refused: {reason}"),
            Self::GroupBroken { by, cause } => {
                write!(f, "the tensor group was broken by rank {by}: {cause}")
            }
            Self::Collective(kind) => {
                write!(f, "collective refused: {}", CollectiveError::new(*kind))
            }
        }
    }
}

impl Error for TensorParallelError {}

impl From<CollectiveError> for TensorParallelError {
    fn from(error: CollectiveError) -> Self {
        Self::Collective(error.kind())
    }
}
