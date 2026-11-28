// =============================================================================
// File: rng.rs
// Description: The generator as a logical resource: a draw is a function of seed, stream and
//              counter, so preemption, migration and branch order cannot change it.
// Example: let value = rng.next_unit()?;
// =============================================================================

//! Chapter 21: *"The RNG is a logical resource. The generator state, the consumption counter and
//! speculation branches are serializable, so preemption and migration do not change sampling
//! semantics in the declared deterministic mode."*
//!
//! The only way to make that true is to stop the generator having history. A generator that carries
//! internal state advanced by each draw has to be moved byte-for-byte across a preemption, and a
//! draw that happened on one node cannot be reproduced on another without it. So this one is
//! **counter-based**: the `n`-th draw of a stream is a pure function
//!
//! ```text
//! draw(seed, stream, n)
//! ```
//!
//! and the whole generator is those three numbers. Preemption stores twenty-four bytes; migration
//! moves twenty-four bytes; recovery from a `CommittedSafePoint` restores twenty-four bytes and the
//! next draw is the draw that would have happened. [`LogicalRng::seek`] exists because seeking is
//! meaningful for a counter and meaningless for a state machine.
//!
//! ## Branches
//!
//! [`LogicalRng::branch`] derives a child stream from the request seed and the branch **index** —
//! not from the parent's counter and not from the order branches were started in. That is what the
//! card's `branch_rng_deterministic_under_reordering` is about: running branch 2 before branch 0
//! cannot change either branch's answer, because neither answer depends on the other having run.
//!
//! ## The mixing function
//!
//! `SplitMix64`'s finalizer, applied to a counter-derived value: a well-studied avalanche function,
//! four multiplications and four shifts. **It is not written out here.** It was until 2026-08-26,
//! and so was the increment it uses, and so was a second copy of that increment in
//! `tenta-transport`; the two crates share nothing and must not depend on each other, so the
//! duplicate was recorded in `runtime/tools/task-validator/data/duplicate-constant-allowlist.md`
//! with a deadline written into it — *"if a third copy appears, that is a signal the shared
//! generator crate is overdue, not a signal to widen this line"*. The third copy was asked for by
//! the reference for a gfx1201 nucleus sampler, and [`tenta_rng`] is what the line said to build
//! instead. This module keeps what chapter 21 describes — the logical resource, its branches, its
//! consumption counter and its checkpoint — and calls in for the arithmetic.
//!
//! It is a *sampling* generator, not a cryptographic one, and [`LogicalRng::next_u64`] says so.

use crate::error::{ProcessorRefusal, ProcessorResult};
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::{Checkpoint, CheckpointKind};

/// The schema version of the generator checkpoint encoding.
pub const RNG_CHECKPOINT_SCHEMA_VERSION: u32 = 1;

/// Which stream of the request's generator a draw comes from.
///
/// Streams are derived, never chosen: [`LogicalRng::root`] and [`LogicalRng::branch`] are the only
/// producers, so two branches cannot be given the same stream by a caller passing the same number
/// twice.
///
/// Deliberately **not** `tenta_quant::RngStreamId`, and named differently so nobody has to work out
/// which is meant. That one is a [`tenta_quant::SemanticName`]: the stream a *kernel* declares it
/// draws from, part of an operator's numeric contract. This one is a derived sixty-four-bit tag
/// naming one branch of one *request's* generator, and it is a number nobody writes down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SamplingStreamId(u64);

impl SamplingStreamId {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for SamplingStreamId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "rng-stream:{:016x}", self.0)
    }
}

/// A request's generator, or one branch of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalRng {
    seed: u64,
    stream: SamplingStreamId,
    counter: u64,
}

impl LogicalRng {
    /// The request's root stream, from the seed the request was admitted with.
    #[must_use]
    pub const fn root(seed: u64) -> Self {
        Self {
            seed,
            stream: SamplingStreamId(0),
            counter: 0,
        }
    }

    /// The stream of one branch of this request.
    ///
    /// Derived from the request seed and the branch index alone. Not from `self.counter`: a branch
    /// whose stream depended on how many draws the parent had made would produce different tokens
    /// depending on when it was forked, and the card requires the opposite.
    #[must_use]
    pub const fn branch(&self, branch: u32) -> Self {
        // `branch + 1` so branch 0 does not derive the root stream.
        let tag = tenta_rng::branch_stream(self.seed, branch);
        Self {
            seed: self.seed,
            stream: SamplingStreamId(tag),
            counter: 0,
        }
    }

    /// The seed this generator was derived from.
    #[must_use]
    pub const fn seed(self) -> u64 {
        self.seed
    }

    #[must_use]
    pub const fn stream(self) -> SamplingStreamId {
        self.stream
    }

    /// How many draws have been taken. The consumption counter chapter 21 asks to be serializable.
    #[must_use]
    pub const fn counter(self) -> u64 {
        self.counter
    }

    /// Moves the counter to an exact position, for a resume from a recorded checkpoint.
    ///
    /// Legal precisely because the generator is counter-based. It is how a resumed request draws
    /// what the crashed one would have drawn next.
    pub const fn seek(&mut self, counter: u64) {
        self.counter = counter;
    }

    /// The next 64 bits. Not a cryptographic generator: it decides which token is sampled, and it
    /// is chosen for reproducibility and avalanche rather than for unpredictability.
    pub fn next_u64(&mut self) -> ProcessorResult<u64> {
        let next = self
            .counter
            .checked_add(1)
            .ok_or(ProcessorRefusal::RngCounterExhausted {
                stream: self.stream.0,
                at: self.counter,
            })?;
        let value = tenta_rng::counter_draw(self.seed, self.stream.0, self.counter);
        self.counter = next;
        Ok(value)
    }

    /// The next value in `[0, 1)`.
    ///
    /// Fifty-three bits over `2^53`, which is every `f64` in the interval that has a chance of
    /// being hit and none that cannot. The result is never exactly `1.0`, so a cumulative
    /// comparison against a normalized distribution always finds a bucket.
    pub fn next_unit(&mut self) -> ProcessorResult<f64> {
        Ok(tenta_rng::unit_from_bits(self.next_u64()?))
    }

    /// The generator as bytes, for the checkpoint the decode commit carries.
    ///
    /// Written with the crate-wide canonical encoder, so the checkpoint body of a generator is
    /// encoded the same way as everything else this tree hashes.
    #[must_use]
    pub fn checkpoint_body(&self) -> Vec<u8> {
        let mut writer = CanonicalWriter::new();
        writer.u32(RNG_CHECKPOINT_SCHEMA_VERSION);
        writer.u64(self.seed);
        writer.u64(self.stream.0);
        writer.u64(self.counter);
        writer.into_bytes()
    }

    /// Reads a generator back from a recorded checkpoint body.
    ///
    /// Every field is validated: a body of the wrong length, the wrong tags or a schema version
    /// this build does not know is a refusal, never a generator with a guessed field.
    pub fn from_checkpoint_body(bytes: &[u8]) -> ProcessorResult<Self> {
        let mut reader = crate::sampling::BodyReader::new(bytes);
        let version = reader
            .u32()
            .map_err(|at| ProcessorRefusal::MalformedRngCheckpoint {
                at,
                reason: "does not begin with a schema version",
            })?;
        if version != RNG_CHECKPOINT_SCHEMA_VERSION {
            return Err(ProcessorRefusal::MalformedRngCheckpoint {
                at: 0,
                reason: "was written under a generator schema version this build does not have",
            });
        }
        let seed = reader
            .u64()
            .map_err(|at| ProcessorRefusal::MalformedRngCheckpoint {
                at,
                reason: "does not carry a seed",
            })?;
        let stream = reader
            .u64()
            .map_err(|at| ProcessorRefusal::MalformedRngCheckpoint {
                at,
                reason: "does not carry a stream",
            })?;
        let counter = reader
            .u64()
            .map_err(|at| ProcessorRefusal::MalformedRngCheckpoint {
                at,
                reason: "does not carry a consumption counter",
            })?;
        reader
            .finish()
            .map_err(|at| ProcessorRefusal::MalformedRngCheckpoint {
                at,
                reason: "carries bytes past the end of the generator",
            })?;
        Ok(Self {
            seed,
            stream: SamplingStreamId(stream),
            counter,
        })
    }

    /// The digest of the generator body.
    pub fn digest(&self) -> ProcessorResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.bytes(&self.checkpoint_body());
        let domain = SchemaId::new("sampling-rng-checkpoint", RNG_CHECKPOINT_SCHEMA_VERSION)?;
        Ok(writer.hash(domain)?)
    }

    /// The checkpoint the decode commit carries for this generator.
    ///
    /// Always [`CheckpointKind::Rng`]: the kind is not an argument, so a generator checkpoint
    /// cannot end up in the sampler or constraint slot.
    pub fn checkpoint(&self) -> ProcessorResult<Checkpoint> {
        Ok(Checkpoint::new(CheckpointKind::Rng, self.digest()?))
    }
}
