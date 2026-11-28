// =============================================================================
// File: target.rs
// Description: The target model as this crate sees it — a prefix in, one position's logits out —
//              and the answer it gives for a whole proposal.
// Example: let output = TargetOutput::over(&model, &prefix, &proposal)?;
// =============================================================================

use crate::error::{SpeculationRefusal, SpeculationResult};
use crate::provider::Proposal;
use tenta_processors::Logits;
use tenta_request_runtime::TokenId;

/// The target model, reduced to the one thing verification needs from it.
///
/// Deliberately not a backend, a plan or a bound executable: speculation's correctness argument is
/// about *which logits condition which position*, and everything else about how they were computed
/// is `TF-P02-017`'s and the backend cards'. A test can therefore give this crate an exact CPU
/// model and get a real answer about acceptance.
pub trait TargetModel {
    /// The logits for the position that follows `prefix`.
    fn logits(&self, prefix: &[TokenId]) -> SpeculationResult<Logits>;
}

/// What the target answered for one proposal.
///
/// Entry `i` is the target's logits for the position the proposal's `i`-th token would occupy,
/// conditioned on the committed prefix followed by the proposal's first `i` tokens. That
/// conditioning is the whole of speculative decoding's correctness: entry `i` is the distribution
/// the target would have had at that position **if** every earlier proposed token were the one it
/// chose, which is exactly the case verification checks before it reads entry `i + 1`.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetOutput {
    position: u64,
    positions: Vec<Logits>,
}

impl TargetOutput {
    /// Takes an answer, refusing one that does not cover the proposal.
    pub fn of(position: u64, positions: Vec<Logits>) -> Self {
        Self {
            position,
            positions,
        }
    }

    /// Runs the target over a proposal, one position at a time.
    pub fn over(
        model: &dyn TargetModel,
        committed: &[TokenId],
        proposal: &Proposal,
    ) -> SpeculationResult<Self> {
        let mut prefix = committed.to_vec();
        let mut positions = Vec::with_capacity(proposal.len());
        for entry in proposal.entries() {
            positions.push(model.logits(&prefix)?);
            prefix.push(entry.token());
        }
        Ok(Self {
            position: proposal.position(),
            positions,
        })
    }

    /// The generation position of entry zero.
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Refuses an answer that is not this proposal's.
    pub fn admit(&self, proposal: &Proposal) -> SpeculationResult<()> {
        if self.positions.len() != proposal.len() {
            return Err(SpeculationRefusal::TargetOutputLengthMismatch {
                proposal: proposal.len(),
                positions: self.positions.len(),
            });
        }
        if self.position != proposal.position() {
            return Err(SpeculationRefusal::TargetOutputPositionMismatch {
                expected: proposal.position(),
                found: self.position,
            });
        }
        Ok(())
    }

    /// One position's logits, as a fresh vector the sampling pipeline may modify in place.
    pub fn at(&self, offset: usize) -> SpeculationResult<Logits> {
        self.positions
            .get(offset)
            .cloned()
            .ok_or(SpeculationRefusal::TargetOutputLengthMismatch {
                proposal: offset + 1,
                positions: self.positions.len(),
            })
    }
}
