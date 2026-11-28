// =============================================================================
// File: candidates.rs
// Description: A stage's set of legal candidates, and the separate, replaceable decision that picks
//              one of them.
// Example: let chosen = selector.choose(region, &candidates)?;
// =============================================================================

//! Chapter 10 and invariant 19 say the same thing from two directions: the compiler prepares the
//! legal variants and the online scheduler picks among them. Both halves are only true if the two
//! are different operations, so they are two types here.
//!
//! A [`CandidateSet`] is produced by a stage and cannot be empty — a stage with nothing legal to
//! offer is a refusal, never an empty set a later stage reads as "anything goes". A
//! [`RegionSelector`] reads a set and answers with an index. It takes a **region**, not a node,
//! because chapter 10 forbids choosing per operation in isolation and because a selector that could
//! be handed one node would be one somebody eventually hands one node.

use crate::error::{CompilerRefusal, CompilerResult};
use tenta_plan::{PipelineStage, PlanRegion, RegionCost, RegionCostModel};

/// The legal candidates one stage produced.
///
/// Non-empty by construction, and tagged with the stage that made it, so a candidate set cannot be
/// carried from one stage to another and selected as if it belonged there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateSet<T> {
    stage: PipelineStage,
    candidates: Vec<T>,
}

impl<T> CandidateSet<T> {
    /// Builds a set, refusing an empty one.
    pub(crate) fn new(stage: PipelineStage, candidates: Vec<T>) -> CompilerResult<Self> {
        if candidates.is_empty() {
            return Err(CompilerRefusal::NoLegalCandidate { stage });
        }
        Ok(Self { stage, candidates })
    }

    #[must_use]
    pub const fn stage(&self) -> PipelineStage {
        self.stage
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        // Never true; kept because a `len` without an `is_empty` is a clippy lint and a reader's
        // question. The construction refuses an empty set.
        self.candidates.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.candidates.iter()
    }

    /// The candidate at an index, refusing one the generator did not produce.
    pub fn candidate(&self, index: usize) -> CompilerResult<&T> {
        self.candidates
            .get(index)
            .ok_or(CompilerRefusal::CandidateOutOfRange {
                stage: self.stage,
                index,
                available: self.candidates.len(),
            })
    }

    /// Applies a selector and returns which candidate it chose, and that candidate.
    ///
    /// The selection is a separate call on a separate object: swapping the selector changes which
    /// candidate runs and changes nothing about which candidates exist.
    ///
    /// `pub(crate)` rather than `pub`, because the public door is
    /// [`Pipeline::choose`](crate::pipeline::Pipeline::choose), which does the same thing and then
    /// records the chosen index in the trace. A public selection that skipped the trace would let a
    /// caller choose without the pipeline being able to report that a choice was made — which is
    /// the observability half of chapter 10's separation of generation from selection.
    pub(crate) fn select(
        &self,
        region: &PlanRegion,
        selector: &dyn RegionSelector<T>,
    ) -> CompilerResult<(usize, &T)> {
        let index = selector.choose(region, self)?;
        Ok((index, self.candidate(index)?))
    }
}

/// The decision that picks one candidate.
///
/// Replaceable by design: the pipeline never chooses, and every implementation of this trait is a
/// policy that can be swapped without changing what is legal.
pub trait RegionSelector<T> {
    /// Chooses a candidate for one region.
    ///
    /// The region is the unit. There is no `choose_for_op`, no `choose_for_node` and no overload
    /// taking an operation identity.
    fn choose(&self, region: &PlanRegion, candidates: &CandidateSet<T>) -> CompilerResult<usize>;
}

/// A selector that takes the candidate whose region cost is lowest.
///
/// The cost is a whole-region cost including layout transforms, memory movement and transfers, so
/// this is not "the fastest kernel per operation" wearing a different name.
#[derive(Clone, Copy, Debug)]
pub struct LowestRegionCost {
    model: RegionCostModel,
}

impl LowestRegionCost {
    #[must_use]
    pub const fn new(model: RegionCostModel) -> Self {
        Self { model }
    }
}

/// What a candidate has to be able to say about itself for a cost-based selector to read it.
pub trait CostedCandidate {
    fn region_cost(&self) -> &RegionCost;
}

impl<T: CostedCandidate> RegionSelector<T> for LowestRegionCost {
    fn choose(&self, _region: &PlanRegion, candidates: &CandidateSet<T>) -> CompilerResult<usize> {
        let mut best: Option<(usize, tenta_plan::CostUnits)> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            let cost = self
                .model
                .evaluate(candidate.region_cost())
                .map_err(CompilerRefusal::from)?;
            let better = match best {
                None => true,
                Some((_, incumbent)) => cost < incumbent,
            };
            if better {
                best = Some((index, cost));
            }
        }
        best.map(|(index, _)| index)
            .ok_or(CompilerRefusal::NoLegalCandidate {
                stage: candidates.stage(),
            })
    }
}
