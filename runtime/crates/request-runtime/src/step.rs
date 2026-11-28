// =============================================================================
// File: step.rs
// Description: The twenty-six steps of ARCH-REQUEST-FLOW §38.1, as one table nothing restates.
// Example: recorder.enter(FlowStep::Tokenize)?
// =============================================================================

//! Chapter 38.1 lists the steps of an autoregressive request in order. A list in prose and a
//! sequence of calls in code are two statements of one order, and this tree has already found what
//! happens to two statements of one thing.
//!
//! So the order lives here, once. [`FlowStep::SEQUENCE`] is the chapter's list in the chapter's
//! order, and [`FlowRecorder`] is what the flow moves through it: entering a step out of order is a
//! refusal, and so is finishing with a step of this card's scope never entered.
//!
//! ## Why a step can be in the table and not run
//!
//! Two of the chapter's steps — the optional conversion and streaming of state to a decode node,
//! and the distributed handoff — are named by `TF-P02-019` as out of scope and belong to a later
//! wave. Leaving them out of the table would make the table disagree with the chapter, and adding
//! them as steps the recorder demands would make every request fail. They are in the table with
//! [`FlowScope::DistributedHandoff`], so the table is the chapter's and the recorder knows which
//! rows it is entitled to skip.
//!
//! Two more — applying the chat template and tokenizing — are the chapter's and are **not** this
//! flow's: [`crate::intake::AcceptedRequest::accept`] takes token identifiers that were produced
//! before it was called. They carry [`FlowScope::CallerSupplied`] rather than
//! [`FlowScope::Local`], because a recorder that marked them entered would be signing off on two
//! steps nothing in this crate performs — which is exactly the failure the recorder exists to
//! catch, turned on the recorder itself.

use crate::error::{StepCommitRefusal, StepCommitResult};
use std::fmt;

/// Whether this card runs a step, and if not, what runs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum FlowScope {
    /// The flow this card builds runs it.
    Local,
    /// Split prefill and decode across nodes. Named out of scope by this card.
    DistributedHandoff,
    /// A step this card provides the place for and not the algorithm. Speculation is the one.
    ExtensionPoint,
    /// A step that happens only when something changes. Correcting a batch's composition is the
    /// one: a request that stays in one composition for its whole life never corrects one, and
    /// requiring the step would make every such request fail.
    Conditional,
    /// A step performed before the flow is entered, by whoever built the accepted request.
    ///
    /// The chapter numbers it and this crate does not run it. Naming that plainly is the point: a
    /// `Local` label on a step no code performs is a recorder certifying work that never happened.
    CallerSupplied,
}

impl FlowScope {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::DistributedHandoff => "distributed handoff",
            Self::ExtensionPoint => "extension point",
            Self::Conditional => "conditional",
            Self::CallerSupplied => "caller supplied",
        }
    }

    /// Whether the recorder requires this step before a request may finish.
    #[must_use]
    pub const fn is_required(self) -> bool {
        matches!(self, Self::Local)
    }
}

impl fmt::Display for FlowScope {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One step of chapter 38.1, in the chapter's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum FlowStep {
    /// 1. Accept, authenticate, make the `SecurityContext` and the tenant.
    Accept,
    /// 2. Validate scopes, ownership, limits, model, tools, adapters and generation parameters.
    Validate,
    /// 3. Pin the model, processor and configuration versions.
    PinVersions,
    /// 4. Apply the chat template. Performed by the caller, before the request is accepted.
    ApplyChatTemplate,
    /// 5. Tokenize and preprocess by modality. Performed by the caller, before acceptance.
    Tokenize,
    /// 6. Compute the semantic fingerprint.
    Fingerprint,
    /// 7. Look the prefix, radix and state cache up.
    CacheLookup,
    /// 8. Estimate resources, admit, and pin the durability class in the commit store.
    Admit,
    /// 9. Reserve memory, state, the slot lease and the device and network budgets.
    Reserve,
    /// 10. Choose the prefill plan variant and the placement.
    ChoosePlan,
    /// 11. Chunked prefill with continuous batching.
    ChunkedPrefill,
    /// 12. One `PrefillChunk` commit per stateful chunk.
    CommitPrefillChunk,
    /// 13. Optional conversion and streaming of state to a decode node.
    StreamStateToDecodeNode,
    /// 14. `StateVersionSet`, import with pending outbox, durability proof and owner CAS.
    DistributedHandoff,
    /// 15. Admission to the decode loop.
    AdmitToDecodeLoop,
    /// 16. Choose the speculation plan.
    ChooseSpeculation,
    /// 17. Proposal on the chosen device or devices.
    Proposal,
    /// 18. Target verification.
    VerifyTarget,
    /// 19. Constraint processing and sampling.
    SampleWithConstraints,
    /// 20. One `Decode` commit: token, checkpoints, state version, safe point and outbox record.
    CommitDecode,
    /// 21. Streaming detokenization and emission after the commit.
    DetokenizeAndEmit,
    /// 22. Batch composition by `BindingGeneration`; plan changes by `PlanEpoch`.
    AdjustBatchComposition,
    /// 23. Repeat decode until a stop condition or a cancellation.
    RepeatUntilStop,
    /// 24. Publish the cacheable state atomically.
    PublishCacheableState,
    /// 25. Release leases, reservations and temporary representations.
    ReleaseResources,
    /// 26. Finalize the trace, the accounting and the response.
    Finalize,
}

impl FlowStep {
    /// The chapter's list, in the chapter's order. The only place this order is written.
    pub const SEQUENCE: &'static [Self] = &[
        Self::Accept,
        Self::Validate,
        Self::PinVersions,
        Self::ApplyChatTemplate,
        Self::Tokenize,
        Self::Fingerprint,
        Self::CacheLookup,
        Self::Admit,
        Self::Reserve,
        Self::ChoosePlan,
        Self::ChunkedPrefill,
        Self::CommitPrefillChunk,
        Self::StreamStateToDecodeNode,
        Self::DistributedHandoff,
        Self::AdmitToDecodeLoop,
        Self::ChooseSpeculation,
        Self::Proposal,
        Self::VerifyTarget,
        Self::SampleWithConstraints,
        Self::CommitDecode,
        Self::DetokenizeAndEmit,
        Self::AdjustBatchComposition,
        Self::RepeatUntilStop,
        Self::PublishCacheableState,
        Self::ReleaseResources,
        Self::Finalize,
    ];

    /// The step's position in the chapter, one-based, as the chapter numbers them.
    ///
    /// Derived from [`Self::SEQUENCE`] rather than written down a second time.
    #[must_use]
    pub fn position(self) -> Option<usize> {
        Self::SEQUENCE
            .iter()
            .position(|step| *step == self)
            .map(|index| index + 1)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Accept => "accept",
            Self::Validate => "validate",
            Self::PinVersions => "pin versions",
            Self::ApplyChatTemplate => "apply chat template",
            Self::Tokenize => "tokenize",
            Self::Fingerprint => "fingerprint",
            Self::CacheLookup => "cache lookup",
            Self::Admit => "admit",
            Self::Reserve => "reserve",
            Self::ChoosePlan => "choose plan",
            Self::ChunkedPrefill => "chunked prefill",
            Self::CommitPrefillChunk => "commit prefill chunk",
            Self::StreamStateToDecodeNode => "stream state to decode node",
            Self::DistributedHandoff => "distributed handoff",
            Self::AdmitToDecodeLoop => "admit to decode loop",
            Self::ChooseSpeculation => "choose speculation",
            Self::Proposal => "proposal",
            Self::VerifyTarget => "verify target",
            Self::SampleWithConstraints => "sample with constraints",
            Self::CommitDecode => "commit decode",
            Self::DetokenizeAndEmit => "detokenize and emit",
            Self::AdjustBatchComposition => "adjust batch composition",
            Self::RepeatUntilStop => "repeat until stop",
            Self::PublishCacheableState => "publish cacheable state",
            Self::ReleaseResources => "release resources",
            Self::Finalize => "finalize",
        }
    }

    /// Who runs the step. Exhaustive, no wildcard.
    #[must_use]
    pub const fn scope(self) -> FlowScope {
        match self {
            Self::StreamStateToDecodeNode | Self::DistributedHandoff => {
                FlowScope::DistributedHandoff
            }
            Self::ChooseSpeculation => FlowScope::ExtensionPoint,
            Self::AdjustBatchComposition => FlowScope::Conditional,
            Self::ApplyChatTemplate | Self::Tokenize => FlowScope::CallerSupplied,
            Self::Accept
            | Self::Validate
            | Self::PinVersions
            | Self::Fingerprint
            | Self::CacheLookup
            | Self::Admit
            | Self::Reserve
            | Self::ChoosePlan
            | Self::ChunkedPrefill
            | Self::CommitPrefillChunk
            | Self::AdmitToDecodeLoop
            | Self::Proposal
            | Self::VerifyTarget
            | Self::SampleWithConstraints
            | Self::CommitDecode
            | Self::DetokenizeAndEmit
            | Self::RepeatUntilStop
            | Self::PublishCacheableState
            | Self::ReleaseResources
            | Self::Finalize => FlowScope::Local,
        }
    }

    /// The two loops chapter 38.1 repeats, as position ranges.
    ///
    /// Steps 11 and 12 run once per prompt chunk; steps 15 to 23 run once per token. They are the
    /// only places the chapter goes backwards, and they are written here rather than being inferred
    /// from what the flow happens to call.
    pub const LOOPS: &'static [(usize, usize)] = &[(11, 12), (15, 23)];

    /// The loop this step belongs to, if any.
    #[must_use]
    pub fn enclosing_loop(self) -> Option<(usize, usize)> {
        let position = self.position()?;
        Self::LOOPS
            .iter()
            .copied()
            .find(|(head, tail)| (*head..=*tail).contains(&position))
    }
}

impl fmt::Display for FlowStep {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The order, enforced.
///
/// A recorder is not a log. It refuses the call rather than noting it, because a flow that can
/// execute step 20 before step 9 and be told about it afterwards is a flow that executes step 20
/// before step 9.
#[derive(Clone, Debug, Default)]
pub struct FlowRecorder {
    entered: Vec<FlowStep>,
    furthest: usize,
}

impl FlowRecorder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enters a step, refusing one out of the chapter's order.
    ///
    /// Going backwards is legal in exactly two places, and they are the chapter's own loops: the
    /// prefill chunk loop and the decode loop. A step goes back only to a step of the loop the flow
    /// is still inside; everything else moves forward.
    pub fn enter(&mut self, step: FlowStep) -> StepCommitResult<()> {
        let Some(position) = step.position() else {
            return Err(StepCommitRefusal::UnknownFlowStep);
        };
        // A step this crate does not perform cannot be recorded as performed. The refusal is what
        // stops the trace from certifying work no code here does.
        if step.scope() == FlowScope::CallerSupplied {
            return Err(StepCommitRefusal::FlowStepNotThisFlows { step });
        }
        let repeats = step
            .enclosing_loop()
            .is_some_and(|(_, tail)| self.furthest <= tail);
        if position < self.furthest && !repeats {
            return Err(StepCommitRefusal::FlowStepOutOfOrder {
                step,
                after: self.entered.last().copied(),
            });
        }
        self.furthest = position.max(self.furthest);
        self.entered.push(step);
        Ok(())
    }

    /// The steps entered, in the order they were entered.
    #[must_use]
    pub fn entered(&self) -> &[FlowStep] {
        &self.entered
    }

    /// The distinct steps entered, in the chapter's order.
    #[must_use]
    pub fn distinct(&self) -> Vec<FlowStep> {
        FlowStep::SEQUENCE
            .iter()
            .copied()
            .filter(|step| self.entered.contains(step))
            .collect()
    }

    /// Checks that every step this card is responsible for was entered.
    ///
    /// The steps a later wave owns are not required, and a step this card owns being missing is a
    /// refusal naming it — so a flow that quietly skipped the cache lookup does not pass.
    pub fn require_complete(&self) -> StepCommitResult<()> {
        self.require_complete_before(None)
    }

    /// The same check, restricted to the steps the chapter puts before `step`.
    ///
    /// [`crate::RequestFlow::finish`] asks this before it publishes anything. Completeness is a
    /// precondition of finalizing, and a precondition checked after the cacheable state is
    /// published and the reservations are released is not a precondition: the refusal would leave
    /// the request published, its resources gone and step 24 already past, so the caller could not
    /// even retry. Asking about the steps before 24 is the part of the question that can be
    /// answered before 24 runs; [`Self::require_complete`] still asks the whole of it afterwards.
    pub fn require_complete_before(&self, step: Option<FlowStep>) -> StepCommitResult<()> {
        let limit = match step {
            Some(step) => step.position().ok_or(StepCommitRefusal::UnknownFlowStep)?,
            None => usize::MAX,
        };
        for candidate in FlowStep::SEQUENCE {
            let position = candidate
                .position()
                .ok_or(StepCommitRefusal::UnknownFlowStep)?;
            if position >= limit {
                break;
            }
            if candidate.scope().is_required() && !self.entered.contains(candidate) {
                return Err(StepCommitRefusal::FlowStepMissing { step: *candidate });
            }
        }
        Ok(())
    }
}
