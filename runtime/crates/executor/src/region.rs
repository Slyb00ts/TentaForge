// =============================================================================
// File: region.rs
// Description: The compiled unit a backend offers, and the one door from it to an executable
//              binding. Nothing here names a vendor, a graph format or a queue.
// Example: let bound = region.bind(bindings)?;  // region: &dyn BackendExecutableRegion
// =============================================================================

//! Chapter 22 (`ARCHITECTURE.md:2708`) puts execution on two levels, and this is the lower one.
//! A [`BackendExecutableRegion`] is "a unit compiled for exactly one adapter path":
//! a CUDA or HIP graph, a Metal command buffer, a compiled CPU plan, an NPU graph or a persistent
//! kernel. Which of those it is, is the backend's business; the host contract is the same for all
//! of them and is this trait.
//!
//! ## Why `bind` is provided and `attach` is required
//!
//! The interesting inversion. Chapter 22 gives the region a single `bind()` that both validates and
//! produces a [`BoundExecutable`], and a trait whose only method is `bind` is a trait where every
//! backend re-implements the validation — or forgets it. So the validation is the **provided**
//! method here, and what a backend implements is [`BackendExecutableRegion::attach`]: whatever
//! holding these bindings costs it. A backend cannot skip the descriptor agreement, because the
//! agreement is not in the code it writes.
//!
//! What the descriptor agreement is: the bindings name the schema this region was compiled against,
//! for the phase it was compiled for, at the batch cardinality it has slots for. Everything about
//! *fields* was already settled by [`ExecutionBindings::bind`]; this is the region's own three
//! questions, and they are the three a valid set of bindings for the **wrong region** would answer
//! wrongly.
//!
//! ## What a fresh bind's generation is
//!
//! [`BindingGeneration::initial`]. A rebind moves it, and a rebind goes through
//! [`crate::rebind::BoundExecutableSlot`], which is the only linearization point for that counter.
//! A region that could hand back an arbitrary generation would be a second place the counter moves.

use crate::bindings::{ExecutionBindings, ExecutionPhase};
use crate::error::{ExecutorRefusal, ExecutorResult};
use crate::rebind::BoundExecutable;
use std::fmt;
use tenta_core_types::{BindingGeneration, ContentHash, PlanEpoch};
use tenta_device::identity::AdapterPathId;
use tenta_plan::binding::BindingSchemaId;
use tenta_state::BindingAssociationHolder;

/// What a backend compiled, named in terms this crate can compare.
///
/// Nothing here is a handle: not a graph object, not a command buffer, not a module. Those are the
/// backend's, and the executor has no use for them — what it needs is the four facts a set of
/// bindings can disagree with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutableDescriptor {
    schema: BindingSchemaId,
    schema_hash: ContentHash,
    phase: ExecutionPhase,
    batch_cardinality: u32,
    epoch: PlanEpoch,
    adapter_snapshot: ContentHash,
}

impl ExecutableDescriptor {
    #[must_use]
    pub const fn new(
        schema: BindingSchemaId,
        schema_hash: ContentHash,
        phase: ExecutionPhase,
        batch_cardinality: u32,
        epoch: PlanEpoch,
        adapter_snapshot: ContentHash,
    ) -> Self {
        Self {
            schema,
            schema_hash,
            phase,
            batch_cardinality,
            epoch,
            adapter_snapshot,
        }
    }

    #[must_use]
    pub const fn schema(&self) -> &BindingSchemaId {
        &self.schema
    }

    #[must_use]
    pub const fn schema_hash(&self) -> &ContentHash {
        &self.schema_hash
    }

    #[must_use]
    pub const fn phase(&self) -> ExecutionPhase {
        self.phase
    }

    #[must_use]
    pub const fn batch_cardinality(&self) -> u32 {
        self.batch_cardinality
    }

    /// The plan epoch this region was compiled under. A different one is a full rebind.
    #[must_use]
    pub const fn epoch(&self) -> PlanEpoch {
        self.epoch
    }

    /// The adapter snapshot the region reads. A moved snapshot invalidates the binding.
    #[must_use]
    pub const fn adapter_snapshot(&self) -> &ContentHash {
        &self.adapter_snapshot
    }

    /// Whether these bindings are for this region.
    ///
    /// The schema hash first, for the reason [`ExecutionBindings::bind`] checks it first: a field
    /// name means nothing until the schema is the right one, and a region compiled against another
    /// schema has different field names for the same offsets.
    pub fn admits(&self, bindings: &ExecutionBindings) -> ExecutorResult<()> {
        if bindings.schema_hash() != &self.schema_hash {
            return Err(ExecutorRefusal::Plan(
                tenta_plan::PlanRefusal::BindingSchemaMismatch,
            ));
        }
        if bindings.phase() != self.phase {
            return Err(ExecutorRefusal::RegionPhaseMismatch {
                declared: self.phase,
                bound: bindings.phase(),
            });
        }
        let cardinality = bindings.batch_index().cardinality();
        if cardinality != self.batch_cardinality as usize {
            return Err(ExecutorRefusal::RegionCardinalityMismatch {
                declared: self.batch_cardinality as usize,
                bound: cardinality,
            });
        }
        Ok(())
    }
}

impl fmt::Display for ExecutableDescriptor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "region for schema {} in {} over {} slots at epoch {}",
            self.schema, self.phase, self.batch_cardinality, self.epoch
        )
    }
}

/// One compiled region, on exactly one adapter path.
///
/// Object-safe on purpose: the plugin boundary carries these as `Box<dyn BackendExecutableRegion>`,
/// and a generic parameter here would be a region that can only be held by a caller that knows
/// which backend it is talking to.
pub trait BackendExecutableRegion: Send + Sync {
    /// What this region was compiled as.
    fn descriptor(&self) -> &ExecutableDescriptor;

    /// Exactly one adapter path. Chapter 22 is explicit that a region is not multi-vendor; a plan
    /// that spans adapters is a `CompositeExecutionPlan` of regions, not one region.
    fn adapter_path(&self) -> AdapterPathId;

    /// Whatever holding these bindings costs the backend, and the adapter snapshot it attached to.
    ///
    /// The snapshot is returned rather than read off the descriptor, so a backend that attached to
    /// a different one says so and is refused. A backend that has nothing to do answers with the
    /// descriptor's own snapshot.
    fn attach(&self, bindings: &ExecutionBindings) -> ExecutorResult<ContentHash>;

    /// The descriptor agreement, then the backend's attach, then the bound executable.
    ///
    /// Provided rather than required: see the module documentation. A backend overriding it would
    /// be a backend deciding it does not need the three checks, and the reason to write them once
    /// is that the failure they catch — a valid set of bindings for another region — looks correct
    /// field by field.
    fn bind(&self, bindings: ExecutionBindings) -> ExecutorResult<BoundExecutable> {
        let descriptor = self.descriptor();
        descriptor.admits(&bindings)?;
        let snapshot = self.attach(&bindings)?;
        if &snapshot != descriptor.adapter_snapshot() {
            return Err(ExecutorRefusal::AdapterSnapshotMoved);
        }
        BoundExecutable::try_new(
            bindings,
            descriptor.epoch(),
            BindingGeneration::initial(),
            snapshot,
            BindingAssociationHolder::empty(),
        )
    }
}
