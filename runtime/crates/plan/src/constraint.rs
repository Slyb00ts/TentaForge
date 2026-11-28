// =============================================================================
// File: constraint.rs
// Description: The stable state constraint a plan may carry, the full immutable profile reference
//              it names, and the exact requirement that must never enter a plan.
// Example: constraint.admits(&residency)?
// =============================================================================

//! Invariant 77 splits one idea in two. What survives a rebind is a *constraint*: which profiles,
//! layouts and phases are acceptable and what error ceiling applies. What is made fresh on every
//! submit is a *requirement*: this version, this fingerprint, this lineage root, this
//! representation generation, this replica-set root.
//!
//! Both live here so that the difference is one file's worth of reading rather than a convention.
//! Only one of them can be put into a plan, and the other has a function whose entire job is to say
//! no when somebody tries.

use crate::canonical::{CanonicalWriter, schema};
use crate::error::{ConstraintDefect, EncodableSubject, PlanRefusal, PlanResult};
use crate::snapshot::StateResidency;
use std::collections::BTreeSet;
use tenta_core_types::{ContentHash, StateVersion};
use tenta_device::state::{StateEncodingPhase, StateEncodingProfilePattern, StateLayoutClass};
use tenta_ir::{ErrorContractRef, NumericalLineageRoot, StateKind, StateSlot};
use tenta_memory::RepresentationGeneration;
use tenta_quant::ErrorTolerance;
use tenta_tensor::AccessMode;

/// A full immutable reference to a state encoding profile.
///
/// Invariant 80: a profile is identified by identity, version, body hash *and* schema identity,
/// version and hash. A reference by name and version alone is the shortcut that lets a registry
/// entry be replaced underneath a plan that already matched it.
///
/// `tenta-device` owns the *pattern* a capability declares. The pattern is the negotiable half and
/// carries no hashes on purpose. This is the pinned half, and it is here because nothing owns it
/// yet — TF-P02-013 owns the encoding types themselves and does not exist.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateEncodingProfileRef {
    pattern: StateEncodingProfilePattern,
    body_hash: ContentHash,
    schema: StateEncodingProfilePattern,
    schema_hash: ContentHash,
}

impl StateEncodingProfileRef {
    #[must_use]
    pub const fn new(
        pattern: StateEncodingProfilePattern,
        body_hash: ContentHash,
        schema: StateEncodingProfilePattern,
        schema_hash: ContentHash,
    ) -> Self {
        Self {
            pattern,
            body_hash,
            schema,
            schema_hash,
        }
    }

    #[must_use]
    pub const fn pattern(&self) -> &StateEncodingProfilePattern {
        &self.pattern
    }

    #[must_use]
    pub const fn body_hash(&self) -> &ContentHash {
        &self.body_hash
    }

    #[must_use]
    pub const fn schema(&self) -> &StateEncodingProfilePattern {
        &self.schema
    }

    #[must_use]
    pub const fn schema_hash(&self) -> &ContentHash {
        &self.schema_hash
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) -> PlanResult<()> {
        writer.text(self.pattern.name()).u32(self.pattern.version());
        writer.digest(&self.body_hash);
        writer.text(self.schema.name()).u32(self.schema.version());
        writer.digest(&self.schema_hash);
        Ok(())
    }
}

/// What a plan may say about the state one slot holds.
///
/// Everything here is stable across a submit: it is a statement about which representations are
/// acceptable, never about which one is current. A version, a fingerprint, a lineage root, an
/// encoding-map root or a generation in this type would make an exact relocation a rebind, which
/// is the thing invariant 77 exists to prevent.
/// Not `Eq`: [`ErrorTolerance`] carries floating bounds and is `PartialEq` only. A derived `Eq`
/// here would claim a reflexivity the bounds do not have.
#[derive(Clone, Debug, PartialEq)]
pub struct StateRepresentationConstraint {
    slot: StateSlot,
    state_kind: StateKind,
    access: AccessMode,
    allowed_profiles: BTreeSet<StateEncodingProfileRef>,
    allowed_layouts: BTreeSet<StateLayoutClass>,
    allowed_phases: BTreeSet<StateEncodingPhase>,
    maximum_error: ErrorTolerance,
}

impl StateRepresentationConstraint {
    /// Builds a constraint, refusing one that admits nothing.
    ///
    /// An empty set of profiles, layouts or phases is not "unconstrained": it is a constraint no
    /// residency can satisfy, and a resolver reading it as "anything" is how a plan comes to accept
    /// a representation nobody allowed.
    pub fn new(
        slot: StateSlot,
        state_kind: StateKind,
        access: AccessMode,
        allowed_profiles: BTreeSet<StateEncodingProfileRef>,
        allowed_layouts: BTreeSet<StateLayoutClass>,
        allowed_phases: BTreeSet<StateEncodingPhase>,
        maximum_error: ErrorTolerance,
    ) -> PlanResult<Self> {
        if allowed_profiles.is_empty() {
            return Err(PlanRefusal::ConstraintViolated {
                slot,
                defect: ConstraintDefect::ProfileNotAdmitted,
            });
        }
        if allowed_layouts.is_empty() {
            return Err(PlanRefusal::ConstraintViolated {
                slot,
                defect: ConstraintDefect::LayoutNotAdmitted,
            });
        }
        if allowed_phases.is_empty() {
            return Err(PlanRefusal::ConstraintViolated {
                slot,
                defect: ConstraintDefect::PhaseNotAdmitted,
            });
        }
        Ok(Self {
            slot,
            state_kind,
            access,
            allowed_profiles,
            allowed_layouts,
            allowed_phases,
            maximum_error,
        })
    }

    #[must_use]
    pub const fn slot(&self) -> StateSlot {
        self.slot
    }

    #[must_use]
    pub const fn state_kind(&self) -> StateKind {
        self.state_kind
    }

    #[must_use]
    pub const fn access(&self) -> AccessMode {
        self.access
    }

    #[must_use]
    pub const fn allowed_profiles(&self) -> &BTreeSet<StateEncodingProfileRef> {
        &self.allowed_profiles
    }

    #[must_use]
    pub const fn allowed_layouts(&self) -> &BTreeSet<StateLayoutClass> {
        &self.allowed_layouts
    }

    #[must_use]
    pub const fn allowed_phases(&self) -> &BTreeSet<StateEncodingPhase> {
        &self.allowed_phases
    }

    #[must_use]
    pub const fn maximum_error(&self) -> &ErrorTolerance {
        &self.maximum_error
    }

    /// Whether a concrete residency is inside this constraint.
    ///
    /// This is what makes "an exact relocation within an unchanged constraint" a checkable claim
    /// rather than an assertion a caller makes about itself: a relocation is classified as
    /// touching no counter only when both residencies pass this.
    pub fn admits(&self, residency: &StateResidency) -> PlanResult<()> {
        let defect = |defect| PlanRefusal::ConstraintViolated {
            slot: self.slot,
            defect,
        };
        if residency.slot() != self.slot {
            return Err(defect(ConstraintDefect::SlotMismatch));
        }
        if !self.allowed_profiles.contains(residency.profile()) {
            return Err(defect(ConstraintDefect::ProfileNotAdmitted));
        }
        if !self.allowed_layouts.contains(&residency.layout().class) {
            return Err(defect(ConstraintDefect::LayoutNotAdmitted));
        }
        if !self.allowed_phases.contains(&residency.phase()) {
            return Err(defect(ConstraintDefect::PhaseNotAdmitted));
        }
        Ok(())
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) -> PlanResult<()> {
        writer.u32(self.slot.get());
        writer.tag(match self.state_kind {
            StateKind::KvCache => 1,
            StateKind::Convolution => 2,
            StateKind::Recurrent => 3,
        });
        writer.tag(match self.access {
            AccessMode::ReadOnly => 1,
            AccessMode::ReadWrite => 2,
            AccessMode::WriteOnly => 3,
        });
        writer.count(self.allowed_profiles.len());
        for profile in &self.allowed_profiles {
            profile.encode(writer)?;
        }
        writer.count(self.allowed_layouts.len());
        for layout in &self.allowed_layouts {
            writer.tag(layout_tag(*layout)?);
        }
        writer.count(self.allowed_phases.len());
        for phase in &self.allowed_phases {
            writer.tag(phase_tag(*phase)?);
        }
        match &self.maximum_error {
            ErrorTolerance::Exact => {
                writer.tag(1);
            }
            ErrorTolerance::Bounded {
                absolute,
                relative,
                ulp,
            } => {
                writer.tag(2);
                for bound in [absolute, relative] {
                    match bound {
                        Some(value) => {
                            writer.tag(1).f64(*value);
                        }
                        None => {
                            writer.tag(0);
                        }
                    }
                }
                match ulp {
                    Some(value) => {
                        writer.tag(1).u32(*value);
                    }
                    None => {
                        writer.tag(0);
                    }
                }
            }
        }
        Ok(())
    }

    /// The domain-separated identity of this stable constraint.
    pub fn canonical_identity(&self) -> PlanResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.encode(&mut writer)?;
        Ok(writer.hash(schema("plan-state-representation-constraint", 1)?))
    }
}

/// The tag of a layout class, refusing one this build does not know.
///
/// A shared tag for the unknown case would let two different layouts hash the same, which is a
/// fingerprint collision waiting for the next variant `tenta-device` adds.
pub(crate) fn layout_tag(layout: StateLayoutClass) -> PlanResult<u8> {
    match layout {
        StateLayoutClass::Blocked => Ok(1),
        StateLayoutClass::Contiguous => Ok(2),
        StateLayoutClass::Paged => Ok(3),
        _ => Err(PlanRefusal::UnencodableVariant {
            subject: EncodableSubject::StateLayoutClass,
        }),
    }
}

/// The tag of an encoding phase, refusing one this build does not know.
pub(crate) fn phase_tag(phase: StateEncodingPhase) -> PlanResult<u8> {
    match phase {
        StateEncodingPhase::AtRest => Ok(1),
        StateEncodingPhase::InFlight => Ok(2),
        StateEncodingPhase::InUse => Ok(3),
        _ => Err(PlanRefusal::UnencodableVariant {
            subject: EncodableSubject::StateEncodingPhase,
        }),
    }
}

/// What one submit demands of one state, exactly.
///
/// Every field here is a value that changes without the plan changing: the version advances on each
/// commit, the representation generation advances on each writeback, the replica-set root advances
/// on each repair. That is why none of them is in the plan and all of them are here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactStateRequirement {
    slot: StateSlot,
    expected_version: StateVersion,
    expected_numerical_fingerprint: ContentHash,
    expected_lineage_root: NumericalLineageRoot,
    expected_error_contract: ErrorContractRef,
    expected_encoding_map_root: ContentHash,
    expected_representation_generation: RepresentationGeneration,
    expected_block_replica_set_root: ContentHash,
}

impl ExactStateRequirement {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        slot: StateSlot,
        expected_version: StateVersion,
        expected_numerical_fingerprint: ContentHash,
        expected_lineage_root: NumericalLineageRoot,
        expected_error_contract: ErrorContractRef,
        expected_encoding_map_root: ContentHash,
        expected_representation_generation: RepresentationGeneration,
        expected_block_replica_set_root: ContentHash,
    ) -> Self {
        Self {
            slot,
            expected_version,
            expected_numerical_fingerprint,
            expected_lineage_root,
            expected_error_contract,
            expected_encoding_map_root,
            expected_representation_generation,
            expected_block_replica_set_root,
        }
    }

    #[must_use]
    pub const fn slot(&self) -> StateSlot {
        self.slot
    }

    #[must_use]
    pub const fn expected_version(&self) -> StateVersion {
        self.expected_version
    }

    #[must_use]
    pub const fn expected_numerical_fingerprint(&self) -> &ContentHash {
        &self.expected_numerical_fingerprint
    }

    #[must_use]
    pub const fn expected_lineage_root(&self) -> &NumericalLineageRoot {
        &self.expected_lineage_root
    }

    #[must_use]
    pub const fn expected_error_contract(&self) -> &ErrorContractRef {
        &self.expected_error_contract
    }

    #[must_use]
    pub const fn expected_encoding_map_root(&self) -> &ContentHash {
        &self.expected_encoding_map_root
    }

    #[must_use]
    pub const fn expected_representation_generation(&self) -> RepresentationGeneration {
        self.expected_representation_generation
    }

    #[must_use]
    pub const fn expected_block_replica_set_root(&self) -> &ContentHash {
        &self.expected_block_replica_set_root
    }

    /// The answer to "can this go into the plan", which is no.
    ///
    /// It exists so that the attempt has a name and a refusal rather than being a thing nobody
    /// wrote down. The structural half is that
    /// [`PlanBuilder::with_state_constraint`](crate::plan::PlanBuilder::with_state_constraint)
    /// takes a [`StateRepresentationConstraint`] and there is no `From` to it from here, so the
    /// attempt does not compile in the first place.
    pub fn into_plan_constraint(self) -> PlanResult<StateRepresentationConstraint> {
        Err(PlanRefusal::ExactRequirementInPlan { slot: self.slot })
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) -> PlanResult<()> {
        writer.u32(self.slot.get());
        writer.u64(self.expected_version.get());
        writer.digest(&self.expected_numerical_fingerprint);
        writer.digest(self.expected_lineage_root.hash());
        writer.digest(self.expected_error_contract.hash());
        writer.digest(&self.expected_encoding_map_root);
        writer.u64(self.expected_representation_generation.get());
        writer.digest(&self.expected_block_replica_set_root);
        Ok(())
    }

    /// The single hash a submit precondition compares.
    pub fn identity(&self) -> PlanResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.encode(&mut writer)?;
        Ok(writer.hash(schema("plan-exact-state-requirement", 1)?))
    }
}
