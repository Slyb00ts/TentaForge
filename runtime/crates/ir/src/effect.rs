// =============================================================================
// File: effect.rs
// Description: `EffectSet` as chapter 9.5 defines it, and the resources an operation can name.
//              Effects are what makes reordering, fusion, caching and asynchronous execution legal
//              or illegal, so they are data on the node rather than knowledge in a pass.
// Example: EffectSet::pure().with_write(ResourceRef::State(slot)).with_may_fail()
// =============================================================================

use crate::identity::{CommunicatorId, StateSlot, ValueId};
use std::collections::BTreeSet;
use std::fmt;
use tenta_quant::RngStreamId;

/// What an operation reads or writes.
///
/// A resource is named, never addressed. There is no pointer here and no memory space: where a
/// value lives is a plan decision, and an effect that carried one would make two plans over the
/// same graph incomparable.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ResourceRef {
    /// An SSA value. Reading one is ordinary dataflow; writing one is only legal for the operation
    /// that defines it.
    Value(ValueId),
    /// A logical state slot — a key/value cache, a convolution state, a recurrent matrix.
    State(StateSlot),
    /// A stream of randomness.
    Rng(RngStreamId),
    /// The membership a collective executes against.
    Communicator(CommunicatorId),
}

impl fmt::Display for ResourceRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value(value) => write!(formatter, "{value}"),
            Self::State(slot) => write!(formatter, "{slot}"),
            Self::Rng(stream) => write!(formatter, "!rng/{}", stream.name()),
            Self::Communicator(comm) => write!(formatter, "{comm}"),
        }
    }
}

/// A class of resource an operation allocates.
///
/// Coarse on purpose: what a plan needs to know here is that an allocation happens and roughly
/// where, because that is what decides whether two operations can be fused into one region without
/// the allocation escaping. The exact space, tier and budget belong to the memory runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ResourceClass {
    DeviceMemory,
    HostMemory,
    Workspace,
}

/// The effects one operation declares, exactly as chapter 9.5 writes them.
///
/// The reads and writes are sets rather than lists: a list has an order the producer chose, and
/// two declarations of the same effects written in different orders would not compare equal, which
/// would make "the lowering preserved the effects" a question about formatting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EffectSet {
    reads: BTreeSet<ResourceRef>,
    writes: BTreeSet<ResourceRef>,
    allocates: BTreeSet<ResourceClass>,
    communicates: bool,
    consumes_rng: bool,
    may_fail: bool,
}

impl EffectSet {
    /// An operation that reads nothing outside its operands and writes nothing at all.
    #[must_use]
    pub fn pure() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_read(mut self, resource: ResourceRef) -> Self {
        self.reads.insert(resource);
        self
    }

    #[must_use]
    pub fn with_write(mut self, resource: ResourceRef) -> Self {
        self.writes.insert(resource);
        self
    }

    #[must_use]
    pub fn with_allocation(mut self, class: ResourceClass) -> Self {
        self.allocates.insert(class);
        self
    }

    #[must_use]
    pub const fn with_communication(mut self) -> Self {
        self.communicates = true;
        self
    }

    #[must_use]
    pub const fn with_rng(mut self) -> Self {
        self.consumes_rng = true;
        self
    }

    #[must_use]
    pub const fn with_may_fail(mut self) -> Self {
        self.may_fail = true;
        self
    }

    #[must_use]
    pub const fn writes(&self) -> &BTreeSet<ResourceRef> {
        &self.writes
    }

    #[must_use]
    pub const fn communicates(&self) -> bool {
        self.communicates
    }

    #[must_use]
    pub const fn consumes_rng(&self) -> bool {
        self.consumes_rng
    }

    #[must_use]
    pub const fn may_fail(&self) -> bool {
        self.may_fail
    }

    /// Whether this set writes any state slot. Writing a value is ordinary definition; writing a
    /// state slot is the mutation an operation has to admit to.
    #[must_use]
    pub fn writes_state(&self) -> bool {
        self.writes
            .iter()
            .any(|resource| matches!(resource, ResourceRef::State(_)))
    }

    /// The union of two effect sets, which is what a lowering's several operations amount to.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            reads: self.reads.union(&other.reads).cloned().collect(),
            writes: self.writes.union(&other.writes).cloned().collect(),
            allocates: self.allocates.union(&other.allocates).copied().collect(),
            communicates: self.communicates || other.communicates,
            consumes_rng: self.consumes_rng || other.consumes_rng,
            may_fail: self.may_fail || other.may_fail,
        }
    }

    /// The effects present in `self` and missing from `other`.
    ///
    /// This is the whole of "a lowering must not drop an effect": what the source declared and the
    /// result does not is returned as data, so the refusal names the effect rather than the fact
    /// that something was lost.
    #[must_use]
    pub fn effects_missing_from(&self, other: &Self) -> Vec<MissingEffect> {
        let mut missing = Vec::new();
        for resource in self.writes.difference(&other.writes) {
            missing.push(MissingEffect::Write(resource.clone()));
        }
        for resource in self.reads.difference(&other.reads) {
            missing.push(MissingEffect::Read(resource.clone()));
        }
        for class in self.allocates.difference(&other.allocates) {
            missing.push(MissingEffect::Allocation(*class));
        }
        if self.communicates && !other.communicates {
            missing.push(MissingEffect::Communication);
        }
        if self.consumes_rng && !other.consumes_rng {
            missing.push(MissingEffect::Rng);
        }
        if self.may_fail && !other.may_fail {
            missing.push(MissingEffect::MayFail);
        }
        missing
    }
}

/// One effect a result does not carry and its source did.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum MissingEffect {
    Read(ResourceRef),
    Write(ResourceRef),
    Allocation(ResourceClass),
    Communication,
    Rng,
    MayFail,
}

impl fmt::Display for MissingEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read(resource) => write!(formatter, "read of {resource}"),
            Self::Write(resource) => write!(formatter, "write of {resource}"),
            Self::Allocation(class) => write!(formatter, "allocation of {class:?}"),
            Self::Communication => formatter.write_str("communication"),
            Self::Rng => formatter.write_str("rng consumption"),
            Self::MayFail => formatter.write_str("fallibility"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dropped_write_is_returned_as_data() {
        let slot = StateSlot::new(1);
        let source = EffectSet::pure()
            .with_write(ResourceRef::State(slot))
            .with_rng();
        let lowered = EffectSet::pure().with_rng();
        assert_eq!(
            source.effects_missing_from(&lowered),
            vec![MissingEffect::Write(ResourceRef::State(slot))]
        );
    }

    #[test]
    fn every_kind_of_effect_survives_the_comparison() {
        let source = EffectSet::pure()
            .with_read(ResourceRef::Rng(RngStreamId::new(
                tenta_quant::SemanticName::new("sampling").expect("canonical"),
            )))
            .with_allocation(ResourceClass::Workspace)
            .with_communication()
            .with_may_fail();
        let missing = source.effects_missing_from(&EffectSet::pure());
        assert!(missing.contains(&MissingEffect::Allocation(ResourceClass::Workspace)));
        assert!(missing.contains(&MissingEffect::Communication));
        assert!(missing.contains(&MissingEffect::MayFail));
        assert_eq!(missing.len(), 4);
        assert!(source.effects_missing_from(&source).is_empty());
    }
}
