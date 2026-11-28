// =============================================================================
// File: state.rs
// Description: How a graph names the state it touches: the phase a representation is in, the
//              access contract a kernel declares, and the explicit transcode edge that is the only
//              legal way to change an encoding.
// Example: StateAccessContract::new(slot, StateAccessOperation::Append, phase, encoding, true)
// =============================================================================

use crate::identity::StateSlot;
use std::fmt;
use tenta_quant::RegisteredSemanticId;

/// Which phase a state representation is in.
///
/// Invariant 57 is a statement about these three: a kernel gets state only through an access
/// contract matching its access profile, and reading `AtRest` as if it were `InUse` is forbidden.
/// Making the phase a value on both sides is what lets a verifier see the violation rather than a
/// kernel discovering it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum StateEncodingPhase {
    /// Durable form, as it is stored.
    AtRest,
    /// In transit between tiers or hosts.
    InFlight,
    /// The form a kernel can compute against.
    InUse,
}

impl StateEncodingPhase {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AtRest => "at-rest",
            Self::InFlight => "in-flight",
            Self::InUse => "in-use",
        }
    }
}

impl fmt::Display for StateEncodingPhase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What an operation does to a state slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum StateAccessOperation {
    Read,
    Append,
    Overwrite,
}

impl StateAccessOperation {
    /// Whether this access mutates the state. An append and an overwrite both do; a read does not.
    #[must_use]
    pub const fn mutates(self) -> bool {
        match self {
            Self::Read => false,
            Self::Append | Self::Overwrite => true,
        }
    }
}

/// What a kernel demands of the state it is handed.
///
/// The phase and the encoding are both here because both are ways the same read can be wrong: the
/// right encoding in the wrong phase is invariant 57, and the wrong encoding in the right phase is
/// the implicit transcode chapter 42 forbids.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateAccessContract {
    slot: StateSlot,
    operation: StateAccessOperation,
    required_phase: StateEncodingPhase,
    required_encoding: RegisteredSemanticId,
}

impl StateAccessContract {
    #[must_use]
    pub const fn new(
        slot: StateSlot,
        operation: StateAccessOperation,
        required_phase: StateEncodingPhase,
        required_encoding: RegisteredSemanticId,
    ) -> Self {
        Self {
            slot,
            operation,
            required_phase,
            required_encoding,
        }
    }

    #[must_use]
    pub const fn slot(&self) -> StateSlot {
        self.slot
    }

    #[must_use]
    pub const fn operation(&self) -> StateAccessOperation {
        self.operation
    }

    #[must_use]
    pub const fn required_phase(&self) -> StateEncodingPhase {
        self.required_phase
    }

    #[must_use]
    pub const fn required_encoding(&self) -> &RegisteredSemanticId {
        &self.required_encoding
    }
}

/// The phase and encoding a slot is in where the module begins.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateRepresentation {
    slot: StateSlot,
    phase: StateEncodingPhase,
    encoding: RegisteredSemanticId,
}

impl StateRepresentation {
    #[must_use]
    pub const fn new(
        slot: StateSlot,
        phase: StateEncodingPhase,
        encoding: RegisteredSemanticId,
    ) -> Self {
        Self {
            slot,
            phase,
            encoding,
        }
    }

    #[must_use]
    pub const fn slot(&self) -> StateSlot {
        self.slot
    }

    #[must_use]
    pub const fn phase(&self) -> StateEncodingPhase {
        self.phase
    }

    #[must_use]
    pub const fn encoding(&self) -> &RegisteredSemanticId {
        &self.encoding
    }
}

/// An explicit change of a slot's phase or encoding.
///
/// This is the whole difference between a legal transcode and the one chapter 42 forbids: a legal
/// one is an operation in the graph, so a plan can cost it, an admission can budget it and a
/// verifier can see it. There is no other way to move a slot from one representation to another,
/// because the verifier tracks the representation as it walks and only this operation changes it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateTranscode {
    slot: StateSlot,
    from: StateRepresentationPoint,
    to: StateRepresentationPoint,
}

/// One end of a transcode edge.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateRepresentationPoint {
    pub phase: StateEncodingPhase,
    pub encoding: RegisteredSemanticId,
}

impl StateTranscode {
    #[must_use]
    pub const fn new(
        slot: StateSlot,
        from: StateRepresentationPoint,
        to: StateRepresentationPoint,
    ) -> Self {
        Self { slot, from, to }
    }

    #[must_use]
    pub const fn slot(&self) -> StateSlot {
        self.slot
    }

    #[must_use]
    pub const fn from(&self) -> &StateRepresentationPoint {
        &self.from
    }

    #[must_use]
    pub const fn to(&self) -> &StateRepresentationPoint {
        &self.to
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_does_not_mutate_and_an_append_does() {
        assert!(!StateAccessOperation::Read.mutates());
        assert!(StateAccessOperation::Append.mutates());
        assert!(StateAccessOperation::Overwrite.mutates());
    }
}
