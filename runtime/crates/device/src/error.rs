// =============================================================================
// File: error.rs
// Description: The refusals this crate returns. Lack of support, an unrecognised selector and an
//              inconsistent profile are values a caller must handle, never panics.
// Example: DeviceSelector::parse("thrid")? // Err(DeviceError::Selector { .. })
// =============================================================================

use crate::identity::AdapterPathId;
use crate::profile::{FactValue, ProfileLayerKind};
use crate::topology::{BandwidthDomainId, ContentionDomainId};
use std::error::Error;
use std::fmt;
use std::io;
use tenta_core_types::{CoreError, PhysicalDeviceId, Unsupported};

/// Every refusal this crate can produce.
///
/// `#[non_exhaustive]`, with no `Other`, no `Unknown` and no `Default`: a refusal nobody has named
/// yet must not decode as one somebody already handles, and a device abstraction whose error type
/// has a catch-all is a device abstraction whose callers stop branching.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeviceError {
    /// A capability the caller needs was not declared by the adapter. Undeclared is "no".
    Unsupported(Unsupported),
    /// A refusal raised by the types underneath this crate.
    Core(CoreError),
    /// The device selector could not be read as a selector. Nothing is opened in this case.
    Selector(SelectorRefusal),
    /// The selector was well formed and matched no registered device. Still not a fallback.
    SelectorMatchesNothing(SelectorRefusal),
    /// Text that named a variant this build does not know. The input is not echoed back: an error
    /// that repeats untrusted bytes into a log is a way of moving them somewhere they are trusted.
    UnknownVariant { subject: VariantSubject },
    /// A name-and-version reference outside the canonical charset — an operator profile, an ISA,
    /// an encoding pattern. The reference is what a manifest or another crate matches against, so
    /// a spelling nobody can reproduce is not a reference.
    MalformedReferenceName,
    /// An adapter path kind outside the canonical charset. The kind is what manifests carry, so a
    /// spelling nobody can reproduce is not a kind.
    MalformedAdapterPathKind,
    /// Two adapters claimed one `PhysicalDeviceId` while reporting different hardware identity.
    /// They are not merged: merging them would make one budget answer for two pieces of silicon.
    InconsistentHardwareIdentity { physical_device: PhysicalDeviceId },
    /// The same adapter path was registered twice.
    DuplicateAdapterPath { adapter: AdapterPathId },
    /// An adapter path nobody registered.
    UnknownAdapterPath { adapter: AdapterPathId },
    /// A physical device nobody registered.
    UnknownPhysicalDevice { physical_device: PhysicalDeviceId },
    /// A reservation past what the hardware has. The budget is per `PhysicalDeviceId`, so this is
    /// the same refusal whichever adapter path asked.
    BudgetExhausted {
        physical_device: PhysicalDeviceId,
        requested: u64,
        remaining: u64,
    },
    /// A release of more than was reserved. Absorbing it would hand back budget that outstanding
    /// allocations are still using, which is a double-spend with extra steps.
    ReleaseExceedsReservation {
        physical_device: PhysicalDeviceId,
        requested: u64,
        reserved: u64,
    },
    /// Aggregating the bandwidth of one domain's members without the two things that would make
    /// the number mean anything.
    BandwidthAggregation {
        domain: BandwidthDomainId,
        missing: AggregationRequirement,
    },
    /// Asking a contention domain how much its members keep when they run together, without the
    /// measured interference model that would make the number mean anything.
    ContentionAggregation {
        domain: ContentionDomainId,
        missing: AggregationRequirement,
    },
    /// Two profile layers declared one capability with different values. Boxed because it is by
    /// far the largest refusal and every other one would otherwise pay for it.
    ProfileConflict(Box<ProfileConflict>),
    /// A profile file that is not a profile.
    ProfileMalformed { line: usize, defect: ProfileDefect },
    /// A correction declared by a layer that is not a static profile. Only a static profile may
    /// correct a known driver defect; a measurement replacing discovery is an override with no
    /// second opinion left to compare against.
    ProfileCorrectionFromObservedLayer { layer: ProfileLayerKind },
    /// A correction whose replaced value is not the value the resolved profile actually carries.
    /// The correction is refused rather than applied: it was written against different hardware,
    /// different firmware or a different driver, and applying it would be a silent override.
    ProfileCorrectionUnmatched {
        capability: tenta_core_types::CapabilityId,
        expected: FactValue,
        found: Option<FactValue>,
    },
    /// A profile file that could not be read. The kind is kept; the path is not, because a path
    /// read out of a configuration tree is still input.
    ProfileUnreadable { kind: io::ErrorKind },
}

/// The result every fallible entry point of this crate returns.
pub type DeviceResult<T> = Result<T, DeviceError>;

/// Why a selector was refused, as data rather than as a sentence.
///
/// A refusal that carried the offending text would tempt a caller into pattern-matching on the
/// text, and would put untrusted bytes into every log that prints the error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SelectorRefusal {
    /// The value was empty.
    Empty,
    /// The value named no form this build knows. This is where a misspelt `secodn` lands, and it
    /// is why it lands there instead of on the default card.
    UnknownForm,
    /// An ordinal form whose number was not a number.
    MalformedOrdinal,
    /// A `physical-device:` form whose identity was not an identity. Its own reason: nothing about
    /// it is an ordinal, and sharing `MalformedOrdinal` told a caller the wrong thing about which
    /// half of the selector was wrong.
    MalformedPhysicalDevice,
    /// Ordinal zero. Devices are counted from one, the way the two cards of a machine are.
    ZeroOrdinal,
    /// A well-formed ordinal past the end of the registry.
    OrdinalOutOfRange { requested: usize, registered: usize },
    /// A well-formed explicit identity nobody registered.
    NoSuchDevice,
    /// The selector named registered hardware whose every path has failed. Not the same answer as
    /// "no such device": the card is there and unreachable, and saying so is the explicit
    /// degradation report chapter 11.2 asks for.
    NoLiveAdapterPath,
    /// No device was marked as the default, and the selector asked for it. There is no implicit
    /// default: "the first one enumerated" is a convention, and this crate exists to stop
    /// conventions from choosing hardware.
    NoDefaultDeclared,
}

/// Which closed variant set was asked to read text it does not know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VariantSubject {
    HardwareAccessClass,
    DeviceKind,
    ComplianceScope,
    ProfileLayerKind,
    QueueKind,
    CoherenceKind,
    ExternalMemoryKind,
    IsolationMode,
    StateTierKind,
}

/// What an aggregate bandwidth number would need before it means anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AggregationRequirement {
    /// No contention model: the members share a physical resource, so their nominal figures are
    /// not additive and no arithmetic on them is defensible.
    ContentionModel,
    /// No measurement: a contention model without a measured surface is still a guess.
    Measurement,
    /// A measurement the contention model does not admit. A number labelled `Measured` that exceeds
    /// the ceiling the model implies is one of the two being wrong, and the arithmetic that would
    /// paper over it is the naive sum by another route.
    ModelAgreement,
}

/// Two layers of one profile stack disagreeing about one capability.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileConflict {
    /// The capability both layers named.
    pub capability: tenta_core_types::CapabilityId,
    /// The layer that declared it first, in layering order, and what it said.
    pub earlier: crate::profile::AttributedFact,
    /// The layer that declared it later, and what it said instead.
    pub later: crate::profile::AttributedFact,
}

/// What is wrong with a profile file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProfileDefect {
    /// A line that is neither a comment, a table header nor `key = value`.
    NotAKeyValue,
    /// A table header that never closes.
    UnterminatedTable,
    /// A string that never closes.
    UnterminatedString,
    /// A value that is not one of the three shapes a profile may carry.
    UnsupportedValue,
    /// A key outside the canonical charset.
    MalformedKey,
    /// A duplicate key within one table.
    DuplicateKey,
    /// A required field of a profile layer is missing.
    MissingField,
    /// A key, table or array this build does not understand. Ignoring it would silently drop an
    /// author's declaration, and an undeclared capability answers "no".
    UnknownField,
    /// A field that is understood and does not belong here — a selector on the universal layer.
    UnexpectedField,
    /// One name used both as a table and as an array of tables.
    NameIsBothTableAndArray,
    /// A capability entry that declares no value, or more than one.
    AmbiguousFact,
    /// A schema version this build does not know. Reading an unknown schema as the known one is
    /// how a profile silently changes meaning.
    UnknownSchemaVersion,
}

impl fmt::Display for DeviceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(unsupported) => write!(formatter, "{unsupported}"),
            Self::Core(error) => write!(formatter, "{error}"),
            Self::Selector(refusal) => {
                write!(formatter, "device selector refused: {refusal}")
            }
            Self::SelectorMatchesNothing(refusal) => {
                write!(formatter, "device selector matched no device: {refusal}")
            }
            Self::UnknownVariant { subject } => {
                write!(formatter, "unknown {subject} variant")
            }
            Self::MalformedAdapterPathKind => {
                formatter.write_str("adapter path kind is not canonical")
            }
            Self::MalformedReferenceName => formatter.write_str("reference name is not canonical"),
            Self::InconsistentHardwareIdentity { physical_device } => write!(
                formatter,
                "adapters disagree about the hardware identity of {physical_device}"
            ),
            Self::DuplicateAdapterPath { adapter } => {
                write!(formatter, "adapter path {adapter} is already registered")
            }
            Self::UnknownAdapterPath { adapter } => {
                write!(formatter, "adapter path {adapter} is not registered")
            }
            Self::UnknownPhysicalDevice { physical_device } => {
                write!(formatter, "{physical_device} is not registered")
            }
            Self::BudgetExhausted {
                physical_device,
                requested,
                remaining,
            } => write!(
                formatter,
                "{physical_device} has {remaining} bytes left and {requested} were requested"
            ),
            Self::ReleaseExceedsReservation {
                physical_device,
                requested,
                reserved,
            } => write!(
                formatter,
                "{physical_device} has {reserved} bytes reserved and {requested} were released"
            ),
            Self::BandwidthAggregation { domain, missing } => write!(
                formatter,
                "bandwidth of {domain} cannot be aggregated without {missing}"
            ),
            Self::ContentionAggregation { domain, missing } => write!(
                formatter,
                "contention in {domain} cannot be answered without {missing}"
            ),
            Self::ProfileConflict(conflict) => write!(
                formatter,
                "capability {} is declared by {} and contradicted by {}",
                conflict.capability, conflict.earlier.source, conflict.later.source
            ),
            Self::ProfileCorrectionFromObservedLayer { layer } => write!(
                formatter,
                "the {layer} layer may not correct a discovered value"
            ),
            Self::ProfileCorrectionUnmatched {
                capability,
                expected,
                found,
            } => match found {
                Some(found) => write!(
                    formatter,
                    "the correction of {capability} replaces {expected} and the profile says {found}"
                ),
                None => write!(
                    formatter,
                    "the correction of {capability} replaces {expected} and nothing declared it"
                ),
            },
            Self::ProfileMalformed { line, defect } => {
                write!(formatter, "malformed profile at line {line}: {defect}")
            }
            Self::ProfileUnreadable { kind } => {
                write!(formatter, "profile could not be read: {kind:?}")
            }
        }
    }
}

impl fmt::Display for SelectorRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("the value is empty"),
            Self::UnknownForm => formatter.write_str("the value names no known selector form"),
            Self::MalformedOrdinal => formatter.write_str("the ordinal is not a number"),
            Self::ZeroOrdinal => formatter.write_str("devices are counted from one"),
            Self::OrdinalOutOfRange {
                requested,
                registered,
            } => write!(
                formatter,
                "device {requested} was asked for and {registered} are registered"
            ),
            Self::MalformedPhysicalDevice => {
                formatter.write_str("the physical device selector is not an identity")
            }
            Self::NoSuchDevice => formatter.write_str("no registered device has that identity"),
            Self::NoLiveAdapterPath => formatter.write_str("every path to that device has failed"),
            Self::NoDefaultDeclared => formatter.write_str("no device is declared as the default"),
        }
    }
}

impl fmt::Display for VariantSubject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::HardwareAccessClass => "hardware access class",
            Self::DeviceKind => "device kind",
            Self::ComplianceScope => "compliance scope",
            Self::ProfileLayerKind => "profile layer kind",
            Self::QueueKind => "queue kind",
            Self::CoherenceKind => "coherence kind",
            Self::ExternalMemoryKind => "external memory kind",
            Self::IsolationMode => "isolation mode",
            Self::StateTierKind => "state tier kind",
        })
    }
}

impl fmt::Display for AggregationRequirement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::ContentionModel => "a contention model",
            Self::Measurement => "a measurement",
            Self::ModelAgreement => "a measurement its contention model admits",
        })
    }
}

impl fmt::Display for ProfileDefect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::NotAKeyValue => "the line is neither a comment, a table nor a key",
            Self::UnterminatedTable => "the table header does not close",
            Self::UnterminatedString => "the string does not close",
            Self::UnsupportedValue => "the value is not a string, an integer or a boolean",
            Self::MalformedKey => "the key is not canonical",
            Self::DuplicateKey => "the key occurs twice in one table",
            Self::MissingField => "a required field is missing",
            Self::UnknownField => "the key is not one this build understands",
            Self::UnexpectedField => "the key does not belong on this layer",
            Self::NameIsBothTableAndArray => "the name is both a table and an array of tables",
            Self::AmbiguousFact => "the capability declares no value, or more than one",
            Self::UnknownSchemaVersion => "the schema version is unknown to this build",
        })
    }
}

impl Error for DeviceError {}

impl From<Unsupported> for DeviceError {
    fn from(unsupported: Unsupported) -> Self {
        Self::Unsupported(unsupported)
    }
}

impl From<CoreError> for DeviceError {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}
