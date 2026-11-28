// =============================================================================
// File: capability.rs
// Description: Capabilities as generative descriptors, and a set that answers "no" to anything it
//              was not told about.
// Example: capabilities.require(&CapabilityId::new("memory", "peer-to-peer", 1)?)?
// =============================================================================

use crate::canonical::is_canonical_segment;
use crate::error::{CoreError, CoreResult, Supported};
use crate::error::{Unsupported, UnsupportedReason, UnsupportedSubject};
use std::collections::BTreeSet;
use std::fmt;

/// One capability, named generatively rather than drawn from a closed list.
///
/// A closed enum of capability names would have to be extended in the core for every backend that
/// declares something new, which is the coupling the boundaries forbid. The identity is the whole
/// triple: a capability declared at version 1 is not the capability required at version 2.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CapabilityId {
    namespace: String,
    name: String,
    version: u32,
}

impl CapabilityId {
    /// Builds a capability identity, refusing anything that is not canonical.
    ///
    /// The charset is closed on purpose: two spellings of one capability would make a set that
    /// answers "no" to a capability it holds.
    pub fn new(namespace: &str, name: &str, version: u32) -> CoreResult<Self> {
        Ok(Self {
            namespace: canonical_segment(namespace)?,
            name: canonical_segment(name)?,
            version,
        })
    }

    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// The same capability at another version. Used by a planner that is willing to lower.
    pub fn at_version(&self, version: u32) -> Self {
        Self {
            namespace: self.namespace.clone(),
            name: self.name.clone(),
            version,
        }
    }
}

impl fmt::Display for CapabilityId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}/{}/v{}",
            self.namespace, self.name, self.version
        )
    }
}

/// The canonical charset is [`is_canonical_segment`]'s, shared with a schema name; only which
/// refusal a caller gets back is this domain's own.
fn canonical_segment(segment: &str) -> CoreResult<String> {
    if is_canonical_segment(segment) {
        Ok(segment.to_owned())
    } else {
        Err(CoreError::MalformedCapabilitySegment)
    }
}

/// What a device, adapter or artifact declares it can do.
///
/// The set holds only what was declared. There is no mode in which an undeclared capability is
/// treated as available, and no query that answers "probably": detected capabilities are not an
/// execution path, and a set that guessed would make one out of nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapabilitySet {
    declared: BTreeSet<CapabilityId>,
}

impl CapabilitySet {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares a capability. Returns whether it was not already there.
    pub fn declare(&mut self, capability: CapabilityId) -> bool {
        self.declared.insert(capability)
    }

    /// Whether this exact capability, at this exact version, was declared.
    #[must_use]
    pub fn contains(&self, capability: &CapabilityId) -> bool {
        self.declared.contains(capability)
    }

    /// The capability as a value a planner can branch on.
    ///
    /// When the same namespace and name are declared at another version, the refusal says so and
    /// carries both versions, so a planner can decide whether lowering to the declared one is
    /// legal instead of rediscovering the fact by scanning the set.
    pub fn require(&self, capability: &CapabilityId) -> Supported<()> {
        if self.contains(capability) {
            return Ok(());
        }
        let declared = self
            .declared
            .iter()
            .find(|candidate| {
                candidate.namespace == capability.namespace && candidate.name == capability.name
            })
            .map(CapabilityId::version);
        let reason = match declared {
            Some(declared) => UnsupportedReason::VersionMismatch {
                required: capability.version,
                declared,
            },
            None => UnsupportedReason::NotDeclared,
        };
        Err(Unsupported::new(
            UnsupportedSubject::Capability(capability.clone()),
            reason,
        ))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.declared.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.declared.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &CapabilityId> {
        self.declared.iter()
    }
}

impl FromIterator<CapabilityId> for CapabilitySet {
    fn from_iter<I: IntoIterator<Item = CapabilityId>>(capabilities: I) -> Self {
        Self {
            declared: capabilities.into_iter().collect(),
        }
    }
}
