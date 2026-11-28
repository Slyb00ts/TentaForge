// =============================================================================
// File: error.rs
// Description: Every refusal of the cache runtime above the capacity descriptor.
// Example: cache.lookup(asking, &namespace, &key)? // Err(CacheRefusal::CrossTenantLookup { .. })
// =============================================================================

use crate::capacity::CapacityRefusal;
use crate::class::{CacheClass, KeyDependency};
use std::error::Error;
use std::fmt;
use tenta_core_types::{CoreError, TenantId};

/// Every refusal this crate can produce.
///
/// The capacity refusals are carried rather than repeated: [`CapacityRefusal`] is the one the
/// execution path formats, and it lives in a module with no dependencies so it can.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CacheRefusal {
    Core(CoreError),
    Capacity(CapacityRefusal),
    State(Box<tenta_state::StateRefusal>),

    /// A key missing a dependency its class declares.
    MissingKeyDependency {
        class: CacheClass,
        dependency: KeyDependency,
    },
    /// A key carrying a dependency its class does not declare.
    ///
    /// Extra dependencies are not harmless: they invalidate entries that did not need invalidating,
    /// and a sampling parameter in a key/value key throws the whole cache away on a temperature
    /// change.
    ForeignKeyDependency {
        class: CacheClass,
        dependency: KeyDependency,
    },
    /// A dependency supplied twice.
    DuplicateKeyDependency {
        dependency: KeyDependency,
    },
    /// A key of one class offered where another class's key belongs.
    ///
    /// Produced by [`crate::namespace::NamespacedCache::get`], which is the one read that already
    /// holds an admission: the admission names a namespace of one class and the key handed in is of
    /// another, so the admission is being spent on something it was never granted for.
    KeyOfAnotherClass {
        expected: CacheClass,
        observed: CacheClass,
    },
    /// An admission granted for one key, spent on another.
    ///
    /// This is the cross-tenant read the allowlist would otherwise not close: an admission obtained
    /// for an allowlisted system prefix names that prefix, and offering a different key of the same
    /// class with it is an attempt to read an entry nobody put on the list.
    AdmissionForAnotherKey,

    /// A lookup in another tenant's namespace with no policy admitting it.
    ///
    /// Raised before the entry is looked for, so the answer does not depend on whether the entry
    /// exists — otherwise the refusal is itself the side channel the policy exists to close.
    CrossTenantLookup {
        holder: TenantId,
        asking: TenantId,
    },
    /// A shared lookup for a prefix that is not on the system allowlist.
    PrefixNotOnAllowlist,
    /// A namespace whose class does not match the key's.
    NamespaceClassMismatch {
        namespace: CacheClass,
        key: CacheClass,
    },

    /// An entry whose checksum does not match its body.
    EntryChecksumMismatch,
    /// An entry written under a schema version this build does not read.
    EntrySchemaMismatch {
        expected: u32,
        observed: u32,
    },
    /// An entry that stops before it ends.
    EntryTruncated {
        needed: usize,
        present: usize,
    },
    /// An entry naming a class this build does not know.
    UnknownEntryClass {
        code: u32,
    },
    /// An entry something still holds.
    EntryStillHeld {
        held: crate::radix::EntryHold,
        count: usize,
    },

    /// A node nobody created.
    UnknownNode {
        node: u64,
    },
    /// A fork of a version nobody published, or of a node whose version moved on.
    ForkOfUncommittedVersion,
    /// A node extended past the prefix a fork froze.
    FrozenPrefixWrite {
        at: u64,
    },
    /// A node whose content moved since the caller observed it.
    ///
    /// The third arm of the invariant: an entry is protected by an active generation as well as by
    /// a refcount and a lease. A holder that observed generation three and comes back to remove or
    /// replace the node at generation four loses the compare, because the thing it observed is not
    /// the thing that is there.
    EntryGenerationMoved {
        observed: u64,
        active: u64,
    },
    /// A gather naming more blocks than the cache has.
    MaterializationBlocksOutsideCache {
        blocks: usize,
        available: usize,
    },
    /// A gather whose elements have no bytes.
    ///
    /// Its own refusal rather than the one above: a caller told that its block count is outside the
    /// cache when the block count was legal and the element size was zero handles the wrong case,
    /// and the message it reads describes a gather that would have been accepted.
    MaterializationElementOfNoBytes {
        blocks: usize,
    },
    /// A materialisation whose resident cost does not fit the budget. This is what invalidates a
    /// placement: the answer is another placement, not a copy that does not fit.
    MaterializationExceedsBudget {
        needed: u64,
        available: u64,
    },
}

/// The result every fallible entry point of this crate returns.
pub type CacheResult<T> = Result<T, CacheRefusal>;

impl From<CoreError> for CacheRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<CapacityRefusal> for CacheRefusal {
    fn from(error: CapacityRefusal) -> Self {
        Self::Capacity(error)
    }
}

impl From<tenta_state::StateRefusal> for CacheRefusal {
    fn from(error: tenta_state::StateRefusal) -> Self {
        Self::State(Box::new(error))
    }
}

impl fmt::Display for CacheRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::Capacity(error) => write!(formatter, "{error}"),
            Self::State(error) => write!(formatter, "{error}"),
            Self::MissingKeyDependency { class, dependency } => write!(
                formatter,
                "the {class} key needs {dependency} and it was not supplied"
            ),
            Self::ForeignKeyDependency { class, dependency } => write!(
                formatter,
                "the {class} key does not depend on {dependency}, and adding it would invalidate \
                 entries that did not need it"
            ),
            Self::DuplicateKeyDependency { dependency } => {
                write!(formatter, "{dependency} was supplied twice")
            }
            Self::KeyOfAnotherClass { expected, observed } => {
                write!(
                    formatter,
                    "this is a {observed} key and a {expected} one belongs here"
                )
            }
            Self::AdmissionForAnotherKey => formatter.write_str(
                "this admission was granted for another key and cannot be spent on this one",
            ),
            Self::CrossTenantLookup { holder, asking } => write!(
                formatter,
                "tenant {} may not look in tenant {}'s namespace",
                asking.get(),
                holder.get()
            ),
            Self::PrefixNotOnAllowlist => {
                formatter.write_str("the prefix is not on the shared system allowlist")
            }
            Self::NamespaceClassMismatch { namespace, key } => write!(
                formatter,
                "a {key} key does not belong in a {namespace} namespace"
            ),
            Self::EntryChecksumMismatch => {
                formatter.write_str("the entry's checksum does not match its body")
            }
            Self::EntrySchemaMismatch { expected, observed } => write!(
                formatter,
                "the entry is schema version {observed} and this build reads {expected}"
            ),
            Self::EntryTruncated { needed, present } => write!(
                formatter,
                "the entry needs {needed} bytes and {present} are there"
            ),
            Self::UnknownEntryClass { code } => {
                write!(
                    formatter,
                    "{code} does not name a cache class of this build"
                )
            }
            Self::EntryStillHeld { held, count } => {
                write!(formatter, "{count} {held} still hold this entry")
            }
            Self::UnknownNode { node } => write!(formatter, "node {node} was never created"),
            Self::ForkOfUncommittedVersion => {
                formatter.write_str("a fork needs the version the node was published at")
            }
            Self::FrozenPrefixWrite { at } => {
                write!(formatter, "position {at} is inside a frozen prefix")
            }
            Self::EntryGenerationMoved { observed, active } => write!(
                formatter,
                "the entry was observed at generation {observed} and is at generation {active}"
            ),
            Self::MaterializationBlocksOutsideCache { blocks, available } => write!(
                formatter,
                "a gather of {blocks} blocks over a cache of {available}"
            ),
            Self::MaterializationElementOfNoBytes { blocks } => write!(
                formatter,
                "a gather of {blocks} blocks whose elements are zero bytes"
            ),
            Self::MaterializationExceedsBudget { needed, available } => write!(
                formatter,
                "the materialisation needs {needed} bytes at once and the budget is {available}"
            ),
        }
    }
}

impl Error for CacheRefusal {}
