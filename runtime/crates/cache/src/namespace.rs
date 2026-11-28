// =============================================================================
// File: namespace.rs
// Description: Whose cache an entry is in, and the only way an entry crosses that line.
// Example: cache.lookup(asking, &namespace, &key)?
// =============================================================================

//! A prefix cache leaks by answering. If tenant B asks for a prefix and the answer comes back fast,
//! B has learned that somebody processed that prefix — and a prefix is usually the text of a prompt.
//! The refusal has to come **before** the lookup, or the refusal is itself the channel: a
//! "not authorised" that arrives quickly for a present entry and slowly for an absent one says the
//! same thing the hit would have said.
//!
//! So [`NamespacedCache::lookup`] resolves the namespace and the authorisation first, and only a
//! lookup that has already been admitted ever touches the map. Chapter 18 names two strategies and
//! both are here: sharing is limited to system prefixes on an allowlist, and the policy declares
//! whether responses in that namespace are time-aligned. The alignment is *declared* here and
//! enforced by `TF-P02-024`; [`Admission::alignment`] is the value it enforces, and it is on the
//! path rather than in a configuration file somebody has to remember to read.

use crate::class::CacheClass;
use crate::error::{CacheRefusal, CacheResult};
use crate::key::CacheKey;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::{ContentHash, TenantId};

/// One tenant's space of one class.
///
/// Both halves matter. Without the tenant an entry is everybody's; without the class a token prefix
/// and a compiled module share an eviction policy and a lifetime, which is how a driver update ends
/// up throwing away a request's state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheNamespace {
    tenant: TenantId,
    class: CacheClass,
}

impl CacheNamespace {
    #[must_use]
    pub const fn new(tenant: TenantId, class: CacheClass) -> Self {
        Self { tenant, class }
    }

    #[must_use]
    pub const fn tenant(self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn class(self) -> CacheClass {
        self.class
    }
}

impl fmt::Display for CacheNamespace {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "tenant {} / {}", self.tenant.get(), self.class)
    }
}

/// Whether responses out of a namespace are held to a common time.
///
/// Declared here, enforced by `TF-P02-024`. A value of [`Self::Aligned`] is a requirement on the
/// path that serves the answer, and this crate's job is to say when it applies rather than to wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ResponseAlignment {
    /// The answer goes out when it is ready.
    Immediate,
    /// The answer is held to the time an equivalent miss would have taken.
    Aligned,
}

impl fmt::Display for ResponseAlignment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Immediate => "immediate",
            Self::Aligned => "aligned",
        })
    }
}

/// What, if anything, crosses a tenant boundary.
///
/// Two variants and no third. There is no "allow all" and no "same organisation": the only shared
/// thing is a prefix somebody put on a list, and the list holds digests rather than descriptions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SharingPolicy {
    /// Nothing crosses. This is the default, and it is the default because a cache that shares by
    /// accident shares somebody's prompt.
    #[default]
    Disabled,
    /// The prefixes on the list cross, and nothing else does.
    SystemPrefixAllowlist {
        prefixes: BTreeSet<ContentHash>,
        alignment: ResponseAlignment,
    },
}

impl SharingPolicy {
    /// The wire code of a policy variant.
    #[must_use]
    pub const fn code(&self) -> u32 {
        match self {
            Self::Disabled => 0,
            Self::SystemPrefixAllowlist { .. } => 1,
        }
    }

    /// Whether a code names a variant of this build.
    ///
    /// Returns the name rather than a policy, because a policy needs its list and a code does not
    /// carry one. An unknown code is `None` and never a fallback to [`Self::Disabled`] — reading a
    /// configuration written by a build that knew more and quietly choosing the strictest option
    /// looks safe and is a silent change of behaviour.
    #[must_use]
    pub const fn name_of_code(code: u32) -> Option<&'static str> {
        match code {
            0 => Some("disabled"),
            1 => Some("system prefix allowlist"),
            _ => None,
        }
    }

    fn alignment(&self) -> ResponseAlignment {
        match self {
            Self::Disabled => ResponseAlignment::Immediate,
            Self::SystemPrefixAllowlist { alignment, .. } => *alignment,
        }
    }
}

/// Decides whether `asking` may read `holder`'s entry under `digest`, without looking for it.
///
/// The one authorisation rule of this crate, in one place. [`NamespacedCache::admit`] applies it to
/// a class namespace and [`crate::radix::RadixCache::lookup`] applies it to a prefix fingerprint;
/// neither writes the rule out again, because two copies of a sharing rule is how a cache ends up
/// sharing on one path and not the other.
///
/// Nothing here reads a map, and nothing it is called from may read one before it has answered.
pub fn authorize(
    policy: &SharingPolicy,
    asking: TenantId,
    holder: TenantId,
    digest: &ContentHash,
) -> CacheResult<ResponseAlignment> {
    if asking != holder {
        match policy {
            SharingPolicy::Disabled => {
                return Err(CacheRefusal::CrossTenantLookup { holder, asking });
            }
            SharingPolicy::SystemPrefixAllowlist { prefixes, .. } => {
                if !prefixes.contains(digest) {
                    return Err(CacheRefusal::PrefixNotOnAllowlist);
                }
            }
        }
    }
    Ok(policy.alignment())
}

/// A lookup that has been authorised and not yet performed.
///
/// It exists so the order cannot be written the other way round: there is no method on the cache
/// that reads an entry without one of these, and the only way to get one is
/// [`NamespacedCache::admit`], which does the namespace and authorisation checks.
///
/// It names the **key** as well as the namespace, and that is what makes an allowlist an allowlist.
/// Under [`SharingPolicy::SystemPrefixAllowlist`] a foreign tenant legitimately obtains an admission
/// for a listed prefix; if the admission carried only the namespace, that same admission would read
/// any entry of that class in the holder's space, listed or not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Admission {
    namespace: CacheNamespace,
    asking: TenantId,
    key: ContentHash,
    alignment: ResponseAlignment,
}

impl Admission {
    #[must_use]
    pub const fn namespace(&self) -> CacheNamespace {
        self.namespace
    }

    #[must_use]
    pub const fn asking(&self) -> TenantId {
        self.asking
    }

    /// The one key this admission was granted for.
    #[must_use]
    pub const fn key(&self) -> &ContentHash {
        &self.key
    }

    /// The time discipline the answer to this lookup is held to.
    #[must_use]
    pub const fn alignment(&self) -> ResponseAlignment {
        self.alignment
    }
}

/// A cache split by tenant and class, with one policy governing what crosses.
#[derive(Clone, Debug, Default)]
pub struct NamespacedCache<V> {
    policy: SharingPolicy,
    entries: BTreeMap<(u64, u32, ContentHash), V>,
}

impl<V> NamespacedCache<V> {
    #[must_use]
    pub fn new(policy: SharingPolicy) -> Self {
        Self {
            policy,
            entries: BTreeMap::new(),
        }
    }

    #[must_use]
    pub const fn policy(&self) -> &SharingPolicy {
        &self.policy
    }

    /// Decides whether `asking` may look in `namespace` for `key`, without looking.
    ///
    /// Nothing in here reads [`Self::entries`], and that is the property the whole module is for.
    pub fn admit(
        &self,
        asking: TenantId,
        namespace: CacheNamespace,
        key: &CacheKey,
    ) -> CacheResult<Admission> {
        if key.class() != namespace.class() {
            return Err(CacheRefusal::NamespaceClassMismatch {
                namespace: namespace.class(),
                key: key.class(),
            });
        }
        let alignment = authorize(&self.policy, asking, namespace.tenant(), key.digest())?;
        Ok(Admission {
            namespace,
            asking,
            key: key.digest().clone(),
            alignment,
        })
    }

    /// Inserts into a namespace the caller owns.
    ///
    /// Insertion is never shared: an allowlisted prefix is read across the boundary and written by
    /// the tenant whose namespace it is, so a tenant cannot plant an entry in another's space.
    pub fn insert(
        &mut self,
        owner: TenantId,
        namespace: CacheNamespace,
        key: &CacheKey,
        value: V,
    ) -> CacheResult<()> {
        if owner != namespace.tenant() {
            return Err(CacheRefusal::CrossTenantLookup {
                holder: namespace.tenant(),
                asking: owner,
            });
        }
        if key.class() != namespace.class() {
            return Err(CacheRefusal::NamespaceClassMismatch {
                namespace: namespace.class(),
                key: key.class(),
            });
        }
        self.entries.insert(Self::slot(namespace, key), value);
        Ok(())
    }

    /// Reads an entry, given an admission for it.
    ///
    /// The key is passed again and checked against the admission — class **and** digest — so an
    /// admission for one key cannot be spent on another. Both checks come before the map is
    /// touched, so a spent-on-another-key attempt cannot tell a present entry from an absent one.
    pub fn get(&self, admission: &Admission, key: &CacheKey) -> CacheResult<Option<&V>> {
        if key.class() != admission.namespace().class() {
            return Err(CacheRefusal::KeyOfAnotherClass {
                expected: admission.namespace().class(),
                observed: key.class(),
            });
        }
        // The class matched, so the two digests are in one domain and `try_equals` compares them
        // rather than refusing. It is used instead of `==` because a digest of another domain is a
        // caller error and never a quiet "not equal".
        let same = key
            .digest()
            .try_equals(admission.key())
            .map_err(CacheRefusal::from)?;
        if !same {
            return Err(CacheRefusal::AdmissionForAnotherKey);
        }
        Ok(self.entries.get(&Self::slot(admission.namespace(), key)))
    }

    /// The whole lookup: authorise, then read.
    pub fn lookup(
        &self,
        asking: TenantId,
        namespace: CacheNamespace,
        key: &CacheKey,
    ) -> CacheResult<Option<&V>> {
        let admission = self.admit(asking, namespace, key)?;
        self.get(&admission, key)
    }

    /// How many entries are held. For eviction accounting and for the tests.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn slot(namespace: CacheNamespace, key: &CacheKey) -> (u64, u32, ContentHash) {
        (
            namespace.tenant().get(),
            namespace.class().code(),
            key.digest().clone(),
        )
    }
}
