// =============================================================================
// File: address.rs
// Description: A content address: a domain-separated hash that also remembers what it addresses.
// Example: let address: ContentAddress<Manifest> = ContentAddress::in_domain(hash)?;
// =============================================================================

//! Four crates had written this type by the time `TF-P02-030` counted them, and the four agreed
//! about what it is: thirty-two bytes in a named domain, plus a phantom parameter saying what the
//! bytes are the bytes *of*. They disagreed about nothing except which of them owned it.
//!
//! The phantom parameter is not decoration. An address of a manifest and an address of a licence
//! are both a `ContentHash` in a domain, they are used within a few lines of each other in the
//! trust path, and without the parameter the compiler would accept one where the other was meant.
//!
//! ## What is here and what is not
//!
//! [`ContentAddress::in_domain`] takes a hash and refuses one whose domain is not the type's. What
//! it does not do is *compute* the hash: this crate carries no digest algorithm on purpose, so a
//! caller builds the hash with its own canonical encoder and wraps it here. That keeps the encoding
//! where the fields are — a body's canonical form is a property of the body, not of the address.

use crate::error::{CoreError, CoreResult};
use crate::hash::{ContentHash, SchemaId};
use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

/// A kind of body that can be addressed by its content.
///
/// The domain is a property of the type rather than of the call site, so two different bodies
/// cannot be addressed in one domain by a caller that passed the wrong string.
pub trait AddressedBody {
    /// The hash domain bodies of this kind live in.
    const DOMAIN: &'static str;
    /// The schema version of that domain.
    const DOMAIN_VERSION: u32;

    /// The domain as a schema identity.
    fn domain() -> CoreResult<SchemaId> {
        SchemaId::new(Self::DOMAIN, Self::DOMAIN_VERSION)
    }
}

/// The address of one immutable body, typed by what it addresses.
pub struct ContentAddress<T> {
    hash: ContentHash,
    kind: PhantomData<fn() -> T>,
}

impl<T: AddressedBody> ContentAddress<T> {
    /// Takes an address, refusing a hash from another domain.
    ///
    /// A digest taken over a licence is not evidence about a provenance record even when it is
    /// thirty-two correct bytes, and the domain is what says which it is.
    pub fn in_domain(hash: ContentHash) -> CoreResult<Self> {
        let expected = T::domain()?;
        if hash.domain() != &expected {
            return Err(CoreError::HashDomainMismatch {
                expected,
                found: hash.domain().clone(),
            });
        }
        Ok(Self {
            hash,
            kind: PhantomData,
        })
    }

    /// Whether this address is the address of that hash.
    ///
    /// The comparison a lookup is followed by: a digest is a bucket, and what proves a body is the
    /// one that was asked for is recomputing it and comparing here.
    pub fn addresses(&self, hash: &ContentHash) -> CoreResult<bool> {
        self.hash.try_equals(hash)
    }
}

impl<T> ContentAddress<T> {
    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.hash
    }
}

// The impls are written out rather than derived: `derive` would put a bound on `T`, and `T` is
// never held.

impl<T> Clone for ContentAddress<T> {
    fn clone(&self) -> Self {
        Self {
            hash: self.hash.clone(),
            kind: PhantomData,
        }
    }
}

impl<T> fmt::Debug for ContentAddress<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "ContentAddress({})", self.hash)
    }
}

impl<T> fmt::Display for ContentAddress<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.hash)
    }
}

impl<T> PartialEq for ContentAddress<T> {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
    }
}

impl<T> Eq for ContentAddress<T> {}

impl<T> PartialOrd for ContentAddress<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for ContentAddress<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.hash.cmp(&other.hash)
    }
}

impl<T> Hash for ContentAddress<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash.hash(state);
    }
}
