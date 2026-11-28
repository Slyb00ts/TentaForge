// =============================================================================
// File: address.rs
// Description: How this crate's bodies describe themselves, so an address can be computed from one.
// Example: let address = ContentAddress::of(&descriptor)?;
// =============================================================================

//! The address type is `tenta-core-types`'. `TF-P02-030` gave it one definition after four crates
//! had each written the same phantom-typed content hash.
//!
//! What stays here is the half that cannot live there: `tenta-core-types` carries no digest
//! algorithm on purpose, so computing an address from a *body* belongs to a crate that has a
//! canonical encoder. [`ContentAddressed`] is that half — a body says how it is written, and
//! [`address_of`] turns that into an address in the body's own domain.

use crate::canonical::{CanonicalWriter, schema};
use crate::error::StepCommitResult;
use tenta_core_types::{AddressedBody, ContentAddress};

/// A body that can be addressed by its content.
///
/// It requires [`AddressedBody`], so a type that can be written canonically also says which domain
/// its addresses live in — the two halves cannot be given separately and then disagree.
pub trait ContentAddressed: AddressedBody {
    /// Writes the whole body, excluding any self-hash field.
    fn write_canonical(&self, writer: &mut CanonicalWriter);
}

/// The address of a body, computed from the body.
///
/// Taking the body rather than a hash is the point: an address a caller assembled would be a claim
/// about content nobody had to produce.
pub fn address_of<T: ContentAddressed>(body: &T) -> StepCommitResult<ContentAddress<T>> {
    let mut writer = CanonicalWriter::new();
    body.write_canonical(&mut writer);
    Ok(ContentAddress::in_domain(
        writer.hash(schema(T::DOMAIN, T::DOMAIN_VERSION)?)?,
    )?)
}

/// Whether an address is the address of that body.
///
/// The comparison a lookup is followed by: a digest is a bucket, and what proves the body is the
/// one that was asked for is recomputing it.
pub fn addresses<T: ContentAddressed>(
    address: &ContentAddress<T>,
    body: &T,
) -> StepCommitResult<bool> {
    Ok(&address_of(body)? == address)
}
