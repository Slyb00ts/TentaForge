// =============================================================================
// File: canonical.rs
// Description: The one domain helper. This crate adds no canonical encoder of its own.
// Example: let hash = writer.hash(domain("handoff-state-version-set", 1)?)?;
// =============================================================================

//! `duplicate-type-allowlist.md` records that this workspace already holds nine `CanonicalWriter`s
//! in two incompatible wire formats and that `TF-P02-030` owns the reconciliation. This crate adds
//! a tenth to neither side: every hash it takes goes through
//! [`tenta_request_runtime::canonical::CanonicalWriter`], which is the encoder the step commit,
//! the safe point and the resume descriptor are already hashed with — the objects a handoff has to
//! agree with byte for byte.
//!
//! What is here is the three lines `tenta-request-runtime` keeps `pub(crate)`: turning a name and a
//! version into a schema identity.

use crate::error::HandoffResult;
use tenta_core_types::SchemaId;

/// A schema domain for a digest this crate produces.
pub(crate) fn domain(name: &str, version: u32) -> HandoffResult<SchemaId> {
    Ok(SchemaId::new(name, version)?)
}
