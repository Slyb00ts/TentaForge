// =============================================================================
// File: address.rs
// Description: The bodies this crate addresses by content, and the domains they live in.
// Example: let address = record.content_address()?;  // ContentAddress<AttemptStartRecord>
// =============================================================================

//! The address type is `tenta-core-types`'. Four crates had written the same phantom-typed content
//! hash — an address of a start record and an address of an operation body are both thirty-two
//! bytes in a named domain, used within a few lines of each other in the recovery path — and
//! `TF-P02-030` gave it one definition.
//!
//! What stays here is which of this crate's bodies are addressed, and in which domain.

use crate::recovery::AttemptStartRecord;
use tenta_core_types::AddressedBody;

impl AddressedBody for AttemptStartRecord {
    const DOMAIN: &'static str = "executor-attempt-start-record";
    const DOMAIN_VERSION: u32 = 1;
}
