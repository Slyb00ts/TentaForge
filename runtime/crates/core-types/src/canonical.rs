// =============================================================================
// File: canonical.rs
// Description: The one canonical-segment rule the crate's named domains are spelled under.
// Example: if !is_canonical_segment(name) { return Err(CoreError::MalformedSchemaName); }
// =============================================================================

//! A schema name and a capability segment are the same rule wearing two refusals. Both name a
//! domain that a producer somewhere else has to reproduce byte for byte, so both are closed to a
//! second spelling of one name — and until `TF-P02-002` was re-audited, both were written out
//! separately, one in `hash.rs` and one in `capability.rs`. A charset that had to be widened would
//! have been widened in one of them.
//!
//! The predicate lives here and the refusal stays with the caller: `hash.rs` still answers
//! [`crate::CoreError::MalformedSchemaName`] and `capability.rs` still answers
//! [`crate::CoreError::MalformedCapabilitySegment`], because which domain was misspelled is what a
//! caller acts on.

/// Whether the text is a canonical segment: non-empty, and lowercase ASCII, digits and `-` only.
///
/// Uppercase is refused rather than folded. Folding would make two spellings one value at the
/// point of construction and leave every producer that already hashed the other spelling holding
/// bytes nothing can reproduce.
pub(crate) fn is_canonical_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}
