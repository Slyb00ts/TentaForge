// =============================================================================
// File: canonical.rs
// Description: The domain names this crate hashes under, and the one encoder it hashes with —
//              which is somebody else's, on purpose.
// Example: let mut writer = CanonicalWriter::new(); writer.u64(4); writer.hash(schema("x", 1)?)
// =============================================================================

use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use tenta_core_types::SchemaId;

/// The schema of a communicator's membership hash.
pub const MEMBERSHIP_SCHEMA: (&str, u32) = ("collective-membership", 1);
/// The schema of a topology hash.
pub const TOPOLOGY_SCHEMA: (&str, u32) = ("collective-topology", 1);
/// The schema of a reduction schedule's content hash.
pub const SCHEDULE_SCHEMA: (&str, u32) = ("collective-reduction-schedule", 1);
/// The schema of a routing spec's hash.
pub const ROUTING_SCHEMA: (&str, u32) = ("collective-moe-routing", 1);
/// The schema of the schema hash this crate mints for the semantics it registers.
///
/// Added 2026-08-25. Every router score, normalization and expert activation this build publishes
/// used to carry `ContentHash::new(ROUTING_SCHEMA, [0_u8; 32])` — **one zero digest shared by all
/// four**, under the routing schema even for the `moe-expert` namespace — while all three resolvers
/// keyed on namespace, name and version and never looked at the hash. A revised gated-SiLU carrying
/// its true schema hash therefore resolved to this build's expression.
pub const SEMANTIC_SCHEMA: (&str, u32) = ("collective-registered-semantic", 1);

/// Builds a schema identity for a name this crate writes down itself.
///
/// The names above are literals and always canonical, so the refusal never fires. It is still
/// propagated rather than unwrapped: a crate that unwraps "because it cannot happen" is one edit
/// away from a panic.
pub fn schema(name: &str, version: u32) -> CollectiveResult<SchemaId> {
    SchemaId::new(name, version)
        .map_err(|_| CollectiveError::new(CollectiveErrorKind::CanonicalDomain))
}

/// Builds a schema identity from one of the pairs above.
pub fn domain(pair: (&str, u32)) -> CollectiveResult<SchemaId> {
    schema(pair.0, pair.1)
}
