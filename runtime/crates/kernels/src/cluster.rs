// =============================================================================
// File: cluster.rs
// Description: When one node may use an artifact another node compiled.
// Example: accept_shared(&mine, &theirs, &payload, &admitted)?
// =============================================================================

//! Chapter 13 allows sharing between nodes with an *identical* `CodegenArtifactDescriptor` or a
//! compatible `NpuArtifactManifest`, and requires the receiver to verify the checksum and the
//! manifest regardless. Both halves are here and the first is deliberately strict: identity is
//! whole-value equality of every one of the eleven fields, not equality of the cache key. A
//! receiver that concluded "identical" from a digest would accept whatever the sender put in the
//! bucket, which is the same defect as a registry lookup that skips the field comparison.

use crate::codegen::CodegenArtifactDescriptor;
use crate::error::{ArtifactRefusal, KernelRefusal, KernelResult};
use crate::store::payload_checksum;
use crate::trust::AdmittedArtifact;

/// Accepts an artifact a peer offered, or refuses.
///
/// Three things are checked in order and none is skippable: the descriptors are identical field by
/// field, the manifest hashes to what it claims, and the payload hashes to what the manifest says.
/// Sharing does not bypass the trust classes — the `admitted` argument is a [`AdmittedArtifact`],
/// which only `TrustStore::admit` produces, so a peer's artifact has already been through the same
/// policy a local one would be.
pub fn accept_shared(
    mine: &CodegenArtifactDescriptor,
    theirs: &CodegenArtifactDescriptor,
    payload: &[u8],
    admitted: &AdmittedArtifact,
) -> KernelResult<()> {
    if !mine.is_identical_to(theirs) {
        return Err(KernelRefusal::ClusterDescriptorMismatch);
    }
    admitted.manifest().verify_self_hash()?;
    let body = admitted.manifest().body();
    if payload.len() as u64 != body.artifact_byte_length {
        return Err(KernelRefusal::UnsupportedArtifact(Box::new(
            ArtifactRefusal::PayloadTruncated {
                declared: body.artifact_byte_length,
                found: payload.len() as u64,
            },
        )));
    }
    let checksum = payload_checksum(payload)?;
    let equal = checksum
        .try_equals(&body.artifact_content_hash)
        .map_err(KernelRefusal::Core)?;
    if equal {
        Ok(())
    } else {
        Err(KernelRefusal::UnsupportedArtifact(Box::new(
            ArtifactRefusal::PayloadChecksumMismatch,
        )))
    }
}
