// =============================================================================
// File: nano_mixer.rs
// Description: A BF16 Nano DFlash2 image bound to its draft files and target.
// Example: let draft = NanoMixer::new(release_digest);
// =============================================================================

//! The draft is the payload of the authenticated file, in producer order.
//! All 81 offsets in that payload are multiples of 256. The payload is
//! immutable, including the codebooks. Only the metadata varies with the
//! target that supplies the token embeddings and the vocabulary projection.

use crate::dflash::{ImageManifest, content_hash, image_manifest};
use crate::{
    ChunkDigest, DFlashArtifact, DFlashBinding, ExecutionArtifactRefusal, ExecutionArtifactResult,
    ExecutionManifest, NemoChonkMetadata, ProfileDescriptor,
};
use sha2::{Digest, Sha256};
use tenta_core_types::ContentHash;

const PROFILE: &str = "nemochonk-mixer-dflash2";
const MAGIC: &[u8; 8] = b"TFD2NMI1";
const GGUF_TAG: &[u8; 8] = b"TFD2NMG1";
const TENSOR: &str = "dflash.nemochonk.mixer.bf16";
/// SHA-256 of the concatenation of the SHA-256 leaves of the payload.
const LEAVES: [u8; 32] = [
    0x28, 0xed, 0x33, 0x06, 0x78, 0xbf, 0x70, 0x4b, 0xa9, 0xf7, 0xf7, 0xda, 0xf0, 0x3f, 0x7a, 0x9e,
    0x32, 0x70, 0x6a, 0x1b, 0x16, 0x2c, 0xb0, 0x83, 0x7d, 0xe7, 0x1d, 0x42, 0xbf, 0x47, 0xd4, 0x0b,
];

fn refused() -> ExecutionArtifactRefusal {
    ExecutionArtifactRefusal::Invalid {
        message: "Nano DFlash2 requires the pinned BF16 mixer image and its own Nano target"
            .to_owned(),
    }
}

/// The producer's BF16 draft. Its five readouts are specific to the target
/// release, whose content identity travels in the metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NanoMixer {
    target: [u8; 32],
    gguf: bool,
}

impl NanoMixer {
    /// Shared name of the two target bindings.
    pub const NAME: &'static str = PROFILE;
    /// Bytes in the BF16 payload.
    pub const BYTES: u64 = 1_119_676_928;
    /// SHA-256 of config.json followed by the complete model.safetensors.
    pub const SOURCE: [u8; 32] = [
        0xa5, 0x63, 0x31, 0x7b, 0xf8, 0x25, 0xc2, 0x4d, 0xe3, 0x79, 0x8d, 0x24, 0xca, 0x28, 0x5d,
        0x0d, 0x48, 0xd9, 0x1f, 0x3a, 0xb4, 0x04, 0x12, 0xfc, 0xdc, 0xd5, 0x42, 0xd4, 0x5a, 0x7b,
        0xc6, 0x70,
    ];
    /// Transform carrying the producer's payload verbatim.
    pub const TRANSFORMATION: &'static str = "safetensors-nemochonk-mixer-bf16/1";
    /// Registry destination for unmodified BF16 words.
    pub const ENCODING: u32 = tenta_core_types::encoding_code::BF16_RESIDENT;

    /// Bind this image to the content identity of an admitted release.
    #[must_use]
    pub const fn new(target: [u8; 32]) -> Self {
        Self {
            target,
            gguf: false,
        }
    }

    /// The one-file GGUF binding has a different tag and profile version,
    /// even if supplied with the same digest as the safetensors binding.
    #[must_use]
    pub const fn for_gguf(target: [u8; 32]) -> Self {
        Self { target, gguf: true }
    }

    const fn version(self) -> u32 {
        if self.gguf { 2 } else { 1 }
    }

    /// The rule for the stored tensors and the five conditioned features.
    ///
    /// # Errors
    /// A registry name fails schema validation.
    pub fn profile(version: u32) -> ExecutionArtifactResult<ProfileDescriptor> {
        let target = match version {
            1 => "TFD2NMI1, release digest, BF16 payload, ",
            2 => "TFD2NMG1, single GGUF digest, Q8_0 vocabulary, BF16 payload, ",
            _ => return Err(refused()),
        };
        const RULE: &[u8] = concat!(
            "mixer inputs 5/21/39/57 and terminal 72, ",
            "causal 2048, selector 32, source "
        )
        .as_bytes();
        let body = [target.as_bytes(), RULE, &Self::SOURCE].concat();
        Ok(ProfileDescriptor {
            name: PROFILE.to_owned(),
            version,
            body_hash: content_hash("tentaforge-dflash-profile", 1, &body)?,
            schema_ref: content_hash("tentaforge-profile-schema", 1, PROFILE.as_bytes())?,
        })
    }

    /// Length of the metadata span behind the original weights.
    pub const METADATA_BYTES: usize = MAGIC.len() + 32;
    /// The constants span follows the payload at a 256-byte boundary.
    pub const ARENA_BYTES: u64 = Self::BYTES.next_multiple_of(256) + Self::METADATA_BYTES as u64;

    /// Exact metadata used in both snapshot and manifest.
    #[must_use]
    pub fn encode(self) -> [u8; Self::METADATA_BYTES] {
        let mut encoded = [0; Self::METADATA_BYTES];
        let (tag, identity) = encoded.split_at_mut(MAGIC.len());
        tag.copy_from_slice(if self.gguf { GGUF_TAG } else { MAGIC });
        identity.copy_from_slice(&self.target);
        encoded
    }

    /// Check the target before lending any arena to the engine.
    ///
    /// # Errors
    /// A different source domain, a split GGUF or a mismatched target.
    pub fn check_target(self, target: &NemoChonkMetadata) -> ExecutionArtifactResult<()> {
        let domain = match target {
            NemoChonkMetadata::Gguf(members) => self.gguf && members.len() == 1,
            NemoChonkMetadata::Release(_) => !self.gguf,
        };
        if !domain || target.identity()?.identity.digest() != &self.target {
            return Err(refused());
        }
        Ok(())
    }

    fn snapshot(self) -> ExecutionArtifactResult<ContentHash> {
        let identity = [
            Self::SOURCE.as_slice(),
            Self::TRANSFORMATION.as_bytes(),
            &self.encode(),
        ]
        .concat();
        content_hash("tentaforge-model-snapshot", 1, &identity)
    }

    fn binding() -> ExecutionArtifactResult<DFlashBinding> {
        Ok(DFlashBinding {
            id: "draft-v1".to_owned(),
            version: 1,
            hash: content_hash("tentaforge-binding-schema", 1, b"draft-v1")?,
        })
    }

    fn check_leaves(leaves: &[ChunkDigest]) -> ExecutionArtifactResult<()> {
        if leaves.len() != crate::chunk_count(Self::BYTES)?
            || <[u8; 32]>::from(Sha256::digest(leaves.as_flattened())) != LEAVES
        {
            return Err(refused());
        }
        Ok(())
    }

    /// Require one image, pinned leaf digests, one fixed-size metadata
    /// section, and no other work or allocation before the upload.
    ///
    /// # Errors
    /// The source or the manifest does not describe this profile.
    pub fn admit(
        source: &ContentHash,
        manifest: &ExecutionManifest,
    ) -> ExecutionArtifactResult<()> {
        let schema = tenta_core_types::SchemaId::of_source("tentaforge-model-source")
            .map_err(|_| refused())?;
        let [tensor] = manifest.tensors.as_slice() else {
            return Err(refused());
        };
        let [section] = manifest.sections.as_slice() else {
            return Err(refused());
        };
        let domain = |name| tenta_core_types::SchemaId::of_source(name).map_err(|_| refused());
        if source.domain() != &schema
            || source.digest() != &Self::SOURCE
            || section.hash.domain() != &domain("tentaforge-model-section")?
            || manifest.model_snapshot_hash.domain() != &domain("tentaforge-model-snapshot")?
        {
            return Err(refused());
        }
        Self::check_leaves(&tensor.chunks)?;
        // Compare every descriptor before allocating an arena. The only two
        // values that depend on the target are supplied as commitments now
        // and recomputed from the actual metadata during seal.
        let mut expected = Self::manifest(
            manifest.profile.version,
            Self::BYTES,
            tensor.chunks.clone(),
            manifest.model_snapshot_hash.clone(),
            &Self::binding()?,
            &[0; 40],
        )?;
        let [metadata] = expected.sections.as_mut_slice() else {
            return Err(refused());
        };
        metadata.hash.clone_from(&section.hash);
        if &expected.with_derived_hashes()? != manifest {
            return Err(refused());
        }
        Ok(())
    }

    fn manifest(
        version: u32,
        length: u64,
        leaves: Vec<ChunkDigest>,
        snapshot_hash: ContentHash,
        binding: &DFlashBinding,
        metadata: &[u8],
    ) -> ExecutionArtifactResult<ExecutionManifest> {
        image_manifest(&ImageManifest {
            profile: Self::profile(version)?,
            metadata,
            image_length: length,
            leaves,
            snapshot_hash,
            binding,
            tensor_name: TENSOR,
            encoding: Self::ENCODING,
            provenance: "dflash",
        })
    }

    /// The manifest for a single BF16 image and its bound metadata.
    ///
    /// # Errors
    /// A mismatched source, image, target snapshot or binding.
    pub fn artifact(
        self,
        length: u64,
        leaves: Vec<ChunkDigest>,
        snapshot_hash: ContentHash,
        binding: &DFlashBinding,
    ) -> ExecutionArtifactResult<DFlashArtifact> {
        let expected = Self::binding()?;
        if length != Self::BYTES
            || snapshot_hash != self.snapshot()?
            || expected.id != binding.id
            || expected.version != binding.version
            || expected.hash != binding.hash
        {
            return Err(refused());
        }
        Self::check_leaves(&leaves)?;
        let metadata = self.encode().to_vec();
        let manifest = Self::manifest(
            self.version(),
            length,
            leaves,
            snapshot_hash,
            binding,
            &metadata,
        )?;
        Ok(DFlashArtifact { manifest, metadata })
    }

    /// Reconstruct the entire manifest with the target the uploaded metadata
    /// names. Attachment additionally checks the actual target identity.
    ///
    /// # Errors
    /// Altered metadata, source, leaves, snapshot, region, section or binding.
    pub fn seal(
        source: &ContentHash,
        metadata: &[u8],
        manifest: &ExecutionManifest,
    ) -> ExecutionArtifactResult<Self> {
        Self::admit(source, manifest)?;
        let [tensor] = manifest.tensors.as_slice() else {
            return Err(refused());
        };
        let shape = if let Some(target) = metadata.strip_prefix(MAGIC) {
            Self::new(target.try_into().map_err(|_| refused())?)
        } else if let Some(target) = metadata.strip_prefix(GGUF_TAG) {
            Self::for_gguf(target.try_into().map_err(|_| refused())?)
        } else {
            return Err(refused());
        };
        let expected = shape.artifact(
            Self::BYTES,
            tensor.chunks.clone(),
            shape.snapshot()?,
            &Self::binding()?,
        )?;
        if &expected.manifest != manifest {
            return Err(refused());
        }
        Ok(shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Another release must not share a snapshot, even for the same draft payload.
    #[test]
    fn the_mixer_snapshot_is_for_its_target_alone() {
        let a = NanoMixer::new([1; 32]);
        let b = NanoMixer::new([2; 32]);
        assert_ne!(a.snapshot().unwrap(), b.snapshot().unwrap());
        let gguf = NanoMixer::for_gguf([1; 32]);
        assert_ne!(gguf.snapshot().unwrap(), a.snapshot().unwrap());
        assert_ne!(
            NanoMixer::profile(1).unwrap().body_hash,
            NanoMixer::profile(2).unwrap().body_hash
        );
        assert!(NanoMixer::profile(3).is_err());
        let single = NemoChonkMetadata::Gguf(vec![(100, [1; 32])]);
        gguf.check_target(&single).unwrap();
        assert!(a.check_target(&single).is_err());
        assert!(NanoMixer::for_gguf([2; 32]).check_target(&single).is_err());
        for members in [
            vec![],
            vec![(0, [1; 32])],
            vec![(100, [1; 32]), (21, [2; 32])],
        ] {
            assert!(
                gguf.check_target(&NemoChonkMetadata::Gguf(members))
                    .is_err()
            );
        }
        assert_eq!(a.encode().strip_prefix(MAGIC).unwrap(), [1; 32]);
        let leaves = vec![[0; 32]; crate::chunk_count(NanoMixer::BYTES).unwrap()];
        assert!(NanoMixer::check_leaves(&leaves).is_err());
        assert!(NanoMixer::check_leaves(&[]).is_err());
        assert!(
            a.artifact(
                NanoMixer::BYTES,
                leaves,
                b.snapshot().unwrap(),
                &NanoMixer::binding().unwrap()
            )
            .is_err()
        );
    }
}
