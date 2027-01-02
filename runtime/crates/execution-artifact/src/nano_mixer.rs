// =============================================================================
// File: nano_mixer.rs
// Description: A Nano DFlash2 image bound to its draft files and target.
// Example: let draft = NanoMixer::new(release_digest);
// =============================================================================

//! The BF16 image keeps the authenticated file's order. An explicit
//! GGUF binding stores its 47 draft projections in affine steps. Each
//! profile pins the complete image, including the original codebooks,
//! and binds the exact target supplying the vocabulary projection.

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
const AFFINE_TAG: &[u8; 8] = b"TFD2NMA1";
const AFFINE_LEAVES: [u8; 32] = [
    0x63, 0x68, 0x0e, 0x25, 0xf6, 0xfa, 0xd6, 0x73, 0x2b, 0xcb, 0xa7, 0xa8, 0xfb, 0x9d, 0xee, 0x5d,
    0xa4, 0x41, 0xbe, 0xe1, 0xb9, 0x7e, 0x32, 0xe5, 0x7d, 0xe9, 0xc5, 0x19, 0xac, 0xf5, 0x33, 0x82,
];
const TENSOR: &str = "dflash.nemochonk.mixer.bf16";
/// SHA-256 of the concatenation of the SHA-256 leaves of the payload.
const LEAVES: [u8; 32] = [
    0x28, 0xed, 0x33, 0x06, 0x78, 0xbf, 0x70, 0x4b, 0xa9, 0xf7, 0xf7, 0xda, 0xf0, 0x3f, 0x7a, 0x9e,
    0x32, 0x70, 0x6a, 0x1b, 0x16, 0x2c, 0xb0, 0x83, 0x7d, 0xe7, 0x1d, 0x42, 0xbf, 0x47, 0xd4, 0x0b,
];

fn refused() -> ExecutionArtifactRefusal {
    ExecutionArtifactRefusal::Invalid {
        message: "Nano DFlash2 requires a pinned mixer image and its own Nano target".to_owned(),
    }
}

/// The authenticated producer draft. Its five readouts are specific to the target
/// release, whose content identity travels in the metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NanoMixer {
    target: [u8; 32],
    version: u32,
}

impl NanoMixer {
    /// Shared name of the target and weight bindings.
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

    /// One target binding for the group's explicit four-bit projection image.
    pub const AFFINE_VERSION: u32 = 3;
    /// The two selector codebooks, gains and short convolutions stay BF16.
    pub const AFFINE_BYTES: u64 = 534_669_824;
    /// Bytes in the affine image's arena, including its target binding.
    pub const AFFINE_ARENA_BYTES: u64 =
        Self::AFFINE_BYTES.next_multiple_of(256) + Self::METADATA_BYTES as u64;
    /// ADR-0016 affine resident steps, 4 bits, groups of 64.
    pub const AFFINE_ENCODING: u32 = tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT;
    /// Original draft, canonical BF16-rounded affine coefficients, resident layout.
    pub const AFFINE_TRANSFORMATION: &'static str = "safetensors-nemochonk-mixer-af4g64/1";

    /// The exact 47 projections in file order as (BF16 byte offset, width, rows).
    /// Their 128-column steps use the 80-byte layout of ADR-0016.
    pub const PROJECTIONS: [(usize, usize, usize); 47] = {
        let mut out = [(0, 0, 0); 47];
        out[0] = (0, 3072, 256);
        out[1] = (270_008_320, 15_360, 3072);
        let mut at = 364_386_304;
        let mut layers = out.split_at_mut(2).1;
        while let Some((layer, rest)) = layers.split_first_chunk_mut::<9>() {
            *layer = [
                (at + 24_576, 3072, 768),
                (at + 4_749_312, 6144, 3072),
                (at + 42_498_048, 3072, 6144),
                (at + 80_246_784, 3072, 6144),
                (at + 118_020_096, 3072, 768),
                (at + 122_745_088, 3072, 256),
                (at + 124_317_952, 2048, 3072),
                (at + 136_901_120, 3072, 2048),
                (at + 149_484_032, 3072, 256),
            ];
            layers = rest;
            at += 151_056_896;
        }
        out
    };

    /// Bind the independently sealed affine projection image to a single named GGUF.
    #[must_use]
    pub const fn for_affine_gguf(target: [u8; 32]) -> Self {
        Self {
            target,
            version: Self::AFFINE_VERSION,
        }
    }

    /// Whether this exact sealed profile uses the affine projections.
    #[must_use]
    pub const fn affine(self) -> bool {
        self.version == Self::AFFINE_VERSION
    }

    /// Size of the selected immutable payload.
    #[must_use]
    pub const fn image_bytes(self) -> u64 {
        if self.affine() {
            Self::AFFINE_BYTES
        } else {
            Self::BYTES
        }
    }

    /// The same transformation name must enter the configuration and the snapshot.
    #[must_use]
    pub const fn transformation(self) -> &'static str {
        if self.affine() {
            Self::AFFINE_TRANSFORMATION
        } else {
            Self::TRANSFORMATION
        }
    }

    /// Bind this image to the content identity of an admitted release.
    #[must_use]
    pub const fn new(target: [u8; 32]) -> Self {
        Self { target, version: 1 }
    }

    /// The one-file GGUF binding has a different tag and profile version,
    /// even if supplied with the same digest as the safetensors binding.
    #[must_use]
    pub const fn for_gguf(target: [u8; 32]) -> Self {
        Self { target, version: 2 }
    }

    /// The rule for the stored tensors and the five conditioned features.
    ///
    /// # Errors
    /// A registry name fails schema validation.
    pub fn profile(version: u32) -> ExecutionArtifactResult<ProfileDescriptor> {
        let target = match version {
            1 => "TFD2NMI1, release digest, BF16 payload, ",
            2 => "TFD2NMG1, single GGUF digest, Q8_0 vocabulary, BF16 payload, ",
            Self::AFFINE_VERSION => {
                "TFD2NMA1, single GGUF digest, Q8_0 vocabulary, 47 AF4G64 projections, BF16 scales, biases, codebooks and gains, "
            }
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
        tag.copy_from_slice(match self.version {
            1 => MAGIC,
            2 => GGUF_TAG,
            _ => AFFINE_TAG,
        });
        identity.copy_from_slice(&self.target);
        encoded
    }

    /// Check the target before lending any arena to the engine.
    ///
    /// # Errors
    /// A different source domain, a split GGUF or a mismatched target.
    pub fn check_target(self, target: &NemoChonkMetadata) -> ExecutionArtifactResult<()> {
        let domain = match target {
            NemoChonkMetadata::Gguf(members) => self.version != 1 && members.len() == 1,
            NemoChonkMetadata::Release(_) => self.version == 1,
        };
        if !domain || target.identity()?.identity.digest() != &self.target {
            return Err(refused());
        }
        Ok(())
    }

    fn snapshot(self) -> ExecutionArtifactResult<ContentHash> {
        let identity = [
            Self::SOURCE.as_slice(),
            self.transformation().as_bytes(),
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

    fn check_leaves(version: u32, leaves: &[ChunkDigest]) -> ExecutionArtifactResult<u64> {
        let (bytes, hash) = match version {
            1 | 2 => (Self::BYTES, LEAVES),
            Self::AFFINE_VERSION => (Self::AFFINE_BYTES, AFFINE_LEAVES),
            _ => return Err(refused()),
        };
        if leaves.len() != crate::chunk_count(bytes)?
            || <[u8; 32]>::from(Sha256::digest(leaves.as_flattened())) != hash
        {
            return Err(refused());
        }
        Ok(bytes)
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
        let length = Self::check_leaves(manifest.profile.version, &tensor.chunks)?;
        // Compare every descriptor before allocating an arena. The only two
        // values that depend on the target are supplied as commitments now
        // and recomputed from the actual metadata during seal.
        let mut expected = Self::manifest(
            manifest.profile.version,
            length,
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
            tensor_name: if version == Self::AFFINE_VERSION {
                "dflash.nemochonk.mixer.af4g64"
            } else {
                TENSOR
            },
            encoding: if version == Self::AFFINE_VERSION {
                Self::AFFINE_ENCODING
            } else {
                Self::ENCODING
            },
            provenance: "dflash",
        })
    }

    /// The manifest for a single selected image and its bound metadata.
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
        if length != self.image_bytes()
            || snapshot_hash != self.snapshot()?
            || expected.id != binding.id
            || expected.version != binding.version
            || expected.hash != binding.hash
        {
            return Err(refused());
        }
        Self::check_leaves(self.version, &leaves)?;
        let metadata = self.encode().to_vec();
        let manifest = Self::manifest(
            self.version,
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
        } else if let Some(target) = metadata.strip_prefix(AFFINE_TAG) {
            Self::for_affine_gguf(target.try_into().map_err(|_| refused())?)
        } else {
            return Err(refused());
        };
        let expected = shape.artifact(
            shape.image_bytes(),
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
        let compact = NanoMixer::for_affine_gguf([1; 32]);
        assert_ne!(compact.snapshot().unwrap(), gguf.snapshot().unwrap());
        assert_ne!(
            NanoMixer::profile(2).unwrap().body_hash,
            NanoMixer::profile(3).unwrap().body_hash
        );
        assert!(NanoMixer::profile(4).is_err());
        assert_eq!(compact.encode().strip_prefix(AFFINE_TAG).unwrap(), [1; 32]);
        assert!(compact.affine());
        assert!(!gguf.affine());
        let single = NemoChonkMetadata::Gguf(vec![(100, [1; 32])]);
        gguf.check_target(&single).unwrap();
        compact.check_target(&single).unwrap();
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
        assert!(NanoMixer::check_leaves(1, &leaves).is_err());
        assert!(NanoMixer::check_leaves(2, &[]).is_err());
        let other = vec![[0; 32]; crate::chunk_count(compact.image_bytes()).unwrap()];
        assert!(NanoMixer::check_leaves(3, &other).is_err());
        let mut next = 0;
        let mut elements = 0;
        for (src, width, rows) in NanoMixer::PROJECTIONS {
            assert!(src >= next && src.is_multiple_of(256));
            assert!(width.is_multiple_of(128) && rows.is_multiple_of(128));
            assert!((src - elements * 11 / 8).is_multiple_of(256));
            elements += width * rows;
            next = src + width * rows * 2;
        }
        assert_eq!(elements, 425_459_712);
        assert_eq!(next + 6144, NanoMixer::BYTES as usize);
        assert_eq!(
            NanoMixer::BYTES as usize - elements * 11 / 8,
            compact.image_bytes() as usize
        );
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
