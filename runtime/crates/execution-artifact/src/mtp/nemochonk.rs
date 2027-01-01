// =============================================================================
// File: mtp/nemochonk.rs
// Description: NemoChonk Nano's own prediction head (block 40 in the release or a sidecar) as a drafter's image: its tensors, their
//              places by the types a file stores them in, the metadata that names those types, and its manifest.
// Example: let head = NanoMtpHead::of(types)?; let experts = head.tensor("ffn_up_exps.weight");
// =============================================================================

//! **The head is one more block of the target**: sparse attention with its index and a routed feed-forward, as blocks 3 to
//! 36 of the target have them, over one residual of 3,072 instead of three streams. Before it lie two norms and a
//! projection of `[embedding | hidden]`, behind it a norm. It drafts through the target's own embedding and output head,
//! so the two copies its file carries are not in the image.
//!
//! **The image is the block's tensors in the target's layout** in the order of [`NANO_MTP_TENSORS`], each at the next
//! multiple of [`NANO_MTP_ALIGN`] bytes with zeros between. It says nothing of itself: the types are the load's resident
//! metadata, and every place follows from them ([`NanoMtpHead::tensors`]). The widths are the model's and no file's to
//! choose, as the target's are.

use super::{MtpArtifact, MtpBinding, refused};
use crate::dflash::{ImageManifest, content_hash, image_manifest};
use crate::{ChunkDigest, ExecutionArtifactResult, NanoRowGeometry, ProfileDescriptor};
use tenta_core_types::ContentHash;

/// The resident profile a Nano head's manifest and snapshot carry.
pub const NANO_MTP_PROFILE_NAME: &str = "nemochonk-mtp-drafter";
pub const NANO_MTP_PROFILE_VERSION: u32 = 1;
/// The embedded prediction block is bound to the identity of its own release.
pub const NANO_RELEASE_MTP_PROFILE_VERSION: u32 = 2;
/// The source and layout rule in the embedded head's snapshot.
pub const NANO_RELEASE_MTP_TRANSFORMATION: &str = "safetensors-nemochonk-embedded/1";
/// The one weights tensor of its manifest.
pub const NANO_MTP_IMAGE_TENSOR: &str = "mtp.nemochonk.image";
/// Every tensor of the image starts on a multiple of this, as the target's matrices do in its arena.
pub const NANO_MTP_ALIGN: u64 = 256;
/// The block of the sidecar the head is, one past the target's last.
pub const NANO_MTP_BLOCK: u32 = 40;
/// **What a position of a drafting seat takes in the head's own cache**: a key and a value of 256 halves, and an index
/// key of 128 bytes in FP8.
pub const NANO_MTP_POSITION_BYTES: u64 = 2 * 256 * 2 + 128;
/// The metadata's magic.
const HEAD_MAGIC: &[u8; 8] = b"TFMTPNH1";
const RELEASE_HEAD_MAGIC: &[u8; 8] = b"TFMTPNH2";
const COUNT: usize = NANO_MTP_TENSORS.len();

/// **The head's tensors**: the name behind `blk.40.` and the dimensions, innermost first, in the order of their names.
pub const NANO_MTP_TENSORS: [(&str, &[u64]); 27] = [
    ("attn_k.weight", &[3072, 256]),
    ("attn_norm.weight", &[3072]),
    ("attn_output.weight", &[4096, 3072]),
    ("attn_q.weight", &[3072, 4096]),
    ("attn_v.weight", &[3072, 256]),
    ("exp_probs_b.bias", &[512]),
    ("ffn_down_exps.weight", &[4096, 768, 512]),
    ("ffn_down_shexp.weight", &[4096, 3072]),
    ("ffn_gate_inp.weight", &[3072, 512]),
    ("ffn_latent_down.weight", &[3072, 768]),
    ("ffn_latent_up.weight", &[768, 3072]),
    ("ffn_norm.weight", &[3072]),
    ("ffn_pre_exp_norm.weight", &[3072]),
    ("ffn_routed_norm.weight", &[768]),
    ("ffn_up_exps.weight", &[768, 4096, 512]),
    ("ffn_up_shexp.weight", &[3072, 4096]),
    ("indexer.attn_k.weight", &[3072, 128]),
    ("indexer.attn_q_b.weight", &[3072, 512]),
    ("indexer.k_norm.bias", &[128]),
    ("indexer.k_norm.weight", &[128]),
    ("indexer.proj.weight", &[3072, 4]),
    ("indexer.q_norm.bias", &[3072]),
    ("indexer.q_norm.weight", &[3072]),
    ("nextn.eh_proj.weight", &[6144, 3072]),
    ("nextn.enorm.weight", &[3072]),
    ("nextn.hnorm.weight", &[3072]),
    ("nextn.shared_head_norm.weight", &[3072]),
];

/// The experts' tensor whose encoding the image is declared under, being most of its bytes.
const BULK: &str = "ffn_up_exps.weight";

/// The rows of the tensor named `name` behind `blk.40.`, stored as `ggml_type`.
fn stored(
    name: &str,
    dimensions: &[u64],
    ggml_type: u32,
) -> ExecutionArtifactResult<NanoRowGeometry> {
    NanoRowGeometry::stored(&nano_mtp_tensor_name(name), dimensions, ggml_type)
}

/// What a sidecar calls the head's tensor `name`.
#[must_use]
pub fn nano_mtp_tensor_name(name: &str) -> String {
    format!("blk.{NANO_MTP_BLOCK}.{name}")
}

/// **What one file's head is**: the GGML type of each of its tensors, in the order of [`NANO_MTP_TENSORS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NanoMtpHead {
    types: [u32; COUNT],
    encoding: u32,
    release: Option<[u8; 32]>,
}

impl NanoMtpHead {
    /// The head whose tensors are stored as `types`.
    ///
    /// # Errors
    ///
    /// The first tensor of a type the model's file format does not give it, by its name and its type.
    pub fn of(types: [u32; COUNT]) -> ExecutionArtifactResult<Self> {
        let mut encoding = 0;
        for ((name, dimensions), ggml_type) in NANO_MTP_TENSORS.into_iter().zip(types) {
            let own = stored(name, dimensions, ggml_type)?;
            if name == BULK {
                encoding = own.encoding()?;
            }
        }
        Ok(Self {
            types,
            encoding,
            release: None,
        })
    }

    /// The head of the original safetensors release, under the target's storage rule.
    ///
    /// # Errors
    ///
    /// A disagreement between the release's types and the model's row geometry.
    pub fn from_release() -> ExecutionArtifactResult<Self> {
        let mut types = [0; COUNT];
        for (code, (name, dimensions)) in types.iter_mut().zip(NANO_MTP_TENSORS) {
            let &columns = dimensions
                .first()
                .ok_or_else(|| refused("a Nano prediction tensor has no columns"))?;
            *code = crate::release_storage(&nano_mtp_tensor_name(name), dimensions.len(), columns);
        }
        Self::of(types)
    }

    /// Bind the fixed storage layout to an already admitted release.
    ///
    /// # Errors
    ///
    /// As for [`Self::from_release`].
    pub fn for_release(source: [u8; 32]) -> ExecutionArtifactResult<Self> {
        Ok(Self {
            release: Some(source),
            ..Self::from_release()?
        })
    }

    /// The release the head belongs to. Sidecars have no such binding.
    #[must_use]
    pub const fn release_source(&self) -> Option<[u8; 32]> {
        self.release
    }

    /// Verify the target identity before replacing any existing head on the device.
    ///
    /// # Errors
    ///
    /// A sidecar on a safetensors model, an embedded head on GGUF or a different release.
    pub fn check_target(&self, target: &crate::NemoChonkMetadata) -> ExecutionArtifactResult<()> {
        match (self.release, target) {
            (None, crate::NemoChonkMetadata::Gguf(_)) => Ok(()),
            (Some(source), crate::NemoChonkMetadata::Release(release))
                if release.identity()?.identity.digest() == &source =>
            {
                Ok(())
            }
            _ => Err(refused(
                "the Nano prediction head belongs to a different source",
            )),
        }
    }

    /// Every tensor of the image in its order: its name behind `blk.40.`, its first byte in the image, and its rows with
    /// every outer dimension flattened.
    #[must_use]
    pub fn tensors(&self) -> Vec<(&'static str, u64, NanoRowGeometry)> {
        let mut end = 0_u64;
        let named = NANO_MTP_TENSORS.into_iter().zip(self.types);
        named
            .filter_map(|((name, dimensions), ggml_type)| {
                let geometry = stored(name, dimensions, ggml_type).ok()?;
                let offset = end.next_multiple_of(NANO_MTP_ALIGN);
                end = offset + geometry.bytes();
                Some((name, offset, geometry))
            })
            .collect()
    }

    /// The first byte in the image and the rows of the tensor named `name` behind `blk.40.`.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<(u64, NanoRowGeometry)> {
        let own = self.tensors().into_iter().find(|own| own.0 == name);
        own.map(|(_, offset, geometry)| (offset, geometry))
    }

    /// The bytes of the whole image, a multiple of [`NANO_MTP_ALIGN`]: what a device holds of it.
    #[must_use]
    pub fn image_bytes(&self) -> u64 {
        let last = self.tensors().last().map(|own| own.1 + own.2.bytes());
        last.unwrap_or(0).next_multiple_of(NANO_MTP_ALIGN)
    }

    /// The encoding the image's one weights tensor is declared under: its experts'.
    #[must_use]
    pub const fn encoding(&self) -> u32 {
        self.encoding
    }

    /// A magic, then the source digest for an embedded block, then the tensor count and types.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let words = std::iter::once(COUNT as u32).chain(self.types);
        let mut out = match self.release {
            Some(source) => [RELEASE_HEAD_MAGIC.as_slice(), &source].concat(),
            None => HEAD_MAGIC.to_vec(),
        };
        words.for_each(|word| out.extend_from_slice(&word.to_le_bytes()));
        out
    }

    /// Require the canonical image of this release, including every type and the source digest.
    ///
    /// # Errors
    ///
    /// A malformed head, a sidecar or the head of another release.
    pub fn decode_release(metadata: &[u8], source: [u8; 32]) -> ExecutionArtifactResult<Self> {
        let expected = Self::for_release(source)?;
        if expected.encode() != metadata {
            return Err(refused("the embedded Nano head differs from its release"));
        }
        Ok(expected)
    }

    /// Reads the sidecar form of [`Self::encode`].
    ///
    /// # Errors
    ///
    /// Bytes that are not exactly one head, or a type [`Self::of`] refuses.
    pub fn decode(metadata: &[u8]) -> ExecutionArtifactResult<Self> {
        let malformed = || refused("the Nano head's metadata is malformed");
        let words = metadata.strip_prefix(HEAD_MAGIC).ok_or_else(malformed)?;
        let (words, rest) = words.as_chunks::<4>();
        let mut words = words.iter().map(|&word| u32::from_le_bytes(word));
        if !rest.is_empty() || words.next() != Some(COUNT as u32) {
            return Err(malformed());
        }
        let types = words.collect::<Vec<_>>();
        Self::of(types.try_into().map_err(|_| malformed())?)
    }
}

/// The profile's descriptor: its name and version, the hash of the layout rule it names and its schema reference.
///
/// # Errors
///
/// None: the names are this module's own.
pub fn nano_mtp_profile_ref() -> ExecutionArtifactResult<ProfileDescriptor> {
    Ok(ProfileDescriptor {
        name: NANO_MTP_PROFILE_NAME.to_owned(),
        version: NANO_MTP_PROFILE_VERSION,
        body_hash: content_hash(
            "tentaforge-mtp-profile",
            1,
            b"nemochonk-mtp-drafter/1: blk.40 of a nemochonk MTP sidecar, 27 tensors in the order of their names, raw GGUF payloads each on a multiple of 256 bytes, their GGML types in the resident metadata",
        )?,
        schema_ref: content_hash(
            "tentaforge-profile-schema",
            1,
            NANO_MTP_PROFILE_NAME.as_bytes(),
        )?,
    })
}

/// A loader must support the named source before requesting its descriptor.
///
/// # Errors
///
/// An unassigned profile version.
pub fn nano_mtp_profile_version(version: u32) -> ExecutionArtifactResult<ProfileDescriptor> {
    match version {
        NANO_MTP_PROFILE_VERSION => nano_mtp_profile_ref(),
        NANO_RELEASE_MTP_PROFILE_VERSION => Ok(ProfileDescriptor {
            name: NANO_MTP_PROFILE_NAME.to_owned(),
            version,
            body_hash: content_hash(
                "tentaforge-mtp-profile",
                version,
                b"nemochonk-mtp-drafter/2: embedded blk.40, 27 tensors in Nano release layout at multiples of 256 bytes. TFMTPNH2, release digest, count and types as little-endian u32 words",
            )?,
            schema_ref: content_hash(
                "tentaforge-profile-schema",
                version,
                NANO_MTP_PROFILE_NAME.as_bytes(),
            )?,
        }),
        _ => Err(refused("unassigned Nano prediction profile version")),
    }
}

/// Check the identity, layout and metadata of the embedded head before allocating its image.
/// The image's actual bytes are still checked against the leaves during upload.
///
/// # Errors
///
/// A different source, transformation, snapshot or tensor layout.
pub fn admit_nano_release_head(
    source: &ContentHash,
    manifest: &crate::ExecutionManifest,
) -> ExecutionArtifactResult<NanoMtpHead> {
    let mismatch = || {
        refused("the embedded Nano head does not match the admitted release and its image layout")
    };
    let schema =
        tenta_core_types::SchemaId::of_source("tentaforge-model-source").map_err(|_| mismatch())?;
    if source.domain() != &schema {
        return Err(mismatch());
    }
    let head = NanoMtpHead::for_release(*source.digest())?;
    let [image] = manifest.tensors.as_slice() else {
        return Err(mismatch());
    };
    let expected = embedded_image(&head, image.chunks.clone())?;
    if &expected.manifest != manifest {
        return Err(mismatch());
    }
    Ok(head)
}

fn embedded_image(
    head: &NanoMtpHead,
    chunks: Vec<ChunkDigest>,
) -> ExecutionArtifactResult<MtpArtifact> {
    let Some(source) = head.release_source() else {
        return Err(refused("a sidecar is not an embedded Nano head"));
    };
    let identity = [
        source.as_slice(),
        NANO_RELEASE_MTP_TRANSFORMATION.as_bytes(),
        head.encode().as_slice(),
    ]
    .concat();
    let snapshot = content_hash("tentaforge-model-snapshot", 1, &identity)?;
    let binding = MtpBinding {
        id: "draft-v1".to_owned(),
        version: 1,
        hash: content_hash("tentaforge-binding-schema", 1, b"draft-v1")?,
    };
    nano_mtp_artifact(head, chunks, snapshot, &binding)
}

/// Whether a profile descriptor names the original sidecar profile.
#[must_use]
pub fn is_nano_mtp_profile(name: &str, version: u32) -> bool {
    name == NANO_MTP_PROFILE_NAME && version == NANO_MTP_PROFILE_VERSION
}

/// **The manifest and the metadata of a Nano head's load**: one weights span that holds the image as one tensor, whose
/// ADR-0035 leaves are `leaves`, and a constants span that holds [`NanoMtpHead::encode`].
///
/// # Errors
///
/// Leaves that do not cover the image, or a binding the manifest codec refuses.
pub fn nano_mtp_artifact(
    head: &NanoMtpHead,
    leaves: Vec<ChunkDigest>,
    snapshot_hash: ContentHash,
    binding: &MtpBinding,
) -> ExecutionArtifactResult<MtpArtifact> {
    let metadata = head.encode();
    let manifest = image_manifest(&ImageManifest {
        profile: if head.release_source().is_some() {
            nano_mtp_profile_version(NANO_RELEASE_MTP_PROFILE_VERSION)?
        } else {
            nano_mtp_profile_ref()?
        },
        metadata: &metadata,
        image_length: head.image_bytes(),
        leaves,
        snapshot_hash,
        binding,
        tensor_name: NANO_MTP_IMAGE_TENSOR,
        encoding: head.encoding(),
        provenance: "mtp",
    })?;
    Ok(MtpArtifact { manifest, metadata })
}

#[cfg(test)]
mod tests {
    use super::*;

    const F32: u32 = 0;
    const Q8_0: u32 = 8;
    const BF16: u32 = 30;
    const MXFP4: u32 = 39;

    /// The types of a published sidecar: its dense matrices as `dense`, the index's weighing as `weighing`.
    fn types(dense: u32, weighing: u32) -> [u32; COUNT] {
        NANO_MTP_TENSORS.map(|(name, dimensions)| match name {
            "ffn_gate_inp.weight" => F32,
            "indexer.proj.weight" => weighing,
            _ if dimensions.len() == 1 => F32,
            _ if name.ends_with("_exps.weight") => MXFP4,
            _ => dense,
        })
    }

    /// The release's index projection stays BF16. The published BF16 sidecar widens it.
    #[test]
    fn release_head_keeps_the_index_projection_as_stored() {
        let head = NanoMtpHead::from_release().unwrap();
        assert_eq!(head, NanoMtpHead::of(types(BF16, BF16)).unwrap());
        assert_eq!(head.image_bytes(), 1_872_623_616);
        assert_eq!(head.tensors().len(), COUNT);
        assert!(!published().contains(&head));
        assert_eq!(NanoMtpHead::decode(&head.encode()).unwrap(), head);
    }

    #[test]
    fn embedded_metadata_is_bound_to_the_source_and_the_layout() {
        let digest = [7; 32];
        let head = NanoMtpHead::for_release(digest).unwrap();
        let data = head.encode();
        assert_eq!(data.len(), 8 + 32 + 4 + 4 * COUNT);
        assert_eq!(head.release_source(), Some(digest));
        assert_eq!(NanoMtpHead::decode_release(&data, digest).unwrap(), head);
        assert!(NanoMtpHead::decode(&data).is_err());
        assert!(NanoMtpHead::decode_release(&data, [8; 32]).is_err());
        for at in 0..data.len() {
            let mut corrupted = data.clone();
            corrupted[at] ^= 1;
            assert!(NanoMtpHead::decode_release(&corrupted, digest).is_err());
            assert!(NanoMtpHead::decode_release(&data[..at], digest).is_err());
        }
        let plain = NanoMtpHead::from_release().unwrap();
        assert!(NanoMtpHead::decode_release(&plain.encode(), digest).is_err());
        assert_eq!(plain.tensors(), head.tensors());
        let one = nano_mtp_profile_ref().unwrap();
        let two = nano_mtp_profile_version(NANO_RELEASE_MTP_PROFILE_VERSION).unwrap();
        assert_eq!(one.name, two.name);
        assert_ne!(one.version, two.version);
        assert_ne!(one.body_hash, two.body_hash);
        assert_ne!(one.schema_ref, two.schema_ref);
        assert!(!is_nano_mtp_profile(&two.name, two.version));
        assert!(nano_mtp_profile_version(3).is_err());
    }

    #[test]
    fn only_a_head_of_the_same_release_can_attach() {
        use crate::{
            NanoFileRole as File, NanoRelease, NanoReleaseFile, NemoChonkMetadata as Target,
        };
        let files = [File::Shard, File::Index, File::Parameters, File::Tokenizer].map(|role| {
            NanoReleaseFile {
                role,
                ordinal: 0,
                length: 64,
                digest: [role as u8; 32],
            }
        });
        let release =
            |directory| Target::Release(NanoRelease::of(64, files.to_vec(), directory).unwrap());
        let target = release([2; 32]);
        let source = *target.identity().unwrap().identity.digest();
        let same_bytes_other_format = Target::Gguf(vec![(64, source)]);
        let embedded = NanoMtpHead::for_release(source).unwrap();
        embedded.check_target(&target).unwrap();
        assert!(embedded.check_target(&release([1; 32])).is_err());
        assert!(embedded.check_target(&same_bytes_other_format).is_err());
        for sidecar in published() {
            assert!(sidecar.check_target(&target).is_err());
            sidecar.check_target(&same_bytes_other_format).unwrap();
        }
    }

    #[test]
    fn embedded_head_requires_its_own_manifest_before_upload() {
        let source = ContentHash::new(
            tenta_core_types::SchemaId::of_source("tentaforge-model-source").unwrap(),
            [3; 32],
        );
        let head = NanoMtpHead::for_release(*source.digest()).unwrap();
        let count = head.image_bytes().div_ceil(crate::TREE_CHUNK_BYTES) as usize;
        let manifest = embedded_image(&head, vec![[6; 32]; count])
            .unwrap()
            .manifest;
        assert_eq!(admit_nano_release_head(&source, &manifest).unwrap(), head);
        let another = ContentHash::new(source.domain().clone(), [7; 32]);
        let sidecar = ContentHash::new(
            tenta_core_types::SchemaId::of_source("gguf-artifact").unwrap(),
            *source.digest(),
        );
        for wrong in [another, sidecar] {
            assert!(admit_nano_release_head(&wrong, &manifest).is_err());
        }
        let check = |edit: fn(&mut crate::ExecutionManifest)| {
            let mut changed = manifest.clone();
            edit(&mut changed);
            assert!(admit_nano_release_head(&source, &changed).is_err());
        };
        check(|m| m.tensors.clear());
        check(|m| m.tensors[0].name.push('!'));
        check(|m| m.tensors[0].length -= 1);
        check(|m| m.tensors[0].encoding = 0);
        check(|m| m.tensors[0].chunks[0][0] ^= 1);
        check(|m| m.profile = nano_mtp_profile_ref().unwrap());
        check(|m| m.binding_schema_version += 1);
        check(|m| m.spans[0].length += 256);
        check(|m| m.spans[1].arena_offset += 256);
    }

    /// The three published sidecars: ggml-org's, Unsloth's `Q8_0` and its `BF16`.
    fn published() -> [NanoMtpHead; 3] {
        [(Q8_0, BF16), (Q8_0, F32), (BF16, F32)]
            .map(|(dense, weighing)| NanoMtpHead::of(types(dense, weighing)).expect("a head"))
    }

    /// **The image is the file's tensors but for the two the target has**, one behind another.
    ///
    /// **Mutation:** a dimension of one tensor changed, or the alignment left out: the bytes or the places differ.
    #[test]
    fn a_published_heads_places_follow_from_its_types() {
        // what the three files' directories hold beside the embedding and the output head
        let stored = [1_800_001_536_u64, 1_800_026_112, 1_872_648_192];
        for (head, stored) in published().into_iter().zip(stored) {
            let tensors = head.tensors();
            assert_eq!(tensors.len(), COUNT);
            let bytes = tensors.iter().map(|own| own.2.bytes()).sum::<u64>();
            assert_eq!(bytes, stored);
            let mut end = 0;
            for (name, offset, geometry) in &tensors {
                assert!(offset.is_multiple_of(NANO_MTP_ALIGN), "{name}");
                assert!((0..NANO_MTP_ALIGN).contains(&(offset - end)), "{name}");
                end = offset + geometry.bytes();
            }
            assert_eq!(head.image_bytes(), end.next_multiple_of(NANO_MTP_ALIGN));
            assert_eq!(
                head.tensor("nextn.eh_proj.weight").expect("one").1.columns,
                6_144
            );
            assert_eq!(head.encoding(), 180);
        }
        assert!(NANO_MTP_TENSORS.is_sorted_by_key(|own| own.0));
        assert_eq!(NANO_MTP_POSITION_BYTES, 1_152);
    }

    /// **A type the model's files do not give a tensor is refused by both names**, in a file and in metadata alike.
    #[test]
    fn a_head_is_refused_by_tensor_and_type() {
        const Q4_0: u32 = 2;
        for (name, ggml_type) in [
            ("attn_q.weight", Q4_0),
            ("ffn_up_exps.weight", Q8_0),
            ("ffn_gate_inp.weight", BF16),
            ("indexer.proj.weight", Q8_0),
            ("nextn.enorm.weight", BF16),
            ("nextn.eh_proj.weight", 99),
        ] {
            let mut own = types(Q8_0, F32);
            let at = NANO_MTP_TENSORS.iter().position(|own| own.0 == name);
            own[at.expect("a tensor")] = ggml_type;
            let refusal = NanoMtpHead::of(own).expect_err(name).to_string();
            assert!(
                refusal.contains(name) && refusal.contains(&format!("type {ggml_type}")),
                "{refusal}"
            );
            let metadata = NanoMtpHead {
                types: own,
                encoding: 0,
                release: None,
            }
            .encode();
            assert!(NanoMtpHead::decode(&metadata).is_err());
        }
    }

    #[test]
    fn the_metadata_is_exactly_one_head() {
        for head in published() {
            let metadata = head.encode();
            assert_eq!(NanoMtpHead::decode(&metadata).expect("a head"), head);
            for cut in [0, 7, 8, 12, metadata.len() - 1] {
                assert!(NanoMtpHead::decode(&metadata[..cut]).is_err(), "{cut}");
            }
            let longer = [&metadata[..], &[0; 4]].concat();
            assert!(NanoMtpHead::decode(&longer).is_err());
        }
    }
}
