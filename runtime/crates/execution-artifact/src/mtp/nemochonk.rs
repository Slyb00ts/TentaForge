// =============================================================================
// File: mtp/nemochonk.rs
// Description: NemoChonk Nano's own prediction head (block 40 of its MTP sidecar) as a drafter's image: its tensors, their
//              places by the types a file stores them in, the metadata that names those types, and its manifest.
// Example: let head = NanoMtpHead::of(types)?; let experts = head.tensor("ffn_up_exps.weight");
// =============================================================================

//! **The head is one more block of the target**: sparse attention with its index and a routed feed-forward, as blocks 3 to
//! 36 of the target have them, over one residual of 3,072 instead of three streams. Before it lie two norms and a
//! projection of `[embedding | hidden]`, behind it a norm. It drafts through the target's own embedding and output head,
//! so the two copies its file carries are not in the image.
//!
//! **The image is the block's tensors as the file stores them**, in the order of [`NANO_MTP_TENSORS`], each at the next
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
        Ok(Self { types, encoding })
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

    /// **The head as its load's resident metadata**: a magic, the count of its tensors, and their types.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let words = std::iter::once(COUNT as u32).chain(self.types);
        let mut out = HEAD_MAGIC.to_vec();
        words.for_each(|word| out.extend_from_slice(&word.to_le_bytes()));
        out
    }

    /// Reads what [`Self::encode`] wrote.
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

/// Whether a profile descriptor names a Nano head, by name and version.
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
        profile: nano_mtp_profile_ref()?,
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
