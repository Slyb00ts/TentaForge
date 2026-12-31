// =============================================================================
// File: metadata.rs
// Description: Bounded canonical codec for AMD resident model instance metadata.
// Example: ResidentMetadata::decode(bytes, &context)?;
// =============================================================================

use super::{
    AFFINE_ROW_PADDING, AFFINE_STEP_COLUMNS, AffineResident, ContentHash, ExecutionArtifactResult,
    ExecutionManifest, INTERLEAVE_ROWS, MAX_RESIDENT_PROFILE_METADATA_BYTES,
    ManifestTensorDescriptor, Reader, ResidentFormatRecipe, ResidentProfile, ResidentProfileKind,
    Writer, checked_add, checked_string_len, refusal, try_vec_with_capacity,
};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::fmt::Write as _;
use tenta_core_types::encoding_code::{
    BF16_RESIDENT, FP8_CHANNEL_RESIDENT, FP8_CHANNEL_SOURCE, MLX_AFFINE_RESIDENT,
    MLX_AFFINE_SOURCE, MXFP4_RESIDENT, MXFP4_SOURCE, Q5_K_RESIDENT, Q5_K_SOURCE,
};
use tenta_core_types::{ModelShape, RecurrenceShape, SchemaId};

pub const RESIDENT_METADATA_DOMAIN: &[u8; 27] = b"tentaforge-model-metadata/1";
pub const RESIDENT_METADATA_SCHEMA: &str = "tentaforge-model-metadata";
pub const RESIDENT_METADATA_SCHEMA_VERSION: u32 = 1;
const GEMMA_METADATA_DOMAIN: &[u8; 27] = b"tentaforge-model-metadata/2";
const MAX_SOURCES: usize = 4096;
const MAX_RESIDENT_LAYER_RECORDS: usize = 64;
const MAX_RECORDS: usize = 4096;
/// **The kind of the manifest section that holds the encoded resident metadata**: the one section of this kind, in the
/// constants span, under the `tentaforge-model-section`/1 address of the metadata's bytes ([`metadata_named_by`]).
pub(crate) const METADATA_SECTION_KIND: u32 = 1;

/// **Whether `manifest` names `metadata` as its resident metadata** (ABI 58: what a working-set word's callee holds the
/// metadata it is asked beside to): the manifest decodes, holds exactly one section of the resident-metadata kind, and
/// that section's content address and length are the metadata's (`metadata.1`, the address it was handed under, and
/// its bytes' length). The bytes' own digest is the caller's to check against that address; a refusal names what
/// failed.
pub fn metadata_named_by(
    manifest: &[u8],
    metadata: (&[u8], &ContentHash),
) -> ExecutionArtifactResult<()> {
    let (bytes, address) = metadata;
    let decoded = ExecutionManifest::decode(manifest)?;
    let mut sections = decoded
        .sections
        .iter()
        .filter(|section| section.kind == METADATA_SECTION_KIND);
    let (Some(section), None) = (sections.next(), sections.next()) else {
        return Err(refusal(
            "the manifest holds not exactly one resident-metadata section",
        ));
    };
    if section.hash != *address {
        return Err(refusal(
            "the resident-metadata section names another address",
        ));
    }
    if u64::try_from(bytes.len()).ok() != Some(section.length) {
        return Err(refusal(
            "the resident-metadata section's length is not the metadata's",
        ));
    }
    Ok(())
}
/// **The kinds of a manifest's two spans** (ADR-0016): the weights span and the constants span, which a resident
/// record's `destination_span` names.
pub const WEIGHTS_SPAN_KIND: u32 = 0;
pub const CONSTANTS_SPAN_KIND: u32 = 1;
/// A layer's `layer_kind` (ADR-0016): full attention under a causal mask, every query over the
/// keys up to its own position.
const CAUSAL_ATTENTION_LAYER: u32 = 0;
/// The mixed profiles' gated linear recurrence: every layer but each fourth.
const RECURRENT_LAYER: u32 = 1;
/// Full attention with no mask, every query over every key of its input: every layer of
/// `amd-llama-bidirectional` and no layer of any other profile (ADR-0016 amendment of
/// 2026-10-07).
const BIDIRECTIONAL_ATTENTION_LAYER: u32 = 2;
const SLIDING_BIDIRECTIONAL_LAYER: u32 = 3;
/// **The Llama-3 rotary divisors**, one F32 per rotary pair, which `amd-llama-bidirectional`
/// places in the constants span directly after the output norm. No metadata field indexes it: the
/// engine finds it among the sources by this name (ADR-0016 amendment of 2026-10-07).
const ROTARY_DIVISORS_SOURCE: &str = "rope_freqs.weight";

/// Whisper's metadata version 3 (ADR-0016 amendment of 2026-10-27).
#[path = "speech.rs"]
mod speech;
pub use speech::*;

/// Piper's metadata version 4 (ADR-0016 amendment of 2026-11-01).
#[path = "voice.rs"]
mod voice;
pub use voice::*;

/// The Qwen3-VL vision tower's metadata version 5 (ADR-0016 amendment of 2026-11-01, ADR-0065).
#[path = "vision.rs"]
mod vision;
pub use vision::*;

/// The post-norm cross-encoder's metadata version 9 (ADR-0043 amendment of 2026-12-01).
#[path = "post_norm.rs"]
mod post_norm;
pub use post_norm::*;

/// Gemma 4's text decoder's metadata version 10 (ADR-0016 amendment of 2026-12-02).
#[path = "gemma4.rs"]
mod gemma4;
pub use gemma4::*;

/// VoxCPM2's metadata version 12 (ADR-0016 amendment of 2026-12-18; version 12, its rotation factors, the amendment of
/// 2026-12-18 on the MLX release).
#[path = "voxcpm2.rs"]
mod voxcpm2;
pub use voxcpm2::*;

/// Muse Glimmer's text decoder's metadata version 13 (ADR-0016 amendment of 2026-12-19).
#[path = "muse_glimmer.rs"]
mod muse_glimmer;
pub use muse_glimmer::*;
#[path = "nemochonk.rs"]
mod nemochonk;
pub use nemochonk::*;
/// NemoChonk Nano's vision tower's metadata version 15 (ADR-0016 amendment of 2026-12-23).
#[path = "nemochonk_release.rs"]
mod nemochonk_release;
pub use nemochonk_release::*;

#[path = "nemochonk_vision.rs"]
mod nemochonk_vision;
pub use nemochonk_vision::*;

/// The Qwen3-ASR profile's metadata version 7 (ADR-0016 amendment of 2026-11-05, TF-P02-104).
#[path = "asr.rs"]
mod asr;
pub use asr::*;

/// The routed-experts profile's metadata version 6 (ADR-0016 amendment of 2026-11-05, ADR-0066).
#[path = "moe.rs"]
mod moe;
pub use moe::*;

/// The routed-stream profile's metadata version 8 (ADR-0016 amendment of 2026-11-12, ADR-0068).
#[path = "stream.rs"]
mod stream;
pub use stream::*;

/// The tensors a routed-stream engine reads from a member kept as stored (profile `qwen4-exp` version 3).
#[path = "stream_tensors.rs"]
mod stream_tensors;
pub use stream_tensors::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedSourceDescriptor {
    pub identity: ContentHash,
    pub length: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindingSchemaExpectation {
    pub id: String,
    pub version: u32,
    pub hash: ContentHash,
}

pub struct ResidentMetadataContext<'a> {
    pub profile: &'a ResidentProfile,
    pub manifest: Option<&'a ExecutionManifest>,
    pub admitted_source: &'a AdmittedSourceDescriptor,
    pub expected_model_snapshot: &'a ContentHash,
    pub expected_binding_schema: &'a BindingSchemaExpectation,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentMetadataSource {
    pub name: String,
    pub source_artifact_hash: ContentHash,
    pub source_byte_offset: u64,
    pub source_byte_length: u64,
    pub source_dimensions: Vec<u64>,
    pub source_encoding: u32,
    pub source_content_hash: ContentHash,
    pub destination_span: u32,
    pub destination_offset: u64,
    pub destination_length: u64,
    pub destination_rows: u32,
    pub destination_columns: u32,
    pub destination_groups: u32,
    pub destination_encoding: u32,
    pub destination_group_shift: u32,
    pub destination_row_padding: u32,
    pub destination_block_bytes: u32,
    pub destination_alignment: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentPlaneReference {
    pub field_role: u32,
    pub source_index: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentNormReference {
    pub field_role: u32,
    pub source_index: u32,
    pub destination_offset: u64,
    pub destination_length: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentLayerMetadata {
    pub layer_ordinal: u32,
    pub layer_kind: u32,
    pub planes: Vec<ResidentPlaneReference>,
    pub norms: Vec<ResidentNormReference>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentRegionMetadata {
    pub region_ordinal: u32,
    pub region_kind: u32,
    pub state_role: u32,
    pub layer_start: u32,
    pub layer_count: u32,
}

/// The geometry and arithmetic of one declared attention kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentAttentionKind {
    pub layer_kind: u32,
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub rope_base_bits: u32,
    pub window_radius: u32,
    pub score_scale_bits: u32,
    pub value_norm: u32,
}

pub const GEMMA_EMBEDDING2_ATTENTION_KINDS: [ResidentAttentionKind; 2] = [
    ResidentAttentionKind {
        layer_kind: 2,
        query_heads: 4,
        kv_heads: 1,
        head_dim: 512,
        rotary_dim: 512,
        rope_base_bits: 0x49742400,
        window_radius: 0,
        score_scale_bits: 0x3f800000,
        value_norm: 1,
    },
    ResidentAttentionKind {
        layer_kind: 3,
        query_heads: 4,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 256,
        rope_base_bits: 0x461c4000,
        window_radius: 512,
        score_scale_bits: 0x3f800000,
        value_norm: 1,
    },
];

#[derive(Clone, Debug, PartialEq)]
pub struct ResidentMetadata {
    pub metadata_version: u32,
    pub model_snapshot_hash: ContentHash,
    pub architecture_name: String,
    pub shape: ModelShape,
    pub attention_kinds: Vec<ResidentAttentionKind>,
    pub embedding_scale_bits: u32,
    pub per_layer_input: u32,
    /// Metadata version 3's speech block: present exactly under `whisper-encoder-decoder`.
    pub speech: Option<SpeechMetadata>,
    /// Metadata version 4's voice block: present exactly under `piper-vits`.
    pub voice: Option<VoiceMetadata>,
    /// A vision tower's block: metadata version 5's under `qwen3vl-vision-tower`, version 15's under
    /// `nemochonk-vision-tower`, and under no other profile. The profile says which graph runs.
    pub vision: Option<VisionMetadata>,
    /// Metadata version 7's audio block: present exactly under `qwen3-asr`.
    pub audio: Option<AsrMetadata>,
    /// Metadata version 6's routed block: present exactly under `routed-experts`.
    pub moe: Option<MoeMetadata>,
    /// Metadata version 8's stream block: present exactly under `qwen4-exp`.
    pub routed_stream: Option<StreamMetadata>,
    /// Metadata version 9's post-norm block: present exactly under `post-norm-encoder`.
    pub post_norm: Option<PostNormMetadata>,
    /// Metadata version 10's Gemma 4 text block: present exactly under `gemma4-text`.
    pub gemma4: Option<Gemma4Metadata>,
    /// Metadata version 12's VoxCPM2 block: present exactly under `voxcpm2`.
    pub vox: Option<VoxMetadata>,
    /// Metadata version 13's Muse Glimmer text block: present exactly under `muse-glimmer-text`.
    pub muse_glimmer: Option<MuseGlimmerMetadata>,
    /// Version 14 binds one target GGUF or the ordered target pair.
    pub nemochonk: Option<NemoChonkMetadata>,
    pub sources: Vec<ResidentMetadataSource>,
    pub layers: Vec<ResidentLayerMetadata>,
    pub head_source_index: u32,
    pub output_norm_source_index: u32,
    pub embedding_source_index: u32,
    pub schedule_class: u32,
    pub regions: Vec<ResidentRegionMetadata>,
}

impl ResidentMetadata {
    pub fn encode(
        &self,
        context: &ResidentMetadataContext<'_>,
    ) -> ExecutionArtifactResult<Vec<u8>> {
        if context.manifest.is_some() {
            return Err(refusal(
                "metadata encoder requires a pre-finalization context",
            ));
        }
        self.validate_structure(context)?;
        let encoded_len = encoded_metadata_len(self)?;
        let mut writer = Writer::with_capacity(encoded_len)?;
        writer.bytes(match self.metadata_version {
            10 => GEMMA4_METADATA_DOMAIN,
            VOX_METADATA_VERSION => VOX_METADATA_DOMAIN,
            MUSE_GLIMMER_METADATA_VERSION => MUSE_GLIMMER_METADATA_DOMAIN,
            NEMOCHONK_METADATA_VERSION => NEMOCHONK_METADATA_DOMAIN,
            NEMOCHONK_RELEASE_METADATA_VERSION => NEMOCHONK_RELEASE_METADATA_DOMAIN,
            NEMOCHONK_VISION_METADATA_VERSION => NEMOCHONK_VISION_METADATA_DOMAIN,
            2 => GEMMA_METADATA_DOMAIN,
            3 => SPEECH_METADATA_DOMAIN,
            4 => VOICE_METADATA_DOMAIN,
            5 => VISION_METADATA_DOMAIN,
            6 => MOE_METADATA_DOMAIN,
            7 => ASR_METADATA_DOMAIN,
            8 => STREAM_METADATA_DOMAIN,
            9 => POST_NORM_METADATA_DOMAIN,
            _ => RESIDENT_METADATA_DOMAIN,
        });
        writer.u32(self.metadata_version);
        writer.hash(&self.model_snapshot_hash)?;
        writer.string_u16(&self.architecture_name)?;
        encode_shape(&mut writer, &self.shape);
        writer.u32(self.shape.rope_base.to_bits());
        writer.u32(self.shape.epsilon.to_bits());
        match &self.shape.recurrence {
            Some(recurrence) => {
                writer.bytes(&[1]);
                writer.u32(recurrence.state as u32);
                writer.u32(recurrence.key_heads as u32);
                writer.u32(recurrence.value_heads as u32);
                writer.u32(recurrence.conv_kernel as u32);
                writer.u32(recurrence.full_attention_interval as u32);
            }
            None => writer.bytes(&[0]),
        }
        if self.metadata_version == 2 {
            writer.u32(self.attention_kinds.len() as u32);
            for kind in &self.attention_kinds {
                writer.u32(kind.layer_kind);
                writer.u32(kind.query_heads);
                writer.u32(kind.kv_heads);
                writer.u32(kind.head_dim);
                writer.u32(kind.rotary_dim);
                writer.u32(kind.rope_base_bits);
                writer.u32(kind.window_radius);
                writer.u32(kind.score_scale_bits);
                writer.u32(kind.value_norm);
            }
            writer.u32(self.embedding_scale_bits);
            writer.u32(self.per_layer_input);
        }
        if self.metadata_version == 3 {
            self.speech
                .as_ref()
                .ok_or_else(|| refusal("metadata version 3 carries the speech block"))?
                .encode(&mut writer)?;
        }
        if self.metadata_version == 4 {
            self.voice
                .as_ref()
                .ok_or_else(|| refusal("metadata version 4 carries the voice block"))?
                .encode(&mut writer)?;
        }
        if matches!(self.metadata_version, 5 | NEMOCHONK_VISION_METADATA_VERSION) {
            self.vision
                .as_ref()
                .ok_or_else(|| refusal("a tower's metadata carries the vision block"))?
                .encode(&mut writer);
        }
        if self.metadata_version == 6 {
            self.moe
                .as_ref()
                .ok_or_else(|| refusal("metadata version 6 carries the routed block"))?
                .encode(&mut writer);
        }
        if self.metadata_version == 7 {
            self.audio
                .as_ref()
                .ok_or_else(|| refusal("metadata version 7 carries the audio block"))?
                .encode(&mut writer);
        }
        if self.metadata_version == 8 {
            self.routed_stream
                .as_ref()
                .ok_or_else(|| refusal("metadata version 8 carries the stream block"))?
                .encode(&mut writer)?;
        }
        if self.metadata_version == 9 {
            self.post_norm
                .as_ref()
                .ok_or_else(|| refusal("metadata version 9 carries the post-norm block"))?
                .encode(&mut writer);
        }
        if self.metadata_version == 10 {
            self.gemma4
                .as_ref()
                .ok_or_else(|| refusal("metadata version 10 carries the Gemma 4 text block"))?
                .encode(&mut writer);
        }
        if self.metadata_version == VOX_METADATA_VERSION {
            self.vox
                .as_ref()
                .ok_or_else(|| refusal("metadata version 12 carries the VoxCPM2 block"))?
                .encode(&mut writer);
        }
        if self.metadata_version == MUSE_GLIMMER_METADATA_VERSION {
            self.muse_glimmer
                .as_ref()
                .ok_or_else(|| refusal("metadata version 13 carries the Muse Glimmer text block"))?
                .encode(&mut writer);
        }
        if let Some(block) = &self.nemochonk {
            block.encode(&mut writer);
        }
        writer.u32(self.sources.len() as u32);
        for source in &self.sources {
            encode_source(&mut writer, source)?;
        }
        writer.u32(self.layers.len() as u32);
        for layer in &self.layers {
            writer.u32(layer.layer_ordinal);
            writer.u32(layer.layer_kind);
            writer.u32(layer.planes.len() as u32);
            for plane in &layer.planes {
                writer.u32(plane.field_role);
                writer.u32(plane.source_index);
            }
            writer.u32(layer.norms.len() as u32);
            for norm in &layer.norms {
                writer.u32(norm.field_role);
                writer.u32(norm.source_index);
                writer.u64(norm.destination_offset);
                writer.u64(norm.destination_length);
            }
        }
        writer.u32(self.head_source_index);
        writer.u32(self.output_norm_source_index);
        writer.u32(self.embedding_source_index);
        writer.u32(self.schedule_class);
        writer.u32(self.regions.len() as u32);
        for region in &self.regions {
            writer.u32(region.region_ordinal);
            writer.u32(region.region_kind);
            writer.u32(region.state_role);
            writer.u32(region.layer_start);
            writer.u32(region.layer_count);
        }
        if writer.bytes.len() != encoded_len {
            return Err(refusal("resident metadata encoded length is inconsistent"));
        }
        Ok(writer.bytes)
    }

    pub fn decode(
        bytes: &[u8],
        context: &ResidentMetadataContext<'_>,
    ) -> ExecutionArtifactResult<Self> {
        let metadata = Self::decode_wire(bytes)?;
        let layout = metadata.validate_structure(context)?;
        let manifest = context
            .manifest
            .ok_or_else(|| refusal("finalized manifest is required"))?;
        validate_manifest_descriptors(&metadata, manifest, &layout)?;
        metadata.validate_manifest_section(context, bytes.len(), bytes, layout.metadata_offset)?;
        Ok(metadata)
    }

    /// **Decodes `bytes` as the resident metadata `manifest` names, for pricing only** (ABI 58: what a working-set word
    /// reads beside the manifest it is asked with): the wire decode, then the manifest's one resident-metadata section
    /// held to the bytes by its `tentaforge-model-section`/1 address and its length. It admits no source, profile,
    /// snapshot or binding schema and grants no load authority: a load decodes its metadata with [`Self::decode`] and its
    /// whole [`ResidentMetadataContext`].
    ///
    /// # Errors
    /// Bytes that do not decode, a manifest without exactly one resident-metadata section, or a section whose address or
    /// length is not the bytes'.
    pub fn decode_named(
        bytes: &[u8],
        manifest: &ExecutionManifest,
    ) -> ExecutionArtifactResult<Self> {
        let metadata = Self::decode_wire(bytes)?;
        let mut sections = manifest
            .sections
            .iter()
            .filter(|section| section.kind == METADATA_SECTION_KIND);
        let (Some(section), None) = (sections.next(), sections.next()) else {
            return Err(refusal(
                "the manifest holds not exactly one resident-metadata section",
            ));
        };
        if u64::try_from(bytes.len()).ok() != Some(section.length) {
            return Err(refusal(
                "the resident-metadata section's length is not the metadata's",
            ));
        }
        let address = ContentHash::new(
            tenta_core_types::SchemaId::new("tentaforge-model-section", 1)
                .map_err(|_| refusal("metadata section schema is invalid"))?,
            Sha256::digest(bytes).into(),
        );
        if section.hash != address {
            return Err(refusal(
                "the resident-metadata section names another address",
            ));
        }
        Ok(metadata)
    }

    fn decode_wire(bytes: &[u8]) -> ExecutionArtifactResult<Self> {
        if bytes.len() > MAX_RESIDENT_PROFILE_METADATA_BYTES {
            return Err(refusal("resident metadata exceeds limit"));
        }
        let mut reader = Reader { bytes, pos: 0 };
        let domain_version = match reader.take(RESIDENT_METADATA_DOMAIN.len())? {
            // version 10's domain is version 1's and one more digit: the byte after version 1's domain is its version
            // word's low byte (1), never the digit `0`
            domain
                if domain == RESIDENT_METADATA_DOMAIN
                    && reader.bytes.get(reader.pos) == GEMMA4_METADATA_DOMAIN.last() =>
            {
                reader.take(1)?;
                10
            }
            // version 12's likewise: the digit `2`, which version 1's version word never begins with
            domain
                if domain == RESIDENT_METADATA_DOMAIN
                    && reader.bytes.get(reader.pos) == VOX_METADATA_DOMAIN.last() =>
            {
                reader.take(1)?;
                VOX_METADATA_VERSION
            }
            // version 13's likewise: the digit `3`, which version 1's version word never begins with
            domain
                if domain == RESIDENT_METADATA_DOMAIN
                    && reader.bytes.get(reader.pos) == MUSE_GLIMMER_METADATA_DOMAIN.last() =>
            {
                reader.take(1)?;
                MUSE_GLIMMER_METADATA_VERSION
            }
            domain
                if domain == RESIDENT_METADATA_DOMAIN
                    && reader.bytes.get(reader.pos) == NEMOCHONK_METADATA_DOMAIN.last() =>
            {
                reader.take(1)?;
                NEMOCHONK_METADATA_VERSION
            }
            domain
                if domain == RESIDENT_METADATA_DOMAIN
                    && reader.bytes.get(reader.pos) == NEMOCHONK_VISION_METADATA_DOMAIN.last() =>
            {
                reader.take(1)?;
                NEMOCHONK_VISION_METADATA_VERSION
            }
            domain
                if domain == RESIDENT_METADATA_DOMAIN
                    && reader.bytes.get(reader.pos) == NEMOCHONK_RELEASE_METADATA_DOMAIN.last() =>
            {
                reader.take(1)?;
                NEMOCHONK_RELEASE_METADATA_VERSION
            }
            domain if domain == RESIDENT_METADATA_DOMAIN => 1,
            domain if domain == GEMMA_METADATA_DOMAIN => 2,
            domain if domain == SPEECH_METADATA_DOMAIN => 3,
            domain if domain == VOICE_METADATA_DOMAIN => 4,
            domain if domain == VISION_METADATA_DOMAIN => 5,
            domain if domain == MOE_METADATA_DOMAIN => 6,
            domain if domain == ASR_METADATA_DOMAIN => 7,
            domain if domain == STREAM_METADATA_DOMAIN => 8,
            domain if domain == POST_NORM_METADATA_DOMAIN => 9,
            _ => return Err(refusal("resident metadata domain is invalid")),
        };
        let metadata_version = reader.u32()?;
        if metadata_version != domain_version {
            return Err(refusal(
                "resident metadata version disagrees with its domain",
            ));
        }
        let model_snapshot_hash = reader.hash()?;
        let architecture_name = reader.string_u16()?;
        let wire_shape = decode_shape(&mut reader)?;
        let rope_base_bits = reader.u32()?;
        let rms_epsilon_bits = reader.u32()?;
        let mut recurrence = match reader
            .take(1)?
            .first()
            .copied()
            .ok_or_else(|| refusal("resident recurrence flag is truncated"))?
        {
            0 => None,
            1 => Some(RecurrenceShape {
                gdp: None,
                state: reader.u32()? as usize,
                key_heads: reader.u32()? as usize,
                value_heads: reader.u32()? as usize,
                conv_kernel: reader.u32()? as usize,
                full_attention_interval: reader.u32()? as usize,
            }),
            _ => return Err(refusal("resident recurrence flag is unknown")),
        };
        let (attention_kinds, embedding_scale_bits, per_layer_input) = if metadata_version == 2 {
            let count = bounded_count(&mut reader, 2, 36, "attention kind")?;
            if count != 2 {
                return Err(refusal("resident attention kind count is not two"));
            }
            let mut kinds = try_vec_with_capacity(count, "attention kind allocation failed")?;
            for _ in 0..count {
                kinds.push(ResidentAttentionKind {
                    layer_kind: reader.u32()?,
                    query_heads: reader.u32()?,
                    kv_heads: reader.u32()?,
                    head_dim: reader.u32()?,
                    rotary_dim: reader.u32()?,
                    rope_base_bits: reader.u32()?,
                    window_radius: reader.u32()?,
                    score_scale_bits: reader.u32()?,
                    value_norm: reader.u32()?,
                });
            }
            (kinds, reader.u32()?, reader.u32()?)
        } else {
            (Vec::new(), 1.0_f32.to_bits(), 0)
        };
        let speech = if metadata_version == 3 {
            Some(SpeechMetadata::decode(&mut reader)?)
        } else {
            None
        };
        let voice = if metadata_version == 4 {
            Some(VoiceMetadata::decode(&mut reader)?)
        } else {
            None
        };
        let vision = if matches!(metadata_version, 5 | NEMOCHONK_VISION_METADATA_VERSION) {
            Some(VisionMetadata::decode(&mut reader)?)
        } else {
            None
        };
        let moe = if metadata_version == 6 {
            Some(MoeMetadata::decode(&mut reader)?)
        } else {
            None
        };
        let audio = if metadata_version == 7 {
            Some(AsrMetadata::decode(&mut reader)?)
        } else {
            None
        };
        let routed_stream = if metadata_version == 8 {
            Some(StreamMetadata::decode(&mut reader)?)
        } else {
            None
        };
        let post_norm = if metadata_version == 9 {
            Some(PostNormMetadata::decode(&mut reader)?)
        } else {
            None
        };
        let gemma4 = if metadata_version == 10 {
            Some(Gemma4Metadata::decode(&mut reader)?)
        } else {
            None
        };
        let vox = if metadata_version == VOX_METADATA_VERSION {
            Some(VoxMetadata::decode(&mut reader)?)
        } else {
            None
        };
        let muse_glimmer = if metadata_version == MUSE_GLIMMER_METADATA_VERSION {
            Some(MuseGlimmerMetadata::decode(&mut reader)?)
        } else {
            None
        };
        let nemochonk = if matches!(
            metadata_version,
            NEMOCHONK_METADATA_VERSION | NEMOCHONK_RELEASE_METADATA_VERSION
        ) {
            let block = NemoChonkMetadata::decode(&mut reader, metadata_version)?;
            recurrence
                .as_mut()
                .ok_or_else(|| refusal("missing Nano recurrence"))?
                .gdp = Some(tenta_core_types::GdpSchedule::NanoPreview);
            Some(block)
        } else {
            None
        };
        let source_count = bounded_count(&mut reader, MAX_SOURCES, 152, "source")?;
        let mut sources = try_vec_with_capacity(source_count, "source allocation failed")?;
        for _ in 0..source_count {
            sources.push(decode_source(&mut reader)?);
        }
        let layer_count = bounded_count(&mut reader, MAX_RESIDENT_LAYER_RECORDS, 12, "layer")?;
        let mut layers = try_vec_with_capacity(layer_count, "layer allocation failed")?;
        for _ in 0..layer_count {
            let layer_ordinal = reader.u32()?;
            let layer_kind = reader.u32()?;
            let plane_count = bounded_count(&mut reader, MAX_RECORDS, 8, "plane")?;
            let mut planes = try_vec_with_capacity(plane_count, "plane allocation failed")?;
            for _ in 0..plane_count {
                planes.push(ResidentPlaneReference {
                    field_role: reader.u32()?,
                    source_index: reader.u32()?,
                });
            }
            let norm_count = bounded_count(&mut reader, MAX_RECORDS, 24, "norm")?;
            let mut norms = try_vec_with_capacity(norm_count, "norm allocation failed")?;
            for _ in 0..norm_count {
                norms.push(ResidentNormReference {
                    field_role: reader.u32()?,
                    source_index: reader.u32()?,
                    destination_offset: reader.u64()?,
                    destination_length: reader.u64()?,
                });
            }
            layers.push(ResidentLayerMetadata {
                layer_ordinal,
                layer_kind,
                planes,
                norms,
            });
        }
        let metadata = Self {
            metadata_version,
            model_snapshot_hash,
            architecture_name,
            shape: ModelShape {
                // The key/value layout is the Gemma 4 block's table (the wire shape carries none); a block it
                // cannot state is refused where the shape is held to the block's.
                kv_layout: gemma4
                    .as_ref()
                    .and_then(|block| block.kv_layout().ok())
                    .or_else(|| {
                        muse_glimmer
                            .as_ref()
                            .and_then(|block| block.kv_layout().ok())
                    }),
                // The routed block's counts are the shape's (the wire shape carries none); under
                // version 8 they are the stream block's router record, and its stream shape the
                // shape's stream block.
                moe: moe
                    .as_ref()
                    .map(MoeMetadata::moe_shape)
                    .or(routed_stream.as_ref().map(StreamMetadata::moe_shape))
                    .or_else(|| {
                        nemochonk
                            .as_ref()
                            .and_then(|_| ModelShape::nemochonk_nano().moe)
                    }),
                layers: wire_shape.layers,
                hidden: wire_shape.hidden,
                feed_forward: wire_shape.feed_forward,
                query_heads: wire_shape.query_heads,
                kv_heads: wire_shape.kv_heads,
                head_dim: wire_shape.head_dim,
                kv_elements: wire_shape.kv_elements,
                rotary_dim: wire_shape.rotary_dim,
                rope_base: f32::from_bits(rope_base_bits),
                epsilon: f32::from_bits(rms_epsilon_bits),
                context: wire_shape.context,
                vocabulary: wire_shape.vocabulary,
                recurrence,
                stream: routed_stream.as_ref().map(|block| block.stream),
            },
            attention_kinds,
            embedding_scale_bits,
            per_layer_input,
            speech,
            voice,
            vision,
            audio,
            moe,
            routed_stream,
            post_norm,
            gemma4,
            vox,
            muse_glimmer,
            nemochonk,
            sources,
            layers,
            head_source_index: reader.u32()?,
            output_norm_source_index: reader.u32()?,
            embedding_source_index: reader.u32()?,
            schedule_class: reader.u32()?,
            regions: decode_regions(&mut reader)?,
        };
        if reader.pos != bytes.len() {
            return Err(refusal("resident metadata has trailing bytes"));
        }
        Ok(metadata)
    }

    fn validate_structure(
        &self,
        context: &ResidentMetadataContext<'_>,
    ) -> ExecutionArtifactResult<ConstructorLayout> {
        if self.architecture_name.len() > 256 {
            return Err(refusal("resident metadata header is not canonical"));
        }
        let body = context.profile.decode_body()?;
        let profile_kind = body.profile_kind;
        validate_external_context(context, profile_kind)?;
        if profile_kind == ResidentProfileKind::NemoChonkNano {
            return nemochonk::validate(self, context);
        }
        if self.nemochonk.is_some()
            || matches!(
                self.metadata_version,
                NEMOCHONK_METADATA_VERSION | NEMOCHONK_RELEASE_METADATA_VERSION
            )
            || self.shape.recurrence.is_some_and(|r| r.gdp.is_some())
        {
            return Err(refusal("periodic metadata cannot encode GDP"));
        }
        if profile_kind == ResidentProfileKind::NemoChonkVision {
            return nemochonk_vision::validate(self, context);
        }
        // The routed block (metadata version 6) belongs to `routed-experts` alone and a routed
        // shape to it and `qwen4-exp` (ADR-0016 amendments of 2026-11-05 and 2026-11-12).
        if profile_kind != ResidentProfileKind::RoutedExperts
            && (self.moe.is_some()
                || (self.shape.moe.is_some() && profile_kind != ResidentProfileKind::RoutedStream))
        {
            return Err(refusal(
                "the routed block is not admitted under this profile",
            ));
        }
        // The stream block (metadata version 8) and a shape with a stream block belong to
        // `qwen4-exp` alone (ADR-0016 amendment of 2026-11-12).
        if profile_kind != ResidentProfileKind::RoutedStream
            && (self.routed_stream.is_some() || self.shape.stream.is_some())
        {
            return Err(refusal(
                "the stream block is not admitted under this profile",
            ));
        }
        let formats = body
            .recipes
            .first()
            .map(|recipe| recipe.formats.as_slice())
            .unwrap_or_default();
        // **A post-norm encoder is held to its own table** (ADR-0043 amendment of 2026-12-01): the post-norm block
        // decides its sources; it has no layers and no regions. Its block belongs to it alone.
        if profile_kind == ResidentProfileKind::PostNormEncoder {
            return post_norm::validate_structure(self, context, formats);
        }
        if self.post_norm.is_some() {
            return Err(refusal(
                "the post-norm block is not admitted under this profile",
            ));
        }
        // **Gemma 4's text decoder is held to its own table** (ADR-0016 amendment of 2026-12-02): its block decides its
        // sources, its regions and its layout; it has no layer records. Its block belongs to it alone.
        if profile_kind == ResidentProfileKind::Gemma4Text {
            return gemma4::validate_structure(self, context, formats);
        }
        if self.gemma4.is_some() {
            return Err(refusal(
                "the Gemma 4 text block is not admitted under this profile",
            ));
        }
        // **VoxCPM2 is held to its own table** (ADR-0016 amendment of 2026-12-18): its block and the one placement rule
        // decide its sources and its layout; it has no layer records and no regions. Its block belongs to it alone.
        if profile_kind == ResidentProfileKind::VoxCpm2 {
            return voxcpm2::validate_structure(self, context, formats);
        }
        if self.vox.is_some() {
            return Err(refusal(
                "the VoxCPM2 block is not admitted under this profile",
            ));
        }
        // **Muse Glimmer's text decoder is held to its own table** (ADR-0016 amendment of 2026-12-19): its block decides
        // its sources, its regions and its layout; it has no layer records. Its block belongs to it alone.
        if profile_kind == ResidentProfileKind::MuseGlimmerText {
            return muse_glimmer::validate_structure(self, context, formats);
        }
        if self.muse_glimmer.is_some() {
            return Err(refusal(
                "the Muse Glimmer text block is not admitted under this profile",
            ));
        }
        // **Whisper is held to its own table** (ADR-0016 amendment of 2026-10-27): the speech block
        // decides its shape, sources, layers and regions, and no rule below applies to it.
        if profile_kind == ResidentProfileKind::WhisperEncoderDecoder {
            if self.model_snapshot_hash != *context.expected_model_snapshot
                || context.manifest.is_some_and(|manifest| {
                    manifest.profile != context.profile.descriptor()
                        || self.schedule_class != manifest.schedule_class
                })
            {
                return Err(refusal("resident metadata identity is inconsistent"));
            }
            return speech::validate_structure(self, context, formats);
        }
        // **A voice is held to its own table** (ADR-0016 amendment of 2026-11-01): the voice block
        // decides its sources; it has no layers, no regions and no seat.
        if profile_kind == ResidentProfileKind::PiperVits {
            if self.model_snapshot_hash != *context.expected_model_snapshot
                || context.manifest.is_some_and(|manifest| {
                    manifest.profile != context.profile.descriptor()
                        || self.schedule_class != manifest.schedule_class
                })
            {
                return Err(refusal("resident metadata identity is inconsistent"));
            }
            return voice::validate_structure(self, context, formats);
        }
        // **A vision tower is held to its own table** (ADR-0016 amendment of 2026-11-01, ADR-0065):
        // the vision block decides its sources; it has no layers and no regions.
        if profile_kind == ResidentProfileKind::QwenVisionTower {
            if self.model_snapshot_hash != *context.expected_model_snapshot
                || context.manifest.is_some_and(|manifest| {
                    manifest.profile != context.profile.descriptor()
                        || self.schedule_class != manifest.schedule_class
                })
            {
                return Err(refusal("resident metadata identity is inconsistent"));
            }
            return vision::validate_structure(self, context, formats);
        }
        // **A routed-experts model is held to its own table** (ADR-0016 amendment of 2026-11-05):
        // the routed block and the shape decide its sources, layers and regions, its binding schema
        // is `decode-routed` and its schedule class 4.
        if profile_kind == ResidentProfileKind::RoutedExperts {
            return moe::validate_structure(self, context, formats);
        }
        // **A routed-stream model is held to its own table** (ADR-0016 amendment of 2026-11-12):
        // the stream block and the closed shape decide its sources, layers and regions, its binding
        // schema is `decode-routed-stream` and its schedule class 5.
        if profile_kind == ResidentProfileKind::RoutedStream {
            return stream::validate_structure(self, context, formats);
        }
        // **Qwen3-ASR is held to the dense `qwen3` table for its decoder and to the audio block
        // for its tower** (ADR-0016 amendment of 2026-11-05).
        if profile_kind == ResidentProfileKind::Qwen3Asr {
            if self.model_snapshot_hash != *context.expected_model_snapshot
                || context.manifest.is_some_and(|manifest| {
                    manifest.profile != context.profile.descriptor()
                        || self.schedule_class != manifest.schedule_class
                })
            {
                return Err(refusal("resident metadata identity is inconsistent"));
            }
            return asr::validate_structure(self, context, formats);
        }
        if self.audio.is_some() {
            return Err(refusal(
                "the audio block is not admitted under this profile",
            ));
        }
        if self.speech.is_some() {
            return Err(refusal(
                "the speech block is not admitted under this profile",
            ));
        }
        if self.voice.is_some() {
            return Err(refusal(
                "the voice block is not admitted under this profile",
            ));
        }
        if self.vision.is_some() {
            return Err(refusal(
                "the vision block is not admitted under this profile",
            ));
        }
        validate_attention_kinds(self, profile_kind)?;
        if self.model_snapshot_hash != *context.expected_model_snapshot
            || context.manifest.is_some_and(|manifest| {
                manifest.profile != context.profile.descriptor()
                    || self.schedule_class != manifest.schedule_class
            })
            || self.schedule_class != expected_schedule_class(profile_kind)
        {
            return Err(refusal("resident metadata identity is inconsistent"));
        }
        validate_shape(self, profile_kind)?;
        validate_sources(self, context, profile_kind, formats)?;
        validate_layers(self, profile_kind)?;
        let layout = validate_constructor_layout(self, profile_kind)?;
        validate_regions(self, profile_kind)?;
        Ok(layout)
    }

    fn validate_manifest_section(
        &self,
        context: &ResidentMetadataContext<'_>,
        length: usize,
        bytes: &[u8],
        metadata_offset: u64,
    ) -> ExecutionArtifactResult<()> {
        if length > MAX_RESIDENT_PROFILE_METADATA_BYTES || bytes.len() != length {
            return Err(refusal("resident metadata length is invalid"));
        }
        let manifest = context
            .manifest
            .ok_or_else(|| refusal("finalized manifest is required"))?;
        let sections = &manifest.sections;
        let mut metadata_section = None;
        let mut metadata_section_count = 0;
        for candidate in sections {
            if candidate.kind == METADATA_SECTION_KIND {
                metadata_section = Some(candidate);
                metadata_section_count += 1;
            }
        }
        let section = metadata_section.ok_or_else(|| refusal("metadata section is missing"))?;
        if metadata_section_count != 1
            || section.span as usize >= manifest.spans.len()
            || section.alignment != 8
            || section.length != length as u64
            || manifest
                .spans
                .get(section.span as usize)
                .is_none_or(|span| span.kind != CONSTANTS_SPAN_KIND)
        {
            return Err(refusal("metadata section descriptor is invalid"));
        }
        if section.offset != metadata_offset
            || manifest
                .spans
                .get(section.span as usize)
                .is_none_or(|span| span.length != metadata_offset.saturating_add(length as u64))
        {
            return Err(refusal("metadata section placement is invalid"));
        }
        let expected_hash = ContentHash::new(
            tenta_core_types::SchemaId::new("tentaforge-model-section", 1)
                .map_err(|_| refusal("metadata section schema is invalid"))?,
            Sha256::digest(bytes).into(),
        );
        if section.hash != expected_hash {
            return Err(refusal("metadata section hash does not match"));
        }
        Ok(())
    }
}

fn validate_external_context(
    context: &ResidentMetadataContext<'_>,
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<()> {
    // A Whisper GGML file is not a GGUF: it is admitted under its own domain.
    let nano = profile == ResidentProfileKind::NemoChonkNano;
    let admitted = context.admitted_source.identity.domain().name();
    let nano_domains = ["gguf-set", NEMOCHONK_RELEASE_SOURCE];
    let own = nano_domains
        .into_iter()
        .find(|own| nano && *own == admitted);
    let source_domain = if let Some(own) = own {
        own
    } else if profile == ResidentProfileKind::WhisperEncoderDecoder {
        WHISPER_SOURCE_DOMAIN
    } else if profile == ResidentProfileKind::PiperVits {
        VOICE_SOURCE_DOMAIN
    } else {
        "gguf-artifact"
    };
    if context.admitted_source.length == 0
        || context.admitted_source.identity.domain().name() != source_domain
        || SchemaId::of_source(source_domain).ok().as_ref()
            != Some(context.admitted_source.identity.domain())
        || is_zero(context.admitted_source.identity.digest())
        || context.expected_model_snapshot.domain().name() != "model-snapshot"
        || context.expected_model_snapshot.domain().version() != (if nano { 2 } else { 1 })
        || is_zero(context.expected_model_snapshot.digest())
        || context.expected_binding_schema.id.is_empty()
        || context.expected_binding_schema.version == 0
        || is_zero(context.expected_binding_schema.hash.digest())
    {
        return Err(refusal("external identity input is not authenticated"));
    }
    if let Some(manifest) = context.manifest {
        if manifest.binding_schema_id != context.expected_binding_schema.id
            || manifest.binding_schema_version != context.expected_binding_schema.version
            || manifest.binding_schema_hash != context.expected_binding_schema.hash
            || manifest.model_snapshot_hash != *context.expected_model_snapshot
        {
            return Err(refusal("external identity input is not authenticated"));
        }
        let expected_length = manifest.encoded_len_bounded(MAX_RESIDENT_PROFILE_METADATA_BYTES)?;
        let manifest_bytes = manifest.encode()?;
        if manifest_bytes.len() != expected_length {
            return Err(refusal("manifest encoded length is inconsistent"));
        }
    }
    Ok(())
}

fn validate_attention_kinds(
    metadata: &ResidentMetadata,
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<()> {
    if profile == ResidentProfileKind::GemmaEmbedding2 {
        if metadata.metadata_version != 2
            || metadata.attention_kinds.as_slice() != GEMMA_EMBEDDING2_ATTENTION_KINDS
            || metadata.embedding_scale_bits != 0x41b504f3
            || metadata.per_layer_input != 512
        {
            return Err(refusal(
                "Gemma attention kinds or input scales are not canonical",
            ));
        }
    } else if metadata.metadata_version != 1
        || !metadata.attention_kinds.is_empty()
        || metadata.embedding_scale_bits != 1.0_f32.to_bits()
        || metadata.per_layer_input != 0
    {
        return Err(refusal(
            "resident metadata extension is not admitted under this profile",
        ));
    }
    Ok(())
}

/// **The two closed shapes of the dense native profile** (`DenseNative`, kind 0): the Bielik 7B and 11B. A backend that serves the
/// profile recognises its shape by these, not by a copy of the figures.
#[must_use]
pub fn dense_native_shapes() -> [ModelShape; 2] {
    let dense_7b = ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 40,
        hidden: 4096,
        feed_forward: 11264,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        kv_elements: 1024,
        rotary_dim: 128,
        rope_base: 1_000_000.0,
        epsilon: 1.0e-5,
        context: 32768,
        vocabulary: 32128,
        recurrence: None,
    };
    let dense_11b = ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 50,
        hidden: 4096,
        feed_forward: 14336,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        kv_elements: 1024,
        rotary_dim: 128,
        rope_base: 1_000_000.0,
        epsilon: 1.0e-5,
        context: 32768,
        vocabulary: 32128,
        recurrence: None,
    };
    [dense_7b, dense_11b]
}

/// **The closed shapes [`validate_shape`] admits under the profiles whose rule is this module's**: the dense native
/// pair, the mixed 27B, the `qwen3` identities, the small Qwen3.5 hybrids, the Llama bidirectional encoders and
/// EmbeddingGemma 2.
struct ProfileShapes {
    dense_7b: ModelShape,
    dense_11b: ModelShape,
    mixed: ModelShape,
    qwen3: [ModelShape; 5],
    qwen35: [ModelShape; 3],
    llama_bidirectional: ModelShape,
    gemma: ModelShape,
}

fn profile_shapes() -> ProfileShapes {
    let [dense_7b, dense_11b] = dense_native_shapes();
    let mixed = ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 64,
        hidden: 5120,
        feed_forward: 17408,
        query_heads: 24,
        kv_heads: 4,
        head_dim: 256,
        kv_elements: 1024,
        rotary_dim: 64,
        rope_base: 10_000_000.0,
        epsilon: 1.0e-6,
        context: 262144,
        vocabulary: 248320,
        recurrence: Some(RecurrenceShape {
            gdp: None,
            state: 128,
            key_heads: 16,
            value_heads: 48,
            conv_kernel: 4,
            full_attention_interval: 4,
        }),
    };
    // The admitted dense `qwen3` identities (ADR-0016 amendments of 2026-10-04 and 2026-10-06):
    // one closed shape per model, rotary base and context included. The two published `Q5_K_M`
    // files, and the files converted to `Q8_0` from pinned safetensors releases; Qwen3-Reranker
    // 0.6B has the same shape in both forms.
    let qwen3 = |layers: usize,
                 hidden: usize,
                 feed_forward: usize,
                 query_heads: usize,
                 vocabulary: usize,
                 context: usize,
                 rope_base: f32| ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers,
        hidden,
        feed_forward,
        query_heads,
        kv_heads: 8,
        head_dim: 128,
        kv_elements: 1024,
        rotary_dim: 128,
        rope_base,
        epsilon: 1.0e-6,
        context,
        vocabulary,
        recurrence: None,
    };
    let qwen3_shapes = [
        // Jina embeddings v5 small, published `Q5_K_M`.
        qwen3(28, 1024, 3072, 16, 151_936, 40_960, 3_500_000.0),
        // Qwen3-Reranker 0.6B, published `Q5_K_M` and converted `Q8_0`.
        qwen3(28, 1024, 3072, 16, 151_669, 40_960, 1_000_000.0),
        // Jina embeddings v5 small (retrieval, text matching, the MLX repository), converted.
        qwen3(28, 1024, 3072, 16, 151_936, 32_768, 3_500_000.0),
        // jina-reranker-v3 and its MLX repository, converted.
        qwen3(28, 1024, 3072, 16, 151_936, 131_072, 1_000_000.0),
        // Qwen3-Reranker 4B, converted: 32 query heads of 128 over 8 key-value heads.
        qwen3(36, 2560, 9728, 32, 151_669, 40_960, 1_000_000.0),
    ];
    // The small Qwen3.5 hybrids (ADR-0016 amendment of 2026-10-06): the 27B's block, attention and
    // recurrence geometry read from the file — one closed shape per pinned model.
    let qwen35 = |layers: usize,
                  hidden: usize,
                  feed_forward: usize,
                  query_heads: usize,
                  kv_heads: usize,
                  value_heads: usize| ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers,
        hidden,
        feed_forward,
        query_heads,
        kv_heads,
        head_dim: 256,
        kv_elements: kv_heads * 256,
        rotary_dim: 64,
        rope_base: 10_000_000.0,
        epsilon: 1.0e-6,
        context: 262_144,
        vocabulary: 248_320,
        recurrence: Some(RecurrenceShape {
            gdp: None,
            state: 128,
            key_heads: 16,
            value_heads,
            conv_kernel: 4,
            full_attention_interval: 4,
        }),
    };
    let qwen35_shapes = [
        // Qwen3.5-0.8B: 8 query heads over 2 key-value heads, 16 recurrent value heads.
        qwen35(24, 1024, 3584, 8, 2, 16),
        // Qwen3.5-4B: 16 query heads over 4, 32 recurrent value heads over 16 key heads.
        qwen35(32, 2560, 9216, 16, 4, 32),
        // Qwen 3.8 27B in the stock `Q4_K_M` mix (ADR-0016 amendment of 2026-10-17, TF-P02-096):
        // the mixed profile's shape, with its own untied head.
        mixed,
    ];
    // The Llama bidirectional encoders' one closed shape (ADR-0016 amendment of 2026-10-07):
    // llama-nemotron-embed-1b-v2 and llama-nemotron-rerank-1b-v2 declare it alike. 32 query heads
    // of 64 over 8 key-value heads, so a 512-element cache row, and the rotary over the whole head
    // at base 5e5; the Llama-3 scaling is the `rope_freqs.weight` constant, not a shape field.
    let llama_bidirectional = ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 16,
        hidden: 2048,
        feed_forward: 8192,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 64,
        kv_elements: 512,
        rotary_dim: 64,
        rope_base: 500_000.0,
        epsilon: 1.0e-5,
        context: 131_072,
        vocabulary: 128_256,
        recurrence: None,
    };
    let gemma = ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 24,
        hidden: 512,
        feed_forward: 2048,
        query_heads: 4,
        kv_heads: 1,
        head_dim: 512,
        kv_elements: 512,
        rotary_dim: 512,
        rope_base: 1_000_000.0,
        epsilon: 1.0e-6,
        context: 262_144,
        vocabulary: 262_144,
        recurrence: None,
    };
    ProfileShapes {
        dense_7b,
        dense_11b,
        mixed,
        qwen3: qwen3_shapes,
        qwen35: qwen35_shapes,
        llama_bidirectional,
        gemma,
    }
}

/// **Every closed shape a registered decoder or encoder profile admits**, named: the shapes of this module's rule, the
/// routed experts, Qwen3-ASR's decoder, Qwen3.8-Flash-Next and Gemma 4's text decoders. What a pool and a working set are
/// priced over; a test holds every one of them to its figures.
///
/// # Errors
///
/// None for the admitted files' figures (Gemma 4's table's own refusals otherwise).
pub fn registered_shapes() -> ExecutionArtifactResult<Vec<(&'static str, ModelShape)>> {
    let shapes = profile_shapes();
    let mut named = vec![
        ("bielik-7b", shapes.dense_7b),
        ("bielik-11b", shapes.dense_11b),
        ("qwen38-27b-mixed", shapes.mixed),
        ("jina-v5-small", shapes.qwen3[0]),
        ("qwen3-reranker-0.6b", shapes.qwen3[1]),
        ("jina-v5-small-mlx", shapes.qwen3[2]),
        ("jina-reranker-v3", shapes.qwen3[3]),
        ("qwen3-reranker-4b", shapes.qwen3[4]),
        ("qwen35-0.8b", shapes.qwen35[0]),
        ("qwen35-4b", shapes.qwen35[1]),
        ("qwen38-27b", shapes.qwen35[2]),
        ("llama-bidirectional-1b", shapes.llama_bidirectional),
        ("embeddinggemma2", shapes.gemma),
        ("olmoe-1b-7b", crate::moe_shapes()[0]),
        ("qwen3-asr-1.7b", crate::asr_shapes()[0]),
        ("qwen38-flash-next", crate::flash_next_shape()),
    ];
    named.extend(
        crate::GEMMA4_TEXT_SHAPE_NAMES
            .into_iter()
            .zip(crate::gemma4_text_shapes()?)
            .map(|(name, (shape, _))| (name, shape)),
    );
    Ok(named)
}

fn validate_shape(
    metadata: &ResidentMetadata,
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<()> {
    let ProfileShapes {
        dense_7b,
        dense_11b,
        mixed,
        qwen3: qwen3_shapes,
        qwen35: qwen35_shapes,
        llama_bidirectional,
        gemma,
    } = profile_shapes();
    let expected = match profile {
        ResidentProfileKind::GemmaEmbedding2
            if metadata.architecture_name == "gemma-embedding2" =>
        {
            (metadata.shape == gemma).then_some(&metadata.shape)
        }
        ResidentProfileKind::Qwen35Hybrid if metadata.architecture_name == "qwen35" => {
            qwen35_shapes
                .contains(&metadata.shape)
                .then_some(&metadata.shape)
        }
        ResidentProfileKind::Qwen3Dense if metadata.architecture_name == "qwen3" => qwen3_shapes
            .contains(&metadata.shape)
            .then_some(&metadata.shape),
        ResidentProfileKind::LlamaBidirectional if metadata.architecture_name == "llama" => {
            (metadata.shape == llama_bidirectional).then_some(&metadata.shape)
        }
        ResidentProfileKind::DenseNative if metadata.architecture_name == "llama" => {
            if metadata.shape == dense_7b || metadata.shape == dense_11b {
                Some(&metadata.shape)
            } else {
                None
            }
        }
        ResidentProfileKind::Qwen38Mixed
        | ResidentProfileKind::Qwen36Nvfp4Mixed
        | ResidentProfileKind::Qwen38Mxfp4
            if metadata.architecture_name == "qwen35" =>
        {
            (metadata.shape == mixed).then_some(&metadata.shape)
        }
        _ => None,
    };
    let Some(shape) = expected else {
        return Err(refusal("resident architecture or shape is not admitted"));
    };
    let (rope, epsilon) = match profile {
        ResidentProfileKind::DenseNative => (0x49742400, 0x3727c5ac),
        // The rotary base is part of each closed shape above.
        ResidentProfileKind::Qwen3Dense => (shape.rope_base.to_bits(), 0x358637bd),
        ResidentProfileKind::Qwen38Mixed
        | ResidentProfileKind::Qwen36Nvfp4Mixed
        | ResidentProfileKind::Qwen38Mxfp4
        | ResidentProfileKind::Qwen35Hybrid => (0x4b189680, 0x358637bd),
        // 5e5 and 1e-5.
        ResidentProfileKind::LlamaBidirectional => (0x48f42400, 0x3727c5ac),
        ResidentProfileKind::GemmaEmbedding2 => (0x49742400, 0x358637bd),
        // Whisper is admitted by `speech::validate_structure` and never reaches this table.
        ResidentProfileKind::WhisperEncoderDecoder
        | ResidentProfileKind::PiperVits
        | ResidentProfileKind::QwenVisionTower
        | ResidentProfileKind::RoutedExperts
        | ResidentProfileKind::RoutedStream
        | ResidentProfileKind::PostNormEncoder
        | ResidentProfileKind::Gemma4Text
        | ResidentProfileKind::VoxCpm2
        | ResidentProfileKind::MuseGlimmerText
        | ResidentProfileKind::NemoChonkNano
        | ResidentProfileKind::NemoChonkVision
        | ResidentProfileKind::Qwen3Asr => {
            return Err(refusal("the speech profile has its own shape rule"));
        }
    };
    if metadata.shape.rope_base.to_bits() != rope
        || metadata.shape.epsilon.to_bits() != epsilon
        || shape.layers == 0
        || shape.context == 0
        || shape.vocabulary == 0
        || shape.rotary_dim > shape.head_dim
        || shape.rotary_dim % 2 != 0
        || shape.kv_heads.checked_mul(shape.head_dim) != Some(shape.kv_elements)
    {
        return Err(refusal("resident shape scalar is invalid"));
    }
    match (profile, &metadata.shape.recurrence) {
        (
            ResidentProfileKind::DenseNative
            | ResidentProfileKind::Qwen3Dense
            | ResidentProfileKind::LlamaBidirectional
            | ResidentProfileKind::GemmaEmbedding2,
            None,
        ) => Ok(()),
        (
            ResidentProfileKind::Qwen38Mixed
            | ResidentProfileKind::Qwen36Nvfp4Mixed
            | ResidentProfileKind::Qwen38Mxfp4,
            Some(recurrence),
        ) if recurrence.state == 128
            && recurrence.key_heads == 16
            && recurrence.value_heads == 48
            && recurrence.conv_kernel == 4
            && recurrence.full_attention_interval == 4 =>
        {
            Ok(())
        }
        // The closed shapes above fix the hybrid's recurrence; only its presence is asked here.
        (ResidentProfileKind::Qwen35Hybrid, Some(_)) => Ok(()),
        _ => Err(refusal("resident recurrence is invalid")),
    }
}

fn validate_sources(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    profile: ResidentProfileKind,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<()> {
    if metadata.sources.is_empty() || metadata.sources.len() > MAX_SOURCES {
        return Err(refusal("source count is invalid"));
    }
    let form = qwen3_form(metadata, profile);
    let expected_names = expected_source_names(
        metadata.shape.layers as u32,
        profile,
        form,
        ties_head_for(profile, &metadata.shape),
        &|name| source_index(metadata, name).is_ok(),
    )?;
    if metadata.sources.len() != expected_names.len() {
        return Err(refusal("source count does not match shape"));
    }
    for pair in metadata.sources.windows(2) {
        let Some(left) = pair.first() else {
            return Err(refusal("source order is invalid"));
        };
        let Some(right) = pair.get(1) else {
            return Err(refusal("source order is invalid"));
        };
        if left.name.as_bytes().cmp(right.name.as_bytes()) != Ordering::Less {
            return Err(refusal("source order or duplicate is invalid"));
        }
    }
    let mut source_ranges =
        try_vec_with_capacity(metadata.sources.len(), "source range allocation failed")?;
    for (source, expected_name) in metadata.sources.iter().zip(expected_names.iter()) {
        if &source.name != expected_name {
            return Err(refusal("source name set is not canonical"));
        }
        let source_end = source
            .source_byte_offset
            .checked_add(source.source_byte_length)
            .filter(|end| *end <= context.admitted_source.length)
            .ok_or_else(|| refusal("source identity or bounds are invalid"))?;
        if source.name.is_empty()
            || source.name.len() > 256
            || source.source_dimensions.is_empty()
            || source.source_dimensions.len() > 8
            || source.source_artifact_hash != context.admitted_source.identity
            || source.source_content_hash.domain().name() != "tentaforge-model-source"
            || source.source_content_hash.domain().version() != SchemaId::SOURCE_DIGEST_VERSION
            || is_zero(source.source_content_hash.digest())
        {
            return Err(refusal("source identity or bounds are invalid"));
        }
        let expected = expected_source(metadata, source, profile, formats)?;
        if source.source_dimensions != expected.dimensions
            || source.source_encoding != expected.source_encoding
            || source.destination_encoding != expected.destination_encoding
            || source.destination_rows != expected.destination_rows
            || source.destination_columns != expected.destination_columns
            || source.destination_groups != expected.destination_groups
            || source.destination_group_shift != expected.destination_group_shift
            || source.destination_row_padding != expected.destination_row_padding
            || source.destination_block_bytes != expected.destination_block_bytes
            || source.destination_alignment != expected.destination_alignment
            || source.source_byte_length != expected.source_byte_length
            || source.destination_length != expected.destination_length
        {
            return Err(refusal("source encoding or layout is invalid"));
        }
        source_ranges.push((source.source_byte_offset, source_end));
    }
    source_ranges.sort_unstable_by_key(|(offset, _)| *offset);
    for pair in source_ranges.windows(2) {
        let [left, right] = pair else { continue };
        if left.1 > right.0 {
            return Err(refusal("source ranges overlap"));
        }
    }
    Ok(())
}

struct ExpectedSource {
    dimensions: Vec<u64>,
    source_encoding: u32,
    destination_encoding: u32,
    source_byte_length: u64,
    destination_rows: u32,
    destination_columns: u32,
    destination_groups: u32,
    destination_group_shift: u32,
    destination_row_padding: u32,
    destination_block_bytes: u32,
    destination_alignment: u64,
    destination_length: u64,
}

/// **Which form of a dense `qwen3` file this is** (ADR-0016 amendments of 2026-10-06 and
/// 2026-10-07): a file converted from a pinned 16-bit release stores its embedding — and every
/// matrix — as `Q8_0`; one converted exactly from a pinned MLX release stores them as MLX affine
/// codes with their scales and biases beside them; a published `Q5_K_M` file stores the embedding
/// as `Q6_K`; one converted from a 16-bit release kept as released (`Qwen3Reranker4BBf16`, owner
/// decision of 2026-12-02) stores its embedding and every matrix as `BF16`. The shape cannot tell
/// them apart (the 0.6B reranker has one shape in two forms), the embedding's declared encoding
/// can, and every other tensor is then held to that one form. Which backend loads a `BF16` file is
/// the producer's declaration, not this description's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Qwen3Form {
    Published,
    Converted,
    ConvertedBf16,
    Affine,
}

fn qwen3_form(metadata: &ResidentMetadata, profile: ResidentProfileKind) -> Qwen3Form {
    // The Gemma text encoder reads MLX affine files too (TF-P02-089): its form is the embedding's,
    // exactly as the dense `qwen3` profile's is. Any other file of it is `Published`, which its own
    // checks hold to the `Q8_0` and K-quant encodings.
    if profile == ResidentProfileKind::GemmaEmbedding2 {
        return match metadata
            .sources
            .iter()
            .find(|candidate| candidate.name == "token_embd.weight")
            .map(|embedding| embedding.source_encoding)
        {
            Some(MLX_AFFINE_SOURCE) => Qwen3Form::Affine,
            _ => Qwen3Form::Published,
        };
    }
    if profile != ResidentProfileKind::Qwen3Dense {
        return Qwen3Form::Published;
    }
    match metadata
        .sources
        .iter()
        .find(|candidate| candidate.name == "token_embd.weight")
        .map(|embedding| embedding.source_encoding)
    {
        Some(9) => Qwen3Form::Converted,
        Some(1) => Qwen3Form::ConvertedBf16,
        Some(MLX_AFFINE_SOURCE) => Qwen3Form::Affine,
        _ => Qwen3Form::Published,
    }
}

/// **Whether a source record is an MLX affine weight's scales or biases** (ADR-0016 amendment of
/// 2026-10-07, MLX serving): a record of the file's scale dtype (fixed code 0, 1 or 2) that names
/// the affine destination of its codes and owns none of its bytes. The one reading of the rule:
/// the producer, the codec and every engine skip such a record where they walk destinations.
#[must_use]
pub fn is_affine_sidecar(source: &ResidentMetadataSource) -> bool {
    source.destination_encoding == MLX_AFFINE_RESIDENT && matches!(source.source_encoding, 0..=2)
}

/// The two sidecars an affine codes record named `<base>.weight` reads: `<base>.scales` and
/// `<base>.biases`.
#[must_use]
pub fn affine_sidecar_names(codes: &str) -> Option<(String, String)> {
    let base = codes.strip_suffix(".weight")?;
    Some((format!("{base}.scales"), format!("{base}.biases")))
}

/// **The affine setting of a codes record**, from its own dimensions and its scales' (ADR-0016
/// amendment of 2026-10-07, MLX serving): bits from the words a row holds over the declared width
/// `columns`, the group from the scales a row holds. Refused unless both are MLX's own.
pub fn affine_setting(
    columns: u64,
    codes_dimensions: &[u64],
    scale_dimensions: &[u64],
) -> ExecutionArtifactResult<AffineResident> {
    let ([words, rows], [groups, scale_rows]) = (codes_dimensions, scale_dimensions) else {
        return Err(refusal("affine record dimensions are invalid"));
    };
    if columns == 0
        || *groups == 0
        || rows != scale_rows
        || words.checked_mul(32).is_none_or(|bits| bits % columns != 0)
        || !columns.is_multiple_of(*groups)
    {
        return Err(refusal("affine record dimensions are invalid"));
    }
    let bits = u32::try_from(words * 32 / columns)
        .map_err(|_| refusal("affine record dimensions are invalid"))?;
    let group = usize::try_from(columns / groups)
        .map_err(|_| refusal("affine record dimensions are invalid"))?;
    AffineResident::new(bits, group).map_err(|_| refusal("affine setting is not admitted"))
}

/// **What an affine form's record must be**: its codes (`.weight`, code 184) owning the D3
/// destination at the profile row its setting names, or one of its two sidecars (`.scales`,
/// `.biases`) owning no destination bytes (ADR-0016 amendment of 2026-10-07, MLX serving).
/// `None` for a record of another kind (a norm).
fn expected_affine_source(
    metadata: &ResidentMetadata,
    source: &ResidentMetadataSource,
    formats: &[ResidentFormatRecipe],
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<Option<ExpectedSource>> {
    let Some((base, part)) = source.name.rsplit_once('.') else {
        return Ok(None);
    };
    let codes_name = format!("{base}.weight");
    let (logical, encoding) =
        expected_source_dimensions(&codes_name, &metadata.shape, Qwen3Form::Affine, profile)?;
    if encoding != MLX_AFFINE_SOURCE {
        return Ok(None);
    }
    let (&columns, &rows) = match logical.as_slice() {
        [columns, rows] => (columns, rows),
        _ => return Err(refusal("affine logical dimensions are invalid")),
    };
    let scales_name = format!("{base}.scales");
    let scales = metadata
        .sources
        .get(source_index(metadata, &scales_name)?)
        .ok_or_else(|| refusal("affine scales are missing"))?;
    let biases = metadata
        .sources
        .get(source_index(metadata, &format!("{base}.biases"))?)
        .ok_or_else(|| refusal("affine biases are missing"))?;
    let scale_width = match scales.source_encoding {
        0 => 4_u64,
        1 | 2 => 2,
        _ => return Err(refusal("affine scale encoding is invalid")),
    };
    if biases.source_encoding != scales.source_encoding
        || biases.source_dimensions != scales.source_dimensions
    {
        return Err(refusal("affine scales and biases disagree"));
    }
    let codes_dimensions: &[u64] = if part == "weight" {
        &source.source_dimensions
    } else {
        &metadata
            .sources
            .get(source_index(metadata, &codes_name)?)
            .ok_or_else(|| refusal("affine codes are missing"))?
            .source_dimensions
    };
    if codes_dimensions.get(1) != Some(&rows) {
        return Err(refusal("affine record dimensions are invalid"));
    }
    let layout = affine_setting(columns, codes_dimensions, &scales.source_dimensions)?;
    let words = *codes_dimensions
        .first()
        .ok_or_else(|| refusal("affine record dimensions are invalid"))?;
    let groups = columns / layout.group() as u64;
    let to_u32 =
        |value: u64| u32::try_from(value).map_err(|_| refusal("affine field exceeds limit"));
    match part {
        "weight" => {
            let step = layout.step_bytes() as u64;
            // **The setting is admitted only under the profile row that names it**: its prefix,
            // its codes and its step, with every other field of the D3 layout.
            let row = formats.iter().any(|format| {
                format.source_encoding == MLX_AFFINE_SOURCE
                    && format.destination_encoding == MLX_AFFINE_RESIDENT
                    && format.block_elements == AFFINE_STEP_COLUMNS as u32
                    && u64::from(format.block_bytes) == step
                    && format.interleave_rows == INTERLEAVE_ROWS as u32
                    && format.row_padding_multiple == AFFINE_ROW_PADDING as u32
                    && format.scale_prefix_bytes as usize == layout.header_bytes()
                    && format.value_bytes as usize == layout.code_bytes()
                    && format.padding_byte == 0
                    && format.group_shift == 5
            });
            if !row || columns % AFFINE_STEP_COLUMNS as u64 != 0 {
                return Err(refusal("affine setting has no profile row"));
            }
            let padded = round_up(rows, AFFINE_ROW_PADDING as u64)?;
            let destination_length = padded
                .checked_mul(columns / AFFINE_STEP_COLUMNS as u64)
                .and_then(|value| value.checked_mul(step))
                .ok_or_else(|| refusal("affine destination length overflow"))?;
            Ok(Some(ExpectedSource {
                dimensions: try_dimensions(&[words, rows])?,
                source_encoding: MLX_AFFINE_SOURCE,
                destination_encoding: MLX_AFFINE_RESIDENT,
                source_byte_length: words
                    .checked_mul(rows)
                    .and_then(|value| value.checked_mul(4))
                    .ok_or_else(|| refusal("affine source length overflow"))?,
                destination_rows: to_u32(padded)?,
                destination_columns: to_u32(columns)?,
                destination_groups: to_u32(rows.div_ceil(INTERLEAVE_ROWS as u64))?,
                destination_group_shift: 5,
                destination_row_padding: to_u32(padded - rows)?,
                destination_block_bytes: to_u32(step)?,
                destination_alignment: 256,
                destination_length,
            }))
        }
        "scales" | "biases" => Ok(Some(ExpectedSource {
            dimensions: try_dimensions(&[groups, rows])?,
            source_encoding: scales.source_encoding,
            destination_encoding: MLX_AFFINE_RESIDENT,
            source_byte_length: groups
                .checked_mul(rows)
                .and_then(|value| value.checked_mul(scale_width))
                .ok_or_else(|| refusal("affine sidecar length overflow"))?,
            destination_rows: 0,
            destination_columns: 0,
            destination_groups: 0,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: 0,
            destination_alignment: 256,
            destination_length: 0,
        })),
        _ => Err(refusal("affine record name is not admitted")),
    }
}

fn try_dimensions(values: &[u64]) -> ExecutionArtifactResult<Vec<u64>> {
    let mut result = try_vec_with_capacity(values.len(), "source dimension allocation failed")?;
    result.extend_from_slice(values);
    Ok(result)
}

fn expected_source(
    metadata: &ResidentMetadata,
    source: &ResidentMetadataSource,
    profile: ResidentProfileKind,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<ExpectedSource> {
    let form = qwen3_form(metadata, profile);
    if form == Qwen3Form::Affine
        && let Some(expected) = expected_affine_source(metadata, source, formats, profile)?
    {
        return Ok(expected);
    }
    let converted = matches!(form, Qwen3Form::Converted | Qwen3Form::ConvertedBf16);
    let (dimensions, source_encoding) =
        expected_source_dimensions(&source.name, &metadata.shape, form, profile)?;
    // **The hybrid's matrices keep the format their file stores them in** (ADR-0016 amendment of
    // 2026-10-06): the pinned `Q4_K_M` files mix `Q4_K`, `Q5_K`, `Q6_K` and `Q8_0` per tensor and
    // per layer, and each backend's product table refuses any other type by tensor and type
    // (ADR-0070), so each matrix's declared encoding is held to the four the profile keeps, and
    // constants to `F32`.
    let source_encoding = if matches!(
        profile,
        ResidentProfileKind::Qwen35Hybrid | ResidentProfileKind::GemmaEmbedding2
    ) && source_encoding != 0
    {
        match source.source_encoding {
            3 | 4 | 9 | Q5_K_SOURCE => source.source_encoding,
            _ => return Err(refusal("hybrid source encoding is invalid")),
        }
    } else if profile == ResidentProfileKind::Qwen36Nvfp4Mixed && source_encoding == 5 {
        // **Each NVFP4-capable matrix keeps the encoding its file stores it in** (ADR-0016
        // amendment of 2026-11-12): NVFP4, `Q8_0`, the release's FP8 E4M3 codes under a channel
        // scale (`fp8-e4m3-channel`) or its BF16 values (owner rule of 2026-11-13).
        match source.source_encoding {
            5 | 9 | 1 | FP8_CHANNEL_SOURCE => source.source_encoding,
            _ => return Err(refusal("NVFP4 source encoding is invalid")),
        }
    } else if profile == ResidentProfileKind::Qwen36Nvfp4Mixed && source_encoding == 9 {
        // A `Q8_0` matrix of the profile (the head, the recurrence gates and output, the
        // embedding) may be the release's BF16 values, and every one but the embedding (a gather)
        // its FP8 channel form.
        match source.source_encoding {
            9 | 1 => source.source_encoding,
            FP8_CHANNEL_SOURCE if source.name != "token_embd.weight" => source.source_encoding,
            _ => return Err(refusal("NVFP4 source encoding is invalid")),
        }
    } else {
        source_encoding
    };
    // A `_M` file stores some matrices one format up. The dense Bielik files do it for V and the
    // down projection; the `qwen3` files for those two and the attention output. Each tensor
    // keeps the format its file declares, so either is admitted there and nowhere else.
    let source_encoding = if source.source_encoding == 4
        && !converted
        && match profile {
            ResidentProfileKind::DenseNative => {
                source.name.ends_with("attn_v.weight") || source.name.ends_with("ffn_down.weight")
            }
            ResidentProfileKind::Qwen3Dense => {
                source.name.ends_with("attn_v.weight")
                    || source.name.ends_with("ffn_down.weight")
                    || source.name.ends_with("attn_output.weight")
            }
            // A converted Llama bidirectional file is `Q8_0` throughout.
            ResidentProfileKind::Qwen38Mixed
            | ResidentProfileKind::Qwen36Nvfp4Mixed
            | ResidentProfileKind::Qwen38Mxfp4
            | ResidentProfileKind::LlamaBidirectional
            | ResidentProfileKind::Qwen35Hybrid
            | ResidentProfileKind::GemmaEmbedding2
            | ResidentProfileKind::WhisperEncoderDecoder
            | ResidentProfileKind::PiperVits
            | ResidentProfileKind::QwenVisionTower
            | ResidentProfileKind::RoutedExperts
            | ResidentProfileKind::RoutedStream
            | ResidentProfileKind::PostNormEncoder
            | ResidentProfileKind::Gemma4Text
            | ResidentProfileKind::VoxCpm2
            | ResidentProfileKind::MuseGlimmerText
            | ResidentProfileKind::NemoChonkNano
            | ResidentProfileKind::NemoChonkVision
            | ResidentProfileKind::Qwen3Asr => false,
        } {
        4
    } else {
        source_encoding
    };
    let destination_encoding =
        expected_destination_encoding(&source.name, source_encoding, profile)?;
    // **A temporary bridge** (owner rule of 2026-11-13): a backend without the native product of an
    // FP8 channel or BF16 matrix of the NVFP4 profile takes it as the resident `Q8_0` step, converted
    // at load, until its kernel lands; every other destination is the native one.
    let destination_encoding = if profile == ResidentProfileKind::Qwen36Nvfp4Mixed
        && matches!(source_encoding, 1 | FP8_CHANNEL_SOURCE)
        && source.destination_encoding == 6
    {
        6
    } else {
        destination_encoding
    };
    let product = dimensions
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
        .ok_or_else(|| refusal("source dimension product overflow"))?;
    let source_byte_length = source_length(product, source_encoding)?;
    if source_encoding == 0 {
        return Ok(ExpectedSource {
            dimensions,
            source_encoding,
            destination_encoding,
            source_byte_length,
            destination_rows: product
                .try_into()
                .map_err(|_| refusal("constant rows exceed limit"))?,
            destination_columns: 1,
            destination_groups: 0,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: 4,
            destination_alignment: 4,
            destination_length: product
                .checked_mul(4)
                .ok_or_else(|| refusal("constant length overflow"))?,
        });
    }
    let columns = *dimensions
        .first()
        .ok_or_else(|| refusal("matrix columns are missing"))?;
    let real_rows = *dimensions
        .get(1)
        .ok_or_else(|| refusal("matrix rows are missing"))?;
    if columns == 0 || real_rows == 0 || columns % 256 != 0 {
        return Err(refusal("matrix dimensions are not block aligned"));
    }
    let (block_bytes, multiple, interleaved) = match profile {
        ResidentProfileKind::DenseNative => {
            (if destination_encoding == 3 { 144 } else { 210 }, 1, false)
        }
        ResidentProfileKind::Qwen38Mixed => match destination_encoding {
            3 => (144, 1, false),
            6 => (272, 128, true),
            7 => (144, 256, true),
            8 => (210, 128, true),
            _ => return Err(refusal("mixed destination encoding is invalid")),
        },
        ResidentProfileKind::Qwen36Nvfp4Mixed => match destination_encoding {
            5 => (144, 128, true),
            6 => (272, 128, true),
            BF16_RESIDENT => (super::BF16_STEP_BYTES as u64, 128, true),
            FP8_CHANNEL_RESIDENT => (super::FP8_CHANNEL_STEP_BYTES as u64, 128, true),
            _ => return Err(refusal("NVFP4 destination encoding is invalid")),
        },
        // ADR-0016 amendment of 2026-10-16: MXFP4 steps and BF16 steps, both interleaved.
        ResidentProfileKind::Qwen38Mxfp4 => match destination_encoding {
            MXFP4_RESIDENT => (super::MXFP4_STEP_BYTES as u64, 128, true),
            BF16_RESIDENT => (super::BF16_STEP_BYTES as u64, 128, true),
            _ => return Err(refusal("MXFP4 destination encoding is invalid")),
        },
        ResidentProfileKind::Qwen3Dense => match destination_encoding {
            6 => (272, 128, true),
            8 => (210, 128, true),
            Q5_K_RESIDENT => (176, 128, true),
            BF16_RESIDENT => (super::BF16_STEP_BYTES as u64, 128, true),
            _ => return Err(refusal("qwen3 destination encoding is invalid")),
        },
        ResidentProfileKind::LlamaBidirectional => match destination_encoding {
            6 => (272, 128, true),
            _ => {
                return Err(refusal(
                    "Llama bidirectional destination encoding is invalid",
                ));
            }
        },
        // The `Q8_0` file's one row, and the K-quant files' three more, with a `Q4_K` embedding the
        // raw row-major code 3 as under the mixed profile.
        ResidentProfileKind::GemmaEmbedding2 => match destination_encoding {
            3 => (144, 1, false),
            6 => (272, 128, true),
            7 => (144, 256, true),
            8 => (210, 128, true),
            Q5_K_RESIDENT => (176, 128, true),
            _ => return Err(refusal("Gemma destination encoding is invalid")),
        },
        ResidentProfileKind::Qwen35Hybrid => match destination_encoding {
            6 => (272, 128, true),
            7 => (144, 256, true),
            8 => (210, 128, true),
            Q5_K_RESIDENT => (176, 128, true),
            _ => return Err(refusal("hybrid destination encoding is invalid")),
        },
        ResidentProfileKind::WhisperEncoderDecoder
        | ResidentProfileKind::PiperVits
        | ResidentProfileKind::QwenVisionTower
        | ResidentProfileKind::RoutedExperts
        | ResidentProfileKind::RoutedStream
        | ResidentProfileKind::PostNormEncoder
        | ResidentProfileKind::Gemma4Text
        | ResidentProfileKind::VoxCpm2
        | ResidentProfileKind::MuseGlimmerText
        | ResidentProfileKind::NemoChonkNano
        | ResidentProfileKind::NemoChonkVision
        | ResidentProfileKind::Qwen3Asr => {
            return Err(refusal("the speech profile has its own source rule"));
        }
    };
    let stored_rows = if interleaved {
        round_up(real_rows, multiple)?
    } else {
        real_rows
    };
    let destination_length = stored_rows
        .checked_mul(columns / 256)
        .and_then(|v| v.checked_mul(block_bytes))
        .ok_or_else(|| refusal("matrix destination length overflow"))?;
    // the resident FP8 channel step ends in its rows' scales, one `f32` a stored row
    let destination_length = if destination_encoding == FP8_CHANNEL_RESIDENT {
        stored_rows
            .checked_mul(4)
            .and_then(|tail| destination_length.checked_add(tail))
            .ok_or_else(|| refusal("matrix destination length overflow"))?
    } else {
        destination_length
    };
    Ok(ExpectedSource {
        dimensions,
        source_encoding,
        destination_encoding,
        source_byte_length,
        destination_rows: stored_rows
            .try_into()
            .map_err(|_| refusal("matrix rows exceed limit"))?,
        destination_columns: columns
            .try_into()
            .map_err(|_| refusal("matrix columns exceed limit"))?,
        destination_groups: real_rows
            .div_ceil(32)
            .try_into()
            .map_err(|_| refusal("matrix groups exceed limit"))?,
        destination_group_shift: if interleaved { 5 } else { 0 },
        destination_row_padding: stored_rows
            .checked_sub(real_rows)
            .ok_or_else(|| refusal("matrix row padding underflow"))?
            .try_into()
            .map_err(|_| refusal("matrix padding exceeds limit"))?,
        destination_block_bytes: block_bytes as u32,
        destination_alignment: 256,
        destination_length,
    })
}

fn expected_source_dimensions(
    name: &str,
    shape: &ModelShape,
    form: Qwen3Form,
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<(Vec<u64>, u32)> {
    let (feed_forward, vocabulary, hidden) = (
        shape.feed_forward as u32,
        shape.vocabulary as u32,
        shape.hidden as u32,
    );
    fn dimensions(values: &[u64]) -> ExecutionArtifactResult<Vec<u64>> {
        let mut result = try_vec_with_capacity(values.len(), "source dimension allocation failed")?;
        result.extend_from_slice(values);
        Ok(result)
    }
    if profile == ResidentProfileKind::Qwen3Dense {
        return qwen3_source_dimensions(name, shape, form);
    }
    if profile == ResidentProfileKind::LlamaBidirectional {
        return llama_bidirectional_source_dimensions(name, shape);
    }
    if profile == ResidentProfileKind::Qwen35Hybrid {
        return qwen35_source_dimensions(name, shape);
    }
    if profile == ResidentProfileKind::GemmaEmbedding2 {
        let (dimensions, encoding) = gemma_source_dimensions(name, shape)?;
        // An MLX affine file stores every matrix as affine codes, at the logical dimensions
        // (`[columns, rows]`); a norm is unchanged.
        return Ok(if form == Qwen3Form::Affine && encoding == 9 {
            (dimensions, MLX_AFFINE_SOURCE)
        } else {
            (dimensions, encoding)
        });
    }
    let prefix = name.strip_prefix("blk.");
    if let Some(rest) = prefix {
        let (_, suffix) = rest
            .split_once('.')
            .ok_or_else(|| refusal("layer source name is malformed"))?;
        let (dimensions, encoding) = match suffix {
            "attn_q.weight" => (
                dimensions(&[
                    hidden as u64,
                    if profile.is_mixed() { 12288 } else { hidden } as u64,
                ])?,
                if profile.is_mixed() { 9 } else { 3 },
            ),
            "attn_k.weight" | "attn_v.weight" => (
                dimensions(&[hidden as u64, 1024])?,
                if profile.is_mixed() { 9 } else { 3 },
            ),
            "attn_output.weight" => (
                dimensions(&[
                    if profile.is_mixed() { 6144 } else { hidden } as u64,
                    hidden as u64,
                ])?,
                if profile.is_mixed() { 4 } else { 3 },
            ),
            "attn_qkv.weight" => (dimensions(&[hidden as u64, 10240])?, 9),
            "attn_gate.weight" => (dimensions(&[hidden as u64, 6144])?, 9),
            "ssm_alpha.weight" | "ssm_beta.weight" => (dimensions(&[hidden as u64, 48])?, 9),
            "ssm_out.weight" => (dimensions(&[6144, hidden as u64])?, 9),
            "ffn_gate.weight" | "ffn_up.weight" => {
                (dimensions(&[hidden as u64, feed_forward as u64])?, 3)
            }
            "ffn_down.weight" => (dimensions(&[feed_forward as u64, hidden as u64])?, 3),
            "attn_norm.weight" | "ffn_norm.weight" | "post_attention_norm.weight" => {
                (dimensions(&[hidden as u64])?, 0)
            }
            "attn_q_norm.weight" | "attn_k_norm.weight" => (
                dimensions(&[if profile.is_mixed() {
                    256_u64
                } else {
                    hidden as u64
                }])?,
                0,
            ),
            "ssm_norm.weight" => (dimensions(&[128])?, 0),
            "ssm_conv1d.weight" => (dimensions(&[4, 10240])?, 0),
            "ssm_a" | "ssm_dt.bias" => (dimensions(&[48])?, 0),
            "attn_q.scale" | "attn_k.scale" | "attn_v.scale" | "attn_output.scale"
            | "ffn_gate.scale" | "ffn_up.scale" | "ffn_down.scale"
                if profile == ResidentProfileKind::Qwen36Nvfp4Mixed =>
            {
                (dimensions(&[1])?, 0)
            }
            "attn_k.cache_scale" | "attn_v.cache_scale" => (dimensions(&[1])?, 0),
            _ => return Err(refusal("source name is not admitted")),
        };
        return Ok((dimensions, nvfp4_source_encoding(suffix, encoding, profile)));
    }
    let (dimensions, encoding) = match name {
        "output.weight" => (dimensions(&[hidden as u64, vocabulary as u64])?, 4),
        "token_embd.weight" => (dimensions(&[hidden as u64, vocabulary as u64])?, 3),
        "output_norm.weight" => (dimensions(&[hidden as u64])?, 0),
        _ => return Err(refusal("source name is not admitted")),
    };
    Ok((dimensions, nvfp4_source_encoding(name, encoding, profile)))
}

/// A `qwen3` source's dimensions, in GGUF order `[columns, rows]`, and the encoding its file
/// stores it in, as the ADR-0016 amendment of 2026-10-04 lists them. The query projection is
/// `16 × 128 = 2048` rows, not doubled: the model has no attention-output gate. The Q/K norms are
/// one head wide. `Q5_K` is the registry's code 120; a matrix stored one format up is admitted by
/// [`expected_source`], not here.
fn qwen3_source_dimensions(
    name: &str,
    shape: &ModelShape,
    form: Qwen3Form,
) -> ExecutionArtifactResult<(Vec<u64>, u32)> {
    let as_u64 = |value: usize| u64::try_from(value).map_err(|_| refusal("shape exceeds limit"));
    let hidden = as_u64(shape.hidden)?;
    let feed_forward = as_u64(shape.feed_forward)?;
    let vocabulary = as_u64(shape.vocabulary)?;
    let head_dim = as_u64(shape.head_dim)?;
    let query_rows = as_u64(shape.query_heads * shape.head_dim)?;
    let key_value_rows = as_u64(shape.kv_elements)?;
    // A converted file stores every matrix as `Q8_0` (ADR-0016 amendment of 2026-10-06), or as
    // `BF16` where it keeps the release as released (owner decision of 2026-12-02), an
    // MLX-converted one as affine codes (amendment of 2026-10-07; these are the logical
    // `[columns, rows]`, the codes' own dimensions are `expected_affine_source`'s); a published
    // `Q5_K_M` file stores the embedding as `Q6_K` and the rest as `Q5_K`, with the promotions
    // `expected_source` admits.
    let (embedding, matrix) = match form {
        Qwen3Form::Converted => (9, 9),
        Qwen3Form::ConvertedBf16 => (1, 1),
        Qwen3Form::Affine => (MLX_AFFINE_SOURCE, MLX_AFFINE_SOURCE),
        Qwen3Form::Published => (4, Q5_K_SOURCE),
    };
    let (values, encoding): ([u64; 2], u32) = match name {
        "token_embd.weight" => ([hidden, vocabulary], embedding),
        "output_norm.weight" => ([hidden, 0], 0),
        _ => {
            let suffix = name
                .strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'))
                .map(|(_, suffix)| suffix)
                .ok_or_else(|| refusal("source name is not admitted"))?;
            match suffix {
                "attn_q.weight" => ([hidden, query_rows], matrix),
                "attn_k.weight" | "attn_v.weight" => ([hidden, key_value_rows], matrix),
                "attn_output.weight" => ([query_rows, hidden], matrix),
                "ffn_gate.weight" | "ffn_up.weight" => ([hidden, feed_forward], matrix),
                "ffn_down.weight" => ([feed_forward, hidden], matrix),
                "attn_norm.weight" | "ffn_norm.weight" => ([hidden, 0], 0),
                "attn_q_norm.weight" | "attn_k_norm.weight" => ([head_dim, 0], 0),
                _ => return Err(refusal("source name is not admitted")),
            }
        }
    };
    let used = if encoding == 0 { 1 } else { 2 };
    let mut dimensions = try_vec_with_capacity(used, "source dimension allocation failed")?;
    dimensions.extend_from_slice(values.get(..used).unwrap_or_default());
    Ok((dimensions, encoding))
}

/// A Llama bidirectional source's dimensions, in GGUF order `[columns, rows]`, and the encoding
/// its converted file stores it in (ADR-0016 amendment of 2026-10-07): every matrix `Q8_0`, the
/// embedding (which is also the head) included, and every norm `F32`. The query projection and
/// the attention output are `query_heads × head_dim` wide, K and V the 512-element cache row.
/// There are no Q/K norms. The rotary divisors are one `F32` per rotary pair: `rotary_dim / 2`,
/// which the closed shape makes `head_dim / 2 = 32`.
fn llama_bidirectional_source_dimensions(
    name: &str,
    shape: &ModelShape,
) -> ExecutionArtifactResult<(Vec<u64>, u32)> {
    let as_u64 = |value: usize| u64::try_from(value).map_err(|_| refusal("shape exceeds limit"));
    let hidden = as_u64(shape.hidden)?;
    let feed_forward = as_u64(shape.feed_forward)?;
    let vocabulary = as_u64(shape.vocabulary)?;
    let query_rows = as_u64(
        shape
            .query_heads
            .checked_mul(shape.head_dim)
            .ok_or_else(|| refusal("query width overflow"))?,
    )?;
    let key_value_rows = as_u64(shape.kv_elements)?;
    let rotary_pairs = as_u64(shape.rotary_dim / 2)?;
    let (values, encoding): ([u64; 2], u32) = match name {
        "token_embd.weight" => ([hidden, vocabulary], 9),
        "output_norm.weight" => ([hidden, 0], 0),
        ROTARY_DIVISORS_SOURCE => ([rotary_pairs, 0], 0),
        _ => {
            let suffix = name
                .strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'))
                .map(|(_, suffix)| suffix)
                .ok_or_else(|| refusal("source name is not admitted"))?;
            match suffix {
                "attn_q.weight" => ([hidden, query_rows], 9),
                "attn_k.weight" | "attn_v.weight" => ([hidden, key_value_rows], 9),
                "attn_output.weight" => ([query_rows, hidden], 9),
                "ffn_gate.weight" | "ffn_up.weight" => ([hidden, feed_forward], 9),
                "ffn_down.weight" => ([feed_forward, hidden], 9),
                "attn_norm.weight" | "ffn_norm.weight" => ([hidden, 0], 0),
                _ => return Err(refusal("source name is not admitted")),
            }
        }
    };
    let used = if encoding == 0 { 1 } else { 2 };
    let mut dimensions = try_vec_with_capacity(used, "source dimension allocation failed")?;
    dimensions.extend_from_slice(values.get(..used).unwrap_or_default());
    Ok((dimensions, encoding))
}

/// A Qwen3.5 hybrid source's dimensions, in GGUF order `[columns, rows]`, from the closed shape
/// (ADR-0016 amendment of 2026-10-06), and `0` for a constant or `3` for a matrix — whose real
/// encoding is the file's own, held by [`expected_source`]. The 27B's literals, generalised: the
/// query projection carries each head's query and output gate (`2 × heads × 256` rows), the
/// recurrence's convolution covers `2 × key_heads × state + value_heads × state` channels, and
/// there is no `output.weight` — the head is the embedding.
fn qwen35_source_dimensions(
    name: &str,
    shape: &ModelShape,
) -> ExecutionArtifactResult<(Vec<u64>, u32)> {
    let as_u64 = |value: usize| u64::try_from(value).map_err(|_| refusal("shape exceeds limit"));
    let recurrence = shape
        .recurrence
        .ok_or_else(|| refusal("the hybrid declares no recurrence"))?;
    let hidden = as_u64(shape.hidden)?;
    let feed_forward = as_u64(shape.feed_forward)?;
    let vocabulary = as_u64(shape.vocabulary)?;
    let head_dim = as_u64(shape.head_dim)?;
    let attention = as_u64(shape.query_heads * shape.head_dim)?;
    let key_value = as_u64(shape.kv_elements)?;
    let state = as_u64(recurrence.state)?;
    let value_heads = as_u64(recurrence.value_heads)?;
    let inner = as_u64(recurrence.value_heads * recurrence.state)?;
    let channels = as_u64((2 * recurrence.key_heads + recurrence.value_heads) * recurrence.state)?;
    let kernel = as_u64(recurrence.conv_kernel)?;
    let (values, encoding): (&[u64], u32) = match name {
        "token_embd.weight" => (&[hidden, vocabulary], 3),
        // present only where `hybrid_head_is_untied`; the name set decides
        "output.weight" => (&[hidden, vocabulary], 3),
        "output_norm.weight" => (&[hidden], 0),
        _ => {
            let suffix = name
                .strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'))
                .map(|(_, suffix)| suffix)
                .ok_or_else(|| refusal("source name is not admitted"))?;
            match suffix {
                "attn_q.weight" => (&[hidden, 2 * attention], 3),
                "attn_k.weight" | "attn_v.weight" => (&[hidden, key_value], 3),
                "attn_output.weight" => (&[attention, hidden], 3),
                "attn_qkv.weight" => (&[hidden, channels], 3),
                "attn_gate.weight" => (&[hidden, inner], 3),
                "ssm_alpha.weight" | "ssm_beta.weight" => (&[hidden, value_heads], 3),
                "ssm_out.weight" => (&[inner, hidden], 3),
                "ffn_gate.weight" | "ffn_up.weight" => (&[hidden, feed_forward], 3),
                "ffn_down.weight" => (&[feed_forward, hidden], 3),
                "attn_norm.weight" | "post_attention_norm.weight" => (&[hidden], 0),
                "attn_q_norm.weight" | "attn_k_norm.weight" => (&[head_dim], 0),
                "ssm_norm.weight" => (&[state], 0),
                "ssm_conv1d.weight" => (&[kernel, channels], 0),
                "ssm_a" | "ssm_dt.bias" => (&[value_heads], 0),
                "attn_k.cache_scale" | "attn_v.cache_scale" => (&[1], 0),
                _ => return Err(refusal("source name is not admitted")),
            }
        }
    };
    let mut dimensions = try_vec_with_capacity(values.len(), "source dimension allocation failed")?;
    dimensions.extend_from_slice(values);
    Ok((dimensions, encoding))
}

/// The Gemma text sources and their full or sliding layer dimensions.
fn gemma_source_dimensions(
    name: &str,
    shape: &ModelShape,
) -> ExecutionArtifactResult<(Vec<u64>, u32)> {
    let hidden = u64::try_from(shape.hidden).map_err(|_| refusal("shape exceeds limit"))?;
    let values: &[u64] = match name {
        "token_embd.weight" => &[hidden, shape.vocabulary as u64],
        "per_layer_model_proj.weight" => &[hidden, 12_288],
        "output_norm.weight" | "per_layer_proj_norm.weight" => &[hidden],
        _ => {
            let (ordinal, suffix) = name
                .strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'))
                .ok_or_else(|| refusal("Gemma source name is not admitted"))?;
            let ordinal = ordinal
                .parse::<u32>()
                .map_err(|_| refusal("Gemma layer ordinal is invalid"))?;
            if ordinal >= 24 {
                return Err(refusal("Gemma layer ordinal is invalid"));
            }
            let layer_kind = expected_layer_kind(ResidentProfileKind::GemmaEmbedding2, ordinal);
            let kind = GEMMA_EMBEDDING2_ATTENTION_KINDS
                .iter()
                .find(|kind| kind.layer_kind == layer_kind)
                .ok_or_else(|| refusal("Gemma attention kind is missing"))?;
            let query = u64::from(kind.query_heads) * u64::from(kind.head_dim);
            return match suffix {
                "attn_q.weight" => Ok((try_dimensions(&[hidden, query])?, 9)),
                "attn_k.weight" | "attn_v.weight" => Ok((try_dimensions(&[hidden, 512])?, 9)),
                "attn_output.weight" => Ok((try_dimensions(&[query, hidden])?, 9)),
                "ffn_gate.weight" | "ffn_up.weight" => Ok((try_dimensions(&[hidden, 2048])?, 9)),
                "ffn_down.weight" => Ok((try_dimensions(&[2048, hidden])?, 9)),
                "inp_gate.weight" | "proj.weight" => Ok((try_dimensions(&[hidden, hidden])?, 9)),
                "attn_q_norm.weight" | "attn_k_norm.weight" => {
                    Ok((try_dimensions(&[u64::from(kind.head_dim)])?, 0))
                }
                "attn_norm.weight"
                | "post_attention_norm.weight"
                | "ffn_norm.weight"
                | "post_ffw_norm.weight"
                | "post_norm.weight" => Ok((try_dimensions(&[hidden])?, 0)),
                "layer_output_scale.weight" => Ok((try_dimensions(&[1])?, 0)),
                _ => Err(refusal("Gemma source name is not admitted")),
            };
        }
    };
    Ok((
        try_dimensions(values)?,
        if values.len() == 1 { 0 } else { 9 },
    ))
}

/// The source encoding the NVFP4 profile's file stores a tensor in, where it differs from the
/// `qwen38-27b` file's: every attention and feed-forward matrix is NVFP4 (code 5), and the head and
/// the embedding are raw `Q8_0` (code 9). Constants and the `Q8_0` recurrent projections are the
/// same in both files. Any other profile keeps `mixed_or_dense`.
fn nvfp4_source_encoding(name: &str, mixed_or_dense: u32, profile: ResidentProfileKind) -> u32 {
    // **The Quark MXFP4 file** (ADR-0016 amendment of 2026-10-16): every matrix ggml `MXFP4`
    // (code 180), the embedding and the head BF16 (fixed code 1), constants `F32`.
    if profile == ResidentProfileKind::Qwen38Mxfp4 && mixed_or_dense != 0 {
        return match name {
            "output.weight" | "token_embd.weight" => 1,
            _ => MXFP4_SOURCE,
        };
    }
    if profile != ResidentProfileKind::Qwen36Nvfp4Mixed || mixed_or_dense == 0 {
        return mixed_or_dense;
    }
    match name {
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight"
        | "attn_qkv.weight" | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" => 5,
        "output.weight" | "token_embd.weight" => 9,
        _ => mixed_or_dense,
    }
}

fn expected_destination_encoding(
    name: &str,
    source_encoding: u32,
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<u32> {
    if source_encoding == 0 {
        return Ok(0);
    }
    if profile == ResidentProfileKind::Qwen3Dense {
        // Every matrix keeps its own format, interleaved: `Q5_K` as 121, `Q6_K` — the embedding,
        // which is also the tied head, included — as 8, and a converted file's `Q8_0` as 6.
        return match source_encoding {
            Q5_K_SOURCE => Ok(Q5_K_RESIDENT),
            4 => Ok(8),
            9 => Ok(6),
            1 => Ok(BF16_RESIDENT),
            _ => Err(refusal("qwen3 source encoding is invalid")),
        };
    }
    if profile == ResidentProfileKind::Qwen35Hybrid {
        // Every matrix keeps its own format, interleaved: `Q8_0` as 6, `Q4_K` as 7, `Q6_K` — the
        // embedding, which is also the tied head, included — as 8, `Q5_K` as 121.
        return match source_encoding {
            9 => Ok(6),
            3 => Ok(7),
            4 => Ok(8),
            Q5_K_SOURCE => Ok(Q5_K_RESIDENT),
            _ => Err(refusal("hybrid source encoding is invalid")),
        };
    }
    if profile == ResidentProfileKind::Qwen36Nvfp4Mixed {
        // Every matrix keeps its own encoding: NVFP4 as resident NVFP4, `Q8_0` (the head and the
        // embedding included) as the resident `Q8_0` step.
        // An FP8 channel matrix is the resident `fp8-e4m3-channel` step and a BF16 one the
        // resident BF16 step (owner rule of 2026-11-13); `expected_source` admits the temporary
        // `Q8_0` bridge in their place.
        return match source_encoding {
            5 => Ok(5),
            9 => Ok(6),
            1 => Ok(BF16_RESIDENT),
            FP8_CHANNEL_SOURCE => Ok(FP8_CHANNEL_RESIDENT),
            _ => Err(refusal("NVFP4 source encoding is invalid")),
        };
    }
    if profile == ResidentProfileKind::Qwen38Mxfp4 {
        // Every matrix MXFP4 resident; the embedding and the head BF16 resident.
        return match source_encoding {
            MXFP4_SOURCE => Ok(MXFP4_RESIDENT),
            1 => Ok(BF16_RESIDENT),
            _ => Err(refusal("MXFP4 source encoding is invalid")),
        };
    }
    if profile == ResidentProfileKind::LlamaBidirectional {
        // Every matrix, the embedding and tied head included, is `Q8_0`, kept as the resident
        // `Q8_0` step.
        return match source_encoding {
            9 => Ok(6),
            _ => Err(refusal("Llama bidirectional source encoding is invalid")),
        };
    }
    if profile == ResidentProfileKind::GemmaEmbedding2 {
        // Every matrix keeps its own format, interleaved, as under the hybrid profile; the
        // embedding is gathered row by row: the raw `Q4_K` row-major gather, or the interleaved
        // `Q8_0`, `Q6_K` and `Q5_K` ones.
        return if name == "token_embd.weight" {
            match source_encoding {
                9 => Ok(6),
                3 => Ok(3),
                4 => Ok(8),
                Q5_K_SOURCE => Ok(Q5_K_RESIDENT),
                _ => Err(refusal("Gemma embedding source encoding is invalid")),
            }
        } else {
            match source_encoding {
                9 => Ok(6),
                3 => Ok(7),
                4 => Ok(8),
                Q5_K_SOURCE => Ok(Q5_K_RESIDENT),
                _ => Err(refusal("Gemma source encoding is invalid")),
            }
        };
    }
    if name == "token_embd.weight" {
        return Ok(3);
    }
    if name == "output.weight" {
        return Ok(if profile == ResidentProfileKind::DenseNative {
            4
        } else {
            8
        });
    }
    match profile {
        ResidentProfileKind::DenseNative => match source_encoding {
            3 => Ok(3),
            4 => Ok(4),
            _ => Err(refusal("dense source encoding is invalid")),
        },
        ResidentProfileKind::Qwen38Mixed => match source_encoding {
            9 => Ok(6),
            3 => Ok(7),
            4 => Ok(8),
            _ => Err(refusal("mixed source encoding is invalid")),
        },
        ResidentProfileKind::Qwen36Nvfp4Mixed
        | ResidentProfileKind::Qwen3Dense
        | ResidentProfileKind::LlamaBidirectional
        | ResidentProfileKind::Qwen35Hybrid
        | ResidentProfileKind::GemmaEmbedding2
        | ResidentProfileKind::Qwen38Mxfp4
        | ResidentProfileKind::WhisperEncoderDecoder
        | ResidentProfileKind::PiperVits
        | ResidentProfileKind::QwenVisionTower
        | ResidentProfileKind::RoutedExperts
        | ResidentProfileKind::RoutedStream
        | ResidentProfileKind::PostNormEncoder
        | ResidentProfileKind::Gemma4Text
        | ResidentProfileKind::VoxCpm2
        | ResidentProfileKind::MuseGlimmerText
        | ResidentProfileKind::NemoChonkNano
        | ResidentProfileKind::NemoChonkVision
        | ResidentProfileKind::Qwen3Asr => {
            Err(refusal("source encoding is invalid for the profile"))
        }
    }
}

fn source_length(product: u64, encoding: u32) -> ExecutionArtifactResult<u64> {
    match encoding {
        0 => product.checked_mul(4),
        // BF16, fixed code 1: two bytes a value.
        1 => product.checked_mul(2),
        // ggml `MXFP4`: thirty-two elements in seventeen bytes.
        MXFP4_SOURCE => product
            .checked_div(32)
            .and_then(|blocks| blocks.checked_mul(17)),
        3 => product
            .checked_div(256)
            .and_then(|blocks| blocks.checked_mul(144)),
        4 => product
            .checked_div(256)
            .and_then(|blocks| blocks.checked_mul(210)),
        // NVFP4: sixty-four elements in thirty-six bytes, four E4M3 scales then thirty-two code
        // bytes. ADR-0012's global code 5.
        5 => product
            .checked_div(super::GGML_NVFP4_BLOCK_ELEMENTS as u64)
            .and_then(|blocks| blocks.checked_mul(super::GGML_NVFP4_BLOCK_BYTES as u64)),
        9 => product
            .checked_div(32)
            .and_then(|blocks| blocks.checked_mul(34)),
        // `fp8-e4m3-channel`: one E4M3 code a weight (its channel scale is read with it).
        FP8_CHANNEL_SOURCE => Some(product),
        Q5_K_SOURCE => product
            .checked_div(256)
            .and_then(|blocks| blocks.checked_mul(176)),
        _ => None,
    }
    .ok_or_else(|| refusal("source byte length is invalid"))
}

fn validate_layers(
    metadata: &ResidentMetadata,
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<()> {
    if metadata.layers.len() != metadata.shape.layers {
        return Err(refusal("layer count does not match shape"));
    }
    for (ordinal, layer) in metadata.layers.iter().enumerate() {
        if layer.layer_ordinal != ordinal as u32 {
            return Err(refusal("layer order is invalid"));
        }
        let expected_kind = expected_layer_kind(profile, ordinal as u32);
        if layer.layer_kind != expected_kind {
            return Err(refusal("layer kind is invalid"));
        }
        let (planes, norms) = expected_roles(profile, expected_kind);
        let norms = present_norm_roles(metadata, profile, ordinal as u32, norms)?;
        if layer.planes.len() != planes.len() || layer.norms.len() != norms.len() {
            return Err(refusal("layer role cardinality is invalid"));
        }
        for (actual, expected) in layer.planes.iter().zip(planes.iter()) {
            if actual.field_role != *expected {
                return Err(refusal("plane role order is invalid"));
            }
        }
        for (actual, expected) in layer.norms.iter().zip(norms.iter()) {
            if actual.field_role != *expected {
                return Err(refusal("norm role order is invalid"));
            }
        }
    }
    Ok(())
}

/// **The one `layer_kind` layer `ordinal` of a `profile` model declares**: causal full attention
/// for the dense profiles, the mixed profiles' recurrence except at every fourth layer, and
/// bidirectional full attention for every layer of `amd-llama-bidirectional` (ADR-0016
/// amendment of 2026-10-07). Kind 2 is therefore refused under every other profile.
fn expected_layer_kind(profile: ResidentProfileKind, ordinal: u32) -> u32 {
    match profile {
        ResidentProfileKind::DenseNative | ResidentProfileKind::Qwen3Dense => {
            CAUSAL_ATTENTION_LAYER
        }
        ResidentProfileKind::Qwen38Mixed
        | ResidentProfileKind::Qwen36Nvfp4Mixed
        | ResidentProfileKind::Qwen38Mxfp4
        | ResidentProfileKind::Qwen35Hybrid => {
            if (ordinal + 1).is_multiple_of(4) {
                CAUSAL_ATTENTION_LAYER
            } else {
                RECURRENT_LAYER
            }
        }
        ResidentProfileKind::LlamaBidirectional => BIDIRECTIONAL_ATTENTION_LAYER,
        ResidentProfileKind::GemmaEmbedding2 => {
            if (ordinal + 1).is_multiple_of(6) {
                BIDIRECTIONAL_ATTENTION_LAYER
            } else {
                SLIDING_BIDIRECTIONAL_LAYER
            }
        }
        // Whisper's layer kinds are `speech::layer_kind`'s; no kind this path checks is one.
        ResidentProfileKind::WhisperEncoderDecoder
        | ResidentProfileKind::PiperVits
        | ResidentProfileKind::QwenVisionTower
        | ResidentProfileKind::RoutedExperts
        | ResidentProfileKind::RoutedStream
        | ResidentProfileKind::PostNormEncoder
        | ResidentProfileKind::Gemma4Text
        | ResidentProfileKind::VoxCpm2
        | ResidentProfileKind::MuseGlimmerText
        | ResidentProfileKind::NemoChonkNano
        | ResidentProfileKind::NemoChonkVision
        | ResidentProfileKind::Qwen3Asr => u32::MAX,
    }
}

/// Whether the profile's head is tied to its embedding: one `token_embd.weight` source, placed
/// and marked used once, and no `output.weight` (ADR-0016 amendments of 2026-10-04, 2026-10-06
/// and 2026-10-07).
fn ties_head(profile: ResidentProfileKind) -> bool {
    matches!(
        profile,
        ResidentProfileKind::Qwen3Dense
            | ResidentProfileKind::LlamaBidirectional
            | ResidentProfileKind::Qwen35Hybrid
            | ResidentProfileKind::GemmaEmbedding2
    )
}

/// **Whether a hybrid's head is a record of its own** (ADR-0016 amendment of 2026-10-17): the
/// small Qwen3.5 hybrids tie it to the embedding, Qwen 3.8 27B in the stock `Q4_K_M` mix stores an
/// `output.weight`. The one untied hybrid shape is the 27B's, 64 layers of 5120.
#[must_use]
pub fn hybrid_head_is_untied(shape: &ModelShape) -> bool {
    shape.layers == 64 && shape.hidden == 5120
}

/// Whether `profile` placed on `shape` ties its head to its embedding.
fn ties_head_for(profile: ResidentProfileKind, shape: &ModelShape) -> bool {
    ties_head(profile)
        && !(profile == ResidentProfileKind::Qwen35Hybrid && hybrid_head_is_untied(shape))
}

struct ConstructorLayout {
    weight_length: u64,
    metadata_offset: u64,
}

fn validate_constructor_layout(
    metadata: &ResidentMetadata,
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<ConstructorLayout> {
    let mut used = try_vec_with_capacity(metadata.sources.len(), "source usage allocation failed")?;
    used.resize(metadata.sources.len(), false);
    let mut weight_cursor = 0_u64;
    for ordinal in 0..metadata.shape.layers as u32 {
        let (plane_roles, _) = expected_roles(profile, expected_layer_kind(profile, ordinal));
        let layer = metadata
            .layers
            .get(ordinal as usize)
            .ok_or_else(|| refusal("layer index is invalid"))?;
        for (plane, role) in layer.planes.iter().zip(plane_roles.iter()) {
            let index = mark_source(
                &mut used,
                plane.source_index,
                *role,
                ordinal,
                metadata,
                profile,
            )?;
            let source = metadata
                .sources
                .get(index)
                .ok_or_else(|| refusal("plane source index is invalid"))?;
            if source.destination_span != 0 || source.destination_offset != weight_cursor {
                return Err(refusal("weight constructor order is invalid"));
            }
            mark_affine_sidecars(metadata, &mut used, source)?;
            weight_cursor =
                advance_weight_cursor(weight_cursor, source.destination_length, profile)?;
        }
    }
    if profile == ResidentProfileKind::GemmaEmbedding2 {
        let index = source_index(metadata, "per_layer_model_proj.weight")?;
        mark_used(&mut used, index)?;
        let source = metadata
            .sources
            .get(index)
            .ok_or_else(|| refusal("per-layer projection source"))?;
        if source.destination_span != 0 || source.destination_offset != weight_cursor {
            return Err(refusal("per-layer projection constructor order is invalid"));
        }
        mark_affine_sidecars(metadata, &mut used, source)?;
        weight_cursor = advance_weight_cursor(weight_cursor, source.destination_length, profile)?;
    }
    // The dense `qwen3`, the Llama bidirectional and the Qwen3.5 hybrid profiles' head is tied to
    // its embedding (ADR-0016 amendments of 2026-10-04, 2026-10-07 and 2026-10-06): both
    // associations name `token_embd.weight`, which is placed and marked used once, and the file
    // holds no `output.weight` (the source name set has none). Every other profile places a
    // separate head first.
    let tied_head = ties_head_for(profile, &metadata.shape);
    if tied_head {
        let embedding = source_index(metadata, "token_embd.weight")?;
        if metadata.head_source_index != embedding as u32 {
            return Err(refusal("tied head source association is invalid"));
        }
    }
    let specials: &[(&str, u32)] = if tied_head {
        &[("token_embd.weight", metadata.embedding_source_index)]
    } else {
        &[
            ("output.weight", metadata.head_source_index),
            ("token_embd.weight", metadata.embedding_source_index),
        ]
    };
    for &(name, expected_index) in specials {
        let index = source_index(metadata, name)?;
        if expected_index != index as u32 {
            return Err(refusal("special source association is invalid"));
        }
        mark_used(&mut used, index)?;
        let source = metadata
            .sources
            .get(index)
            .ok_or_else(|| refusal("special source index"))?;
        if source.destination_span != 0 || source.destination_offset != weight_cursor {
            return Err(refusal("head or embedding order is invalid"));
        }
        mark_affine_sidecars(metadata, &mut used, source)?;
        weight_cursor = advance_weight_cursor(weight_cursor, source.destination_length, profile)?;
    }

    let mut constants_cursor = 0_u64;
    for ordinal in 0..metadata.shape.layers as u32 {
        let layer = metadata
            .layers
            .get(ordinal as usize)
            .ok_or_else(|| refusal("layer index is invalid"))?;
        for norm in &layer.norms {
            let index = mark_source(
                &mut used,
                norm.source_index,
                norm.field_role,
                ordinal,
                metadata,
                profile,
            )?;
            let source = metadata
                .sources
                .get(index)
                .ok_or_else(|| refusal("norm source index is invalid"))?;
            if source.destination_span != 1
                || source.destination_offset != constants_cursor
                || norm.destination_offset != constants_cursor
                || norm.destination_length != source.destination_length
            {
                return Err(refusal("norm constructor order is invalid"));
            }
            constants_cursor = constants_cursor
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("constants offset overflow"))?;
        }
    }
    let output_norm = source_index(metadata, "output_norm.weight")?;
    if metadata.output_norm_source_index != output_norm as u32 {
        return Err(refusal("final norm source association is invalid"));
    }
    mark_used(&mut used, output_norm)?;
    let output = metadata
        .sources
        .get(output_norm)
        .ok_or_else(|| refusal("output norm source"))?;
    if output.destination_span != 1 || output.destination_offset != constants_cursor {
        return Err(refusal("final norm layout is invalid"));
    }
    constants_cursor = constants_cursor
        .checked_add(output.destination_length)
        .ok_or_else(|| refusal("final norm offset overflow"))?;
    // **The Llama-3 rotary divisors follow the output norm** (ADR-0016 amendment of 2026-10-07):
    // one F32 constant, `[rotary_dim / 2]`, associated by its name alone — no metadata field
    // indexes it, and the engine reads it off the sources. Its dimensions and encoding were held
    // to the shape by `validate_sources`; only `amd-llama-bidirectional` names it.
    if profile == ResidentProfileKind::LlamaBidirectional {
        let divisors = source_index(metadata, ROTARY_DIVISORS_SOURCE)?;
        mark_used(&mut used, divisors)?;
        let source = metadata
            .sources
            .get(divisors)
            .ok_or_else(|| refusal("rotary divisor source"))?;
        if source.destination_span != 1 || source.destination_offset != constants_cursor {
            return Err(refusal("rotary divisor layout is invalid"));
        }
        constants_cursor = constants_cursor
            .checked_add(source.destination_length)
            .ok_or_else(|| refusal("rotary divisor offset overflow"))?;
    }
    if profile == ResidentProfileKind::GemmaEmbedding2 {
        let index = source_index(metadata, "per_layer_proj_norm.weight")?;
        mark_used(&mut used, index)?;
        let source = metadata
            .sources
            .get(index)
            .ok_or_else(|| refusal("per-layer projection norm source"))?;
        if source.destination_span != 1 || source.destination_offset != constants_cursor {
            return Err(refusal("per-layer projection norm order is invalid"));
        }
        constants_cursor = constants_cursor
            .checked_add(source.destination_length)
            .ok_or_else(|| refusal("per-layer projection norm offset overflow"))?;
    }
    if used.iter().any(|used| !used) {
        return Err(refusal("source associations are incomplete"));
    }
    Ok(ConstructorLayout {
        weight_length: weight_cursor,
        metadata_offset: align_up(constants_cursor, 8)?,
    })
}

fn validate_regions(
    metadata: &ResidentMetadata,
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<()> {
    if metadata.regions.len() != 2 {
        return Err(refusal("region count is invalid"));
    }
    let state_role = match profile {
        ResidentProfileKind::DenseNative
        | ResidentProfileKind::Qwen3Dense
        | ResidentProfileKind::LlamaBidirectional
        | ResidentProfileKind::GemmaEmbedding2 => 1,
        ResidentProfileKind::Qwen38Mixed
        | ResidentProfileKind::Qwen36Nvfp4Mixed
        | ResidentProfileKind::Qwen38Mxfp4
        | ResidentProfileKind::Qwen35Hybrid => 3,
        ResidentProfileKind::WhisperEncoderDecoder
        | ResidentProfileKind::PiperVits
        | ResidentProfileKind::QwenVisionTower
        | ResidentProfileKind::RoutedExperts
        | ResidentProfileKind::RoutedStream
        | ResidentProfileKind::PostNormEncoder
        | ResidentProfileKind::Gemma4Text
        | ResidentProfileKind::VoxCpm2
        | ResidentProfileKind::MuseGlimmerText
        | ResidentProfileKind::NemoChonkNano
        | ResidentProfileKind::NemoChonkVision
        | ResidentProfileKind::Qwen3Asr => {
            return Err(refusal("the speech profile has its own region rule"));
        }
    };
    for (ordinal, region) in metadata.regions.iter().enumerate() {
        if region.region_ordinal != ordinal as u32
            || region.region_kind != ordinal as u32
            || region.state_role != state_role
            || region.layer_start != 0
            || region.layer_count != metadata.shape.layers as u32
        {
            return Err(refusal("region coverage is invalid"));
        }
    }
    Ok(())
}

/// Assemble the two canonical arenas for stored rows. Callers establish the
/// family-specific layout and schedule before sharing this transcript.
fn kept_rows_manifest(
    metadata: &ResidentMetadata,
    metadata_bytes: &[u8],
    profile: &crate::ResidentProfile,
    binding: &BindingSchemaExpectation,
    leaves: Vec<Vec<crate::ChunkDigest>>,
    layout: (u64, u64),
    schedule_class: u32,
) -> ExecutionArtifactResult<crate::ExecutionManifest> {
    use crate::{ManifestTensorDescriptor, RegionDescriptor, SectionDescriptor, SpanDescriptor};
    use sha2::{Digest, Sha256};
    use tenta_core_types::SchemaId;
    let derived = |name: &str, version: u32| -> ExecutionArtifactResult<ContentHash> {
        Ok(ContentHash::new(
            SchemaId::new(name, version).map_err(|_| refusal("a manifest schema is invalid"))?,
            [0; 32],
        ))
    };
    let (weight_length, metadata_offset) = layout;
    if leaves.len() != metadata.sources.len() {
        return Err(refusal("a source has no destination leaves"));
    }
    let metadata_length =
        u64::try_from(metadata_bytes.len()).map_err(|_| refusal("metadata length"))?;
    let spans = vec![
        SpanDescriptor {
            ordinal: 0,
            kind: WEIGHTS_SPAN_KIND,
            arena_offset: 0,
            length: weight_length,
            alignment: 256,
            hash: derived("tentaforge-model-span", 2)?,
        },
        SpanDescriptor {
            ordinal: 1,
            kind: CONSTANTS_SPAN_KIND,
            arena_offset: align_up(weight_length, 256)?,
            length: metadata_offset
                .checked_add(metadata_length)
                .ok_or_else(|| refusal("constants span overflow"))?,
            alignment: 256,
            hash: derived("tentaforge-model-span", 2)?,
        },
    ];
    let mut tensors = Vec::with_capacity(metadata.sources.len());
    for (source, chunks) in metadata.sources.iter().zip(leaves) {
        tensors.push(ManifestTensorDescriptor {
            // the manifest's role is the generic rule's: an `F32` source is role 1
            role: u32::from(source.source_encoding == 0),
            name: source.name.clone(),
            dimensions: source.source_dimensions.clone(),
            encoding: source.destination_encoding,
            span: source.destination_span,
            offset: source.destination_offset,
            length: source.destination_length,
            alignment: source.destination_alignment,
            chunks,
            hash: derived("tentaforge-model-tensor", 2)?,
            provenance: "gguf".to_owned(),
        });
    }
    let metadata_hash = ContentHash::new(
        SchemaId::new("tentaforge-model-section", 1)
            .map_err(|_| refusal("metadata section schema is invalid"))?,
        Sha256::digest(metadata_bytes).into(),
    );
    let regions = metadata
        .regions
        .iter()
        .map(|region| RegionDescriptor {
            ordinal: region.region_ordinal,
            kind: region.region_kind,
            section_start: 0,
            section_count: 1,
            state_role: region.state_role,
            hash: metadata.model_snapshot_hash.clone(),
        })
        .collect();
    crate::ExecutionManifest {
        profile: profile.descriptor(),
        model_snapshot_hash: metadata.model_snapshot_hash.clone(),
        binding_schema_id: binding.id.clone(),
        binding_schema_version: binding.version,
        binding_schema_hash: binding.hash.clone(),
        schedule_class,
        schedule_hash: metadata_hash.clone(),
        spans,
        tensors,
        sections: vec![SectionDescriptor {
            kind: METADATA_SECTION_KIND,
            span: 1,
            offset: metadata_offset,
            length: metadata_length,
            alignment: 8,
            hash: metadata_hash,
        }],
        regions,
    }
    .with_derived_hashes()
}

fn validate_manifest_descriptors(
    metadata: &ResidentMetadata,
    manifest: &ExecutionManifest,
    layout: &ConstructorLayout,
) -> ExecutionArtifactResult<()> {
    let [weights, constants] = match manifest.spans.as_slice() {
        [weights, constants] => [weights, constants],
        _ => return Err(refusal("manifest span count is invalid")),
    };
    if weights.ordinal != 0
        || weights.kind != WEIGHTS_SPAN_KIND
        || constants.ordinal != 1
        || constants.kind != CONSTANTS_SPAN_KIND
        || manifest.regions.len() != metadata.regions.len()
        || manifest.regions.iter().any(|region| {
            region.section_start != 0 || region.section_count as usize != manifest.sections.len()
        })
    {
        return Err(refusal("manifest span or region layout is invalid"));
    }
    // **A sidecar has no manifest tensor**: the manifest lists destinations, and an affine
    // weight's one destination is its codes' (ADR-0016 amendment of 2026-10-07, MLX serving).
    let sidecars = metadata
        .sources
        .iter()
        .filter(|source| is_affine_sidecar(source))
        .count();
    if manifest.tensors.len() != metadata.sources.len() - sidecars {
        return Err(refusal("manifest tensor count does not match sources"));
    }
    for (metadata_region, manifest_region) in metadata.regions.iter().zip(manifest.regions.iter()) {
        if metadata_region.region_ordinal != manifest_region.ordinal
            || metadata_region.region_kind != manifest_region.kind
            || metadata_region.state_role != manifest_region.state_role
        {
            return Err(refusal("metadata and manifest regions disagree"));
        }
    }
    for source in metadata
        .sources
        .iter()
        .filter(|source| !is_affine_sidecar(source))
    {
        let role = u32::from(source.source_encoding == 0);
        let tensor = manifest_tensor(manifest, &source.name, role)?;
        compare_destination(source, tensor)?;
    }
    if weights.arena_offset != 0 || weights.length != layout.weight_length {
        return Err(refusal("weights span does not match constructor order"));
    }
    let constants_arena = align_up(
        weights
            .arena_offset
            .checked_add(weights.length)
            .ok_or_else(|| refusal("arena offset overflow"))?,
        256,
    )?;
    if constants.arena_offset != constants_arena {
        return Err(refusal("constants span alignment is invalid"));
    }
    if constants.length < layout.metadata_offset {
        return Err(refusal("constants span is incomplete"));
    }
    Ok(())
}

#[cfg(test)]
fn expected_metadata_offset(metadata: &ResidentMetadata) -> ExecutionArtifactResult<u64> {
    let mut offset = 0_u64;
    for layer in &metadata.layers {
        for norm in &layer.norms {
            offset = offset
                .checked_add(norm.destination_length)
                .ok_or_else(|| refusal("constants offset overflow"))?;
        }
    }
    let output = source_index(metadata, "output_norm.weight")?;
    let output_source = metadata
        .sources
        .get(output)
        .ok_or_else(|| refusal("output norm source"))?;
    offset = offset
        .checked_add(output_source.destination_length)
        .ok_or_else(|| refusal("final norm offset overflow"))?;
    // The rotary divisors, where the metadata carries them, follow the output norm.
    if let Ok(divisors) = source_index(metadata, ROTARY_DIVISORS_SOURCE) {
        let divisors = metadata
            .sources
            .get(divisors)
            .ok_or_else(|| refusal("rotary divisor source"))?;
        offset = offset
            .checked_add(divisors.destination_length)
            .ok_or_else(|| refusal("rotary divisor offset overflow"))?;
    }
    if metadata.architecture_name == "gemma-embedding2" {
        let index = source_index(metadata, "per_layer_proj_norm.weight")?;
        let source = metadata
            .sources
            .get(index)
            .ok_or_else(|| refusal("per-layer projection norm source"))?;
        offset = offset
            .checked_add(source.destination_length)
            .ok_or_else(|| refusal("per-layer projection norm offset overflow"))?;
    }
    align_up(offset, 8)
}

fn compare_destination(
    source: &ResidentMetadataSource,
    tensor: &ManifestTensorDescriptor,
) -> ExecutionArtifactResult<()> {
    if tensor.name != source.name
        || tensor.dimensions != source.source_dimensions
        || tensor.encoding != source.destination_encoding
        || tensor.span != source.destination_span
        || tensor.offset != source.destination_offset
        || tensor.length != source.destination_length
        || tensor.alignment != source.destination_alignment
    {
        return Err(refusal("metadata and manifest tensor disagree"));
    }
    Ok(())
}

fn manifest_tensor<'a>(
    manifest: &'a ExecutionManifest,
    name: &str,
    role: u32,
) -> ExecutionArtifactResult<&'a ManifestTensorDescriptor> {
    manifest
        .tensors
        .iter()
        .find(|tensor| tensor.name == name && tensor.role == role)
        .ok_or_else(|| refusal("manifest tensor is missing"))
}

fn mark_source(
    used: &mut [bool],
    source_index: u32,
    role: u32,
    ordinal: u32,
    metadata: &ResidentMetadata,
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<usize> {
    let index = source_index as usize;
    if used.get(index).is_none_or(|used| *used) {
        return Err(refusal("source is duplicated or out of range"));
    }
    let source = metadata
        .sources
        .get(index)
        .ok_or_else(|| refusal("source index"))?;
    let expected = expected_name_for_role(ordinal, role, profile)?;
    if source.name != expected {
        return Err(refusal("source role association is invalid"));
    }
    let Some(slot) = used.get_mut(index) else {
        return Err(refusal("source is out of range"));
    };
    *slot = true;
    Ok(index)
}

/// **An affine codes record's two sidecars are placed with it** (ADR-0016 amendment of 2026-10-07,
/// MLX serving): each in the weights span at the codes' own offset, owning no bytes, and marked
/// used once, here. A record of any other encoding has none.
fn mark_affine_sidecars(
    metadata: &ResidentMetadata,
    used: &mut [bool],
    codes: &ResidentMetadataSource,
) -> ExecutionArtifactResult<()> {
    if codes.source_encoding != MLX_AFFINE_SOURCE {
        return Ok(());
    }
    let (scales, biases) =
        affine_sidecar_names(&codes.name).ok_or_else(|| refusal("affine codes name is invalid"))?;
    for name in [scales, biases] {
        let index = source_index(metadata, &name)?;
        let sidecar = metadata
            .sources
            .get(index)
            .ok_or_else(|| refusal("affine sidecar index"))?;
        if !is_affine_sidecar(sidecar)
            || sidecar.destination_span != 0
            || sidecar.destination_offset != codes.destination_offset
            || sidecar.destination_length != 0
        {
            return Err(refusal("affine sidecar layout is invalid"));
        }
        mark_used(used, index)?;
    }
    Ok(())
}

fn mark_used(used: &mut [bool], index: usize) -> ExecutionArtifactResult<()> {
    if used.get(index).is_none_or(|used| *used) {
        return Err(refusal("source is duplicated or out of range"));
    }
    let Some(slot) = used.get_mut(index) else {
        return Err(refusal("source is out of range"));
    };
    *slot = true;
    Ok(())
}

fn expected_name_for_role(
    ordinal: u32,
    role: u32,
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<String> {
    // The two mixed profiles name every shared role alike; the NVFP4 profile adds the per-tensor
    // scale of the plane with role `r` as role `20 + r` (ADR-0016 amendment, TF-P02-068).
    let mixed = profile.is_mixed();
    let nvfp4 = profile == ResidentProfileKind::Qwen36Nvfp4Mixed;
    let suffix = match (profile, role) {
        (ResidentProfileKind::GemmaEmbedding2, 0) => "attn_q.weight",
        (ResidentProfileKind::GemmaEmbedding2, 1) => "attn_k.weight",
        (ResidentProfileKind::GemmaEmbedding2, 2) => "attn_v.weight",
        (ResidentProfileKind::GemmaEmbedding2, 3) => "attn_output.weight",
        (ResidentProfileKind::GemmaEmbedding2, 9) => "ffn_gate.weight",
        (ResidentProfileKind::GemmaEmbedding2, 10) => "ffn_up.weight",
        (ResidentProfileKind::GemmaEmbedding2, 11) => "ffn_down.weight",
        (ResidentProfileKind::GemmaEmbedding2, 12) => "attn_norm.weight",
        (ResidentProfileKind::GemmaEmbedding2, 13) => "ffn_norm.weight",
        (ResidentProfileKind::GemmaEmbedding2, 14) => "attn_q_norm.weight",
        (ResidentProfileKind::GemmaEmbedding2, 15) => "attn_k_norm.weight",
        (ResidentProfileKind::GemmaEmbedding2, 32) => "post_attention_norm.weight",
        (ResidentProfileKind::GemmaEmbedding2, 33) => "post_ffw_norm.weight",
        (ResidentProfileKind::GemmaEmbedding2, 34) => "inp_gate.weight",
        (ResidentProfileKind::GemmaEmbedding2, 35) => "proj.weight",
        (ResidentProfileKind::GemmaEmbedding2, 36) => "post_norm.weight",
        (ResidentProfileKind::GemmaEmbedding2, 37) => "layer_output_scale.weight",
        (ResidentProfileKind::DenseNative, 0) => "attn_q.weight",
        (ResidentProfileKind::DenseNative, 1) => "attn_k.weight",
        (ResidentProfileKind::DenseNative, 2) => "attn_v.weight",
        (ResidentProfileKind::DenseNative, 3) => "attn_output.weight",
        (ResidentProfileKind::DenseNative, 9) => "ffn_gate.weight",
        (ResidentProfileKind::DenseNative, 10) => "ffn_up.weight",
        (ResidentProfileKind::DenseNative, 11) => "ffn_down.weight",
        (_, 0) if mixed => "attn_q.weight",
        (_, 1) if mixed => "attn_k.weight",
        (_, 2) if mixed => "attn_v.weight",
        (_, 3) if mixed => "attn_output.weight",
        (_, 4) if mixed => "attn_qkv.weight",
        (_, 5) if mixed => "attn_gate.weight",
        (_, 6) if mixed => "ssm_alpha.weight",
        (_, 7) if mixed => "ssm_beta.weight",
        (_, 8) if mixed => "ssm_out.weight",
        (_, 9) if mixed => "ffn_gate.weight",
        (_, 10) if mixed => "ffn_up.weight",
        (_, 11) if mixed => "ffn_down.weight",
        (ResidentProfileKind::DenseNative, 12) => "attn_norm.weight",
        (ResidentProfileKind::DenseNative, 13) => "ffn_norm.weight",
        (ResidentProfileKind::Qwen3Dense, 0) => "attn_q.weight",
        (ResidentProfileKind::Qwen3Dense, 1) => "attn_k.weight",
        (ResidentProfileKind::Qwen3Dense, 2) => "attn_v.weight",
        (ResidentProfileKind::Qwen3Dense, 3) => "attn_output.weight",
        (ResidentProfileKind::Qwen3Dense, 9) => "ffn_gate.weight",
        (ResidentProfileKind::Qwen3Dense, 10) => "ffn_up.weight",
        (ResidentProfileKind::Qwen3Dense, 11) => "ffn_down.weight",
        (ResidentProfileKind::Qwen3Dense, 12) => "attn_norm.weight",
        (ResidentProfileKind::Qwen3Dense, 13) => "ffn_norm.weight",
        (ResidentProfileKind::Qwen3Dense, 14) => "attn_q_norm.weight",
        (ResidentProfileKind::Qwen3Dense, 15) => "attn_k_norm.weight",
        // The Llama bidirectional block: the dense planes and the two layer norms, no Q/K norm
        // (ADR-0016 amendment of 2026-10-07). Roles 14 and 15 are refused below.
        (ResidentProfileKind::LlamaBidirectional, 0) => "attn_q.weight",
        (ResidentProfileKind::LlamaBidirectional, 1) => "attn_k.weight",
        (ResidentProfileKind::LlamaBidirectional, 2) => "attn_v.weight",
        (ResidentProfileKind::LlamaBidirectional, 3) => "attn_output.weight",
        (ResidentProfileKind::LlamaBidirectional, 9) => "ffn_gate.weight",
        (ResidentProfileKind::LlamaBidirectional, 10) => "ffn_up.weight",
        (ResidentProfileKind::LlamaBidirectional, 11) => "ffn_down.weight",
        (ResidentProfileKind::LlamaBidirectional, 12) => "attn_norm.weight",
        (ResidentProfileKind::LlamaBidirectional, 13) => "ffn_norm.weight",
        (_, 12) if mixed => "attn_norm.weight",
        (_, 13) if mixed => "post_attention_norm.weight",
        (_, 14) if mixed => "attn_q_norm.weight",
        (_, 15) if mixed => "attn_k_norm.weight",
        (_, 16) if mixed => "ssm_norm.weight",
        (_, 17) if mixed => "ssm_conv1d.weight",
        (_, 18) if mixed => "ssm_a",
        (_, 19) if mixed => "ssm_dt.bias",
        // a release's static E4M3 cache scales, on a full-attention layer that carries them
        (_, 38) if mixed => "attn_k.cache_scale",
        (_, 39) if mixed => "attn_v.cache_scale",
        (_, 20) if nvfp4 => "attn_q.scale",
        (_, 21) if nvfp4 => "attn_k.scale",
        (_, 22) if nvfp4 => "attn_v.scale",
        (_, 23) if nvfp4 => "attn_output.scale",
        (_, 29) if nvfp4 => "ffn_gate.scale",
        (_, 30) if nvfp4 => "ffn_up.scale",
        (_, 31) if nvfp4 => "ffn_down.scale",
        _ => return Err(refusal("field role is not admitted")),
    };
    let mut name = String::new();
    let ordinal_length = if ordinal < 10 {
        1
    } else if ordinal < 100 {
        2
    } else if ordinal < 1_000 {
        3
    } else if ordinal < 10_000 {
        4
    } else if ordinal < 100_000 {
        5
    } else if ordinal < 1_000_000 {
        6
    } else if ordinal < 10_000_000 {
        7
    } else if ordinal < 100_000_000 {
        8
    } else if ordinal < 1_000_000_000 {
        9
    } else {
        10
    };
    let name_length = 5_usize
        .checked_add(ordinal_length)
        .and_then(|length| length.checked_add(suffix.len()))
        .ok_or_else(|| refusal("source name length overflow"))?;
    name.try_reserve_exact(name_length)
        .map_err(|_| refusal("source name allocation failed"))?;
    write!(&mut name, "blk.{ordinal}.{suffix}")
        .map_err(|_| refusal("source name formatting failed"))?;
    Ok(name)
}

const DENSE_PLANE_ROLES: &[u32] = &[0, 1, 2, 3, 9, 10, 11];
const DENSE_NORM_ROLES: &[u32] = &[12, 13];
const MIXED_FULL_NORM_ROLES: &[u32] = &[12, 13, 14, 15];
const MIXED_RECURRENT_PLANE_ROLES: &[u32] = &[4, 5, 6, 7, 8, 9, 10, 11];
const MIXED_RECURRENT_NORM_ROLES: &[u32] = &[12, 13, 16, 17, 18, 19];
/// **A per-tensor scale's role is its plane's role plus this**: the NVFP4 profile's `20 + r`
/// (ADR-0016 amendment, TF-P02-068). The plan builder reads it back by the same number.
pub const TENSOR_SCALE_ROLE_BASE: u32 = 20;

/// Whether `role` is a per-tensor scale of the NVFP4 profile.
fn is_tensor_scale(profile: ResidentProfileKind, role: u32) -> bool {
    profile == ResidentProfileKind::Qwen36Nvfp4Mixed
        && (TENSOR_SCALE_ROLE_BASE..TENSOR_SCALE_ROLE_BASE + 12).contains(&role)
}

/// **A full-attention layer's static E4M3 cache scales** (ADR-0050 amendment of 2026-12-16): the keys' and the values'
/// (`attn_k.cache_scale`, `attn_v.cache_scale`, one `f32` each), roles of a mixed profile's attention layer kept only
/// where the file carries them; an E4M3 cache stores `e4m3(x / scale)` and reads its codes back times the scale.
pub const CACHE_SCALE_ROLES: [u32; 2] = [38, 39];

/// Whether `role` is a cache scale of a mixed profile, a role a file may leave out.
fn is_cache_scale(profile: ResidentProfileKind, role: u32) -> bool {
    profile.is_mixed() && CACHE_SCALE_ROLES.contains(&role)
}

/// **The norm roles a layer of this file carries**: the profile's, less every per-tensor scale the
/// file does not hold. A matrix of the NVFP4 profile is NVFP4 or `Q8_0` as its file stores it
/// (ADR-0016 amendment of 2026-11-12), and only an NVFP4 matrix may carry a tensor scale, so a
/// scale is kept where the file holds it and refused beside a matrix that is not NVFP4.
fn present_norm_roles(
    metadata: &ResidentMetadata,
    profile: ResidentProfileKind,
    ordinal: u32,
    roles: &[u32],
) -> ExecutionArtifactResult<Vec<u32>> {
    let mut kept = try_vec_with_capacity(roles.len(), "norm role allocation failed")?;
    for role in roles {
        if is_cache_scale(profile, *role) {
            // a layer's two cache scales are declared together or not at all
            let [keys, values] = CACHE_SCALE_ROLES.map(|role| {
                expected_name_for_role(ordinal, role, profile)
                    .map(|name| source_index(metadata, &name).is_ok())
            });
            let (keys, values) = (keys?, values?);
            if keys != values {
                return Err(refusal(
                    "a layer declares one of its two cache scales (attn_k.cache_scale, attn_v.cache_scale)",
                ));
            }
            if !keys {
                continue;
            }
        }
        if is_tensor_scale(profile, *role) {
            let scale = expected_name_for_role(ordinal, *role, profile)?;
            if source_index(metadata, &scale).is_err() {
                continue;
            }
            let plane = expected_name_for_role(ordinal, *role - TENSOR_SCALE_ROLE_BASE, profile)?;
            let plane = metadata
                .sources
                .get(source_index(metadata, &plane)?)
                .ok_or_else(|| refusal("scaled plane is missing"))?;
            if plane.source_encoding != 5 {
                return Err(refusal("a tensor scale beside a matrix that is not NVFP4"));
            }
        }
        kept.push(*role);
    }
    Ok(kept)
}
/// The NVFP4 profile's constants per layer: the mixed profile's norms, then the per-tensor scale of
/// every scaled NVFP4 plane (`20 + role`). The recurrent `attn_qkv` has no scale in the file.
const NVFP4_FULL_NORM_ROLES: &[u32] = &[12, 13, 14, 15, 20, 21, 22, 23, 29, 30, 31, 38, 39];
/// A mixed profile's full-attention norms and its cache scales where it carries them.
const MIXED_ATTENTION_NORM_ROLES: &[u32] = &[12, 13, 14, 15, 38, 39];
const NVFP4_RECURRENT_NORM_ROLES: &[u32] = &[12, 13, 16, 17, 18, 19, 29, 30, 31];
const GEMMA_PLANE_ROLES: &[u32] = &[0, 1, 2, 3, 9, 10, 11, 34, 35];
const GEMMA_NORM_ROLES: &[u32] = &[12, 13, 14, 15, 32, 33, 36, 37];

fn expected_roles(profile: ResidentProfileKind, kind: u32) -> (&'static [u32], &'static [u32]) {
    match (profile, kind) {
        (ResidentProfileKind::GemmaEmbedding2, _) => (GEMMA_PLANE_ROLES, GEMMA_NORM_ROLES),
        (ResidentProfileKind::DenseNative, _) => (DENSE_PLANE_ROLES, DENSE_NORM_ROLES),
        (ResidentProfileKind::Qwen3Dense, _) => (DENSE_PLANE_ROLES, MIXED_FULL_NORM_ROLES),
        (ResidentProfileKind::LlamaBidirectional, _) => (DENSE_PLANE_ROLES, DENSE_NORM_ROLES),
        (
            ResidentProfileKind::Qwen38Mixed
            | ResidentProfileKind::Qwen35Hybrid
            | ResidentProfileKind::Qwen38Mxfp4,
            0,
        ) => (DENSE_PLANE_ROLES, MIXED_ATTENTION_NORM_ROLES),
        (
            ResidentProfileKind::Qwen38Mixed
            | ResidentProfileKind::Qwen35Hybrid
            | ResidentProfileKind::Qwen38Mxfp4,
            _,
        ) => (MIXED_RECURRENT_PLANE_ROLES, MIXED_RECURRENT_NORM_ROLES),
        (ResidentProfileKind::Qwen36Nvfp4Mixed, 0) => (DENSE_PLANE_ROLES, NVFP4_FULL_NORM_ROLES),
        (ResidentProfileKind::Qwen36Nvfp4Mixed, _) => {
            (MIXED_RECURRENT_PLANE_ROLES, NVFP4_RECURRENT_NORM_ROLES)
        }
        // Whisper's roles are `speech::plane_roles` and `speech::norm_roles`.
        (
            ResidentProfileKind::WhisperEncoderDecoder
            | ResidentProfileKind::PiperVits
            | ResidentProfileKind::QwenVisionTower
            | ResidentProfileKind::RoutedExperts
            | ResidentProfileKind::RoutedStream
            | ResidentProfileKind::PostNormEncoder
            | ResidentProfileKind::Gemma4Text
            | ResidentProfileKind::VoxCpm2
            | ResidentProfileKind::MuseGlimmerText
            | ResidentProfileKind::NemoChonkNano
            | ResidentProfileKind::NemoChonkVision
            | ResidentProfileKind::Qwen3Asr,
            _,
        ) => (&[], &[]),
    }
}

fn expected_schedule_class(profile: ResidentProfileKind) -> u32 {
    profile.schedule_class()
}

fn expected_source_names(
    layers: u32,
    profile: ResidentProfileKind,
    form: Qwen3Form,
    tied_head: bool,
    scaled: &dyn Fn(&str) -> bool,
) -> ExecutionArtifactResult<Vec<String>> {
    let capacity = (layers as usize)
        .checked_mul(32)
        .and_then(|count| count.checked_add(5))
        .ok_or_else(|| refusal("source name allocation size overflow"))?;
    let mut names = try_vec_with_capacity(capacity, "source name allocation failed")?;
    // **An affine matrix is three records**: its codes and the two sidecars beside them.
    let affine = form == Qwen3Form::Affine;
    let push_matrix = |names: &mut Vec<String>, name: String| {
        if affine && let Some((scales, biases)) = affine_sidecar_names(&name) {
            names.push(scales);
            names.push(biases);
        }
        names.push(name);
    };
    for ordinal in 0..layers {
        let (planes, norms) = expected_roles(profile, expected_layer_kind(profile, ordinal));
        for role in planes {
            push_matrix(&mut names, expected_name_for_role(ordinal, *role, profile)?);
        }
        for role in norms {
            let name = expected_name_for_role(ordinal, *role, profile)?;
            if (is_tensor_scale(profile, *role) || is_cache_scale(profile, *role)) && !scaled(&name)
            {
                continue;
            }
            names.push(name);
        }
    }
    // The globals: a tied head has no `output.weight`, and the one profile that carries the rotary
    // divisors (and ties its head) adds them.
    if !tied_head {
        names.push("output.weight".to_owned());
    }
    names.push("output_norm.weight".to_owned());
    push_matrix(&mut names, "token_embd.weight".to_owned());
    if profile == ResidentProfileKind::LlamaBidirectional {
        names.push(ROTARY_DIVISORS_SOURCE.to_owned());
    }
    if profile == ResidentProfileKind::GemmaEmbedding2 {
        push_matrix(&mut names, "per_layer_model_proj.weight".to_owned());
        names.push("per_layer_proj_norm.weight".to_owned());
    }
    names.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    Ok(names)
}

fn source_index(metadata: &ResidentMetadata, name: &str) -> ExecutionArtifactResult<usize> {
    metadata
        .sources
        .binary_search_by(|source| source.name.as_bytes().cmp(name.as_bytes()))
        .map_err(|_| refusal("source name is missing"))
}

fn advance_weight_cursor(
    cursor: u64,
    length: u64,
    profile: ResidentProfileKind,
) -> ExecutionArtifactResult<u64> {
    let end = cursor
        .checked_add(length)
        .ok_or_else(|| refusal("weight cursor overflow"))?;
    if profile.interleaves() {
        align_up(end, 256)
    } else {
        Ok(end)
    }
}

fn round_up(value: u64, multiple: u64) -> ExecutionArtifactResult<u64> {
    if multiple == 0 {
        return Err(refusal("rounding multiple is zero"));
    }
    let remainder = value % multiple;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(multiple - remainder)
            .ok_or_else(|| refusal("rounding overflow"))
    }
}

fn align_up(value: u64, alignment: u64) -> ExecutionArtifactResult<u64> {
    if !alignment.is_power_of_two() {
        return Err(refusal("alignment is invalid"));
    }
    round_up(value, alignment)
}

fn is_zero(digest: &[u8; 32]) -> bool {
    digest.iter().all(|byte| *byte == 0)
}

fn encoded_metadata_len(metadata: &ResidentMetadata) -> ExecutionArtifactResult<usize> {
    let mut length = 0_usize;
    checked_add(&mut length, RESIDENT_METADATA_DOMAIN.len())?;
    checked_add(&mut length, 4 + 72)?;
    checked_string_len(&mut length, &metadata.architecture_name)?;
    checked_add(&mut length, 8 * 4 + 8 + 4 + 4 + 4 + 1)?;
    if metadata.shape.recurrence.is_some() {
        checked_add(&mut length, 5 * 4)?;
    }
    if let Some(speech) = metadata
        .speech
        .as_ref()
        .filter(|_| metadata.metadata_version == 3)
    {
        speech.encoded_len(&mut length)?;
    }
    if let Some(voice) = metadata
        .voice
        .as_ref()
        .filter(|_| metadata.metadata_version == 4)
    {
        voice.encoded_len(&mut length)?;
    }
    if metadata.vision.is_some() {
        // version 15's domain is one byte longer than version 5's
        let longer = usize::from(metadata.metadata_version == NEMOCHONK_VISION_METADATA_VERSION);
        checked_add(&mut length, longer + VisionMetadata::encoded_len())?;
    }
    if metadata.post_norm.is_some() && metadata.metadata_version == 9 {
        checked_add(&mut length, PostNormMetadata::encoded_len())?;
    }
    if let Some(block) = metadata
        .gemma4
        .as_ref()
        .filter(|_| metadata.metadata_version == 10)
    {
        // version 10's domain is one byte longer than the others
        checked_add(&mut length, 1 + block.encoded_len())?;
    }
    if let Some(block) = metadata
        .vox
        .as_ref()
        .filter(|_| metadata.metadata_version == VOX_METADATA_VERSION)
    {
        // and so is version 12's
        checked_add(&mut length, 1 + block.encoded_len())?;
    }
    if let Some(block) = metadata
        .muse_glimmer
        .as_ref()
        .filter(|_| metadata.metadata_version == MUSE_GLIMMER_METADATA_VERSION)
    {
        // and version 13's
        checked_add(&mut length, 1 + block.encoded_len())?;
    }
    if let Some(block) = &metadata.nemochonk {
        checked_add(&mut length, 1 + block.encoded_len())?;
    }
    if metadata.audio.is_some() && metadata.metadata_version == 7 {
        checked_add(&mut length, AsrMetadata::encoded_len())?;
    }
    if metadata.moe.is_some() && metadata.metadata_version == 6 {
        checked_add(&mut length, MoeMetadata::encoded_len())?;
    }
    if let Some(block) = metadata
        .routed_stream
        .as_ref()
        .filter(|_| metadata.metadata_version == 8)
    {
        block.encoded_len(&mut length)?;
    }
    if metadata.metadata_version == 2 {
        checked_add(&mut length, 4 + 8)?;
        checked_add(
            &mut length,
            metadata
                .attention_kinds
                .len()
                .checked_mul(36)
                .ok_or_else(|| refusal("resident attention kind length overflow"))?,
        )?;
    }
    checked_add(&mut length, 4)?;
    for source in &metadata.sources {
        checked_string_len(&mut length, &source.name)?;
        checked_add(&mut length, 72 + 8 + 8 + 2)?;
        checked_add(
            &mut length,
            source
                .source_dimensions
                .len()
                .checked_mul(8)
                .ok_or_else(|| refusal("resident metadata encoded length overflow"))?,
        )?;
        checked_add(&mut length, 4 + 72 + 4 + 8 + 8 + 7 * 4 + 8)?;
    }
    checked_add(&mut length, 4)?;
    for layer in &metadata.layers {
        checked_add(&mut length, 4 + 4 + 4)?;
        checked_add(
            &mut length,
            layer
                .planes
                .len()
                .checked_mul(8)
                .ok_or_else(|| refusal("resident metadata encoded length overflow"))?,
        )?;
        checked_add(&mut length, 4)?;
        checked_add(
            &mut length,
            layer
                .norms
                .len()
                .checked_mul(24)
                .ok_or_else(|| refusal("resident metadata encoded length overflow"))?,
        )?;
    }
    checked_add(&mut length, 4 * 4 + 4)?;
    checked_add(
        &mut length,
        metadata
            .regions
            .len()
            .checked_mul(5 * 4)
            .ok_or_else(|| refusal("resident metadata encoded length overflow"))?,
    )?;
    if length > MAX_RESIDENT_PROFILE_METADATA_BYTES {
        return Err(refusal("resident metadata exceeds limit"));
    }
    Ok(length)
}

fn encode_shape(writer: &mut Writer, shape: &ModelShape) {
    writer.u32(shape.layers as u32);
    writer.u32(shape.hidden as u32);
    writer.u32(shape.feed_forward as u32);
    writer.u32(shape.query_heads as u32);
    writer.u32(shape.kv_heads as u32);
    writer.u32(shape.head_dim as u32);
    writer.u32(shape.kv_elements as u32);
    writer.u32(shape.rotary_dim as u32);
    writer.u64(shape.context as u64);
    writer.u32(shape.vocabulary as u32);
}

fn decode_shape(reader: &mut Reader<'_>) -> ExecutionArtifactResult<ModelShape> {
    Ok(ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: reader.u32()? as usize,
        hidden: reader.u32()? as usize,
        feed_forward: reader.u32()? as usize,
        query_heads: reader.u32()? as usize,
        kv_heads: reader.u32()? as usize,
        head_dim: reader.u32()? as usize,
        kv_elements: reader.u32()? as usize,
        rotary_dim: reader.u32()? as usize,
        rope_base: 0.0,
        epsilon: 0.0,
        context: usize::try_from(reader.u64()?)
            .map_err(|_| refusal("resident context does not fit target"))?,
        vocabulary: reader.u32()? as usize,
        recurrence: None,
    })
}

fn encode_source(
    writer: &mut Writer,
    source: &ResidentMetadataSource,
) -> ExecutionArtifactResult<()> {
    writer.string_u16(&source.name)?;
    writer.hash(&source.source_artifact_hash)?;
    writer.u64(source.source_byte_offset);
    writer.u64(source.source_byte_length);
    writer.u16(
        source
            .source_dimensions
            .len()
            .try_into()
            .map_err(|_| refusal("source rank is too large"))?,
    );
    for dimension in &source.source_dimensions {
        writer.u64(*dimension);
    }
    writer.u32(source.source_encoding);
    writer.hash(&source.source_content_hash)?;
    writer.u32(source.destination_span);
    writer.u64(source.destination_offset);
    writer.u64(source.destination_length);
    writer.u32(source.destination_rows);
    writer.u32(source.destination_columns);
    writer.u32(source.destination_groups);
    writer.u32(source.destination_encoding);
    writer.u32(source.destination_group_shift);
    writer.u32(source.destination_row_padding);
    writer.u32(source.destination_block_bytes);
    writer.u64(source.destination_alignment);
    Ok(())
}

fn decode_source(reader: &mut Reader<'_>) -> ExecutionArtifactResult<ResidentMetadataSource> {
    let name = reader.string_u16()?;
    let source_artifact_hash = reader.hash()?;
    let source_byte_offset = reader.u64()?;
    let source_byte_length = reader.u64()?;
    let rank = reader.u16()? as usize;
    if rank == 0 || rank > 8 {
        return Err(refusal("source rank is invalid"));
    }
    let needed = rank
        .checked_mul(8)
        .ok_or_else(|| refusal("source rank overflow"))?;
    if reader.remaining() < needed + 4 + 72 + 4 + 8 + 8 + 4 * 6 + 8 {
        return Err(refusal("source record is truncated"));
    }
    let mut source_dimensions = try_vec_with_capacity(rank, "source dimension allocation failed")?;
    for _ in 0..rank {
        source_dimensions.push(reader.u64()?);
    }
    Ok(ResidentMetadataSource {
        name,
        source_artifact_hash,
        source_byte_offset,
        source_byte_length,
        source_dimensions,
        source_encoding: reader.u32()?,
        source_content_hash: reader.hash()?,
        destination_span: reader.u32()?,
        destination_offset: reader.u64()?,
        destination_length: reader.u64()?,
        destination_rows: reader.u32()?,
        destination_columns: reader.u32()?,
        destination_groups: reader.u32()?,
        destination_encoding: reader.u32()?,
        destination_group_shift: reader.u32()?,
        destination_row_padding: reader.u32()?,
        destination_block_bytes: reader.u32()?,
        destination_alignment: reader.u64()?,
    })
}

fn decode_regions(reader: &mut Reader<'_>) -> ExecutionArtifactResult<Vec<ResidentRegionMetadata>> {
    let count = bounded_count(reader, 2, 20, "region")?;
    let mut regions = try_vec_with_capacity(count, "region allocation failed")?;
    for _ in 0..count {
        regions.push(ResidentRegionMetadata {
            region_ordinal: reader.u32()?,
            region_kind: reader.u32()?,
            state_role: reader.u32()?,
            layer_start: reader.u32()?,
            layer_count: reader.u32()?,
        });
    }
    Ok(regions)
}

fn bounded_count(
    reader: &mut Reader<'_>,
    maximum: usize,
    minimum: usize,
    label: &str,
) -> ExecutionArtifactResult<usize> {
    let count = reader.u32()? as usize;
    if count > maximum
        || count
            .checked_mul(minimum)
            .is_none_or(|size| size > reader.remaining())
    {
        return Err(refusal(&format!("{label} count is too large")));
    }
    Ok(count)
}

#[cfg(test)]
#[path = "asr_tests.rs"]
mod asr_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RegionDescriptor, SectionDescriptor, SpanDescriptor, resident_profiles};
    use tenta_core_types::SchemaId;

    const DENSE_7B: &[u8] = include_bytes!("../goldens/dense-7b.bin");
    const DENSE_11B: &[u8] = include_bytes!("../goldens/dense-11b.bin");
    const MIXED: &[u8] = include_bytes!("../goldens/mixed-qwen38.bin");

    fn hash(name: &str, value: u8) -> ContentHash {
        ContentHash::new(SchemaId::of_source(name).expect("schema"), [value; 32])
    }

    pub(super) fn profile(name: &str) -> &'static ResidentProfile {
        resident_profiles()
            .expect("profiles")
            .iter()
            .find(|profile| profile.name == name)
            .expect("profile")
    }

    pub(super) fn context<'a>(
        metadata: &'a ResidentMetadata,
        bytes: &[u8],
        profile: &'a ResidentProfile,
    ) -> ResidentMetadataContext<'a> {
        let mut weight_cursor = 0_u64;
        let mut tensors = metadata
            .sources
            .iter()
            .filter(|source| !is_affine_sidecar(source))
            .map(|source| ManifestTensorDescriptor {
                role: u32::from(source.source_encoding == 0),
                name: source.name.clone(),
                dimensions: source.source_dimensions.clone(),
                encoding: source.destination_encoding,
                span: source.destination_span,
                offset: source.destination_offset,
                length: source.destination_length,
                alignment: source.destination_alignment,
                chunks: vec![
                    [8; 32];
                    crate::chunk_count(source.destination_length).expect("chunk count")
                ],
                hash: hash("tentaforge-model-tensor", 8),
                provenance: "synthetic structural fixture".to_owned(),
            })
            .collect::<Vec<_>>();
        tensors.sort_by(|left, right| {
            (left.name.as_str(), left.role).cmp(&(right.name.as_str(), right.role))
        });
        for ordinal in 0..metadata.shape.layers as u32 {
            let layer = metadata.layers.get(ordinal as usize).expect("layer");
            for plane in &layer.planes {
                let source = metadata
                    .sources
                    .get(plane.source_index as usize)
                    .expect("plane");
                weight_cursor = advance_weight_cursor(
                    weight_cursor,
                    source.destination_length,
                    profile.decode_body().expect("body").profile_kind,
                )
                .expect("cursor");
            }
        }
        // A tied head is the embedding, placed once.
        for name in [
            "per_layer_model_proj.weight",
            "output.weight",
            "token_embd.weight",
        ]
        .into_iter()
        .filter(|name| source_index(metadata, name).is_ok())
        {
            let source = metadata
                .sources
                .get(source_index(metadata, name).expect("special"))
                .expect("source");
            weight_cursor = advance_weight_cursor(
                weight_cursor,
                source.destination_length,
                profile.decode_body().expect("body").profile_kind,
            )
            .expect("cursor");
        }
        // Qwen3-ASR lays its tower out after the decoder's: the arena is the codec's own layout.
        if metadata.audio.is_some() {
            weight_cursor = asr_layout(metadata).expect("layout").0;
        }
        let metadata_offset = if metadata.audio.is_some() {
            asr_layout(metadata).expect("layout").1
        } else {
            expected_metadata_offset(metadata).expect("metadata offset")
        };
        let constants_offset = align_up(weight_cursor, 256).expect("constants offset");
        let source_length = metadata
            .sources
            .iter()
            .map(|source| source.source_byte_offset + source.source_byte_length)
            .max()
            .expect("source")
            .saturating_add(1);
        let source_identity = metadata.sources[0].source_artifact_hash.clone();
        let section = SectionDescriptor {
            kind: METADATA_SECTION_KIND,
            span: 1,
            offset: metadata_offset,
            length: bytes.len() as u64,
            alignment: 8,
            hash: ContentHash::new(
                SchemaId::new("tentaforge-model-section", 1).expect("schema"),
                Sha256::digest(bytes).into(),
            ),
        };
        let manifest = ExecutionManifest {
            profile: profile.descriptor(),
            model_snapshot_hash: metadata.model_snapshot_hash.clone(),
            binding_schema_id: "synthetic-binding".to_owned(),
            binding_schema_version: 1,
            binding_schema_hash: hash("synthetic-binding-schema", 9),
            schedule_class: metadata.schedule_class,
            schedule_hash: hash("tentaforge-execution-schedule", 10),
            spans: vec![
                SpanDescriptor {
                    ordinal: 0,
                    kind: WEIGHTS_SPAN_KIND,
                    arena_offset: 0,
                    length: weight_cursor,
                    alignment: 256,
                    hash: hash("tentaforge-model-span", 11),
                },
                SpanDescriptor {
                    ordinal: 1,
                    kind: CONSTANTS_SPAN_KIND,
                    arena_offset: constants_offset,
                    length: metadata_offset + bytes.len() as u64,
                    alignment: 256,
                    hash: hash("tentaforge-model-span", 12),
                },
            ],
            tensors,
            sections: vec![section],
            regions: vec![
                RegionDescriptor {
                    ordinal: 0,
                    kind: 0,
                    section_start: 0,
                    section_count: 1,
                    state_role: metadata
                        .regions
                        .first()
                        .map_or(1, |region| region.state_role),
                    hash: hash("tentaforge-execution-region", 13),
                },
                RegionDescriptor {
                    ordinal: 1,
                    kind: 1,
                    section_start: 0,
                    section_count: 1,
                    state_role: metadata
                        .regions
                        .first()
                        .map_or(1, |region| region.state_role),
                    hash: hash("tentaforge-execution-region", 14),
                },
            ],
        }
        .with_derived_hashes()
        .expect("manifest");
        let manifest = Box::leak(Box::new(manifest));
        let admitted_source = Box::leak(Box::new(AdmittedSourceDescriptor {
            identity: source_identity,
            length: source_length,
        }));
        let expected_binding_schema = Box::leak(Box::new(BindingSchemaExpectation {
            id: manifest.binding_schema_id.clone(),
            version: manifest.binding_schema_version,
            hash: manifest.binding_schema_hash.clone(),
        }));
        let expected_model_snapshot = &metadata.model_snapshot_hash;
        ResidentMetadataContext {
            profile,
            manifest: Some(manifest),
            admitted_source,
            expected_model_snapshot,
            expected_binding_schema,
        }
    }

    pub(super) fn producer_context<'a>(
        metadata: &'a ResidentMetadata,
        profile: &'a ResidentProfile,
    ) -> ResidentMetadataContext<'a> {
        let source_length = metadata
            .sources
            .iter()
            .map(|source| {
                source
                    .source_byte_offset
                    .checked_add(source.source_byte_length)
                    .expect("source extent")
            })
            .max()
            .expect("source");
        let admitted_source = Box::leak(Box::new(AdmittedSourceDescriptor {
            identity: metadata.sources[0].source_artifact_hash.clone(),
            length: source_length,
        }));
        let expected_binding_schema = Box::leak(Box::new(BindingSchemaExpectation {
            id: "synthetic-binding".to_owned(),
            version: 1,
            hash: hash("synthetic-binding-schema", 9),
        }));
        ResidentMetadataContext {
            profile,
            manifest: None,
            admitted_source,
            expected_model_snapshot: &metadata.model_snapshot_hash,
            expected_binding_schema,
        }
    }

    /// Jina embeddings v5 small's shape, as its file declares it.
    /// `Qwen3.5-0.8B`'s closed shape (ADR-0016 amendment of 2026-10-06).
    const QWEN35_0_8B_SHAPE: ModelShape = ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 24,
        hidden: 1024,
        feed_forward: 3584,
        query_heads: 8,
        kv_heads: 2,
        head_dim: 256,
        kv_elements: 512,
        rotary_dim: 64,
        rope_base: 10_000_000.0,
        epsilon: 1.0e-6,
        context: 262_144,
        vocabulary: 248_320,
        recurrence: Some(RecurrenceShape {
            gdp: None,
            state: 128,
            key_heads: 16,
            value_heads: 16,
            conv_kernel: 4,
            full_attention_interval: 4,
        }),
    };

    const QWEN3_JINA_SHAPE: ModelShape = ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 28,
        hidden: 1024,
        feed_forward: 3072,
        query_heads: 16,
        kv_heads: 8,
        head_dim: 128,
        kv_elements: 1024,
        rotary_dim: 128,
        rope_base: 3_500_000.0,
        epsilon: 1.0e-6,
        context: 40960,
        vocabulary: 151_936,
        recurrence: None,
    };

    /// The Llama bidirectional encoders' shape, as both converted Nemotron files declare it.
    const NEMOTRON_SHAPE: ModelShape = ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 16,
        hidden: 2048,
        feed_forward: 8192,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 64,
        kv_elements: 512,
        rotary_dim: 64,
        rope_base: 500_000.0,
        epsilon: 1.0e-5,
        context: 131_072,
        vocabulary: 128_256,
        recurrence: None,
    };

    fn typed_producer_metadata(profile_kind: ResidentProfileKind) -> ResidentMetadata {
        typed_producer_metadata_with_dense_variants(profile_kind, false, false, None)
    }

    /// `converted_qwen3` replaces the dense `qwen3` fixture's shape with the given one and stores
    /// every matrix as `Q8_0`, as a file converted from a pinned safetensors release does.
    pub(super) fn typed_producer_metadata_with_dense_variants(
        profile_kind: ResidentProfileKind,
        dense_v_q6: bool,
        dense_down_q4: bool,
        converted_qwen3: Option<ModelShape>,
    ) -> ResidentMetadata {
        typed_producer_metadata_converted_as(
            profile_kind,
            dense_v_q6,
            dense_down_q4,
            converted_qwen3,
            9,
        )
    }

    /// The fixture of [`typed_producer_metadata_with_dense_variants`], a converted dense `qwen3` file storing its
    /// embedding and every matrix as `converted_encoding`: `Q8_0` (9) or the release's `BF16` (1).
    fn typed_producer_metadata_converted_as(
        profile_kind: ResidentProfileKind,
        dense_v_q6: bool,
        dense_down_q4: bool,
        converted_qwen3: Option<ModelShape>,
        converted_encoding: u32,
    ) -> ResidentMetadata {
        let (architecture_name, shape) = match profile_kind {
            ResidentProfileKind::DenseNative => (
                "llama".to_owned(),
                ModelShape {
                    kv_layout: None,
                    moe: None,
                    stream: None,
                    layers: 40,
                    hidden: 4096,
                    feed_forward: 11264,
                    query_heads: 32,
                    kv_heads: 8,
                    head_dim: 128,
                    kv_elements: 1024,
                    rotary_dim: 128,
                    rope_base: 1_000_000.0,
                    epsilon: 1.0e-5,
                    context: 32768,
                    vocabulary: 32128,
                    recurrence: None,
                },
            ),
            ResidentProfileKind::Qwen38Mixed
            | ResidentProfileKind::Qwen36Nvfp4Mixed
            | ResidentProfileKind::Qwen38Mxfp4 => (
                "qwen35".to_owned(),
                ModelShape {
                    kv_layout: None,
                    moe: None,
                    stream: None,
                    layers: 64,
                    hidden: 5120,
                    feed_forward: 17408,
                    query_heads: 24,
                    kv_heads: 4,
                    head_dim: 256,
                    kv_elements: 1024,
                    rotary_dim: 64,
                    rope_base: 10_000_000.0,
                    epsilon: 1.0e-6,
                    context: 262144,
                    vocabulary: 248320,
                    recurrence: Some(RecurrenceShape {
                        gdp: None,
                        state: 128,
                        key_heads: 16,
                        value_heads: 48,
                        conv_kernel: 4,
                        full_attention_interval: 4,
                    }),
                },
            ),
            ResidentProfileKind::Qwen3Dense => (
                "qwen3".to_owned(),
                converted_qwen3.unwrap_or(QWEN3_JINA_SHAPE),
            ),
            ResidentProfileKind::Qwen35Hybrid => ("qwen35".to_owned(), QWEN35_0_8B_SHAPE),
            ResidentProfileKind::LlamaBidirectional => ("llama".to_owned(), NEMOTRON_SHAPE),
            ResidentProfileKind::GemmaEmbedding2 => (
                "gemma-embedding2".to_owned(),
                ModelShape {
                    kv_layout: None,
                    moe: None,
                    stream: None,
                    layers: 24,
                    hidden: 512,
                    feed_forward: 2048,
                    query_heads: 4,
                    kv_heads: 1,
                    head_dim: 512,
                    kv_elements: 512,
                    rotary_dim: 512,
                    rope_base: 1_000_000.0,
                    epsilon: 1.0e-6,
                    context: 262_144,
                    vocabulary: 262_144,
                    recurrence: None,
                },
            ),
            ResidentProfileKind::PiperVits => {
                panic!("Piper has its own fixture (voice_tests)")
            }
            ResidentProfileKind::QwenVisionTower => {
                panic!("the vision tower has its own fixture (vision_tests)")
            }
            ResidentProfileKind::RoutedExperts => {
                panic!("the routed-experts profile has its own fixture (moe_tests)")
            }
            ResidentProfileKind::RoutedStream => {
                panic!("the routed-stream profile has its own fixture (stream_tests)")
            }
            ResidentProfileKind::Qwen3Asr => {
                panic!("Qwen3-ASR has its own fixture (asr_tests)")
            }
            ResidentProfileKind::WhisperEncoderDecoder => {
                panic!("Whisper has its own fixture (speech_tests)")
            }
            ResidentProfileKind::PostNormEncoder => {
                panic!("the post-norm encoder has its own fixture (post_norm_tests)")
            }
            ResidentProfileKind::Gemma4Text => {
                panic!("Gemma 4 text has its own fixture (gemma4_tests)")
            }
            ResidentProfileKind::VoxCpm2 => {
                panic!("VoxCPM2 has its own fixture (voxcpm2_tests)")
            }
            ResidentProfileKind::NemoChonkNano | ResidentProfileKind::NemoChonkVision => {
                panic!("Nano and its tower require their own fixtures")
            }
            ResidentProfileKind::MuseGlimmerText => {
                panic!("Muse Glimmer text has its own fixture (muse_glimmer_tests)")
            }
        };
        let converted = converted_qwen3.is_some();
        let form = if converted && converted_encoding == 1 {
            Qwen3Form::ConvertedBf16
        } else if converted {
            Qwen3Form::Converted
        } else {
            Qwen3Form::Published
        };
        let formats = crate::profile_recipe(profile_kind).1;
        let source_artifact_hash = hash("gguf-artifact", 41);
        let source_content_hash = hash("tentaforge-model-source", 42);
        let model_snapshot_hash = hash("model-snapshot", 43);
        let mut source_offset = 4096_u64;
        let mut sources = expected_source_names(
            shape.layers as u32,
            profile_kind,
            form,
            ties_head_for(profile_kind, &shape),
            &|_| true,
        )
        .expect("source names")
        .into_iter()
        .map(|name| {
            let source_encoding = if (profile_kind == ResidentProfileKind::DenseNative
                    && ((name.ends_with("attn_v.weight") && dense_v_q6)
                        || (name.ends_with("ffn_down.weight") && !dense_down_q4)))
                    // The `qwen3` files store half the V and down projections, and the reranker
                    // some attention outputs, as `Q6_K`. This fixture stores the even layers' V
                    // and down projections and the first six layers' outputs so.
                    || (profile_kind == ResidentProfileKind::Qwen3Dense && !converted && {
                        let ordinal = name
                            .split('.')
                            .nth(1)
                            .and_then(|ordinal| ordinal.parse::<u32>().ok());
                        ((name.ends_with(".attn_v.weight") || name.ends_with(".ffn_down.weight"))
                            && ordinal.is_some_and(|ordinal| ordinal % 2 == 0))
                            || (name.ends_with(".attn_output.weight")
                                && ordinal.is_some_and(|ordinal| ordinal < 6))
                    }) {
                4
            } else if profile_kind == ResidentProfileKind::Qwen35Hybrid
                && expected_source_dimensions(&name, &shape, form, profile_kind)
                    .expect("source dimensions")
                    .1
                    != 0
            {
                // The hybrid file's formats, one of each the profile keeps: the embedding
                // (and tied head) `Q6_K`, the recurrence's input and output `Q5_K`, its gates
                // `Q8_0`, the down projections `Q6_K`, the rest `Q4_K`.
                if name == "token_embd.weight" || name.ends_with(".ffn_down.weight") {
                    4
                } else if name.ends_with(".attn_qkv.weight") || name.ends_with(".ssm_out.weight") {
                    Q5_K_SOURCE
                } else if name.ends_with(".ssm_alpha.weight") || name.ends_with(".ssm_beta.weight")
                {
                    9
                } else {
                    3
                }
            } else {
                expected_source_dimensions(&name, &shape, form, profile_kind)
                    .expect("source dimensions")
                    .1
            };
            let mut source = ResidentMetadataSource {
                name,
                source_artifact_hash: source_artifact_hash.clone(),
                source_byte_offset: source_offset,
                source_byte_length: 0,
                source_dimensions: Vec::new(),
                source_encoding,
                source_content_hash: source_content_hash.clone(),
                destination_span: 0,
                destination_offset: 0,
                destination_length: 0,
                destination_rows: 0,
                destination_columns: 0,
                destination_groups: 0,
                destination_encoding: 0,
                destination_group_shift: 0,
                destination_row_padding: 0,
                destination_block_bytes: 0,
                destination_alignment: 0,
            };
            let mut owner = metadata_for_shape(&shape);
            if converted {
                // The form is read off the embedding's encoding, so the owner names it.
                owner.sources.push(ResidentMetadataSource {
                    name: "token_embd.weight".to_owned(),
                    source_encoding: converted_encoding,
                    ..source.clone()
                });
            }
            let expected =
                expected_source(&owner, &source, profile_kind, &formats).expect("source layout");
            source.source_byte_length = expected.source_byte_length;
            source.source_dimensions = expected.dimensions;
            source.destination_length = expected.destination_length;
            source.destination_rows = expected.destination_rows;
            source.destination_columns = expected.destination_columns;
            source.destination_groups = expected.destination_groups;
            source.destination_encoding = expected.destination_encoding;
            source.destination_group_shift = expected.destination_group_shift;
            source.destination_row_padding = expected.destination_row_padding;
            source.destination_block_bytes = expected.destination_block_bytes;
            source.destination_alignment = expected.destination_alignment;
            source_offset = source_offset
                .checked_add(source.source_byte_length)
                .expect("source extent");
            source
        })
        .collect::<Vec<_>>();
        let metadata_shape = ResidentMetadata {
            metadata_version: 1,
            attention_kinds: Vec::new(),
            embedding_scale_bits: 1.0_f32.to_bits(),
            per_layer_input: 0,
            speech: None,
            voice: None,
            vision: None,
            audio: None,
            routed_stream: None,
            post_norm: None,
            gemma4: None,
            vox: None,
            nemochonk: None,
            muse_glimmer: None,
            moe: None,
            model_snapshot_hash: model_snapshot_hash.clone(),
            architecture_name,
            shape,
            sources: Vec::new(),
            layers: Vec::new(),
            head_source_index: 0,
            output_norm_source_index: 0,
            embedding_source_index: 0,
            schedule_class: expected_schedule_class(profile_kind),
            regions: Vec::new(),
        };
        let mut metadata = metadata_shape;
        if profile_kind == ResidentProfileKind::GemmaEmbedding2 {
            metadata.metadata_version = 2;
            metadata.attention_kinds = GEMMA_EMBEDDING2_ATTENTION_KINDS.to_vec();
            metadata.embedding_scale_bits = 0x41b504f3;
            metadata.per_layer_input = 512;
        }
        metadata.sources.append(&mut sources);
        let mut weight_cursor = 0_u64;
        let mut layers = Vec::new();
        for ordinal in 0..metadata.shape.layers as u32 {
            let kind = expected_layer_kind(profile_kind, ordinal);
            let (plane_roles, norm_roles) = expected_roles(profile_kind, kind);
            let planes = plane_roles
                .iter()
                .map(|role| {
                    let name =
                        expected_name_for_role(ordinal, *role, profile_kind).expect("plane name");
                    let index = source_index(&metadata, &name).expect("source index");
                    let source = metadata.sources.get(index).expect("plane source");
                    weight_cursor = advance_weight_cursor(
                        weight_cursor,
                        source.destination_length,
                        profile_kind,
                    )
                    .expect("weight cursor");
                    ResidentPlaneReference {
                        field_role: *role,
                        source_index: index as u32,
                    }
                })
                .collect();
            let norms = norm_roles
                .iter()
                .map(|role| {
                    let name =
                        expected_name_for_role(ordinal, *role, profile_kind).expect("norm name");
                    let index = source_index(&metadata, &name).expect("source index");
                    let source = metadata.sources.get(index).expect("norm source");
                    ResidentNormReference {
                        field_role: *role,
                        source_index: index as u32,
                        destination_offset: 0,
                        destination_length: source.destination_length,
                    }
                })
                .collect();
            layers.push(ResidentLayerMetadata {
                layer_ordinal: ordinal,
                layer_kind: kind,
                planes,
                norms,
            });
        }
        let specials: &[&str] = if profile_kind == ResidentProfileKind::GemmaEmbedding2 {
            &["per_layer_model_proj.weight", "token_embd.weight"]
        } else if ties_head_for(profile_kind, &shape) {
            &["token_embd.weight"]
        } else {
            &["output.weight", "token_embd.weight"]
        };
        for name in specials {
            let index = source_index(&metadata, name).expect("source index");
            let source = metadata.sources.get(index).expect("special source");
            weight_cursor =
                advance_weight_cursor(weight_cursor, source.destination_length, profile_kind)
                    .expect("weight cursor");
        }
        metadata.layers = layers;
        metadata.head_source_index = source_index(
            &metadata,
            if ties_head_for(profile_kind, &shape) {
                "token_embd.weight"
            } else {
                "output.weight"
            },
        )
        .expect("source index") as u32;
        metadata.embedding_source_index =
            source_index(&metadata, "token_embd.weight").expect("source index") as u32;
        let mut constants_cursor = 0_u64;
        for layer in &mut metadata.layers {
            for norm in &mut layer.norms {
                norm.destination_offset = constants_cursor;
                constants_cursor = constants_cursor
                    .checked_add(norm.destination_length)
                    .expect("constants cursor");
                let source = metadata
                    .sources
                    .get(norm.source_index as usize)
                    .expect("norm source");
                let source = source.clone();
                if let Some(target) = metadata.sources.get_mut(norm.source_index as usize) {
                    target.destination_span = 1;
                    target.destination_offset = norm.destination_offset;
                    target.destination_length = source.destination_length;
                }
            }
        }
        let output_norm = source_index(&metadata, "output_norm.weight").expect("source index");
        metadata.output_norm_source_index = output_norm as u32;
        if let Some(source) = metadata.sources.get_mut(output_norm) {
            source.destination_span = 1;
            source.destination_offset = constants_cursor;
            constants_cursor = constants_cursor
                .checked_add(source.destination_length)
                .expect("constants cursor");
        }
        if profile_kind == ResidentProfileKind::GemmaEmbedding2 {
            let norm =
                source_index(&metadata, "per_layer_proj_norm.weight").expect("projection norm");
            let source = metadata
                .sources
                .get_mut(norm)
                .expect("projection norm source");
            source.destination_span = 1;
            source.destination_offset = constants_cursor;
        }
        // The rotary divisors directly after the output norm.
        if profile_kind == ResidentProfileKind::LlamaBidirectional {
            let divisors = source_index(&metadata, ROTARY_DIVISORS_SOURCE).expect("divisors");
            let source = metadata.sources.get_mut(divisors).expect("divisor source");
            source.destination_span = 1;
            source.destination_offset = constants_cursor;
        }
        let mut weight_cursor = 0_u64;
        for ordinal in 0..metadata.shape.layers as u32 {
            let layer = metadata.layers.get(ordinal as usize).expect("layer");
            for plane in &layer.planes {
                let source = metadata
                    .sources
                    .get_mut(plane.source_index as usize)
                    .expect("plane");
                source.destination_span = 0;
                source.destination_offset = weight_cursor;
                weight_cursor =
                    advance_weight_cursor(weight_cursor, source.destination_length, profile_kind)
                        .expect("weight cursor");
            }
        }
        for name in specials {
            let index = source_index(&metadata, name).expect("source index");
            let source = metadata.sources.get_mut(index).expect("special source");
            source.destination_span = 0;
            source.destination_offset = weight_cursor;
            weight_cursor =
                advance_weight_cursor(weight_cursor, source.destination_length, profile_kind)
                    .expect("weight cursor");
        }
        metadata.regions = vec![
            ResidentRegionMetadata {
                region_ordinal: 0,
                region_kind: 0,
                state_role: if profile_kind.is_mixed() { 3 } else { 1 },
                layer_start: 0,
                layer_count: metadata.shape.layers as u32,
            },
            ResidentRegionMetadata {
                region_ordinal: 1,
                region_kind: 1,
                state_role: if profile_kind.is_mixed() { 3 } else { 1 },
                layer_start: 0,
                layer_count: metadata.shape.layers as u32,
            },
        ];
        metadata
    }

    #[test]
    fn version_one_refuses_unserialized_attention_extensions() {
        let metadata = typed_producer_metadata(ResidentProfileKind::DenseNative);
        for field in 0..3 {
            let mut changed = metadata.clone();
            match field {
                0 => changed.attention_kinds.push(ResidentAttentionKind {
                    layer_kind: 2,
                    query_heads: 4,
                    kv_heads: 1,
                    head_dim: 512,
                    rotary_dim: 512,
                    rope_base_bits: 0x49742400,
                    window_radius: 0,
                    score_scale_bits: 0x3f800000,
                    value_norm: 1,
                }),
                1 => changed.embedding_scale_bits = 2.0_f32.to_bits(),
                _ => changed.per_layer_input = 512,
            }
            assert_eq!(
                refusal_reason(&changed, "amd-dense-native"),
                "resident metadata extension is not admitted under this profile"
            );
        }
    }

    #[test]
    fn gemma_geometry_and_source_roles_round_trip_through_the_v2_wire() {
        let metadata = typed_producer_metadata(ResidentProfileKind::GemmaEmbedding2);
        assert_eq!(metadata.sources.len(), 412);
        assert_eq!(metadata.layers.len(), 24);
        assert_eq!(metadata.head_source_index, metadata.embedding_source_index);
        for (ordinal, layer) in metadata.layers.iter().enumerate() {
            let full = [5, 11, 17, 23].contains(&ordinal);
            assert_eq!(layer.layer_kind, if full { 2 } else { 3 });
            assert_eq!(
                layer
                    .planes
                    .iter()
                    .map(|plane| plane.field_role)
                    .collect::<Vec<_>>(),
                [0, 1, 2, 3, 9, 10, 11, 34, 35]
            );
            assert_eq!(
                layer
                    .norms
                    .iter()
                    .map(|norm| norm.field_role)
                    .collect::<Vec<_>>(),
                [12, 13, 14, 15, 32, 33, 36, 37]
            );
            let query = &metadata.sources[layer.planes[0].source_index as usize];
            let output = &metadata.sources[layer.planes[3].source_index as usize];
            let head_norm = &metadata.sources[layer.norms[2].source_index as usize];
            assert_eq!(
                query.source_dimensions,
                [512, if full { 2048 } else { 1024 }]
            );
            assert_eq!(
                output.source_dimensions,
                [if full { 2048 } else { 1024 }, 512]
            );
            assert_eq!(head_norm.source_dimensions, [if full { 512 } else { 256 }]);
        }
        let profile = profile("amd-gemma-embedding2");
        let bytes = metadata
            .encode(&producer_context(&metadata, profile))
            .expect("Gemma metadata");
        assert_eq!(&bytes[..27], b"tentaforge-model-metadata/2");
        assert_eq!(
            &bytes[174..258],
            include_bytes!("../goldens/gemma-attention-v2.bin")
        );
        let decoded = ResidentMetadata::decode(&bytes, &context(&metadata, &bytes, profile))
            .expect("finalized Gemma metadata");
        assert_eq!(decoded, metadata);
    }

    /// **The metadata a manifest names decodes for pricing to the full decode's fields** ([`ResidentMetadata::decode_named`]):
    /// Gemma's metadata beside the manifest that names it decodes equal to [`ResidentMetadata::decode`] with the whole
    /// context; the section under a forged address, the section one byte longer, and bytes the section does not name are
    /// refused. **Mutation.** Drop the address or the length check: this fails.
    #[test]
    fn the_metadata_a_manifest_names_decodes_for_pricing_as_the_full_decode_does() {
        let metadata = typed_producer_metadata(ResidentProfileKind::GemmaEmbedding2);
        let profile = profile("amd-gemma-embedding2");
        let bytes = metadata
            .encode(&producer_context(&metadata, profile))
            .expect("Gemma metadata");
        let full = context(&metadata, &bytes, profile);
        let manifest = full.manifest.expect("the manifest");
        let decoded = ResidentMetadata::decode(&bytes, &full).expect("the full decode");
        assert_eq!(
            ResidentMetadata::decode_named(&bytes, manifest).expect("named"),
            decoded
        );
        let mut forged = manifest.clone();
        forged.sections[0].hash = hash("tentaforge-model-section", 99);
        assert!(ResidentMetadata::decode_named(&bytes, &forged).is_err());
        let mut longer = manifest.clone();
        longer.sections[0].length += 1;
        assert!(ResidentMetadata::decode_named(&bytes, &longer).is_err());
        let mut other = bytes.clone();
        let last = other.len() - 1;
        other[last] ^= 1;
        assert!(ResidentMetadata::decode_named(&other, manifest).is_err());
    }

    #[test]
    fn gemma_refuses_other_geometries_versions_roles_and_constructor_orders() {
        let metadata = typed_producer_metadata(ResidentProfileKind::GemmaEmbedding2);
        for field in 0..12 {
            let mut changed = metadata.clone();
            match field {
                0 => changed.metadata_version = 1,
                1 => changed.attention_kinds.reverse(),
                2 => changed.attention_kinds[1].window_radius = 1024,
                3 => changed.attention_kinds[0].score_scale_bits = 0.5_f32.to_bits(),
                4 => changed.attention_kinds[1].value_norm = 0,
                5 => changed.embedding_scale_bits = 1.0_f32.to_bits(),
                6 => changed.per_layer_input = 0,
                7 => changed.layers[5].layer_kind = 3,
                8 => changed.layers[0].planes[7].field_role = 36,
                9 => changed.shape.vocabulary = 768,
                10 => {
                    let index = source_index(&changed, "per_layer_model_proj.weight").unwrap();
                    changed.sources[index].destination_offset += 256;
                }
                _ => {
                    let index = source_index(&changed, "per_layer_proj_norm.weight").unwrap();
                    changed.sources[index].destination_offset += 4;
                }
            }
            assert!(
                changed
                    .encode(&producer_context(&changed, profile("amd-gemma-embedding2")))
                    .is_err(),
                "field {field}"
            );
        }
        let bytes = metadata
            .encode(&producer_context(
                &metadata,
                profile("amd-gemma-embedding2"),
            ))
            .unwrap();
        for count in [0_u32, 1, 3, u32::MAX] {
            let mut changed = bytes.clone();
            changed[174..178].copy_from_slice(&count.to_le_bytes());
            assert!(ResidentMetadata::decode_wire(&changed).is_err());
        }
        for count in [0_usize, 1] {
            let mut changed = bytes.clone();
            changed.drain(178 + count * 36..250);
            changed[174..178].copy_from_slice(&(count as u32).to_le_bytes());
            assert!(ResidentMetadata::decode_wire(&changed).is_err());
        }
        for version in [1_u32, 3] {
            let mut changed = bytes.clone();
            changed[27..31].copy_from_slice(&version.to_le_bytes());
            assert!(ResidentMetadata::decode_wire(&changed).is_err());
        }
        let mut other_domain = bytes.clone();
        other_domain[..27].copy_from_slice(b"tentaforge-model-metadata/1");
        assert!(ResidentMetadata::decode_wire(&other_domain).is_err());
        let dense = typed_producer_metadata(ResidentProfileKind::DenseNative);
        let mut other_domain = dense
            .encode(&producer_context(&dense, profile("amd-dense-native")))
            .unwrap();
        other_domain[..27].copy_from_slice(b"tentaforge-model-metadata/2");
        assert!(ResidentMetadata::decode_wire(&other_domain).is_err());
        for end in 174..258 {
            assert!(ResidentMetadata::decode_wire(&bytes[..end]).is_err());
        }
    }

    fn metadata_for_shape(shape: &ModelShape) -> ResidentMetadata {
        ResidentMetadata {
            metadata_version: 1,
            attention_kinds: Vec::new(),
            embedding_scale_bits: 1.0_f32.to_bits(),
            per_layer_input: 0,
            speech: None,
            voice: None,
            vision: None,
            audio: None,
            routed_stream: None,
            post_norm: None,
            gemma4: None,
            vox: None,
            nemochonk: None,
            muse_glimmer: None,
            moe: None,
            model_snapshot_hash: hash("model-snapshot", 43),
            architecture_name: String::new(),
            shape: *shape,
            sources: Vec::new(),
            layers: Vec::new(),
            head_source_index: 0,
            output_norm_source_index: 0,
            embedding_source_index: 0,
            schedule_class: 0,
            regions: Vec::new(),
        }
    }

    fn check_golden(bytes: &[u8], profile_name: &str) {
        let wire = ResidentMetadata::decode_wire(bytes).expect("wire golden");
        let profile = profile(profile_name);
        let producer_context = producer_context(&wire, profile);
        let encoded = wire.encode(&producer_context).expect("producer encoding");
        let context = context(&wire, &encoded, profile);
        let decoded = ResidentMetadata::decode(&encoded, &context).expect("validated golden");
        assert_eq!(decoded, wire);
        assert_eq!(encoded, bytes);
        assert_eq!(
            context.manifest.expect("manifest").profile,
            profile.descriptor()
        );
        assert_eq!(
            context.admitted_source.identity,
            wire.sources[0].source_artifact_hash
        );
        assert_eq!(context.expected_binding_schema.id, "synthetic-binding");
    }

    #[test]
    fn independent_goldens_cover_dense_and_mixed_shapes() {
        check_golden(DENSE_7B, "amd-dense-native");
        check_golden(DENSE_11B, "amd-dense-native");
        check_golden(MIXED, "amd-qwen38-mixed");
    }

    /// A source's digest is read in the one version this build computes: a plugin given the digest of a build before or after
    /// it refuses the load by name, and that build's plugin refuses this one's.
    #[test]
    fn a_sources_digest_of_another_version_is_refused_by_name() {
        let wire = ResidentMetadata::decode_wire(DENSE_7B).expect("wire golden");
        let profile = profile("amd-dense-native");
        let own = SchemaId::SOURCE_DIGEST_VERSION;
        for version in [own - 1, own + 1] {
            let mut context = context(&wire, DENSE_7B, profile);
            let mut source = context.admitted_source.clone();
            source.identity = ContentHash::new(
                SchemaId::new("gguf-artifact", version).expect("a schema"),
                *source.identity.digest(),
            );
            context.admitted_source = &source;
            let Err(refused) = ResidentMetadata::decode(DENSE_7B, &context) else {
                panic!("version {version} was admitted");
            };
            assert!(
                refused
                    .to_string()
                    .contains("external identity input is not authenticated"),
                "{refused}"
            );
        }
    }

    #[test]
    fn typed_producer_round_trip_builds_metadata_before_encoding() {
        for (profile_kind, profile_name) in [
            (ResidentProfileKind::DenseNative, "amd-dense-native"),
            (ResidentProfileKind::Qwen38Mixed, "amd-qwen38-mixed"),
            (ResidentProfileKind::Qwen36Nvfp4Mixed, "amd-qwen36-nvfp4"),
            (ResidentProfileKind::Qwen3Dense, "amd-qwen3-dense"),
            (ResidentProfileKind::Qwen35Hybrid, "qwen35-hybrid"),
            (
                ResidentProfileKind::LlamaBidirectional,
                "amd-llama-bidirectional",
            ),
        ] {
            let metadata = typed_producer_metadata(profile_kind);
            let profile = profile(profile_name);
            let producer_context = producer_context(&metadata, profile);
            let encoded = metadata
                .encode(&producer_context)
                .expect("producer encoding");
            let finalized_context = context(&metadata, &encoded, profile);
            let decoded = ResidentMetadata::decode(&encoded, &finalized_context)
                .expect("validated producer metadata");
            assert_eq!(decoded, metadata);
            assert_eq!(
                encoded.len(),
                encoded_metadata_len(&metadata).expect("metadata length")
            );
        }
    }

    #[test]
    fn dense_q6_v_and_q4_down_are_accepted_but_other_q4_roles_are_refused() {
        let metadata = typed_producer_metadata_with_dense_variants(
            ResidentProfileKind::DenseNative,
            true,
            true,
            None,
        );
        let profile = profile("amd-dense-native");
        let producer_ctx = producer_context(&metadata, profile);
        let encoded = metadata
            .encode(&producer_ctx)
            .expect("dense variant encoding");
        let finalized_context = context(&metadata, &encoded, profile);
        assert!(ResidentMetadata::decode(&encoded, &finalized_context).is_ok());

        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
        ] {
            let mut rejected = metadata.clone();
            let index = source_index(&rejected, name).expect("dense source");
            rejected.sources[index].source_encoding = 4;
            let producer_context = producer_context(&metadata, profile);
            assert!(
                rejected.encode(&producer_context).is_err(),
                "unexpected Q6 acceptance for {name}"
            );
        }
    }

    /// Encodes `metadata` under `profile_name` and decodes it against the finalized manifest.
    pub(super) fn admitted(
        metadata: &ResidentMetadata,
        profile_name: &str,
    ) -> ExecutionArtifactResult<()> {
        let profile = profile(profile_name);
        let encoded = metadata.encode(&producer_context(metadata, profile))?;
        ResidentMetadata::decode(&encoded, &context(metadata, &encoded, profile)).map(|_| ())
    }

    /// **A file converted from a pinned 16-bit release is admitted in its all-`Q8_0` form**
    /// (ADR-0016 amendment of 2026-10-06): every matrix, the embedding and tied head included, as
    /// 9 → 6 at the 272-byte step, under each converted model's own closed shape — Jina's context of
    /// 32,768, jina-reranker-v3's base of 1e6 at the 151,936 vocabulary, and the 4B reranker's 32
    /// query heads at width 2560. A form that mixes the two (one `Q5_K` matrix in a converted file)
    /// and a shape no model declares are refused.
    #[test]
    fn the_qwen3_profile_admits_a_converted_q8_0_file_in_its_own_shape() {
        let converted = |context: usize, vocabulary: usize, rope_base: f32| ModelShape {
            context,
            vocabulary,
            rope_base,
            ..QWEN3_JINA_SHAPE
        };
        let jina = converted(32_768, 151_936, 3_500_000.0);
        let reranker_v3 = converted(131_072, 151_936, 1_000_000.0);
        let reranker_4b = ModelShape {
            layers: 36,
            hidden: 2560,
            feed_forward: 9728,
            query_heads: 32,
            context: 40_960,
            vocabulary: 151_669,
            rope_base: 1_000_000.0,
            ..QWEN3_JINA_SHAPE
        };
        for shape in [jina, reranker_v3, reranker_4b] {
            let metadata = typed_producer_metadata_with_dense_variants(
                ResidentProfileKind::Qwen3Dense,
                false,
                false,
                Some(shape),
            );
            admitted(&metadata, "amd-qwen3-dense").expect("a converted file is admitted");
            let query =
                &metadata.sources[source_index(&metadata, "blk.1.attn_q.weight").expect("q")];
            let rows = (shape.query_heads * shape.head_dim) as u64;
            assert_eq!(
                (
                    query.source_encoding,
                    query.destination_encoding,
                    query.destination_block_bytes
                ),
                (9, 6, 272)
            );
            assert_eq!(query.source_dimensions, vec![shape.hidden as u64, rows]);
            assert_eq!(
                query.source_byte_length,
                shape.hidden as u64 * rows / 32 * 34
            );
            let embedding =
                &metadata.sources[source_index(&metadata, "token_embd.weight").expect("embedding")];
            assert_eq!(
                (embedding.source_encoding, embedding.destination_encoding),
                (9, 6)
            );
            assert_eq!(metadata.head_source_index, metadata.embedding_source_index);

            let mut mixed = metadata.clone();
            let index = source_index(&mixed, "blk.3.ffn_up.weight").expect("up");
            mixed.sources[index].source_encoding = Q5_K_SOURCE;
            assert!(admitted(&mixed, "amd-qwen3-dense").is_err(), "a mixed form");
        }
        let mut unknown = jina;
        unknown.context = 65_536;
        let metadata = typed_producer_metadata_with_dense_variants(
            ResidentProfileKind::Qwen3Dense,
            false,
            false,
            Some(unknown),
        );
        assert!(
            admitted(&metadata, "amd-qwen3-dense").is_err(),
            "an undeclared shape"
        );
    }

    /// **A file kept as released stores its embedding and every matrix as `BF16`, one form** (owner decision of
    /// 2026-12-02): the 4B reranker's all-`BF16` file is read as [`Qwen3Form::ConvertedBf16`] and admitted, each matrix
    /// 1 → `BF16_RESIDENT` at the 512-byte step; a `BF16` file with one `Q8_0` matrix and a `Q8_0` file with one `BF16`
    /// matrix, each record laid out honestly for its own encoding, are refused at that record. Which backend loads the
    /// file is the producer's declaration, not the validator's.
    ///
    /// **Mutation caught.** A `BF16` embedding read as the `Q8_0` form.
    #[test]
    fn the_qwen3_profile_admits_an_all_bf16_file_and_refuses_a_mixed_one() {
        let shape = ModelShape {
            layers: 36,
            hidden: 2560,
            feed_forward: 9728,
            query_heads: 32,
            context: 40_960,
            vocabulary: 151_669,
            rope_base: 1_000_000.0,
            ..QWEN3_JINA_SHAPE
        };
        let of = |encoding: u32| {
            typed_producer_metadata_converted_as(
                ResidentProfileKind::Qwen3Dense,
                false,
                false,
                Some(shape),
                encoding,
            )
        };
        let (bf16, q8) = (of(1), of(9));
        assert_eq!(
            qwen3_form(&bf16, ResidentProfileKind::Qwen3Dense),
            Qwen3Form::ConvertedBf16
        );
        admitted(&bf16, "amd-qwen3-dense").expect("an all-BF16 file is admitted");
        admitted(&q8, "amd-qwen3-dense").expect("an all-Q8_0 file is admitted");
        for source in bf16
            .sources
            .iter()
            .filter(|source| source.source_encoding != 0)
        {
            assert_eq!(
                (
                    source.source_encoding,
                    source.destination_encoding,
                    source.destination_block_bytes as usize
                ),
                (1, BF16_RESIDENT, super::super::BF16_STEP_BYTES),
                "{}",
                source.name
            );
        }
        // one record of `into` replaced by `from`'s record of the same name, laid out for its own encoding, at its offset
        let swapped = |into: &ResidentMetadata, from: &ResidentMetadata, name: &str| {
            let mut mixed = into.clone();
            let index = source_index(&mixed, name).expect("the record");
            let offset = mixed.sources[index].source_byte_offset;
            mixed.sources[index] =
                from.sources[source_index(from, name).expect("its twin")].clone();
            mixed.sources[index].source_byte_offset = offset;
            mixed
        };
        for (mixed, what) in [
            (
                swapped(&bf16, &q8, "blk.3.ffn_up.weight"),
                "a BF16 file with one Q8_0 matrix",
            ),
            (
                swapped(&q8, &bf16, "blk.3.ffn_up.weight"),
                "a Q8_0 file with one BF16 matrix",
            ),
        ] {
            let refusal = admitted(&mixed, "amd-qwen3-dense").expect_err(what);
            assert!(
                refusal
                    .to_string()
                    .contains("source encoding or layout is invalid"),
                "{what}: {refusal}"
            );
        }
    }

    /// The shape jina's MLX repository declares (and its converted `Q8_0` files): context 32,768.
    const QWEN3_JINA_MLX_SHAPE: ModelShape = ModelShape {
        context: 32_768,
        vocabulary: 151_936,
        rope_base: 3_500_000.0,
        ..QWEN3_JINA_SHAPE
    };

    /// **A file converted exactly from an MLX release** (ADR-0016 amendment of 2026-10-07, MLX
    /// serving): the converted fixture with every `Q8_0` matrix replaced by three records — the
    /// codes `[words, rows]` at `bits`, owning the D3 destination, and its scales and biases
    /// `[columns / group, rows]` in `scale_encoding`, owning none — re-placed in constructor order.
    fn affine_qwen3_metadata(bits: u32, group: usize, scale_encoding: u32) -> ResidentMetadata {
        let converted = typed_producer_metadata_with_dense_variants(
            ResidentProfileKind::Qwen3Dense,
            false,
            false,
            Some(QWEN3_JINA_MLX_SHAPE),
        );
        let layout = AffineResident::new(bits, group).expect("an MLX setting");
        let width = if scale_encoding == 0 { 4 } else { 2 };
        let step = layout.step_bytes() as u64;
        let mut offset = 4096_u64;
        let mut sources = Vec::new();
        for source in &converted.sources {
            if source.source_encoding != 9 {
                let mut kept = source.clone();
                kept.source_byte_offset = offset;
                offset += kept.source_byte_length;
                sources.push(kept);
                continue;
            }
            let [columns, rows] = source.source_dimensions[..] else {
                panic!("a matrix")
            };
            let words = columns * u64::from(bits) / 32;
            let groups = columns / group as u64;
            let padded = rows.next_multiple_of(128);
            sources.push(ResidentMetadataSource {
                source_byte_offset: offset,
                source_byte_length: words * rows * 4,
                source_dimensions: vec![words, rows],
                source_encoding: MLX_AFFINE_SOURCE,
                destination_length: padded * (columns / 128) * step,
                destination_rows: padded as u32,
                destination_columns: columns as u32,
                destination_groups: rows.div_ceil(32) as u32,
                destination_encoding: MLX_AFFINE_RESIDENT,
                destination_group_shift: 5,
                destination_row_padding: (padded - rows) as u32,
                destination_block_bytes: step as u32,
                destination_alignment: 256,
                ..source.clone()
            });
            offset += words * rows * 4;
            let (scales, biases) = affine_sidecar_names(&source.name).expect("codes");
            for name in [scales, biases] {
                sources.push(ResidentMetadataSource {
                    name,
                    source_byte_offset: offset,
                    source_byte_length: groups * rows * width,
                    source_dimensions: vec![groups, rows],
                    source_encoding: scale_encoding,
                    destination_length: 0,
                    destination_rows: 0,
                    destination_columns: 0,
                    destination_groups: 0,
                    destination_encoding: MLX_AFFINE_RESIDENT,
                    destination_group_shift: 0,
                    destination_row_padding: 0,
                    destination_block_bytes: 0,
                    destination_alignment: 256,
                    ..source.clone()
                });
                offset += groups * rows * width;
            }
        }
        sources.sort_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
        let mut metadata = ResidentMetadata {
            sources,
            ..converted.clone()
        };
        let index = |metadata: &ResidentMetadata, name: &str| {
            source_index(metadata, name).expect(name) as u32
        };
        let mut cursor = 0_u64;
        let mut place = |metadata: &mut ResidentMetadata, name: &str| {
            let codes = index(metadata, name) as usize;
            metadata.sources[codes].destination_offset = cursor;
            let length = metadata.sources[codes].destination_length;
            for sidecar in affine_sidecar_names(name)
                .map(|(s, b)| [s, b])
                .expect("codes")
            {
                let at = index(metadata, &sidecar) as usize;
                metadata.sources[at].destination_span = 0;
                metadata.sources[at].destination_offset = cursor;
            }
            cursor = advance_weight_cursor(cursor, length, ResidentProfileKind::Qwen3Dense)
                .expect("cursor");
        };
        for ordinal in 0..metadata.layers.len() {
            for plane in 0..metadata.layers[ordinal].planes.len() {
                let role = metadata.layers[ordinal].planes[plane].field_role;
                let name =
                    expected_name_for_role(ordinal as u32, role, ResidentProfileKind::Qwen3Dense)
                        .expect("plane name");
                place(&mut metadata, &name);
                metadata.layers[ordinal].planes[plane].source_index = index(&metadata, &name);
            }
            for norm in 0..metadata.layers[ordinal].norms.len() {
                let role = metadata.layers[ordinal].norms[norm].field_role;
                let name =
                    expected_name_for_role(ordinal as u32, role, ResidentProfileKind::Qwen3Dense)
                        .expect("norm name");
                metadata.layers[ordinal].norms[norm].source_index = index(&metadata, &name);
            }
        }
        place(&mut metadata, "token_embd.weight");
        metadata.embedding_source_index = index(&metadata, "token_embd.weight");
        metadata.head_source_index = metadata.embedding_source_index;
        metadata.output_norm_source_index = index(&metadata, "output_norm.weight");
        metadata
    }

    /// **The dense `qwen3` profile admits a file converted exactly from MLX at every setting the
    /// family has** (ADR-0016 amendment of 2026-10-07, MLX serving): each matrix as codes
    /// 184 → 185 at its own step `8 · 128 / group + 16 · bits`, its scales and biases beside it
    /// owning no bytes and no manifest tensor, in each scale dtype.
    ///
    /// **Mutation caught.** A profile row dropped, a setting read off the step alone, a sidecar
    /// given a manifest tensor or left unplaced: one setting below is refused.
    #[test]
    fn the_qwen3_profile_admits_an_mlx_affine_file_at_every_setting() {
        for bits in crate::AFFINE_BITS {
            for group in crate::AFFINE_GROUPS {
                for scale_encoding in [0, 1, 2] {
                    let metadata = affine_qwen3_metadata(bits, group, scale_encoding);
                    admitted(&metadata, "amd-qwen3-dense").unwrap_or_else(|error| {
                        panic!("{bits} bits, group {group}, scales {scale_encoding}: {error:?}")
                    });
                }
            }
        }
        let metadata = affine_qwen3_metadata(4, 64, 0);
        let source = |name: &str| &metadata.sources[source_index(&metadata, name).expect(name)];
        let query = source("blk.0.attn_q.weight");
        assert_eq!(query.source_dimensions, vec![128, 2048]);
        assert_eq!(
            (query.destination_block_bytes, query.destination_length),
            (16 + 64, 2048 * 8 * 80)
        );
        assert_eq!(
            source("blk.0.attn_q.scales").source_dimensions,
            vec![16, 2048]
        );
        let embedding = source("token_embd.weight");
        assert_eq!(embedding.destination_rows, 151_936);
        assert_eq!(metadata.sources.len(), 28 * (7 * 3 + 4) + 3 + 1);
    }

    /// **Every way an affine record can disagree with its setting, its sidecars or its form is
    /// refused** (ADR-0016 amendment of 2026-10-07, MLX serving).
    ///
    /// **Mutation caught.** Each check in `expected_affine_source` and `mark_affine_sidecars`: the
    /// case that names it is admitted.
    #[test]
    fn an_affine_record_out_of_its_setting_is_refused() {
        let metadata = affine_qwen3_metadata(4, 64, 0);
        admitted(&metadata, "amd-qwen3-dense").expect("the fixture");
        let at =
            |metadata: &ResidentMetadata, name: &str| source_index(metadata, name).expect(name);
        let changed = |change: &dyn Fn(&mut ResidentMetadata)| {
            let mut changed = metadata.clone();
            change(&mut changed);
            changed
        };
        let cases: Vec<(&str, ResidentMetadata)> = vec![
            (
                "seven bits a code",
                changed(&|metadata| {
                    let codes = at(metadata, "blk.2.ffn_up.weight");
                    metadata.sources[codes].source_dimensions[0] = 1024 * 7 / 32;
                }),
            ),
            (
                "group 16",
                changed(&|metadata| {
                    for name in ["blk.2.ffn_up.scales", "blk.2.ffn_up.biases"] {
                        let sidecar = at(metadata, name);
                        metadata.sources[sidecar].source_dimensions[0] = 64;
                    }
                }),
            ),
            (
                "biases of another dtype",
                changed(&|metadata| {
                    let biases = at(metadata, "blk.2.ffn_up.biases");
                    metadata.sources[biases].source_encoding = 2;
                }),
            ),
            (
                "scales of another shape",
                changed(&|metadata| {
                    let scales = at(metadata, "blk.2.ffn_up.scales");
                    metadata.sources[scales].source_dimensions[1] = 3071;
                }),
            ),
            (
                "a step that is not the setting's",
                changed(&|metadata| {
                    let codes = at(metadata, "blk.2.ffn_up.weight");
                    metadata.sources[codes].destination_block_bytes = 72;
                }),
            ),
            (
                "a sidecar owning bytes",
                changed(&|metadata| {
                    let scales = at(metadata, "blk.2.ffn_up.scales");
                    metadata.sources[scales].destination_length = 256;
                }),
            ),
            (
                "a sidecar away from its codes",
                changed(&|metadata| {
                    let biases = at(metadata, "blk.2.ffn_up.biases");
                    metadata.sources[biases].destination_offset += 256;
                }),
            ),
            (
                "a sidecar of a weight encoding",
                changed(&|metadata| {
                    let scales = at(metadata, "blk.2.ffn_up.scales");
                    metadata.sources[scales].source_encoding = 9;
                }),
            ),
            (
                "an affine matrix in a converted file",
                changed(&|metadata| {
                    let embedding = at(metadata, "token_embd.weight");
                    metadata.sources[embedding].source_encoding = 9;
                }),
            ),
        ];
        for (case, metadata) in cases {
            assert!(admitted(&metadata, "amd-qwen3-dense").is_err(), "{case}");
        }
        // A missing sidecar changes the name set, which is refused before anything else.
        let mut missing = metadata.clone();
        missing.sources.remove(at(&missing, "blk.5.attn_k.biases"));
        assert!(
            admitted(&missing, "amd-qwen3-dense").is_err(),
            "a missing sidecar"
        );
        // The setting is admitted only under a row that names it: the same codes against the
        // version 2 rows alone have none.
        let codes = &metadata.sources[at(&metadata, "blk.0.attn_q.weight")];
        let rows = crate::profile_recipe(ResidentProfileKind::Qwen3Dense).1;
        assert!(
            expected_affine_source(&metadata, codes, &rows, ResidentProfileKind::Qwen3Dense)
                .is_ok()
        );
        assert!(
            expected_affine_source(
                &metadata,
                codes,
                &rows[..3],
                ResidentProfileKind::Qwen3Dense
            )
            .is_err()
        );
        // and nowhere else: the same file under the Llama bidirectional profile.
        assert!(admitted(&metadata, LLAMA_BIDIRECTIONAL).is_err());
    }

    /// **The dense `qwen3` profile admits the two files' layout** (ADR-0016 amendment of
    /// 2026-10-04): `Q5_K` as 120 → 121 at the 176-byte step, `Q6_K` as 4 → 8 wherever the file
    /// stores it, one-head-wide Q/K norms, all layers full attention, schedule class 1 with no
    /// recurrence, and KV state regions.
    #[test]
    fn the_qwen3_profile_admits_q5_k_q6_k_and_its_own_layout() {
        let metadata = typed_producer_metadata(ResidentProfileKind::Qwen3Dense);
        admitted(&metadata, "amd-qwen3-dense").expect("the qwen3 fixture is admitted");
        let encoding = |name: &str| {
            let source = &metadata.sources[source_index(&metadata, name).expect(name)];
            (
                source.source_encoding,
                source.destination_encoding,
                source.destination_block_bytes,
                source.source_byte_length,
                source.source_dimensions.clone(),
            )
        };
        assert_eq!(
            encoding("blk.1.attn_q.weight"),
            (120, 121, 176, 2048 * 1024 / 256 * 176, vec![1024, 2048])
        );
        assert_eq!(encoding("blk.7.attn_output.weight").0, 120);
        assert_eq!(encoding("blk.0.attn_output.weight").1, 8);
        assert_eq!(encoding("blk.0.ffn_down.weight").1, 8);
        assert_eq!(encoding("blk.1.ffn_down.weight").1, 121);
        assert_eq!(
            encoding("token_embd.weight"),
            (4, 8, 210, 151_936 * 1024 / 256 * 210, vec![1024, 151_936])
        );
        assert_eq!(encoding("blk.0.attn_q_norm.weight").4, vec![128]);
        assert!(metadata.layers.iter().all(|layer| layer.layer_kind == 0));
        assert_eq!(metadata.schedule_class, 1);
        assert!(metadata.shape.recurrence.is_none());
        assert!(metadata.regions.iter().all(|region| region.state_role == 1));
        assert_eq!(
            metadata.layers[0]
                .norms
                .iter()
                .map(|norm| metadata.sources[norm.source_index as usize].name.as_str())
                .collect::<Vec<_>>(),
            [
                "blk.0.attn_norm.weight",
                "blk.0.ffn_norm.weight",
                "blk.0.attn_q_norm.weight",
                "blk.0.attn_k_norm.weight"
            ]
        );
        // A 256-byte boundary between planes, as in the mixed profiles.
        assert!(
            metadata
                .sources
                .iter()
                .filter(|source| source.destination_span == 0)
                .all(|source| source.destination_offset % 256 == 0)
        );

        // The reranker's shape: its own vocabulary paired with its own rotary base.
        let mut reranker = metadata.clone();
        reranker.shape.vocabulary = 151_669;
        reranker.shape.rope_base = 1_000_000.0;
        assert!(validate_shape(&reranker, ResidentProfileKind::Qwen3Dense).is_ok());
        let mut crossed = metadata.clone();
        crossed.shape.rope_base = 1_000_000.0;
        assert!(
            validate_shape(&crossed, ResidentProfileKind::Qwen3Dense).is_err(),
            "Jina's vocabulary with the reranker's rotary base"
        );
        let mut recurrent = metadata.clone();
        recurrent.shape.recurrence = Some(RecurrenceShape {
            gdp: None,
            state: 128,
            key_heads: 16,
            value_heads: 48,
            conv_kernel: 4,
            full_attention_interval: 4,
        });
        assert!(admitted(&recurrent, "amd-qwen3-dense").is_err());
        let mut renamed = metadata.clone();
        renamed.architecture_name = "qwen35".to_owned();
        assert!(admitted(&renamed, "amd-qwen3-dense").is_err());
        // The same metadata under any other profile is refused.
        for other in ["amd-dense-native", "amd-qwen38-mixed", "amd-qwen36-nvfp4"] {
            assert!(
                admitted(&metadata, other).is_err(),
                "admitted under {other}"
            );
        }
    }

    /// **The hybrid profile admits the small Qwen3.5 files and nothing else** (ADR-0016 amendment
    /// of 2026-10-06): the 0.8B's metadata — every geometry read from its shape, the head tied to
    /// the `Q6_K` embedding, each matrix in its own format among `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` —
    /// validates; the 4B's shape is admitted beside it; the same metadata under the 27B's profile,
    /// a fifth source format, a separate head, an untied head association or the 27B's shape are
    /// refused.
    ///
    /// **Mutation.** Let the hybrid keep `output.weight`, accept any source encoding, or take its
    /// dimensions from the 27B literals: a row fails.
    #[test]
    fn the_hybrid_profile_admits_the_small_qwen35_files_alone() {
        let metadata = typed_producer_metadata(ResidentProfileKind::Qwen35Hybrid);
        assert!(admitted(&metadata, "qwen35-hybrid").is_ok());
        assert_eq!(metadata.head_source_index, metadata.embedding_source_index);
        assert!(source_index(&metadata, "output.weight").is_err());
        let qkv = source_index(&metadata, "blk.0.attn_qkv.weight").expect("a recurrent input");
        assert_eq!(
            metadata.sources[qkv].source_dimensions,
            vec![1024, 6144],
            "2 x 16 x 128 + 16 x 128 channels"
        );
        assert_eq!(metadata.sources[qkv].destination_encoding, Q5_K_RESIDENT);
        let query = source_index(&metadata, "blk.3.attn_q.weight").expect("a gated query");
        assert_eq!(metadata.sources[query].source_dimensions, vec![1024, 4096]);
        for other in ["amd-qwen38-mixed", "amd-qwen36-nvfp4", "amd-qwen3-dense"] {
            assert!(
                admitted(&metadata, other).is_err(),
                "admitted under {other}"
            );
        }
        let mut nvfp4 = metadata.clone();
        nvfp4.sources[query].source_encoding = 5;
        assert!(admitted(&nvfp4, "qwen35-hybrid").is_err(), "a fifth format");
        let mut untied = metadata.clone();
        untied.head_source_index = metadata.output_norm_source_index;
        assert!(
            admitted(&untied, "qwen35-hybrid").is_err(),
            "an untied head"
        );
        let mut four_b = metadata.clone();
        four_b.shape = ModelShape {
            layers: 32,
            hidden: 2560,
            feed_forward: 9216,
            query_heads: 16,
            kv_heads: 4,
            kv_elements: 1024,
            recurrence: Some(RecurrenceShape {
                gdp: None,
                value_heads: 32,
                ..QWEN35_0_8B_SHAPE.recurrence.expect("a recurrence")
            }),
            ..QWEN35_0_8B_SHAPE
        };
        assert!(
            validate_shape(&four_b, ResidentProfileKind::Qwen35Hybrid).is_ok(),
            "the 4B's closed shape"
        );
        let mut large = metadata.clone();
        large.shape = typed_producer_metadata(ResidentProfileKind::Qwen38Mixed).shape;
        // The 27B's shape is the hybrid profile's too, with its own untied head (ADR-0016
        // amendment of 2026-10-17); a neighbouring shape is still refused.
        assert!(
            validate_shape(&large, ResidentProfileKind::Qwen35Hybrid).is_ok(),
            "the 27B stock Q4_K_M is the hybrid profile's"
        );
        assert!(hybrid_head_is_untied(&large.shape));
        assert!(!hybrid_head_is_untied(&four_b.shape));
        large.shape.feed_forward += 1;
        assert!(
            validate_shape(&large, ResidentProfileKind::Qwen35Hybrid).is_err(),
            "a shape beside the 27B"
        );
    }

    /// **`Q6_K` is admitted only where a `qwen3` file stores it**: V, the down projection and the
    /// attention output. Q, K, gate and up are `Q5_K` and nothing else.
    #[test]
    fn the_qwen3_profile_refuses_q6_k_on_the_q5_k_only_roles() {
        let metadata = typed_producer_metadata(ResidentProfileKind::Qwen3Dense);
        let profile = profile("amd-qwen3-dense");
        for name in [
            "blk.1.attn_q.weight",
            "blk.1.attn_k.weight",
            "blk.1.ffn_gate.weight",
            "blk.1.ffn_up.weight",
        ] {
            let mut rejected = metadata.clone();
            let index = source_index(&rejected, name).expect("qwen3 source");
            rejected.sources[index].source_encoding = 4;
            assert!(
                rejected
                    .encode(&producer_context(&metadata, profile))
                    .is_err(),
                "unexpected Q6_K acceptance for {name}"
            );
        }
    }

    /// **The tied head is the embedding, placed once, and only under this profile.**
    ///
    /// The head association must name `token_embd.weight`; a separate `output.weight` source is
    /// not admitted (the name set has none). Under every other profile the head is its own tensor.
    #[test]
    fn the_qwen3_head_is_tied_to_the_embedding_and_nothing_else() {
        let metadata = typed_producer_metadata(ResidentProfileKind::Qwen3Dense);
        assert_eq!(metadata.head_source_index, metadata.embedding_source_index);
        assert!(source_index(&metadata, "output.weight").is_err());

        let mut untied = metadata.clone();
        untied.head_source_index = metadata.output_norm_source_index;
        assert!(admitted(&untied, "amd-qwen3-dense").is_err());

        // A file that also carries `output.weight` is not this profile's file.
        let mut separate = metadata.clone();
        let mut head = separate.sources[metadata.embedding_source_index as usize].clone();
        head.name = "output.weight".to_owned();
        head.source_byte_offset = separate
            .sources
            .iter()
            .map(|source| source.source_byte_offset + source.source_byte_length)
            .max()
            .expect("sources");
        separate.sources.push(head);
        separate
            .sources
            .sort_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
        assert!(admitted(&separate, "amd-qwen3-dense").is_err());

        // Elsewhere, a head that names the embedding is refused.
        let mut dense = typed_producer_metadata(ResidentProfileKind::DenseNative);
        dense.head_source_index = dense.embedding_source_index;
        assert!(admitted(&dense, "amd-dense-native").is_err());
    }

    const LLAMA_BIDIRECTIONAL: &str = "amd-llama-bidirectional";

    /// The reason the codec gives for refusing `metadata` under `profile_name`.
    pub(super) fn refusal_reason(metadata: &ResidentMetadata, profile_name: &str) -> String {
        match admitted(metadata, profile_name) {
            Err(crate::ExecutionArtifactRefusal::Invalid { message }) => message,
            Ok(()) => panic!("admitted under {profile_name}"),
        }
    }

    /// `metadata` with one more source, a copy of `like` renamed to `name` and read from past the
    /// last source byte, in the canonical name order. Its indices are not adjusted: the source
    /// set is refused before any association is read.
    fn with_extra_source(metadata: &ResidentMetadata, like: &str, name: &str) -> ResidentMetadata {
        let mut changed = metadata.clone();
        let mut extra = changed.sources[source_index(&changed, like).expect(like)].clone();
        extra.name = name.to_owned();
        extra.source_byte_offset = changed
            .sources
            .iter()
            .map(|source| source.source_byte_offset + source.source_byte_length)
            .max()
            .expect("sources");
        changed.sources.push(extra);
        changed
            .sources
            .sort_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
        changed
    }

    /// **The Llama bidirectional profile admits the converted Nemotron files' layout** (ADR-0016
    /// amendment of 2026-10-07): every matrix `Q8_0` as 9 → 6 at the 272-byte step, Q and the
    /// attention output 32 heads of 64 wide, K and V the 512-element cache row, the head tied to
    /// the embedding, two norms a layer and no Q/K norm, every layer kind 2, the rotary divisors as
    /// one 32-element F32 constant directly after the output norm, schedule class 1 with no
    /// recurrence, and KV state regions. The same metadata is refused under every other profile.
    ///
    /// **Mutation caught.** Any arm of the new profile changed — its shape, its destination, its
    /// roles, its constants order, its layer kind, its tied head — refuses this fixture or
    /// changes a value asserted below.
    /// **The speech block and version 3 are Whisper's alone** (ADR-0016 amendment of 2026-10-27):
    /// an otherwise admitted Llama bidirectional fixture is refused for exactly the one change.
    #[test]
    fn a_speech_block_or_version_three_is_refused_under_another_profile() {
        let metadata = typed_producer_metadata(ResidentProfileKind::LlamaBidirectional);
        admitted(&metadata, LLAMA_BIDIRECTIONAL).expect("the fixture is admitted");
        let profile = profile(LLAMA_BIDIRECTIONAL);
        let reason = |metadata: &ResidentMetadata| {
            metadata
                .encode(&producer_context(metadata, profile))
                .expect_err("refused")
                .to_string()
        };
        let mut speech = metadata.clone();
        speech.speech = Some(SpeechMetadata {
            mel_bins: 80,
            audio_context: 1500,
            audio_state: 512,
            audio_heads: 8,
            audio_layers: 6,
            text_context: 448,
            text_state: 512,
            text_heads: 8,
            text_layers: 6,
            vocabulary: 51_865,
            weight_form: WEIGHT_FORM_FP16,
            vocabulary_entries: Vec::new(),
        });
        assert!(
            reason(&speech).contains("speech block is not admitted under this profile"),
            "{}",
            reason(&speech)
        );
        let mut version_three = metadata.clone();
        version_three.metadata_version = 3;
        assert!(
            reason(&version_three).contains("extension is not admitted under this profile"),
            "{}",
            reason(&version_three)
        );
    }

    #[test]
    fn the_llama_bidirectional_profile_admits_its_own_layout() {
        let metadata = typed_producer_metadata(ResidentProfileKind::LlamaBidirectional);
        admitted(&metadata, LLAMA_BIDIRECTIONAL).expect("the Nemotron fixture is admitted");
        // 16 layers of seven planes and two norms, the output norm, the divisors, the embedding.
        assert_eq!(metadata.sources.len(), 16 * 9 + 3);
        let source = |name: &str| &metadata.sources[source_index(&metadata, name).expect(name)];
        let layout = |name: &str| {
            let source = source(name);
            (
                source.source_encoding,
                source.destination_encoding,
                source.destination_block_bytes,
                source.source_dimensions.clone(),
            )
        };
        assert_eq!(layout("blk.0.attn_q.weight"), (9, 6, 272, vec![2048, 2048]));
        assert_eq!(layout("blk.0.attn_k.weight"), (9, 6, 272, vec![2048, 512]));
        assert_eq!(layout("blk.9.attn_v.weight"), (9, 6, 272, vec![2048, 512]));
        assert_eq!(
            layout("blk.0.attn_output.weight"),
            (9, 6, 272, vec![2048, 2048])
        );
        assert_eq!(layout("blk.4.ffn_up.weight"), (9, 6, 272, vec![2048, 8192]));
        assert_eq!(
            layout("blk.15.ffn_down.weight"),
            (9, 6, 272, vec![8192, 2048])
        );
        assert_eq!(
            layout("token_embd.weight"),
            (9, 6, 272, vec![2048, 128_256])
        );
        assert_eq!(layout("blk.3.ffn_norm.weight"), (0, 0, 4, vec![2048]));
        let key = source("blk.0.attn_k.weight");
        assert_eq!(key.source_byte_length, 2048 * 512 / 32 * 34);
        assert_eq!(
            (key.destination_rows, key.destination_row_padding),
            (512, 0)
        );
        // The tied head: one record, no `output.weight`.
        assert_eq!(metadata.head_source_index, metadata.embedding_source_index);
        assert!(source_index(&metadata, "output.weight").is_err());
        // Two norms a layer, no Q/K norm.
        assert_eq!(
            metadata.layers[0]
                .norms
                .iter()
                .map(|norm| metadata.sources[norm.source_index as usize].name.as_str())
                .collect::<Vec<_>>(),
            ["blk.0.attn_norm.weight", "blk.0.ffn_norm.weight"]
        );
        assert!(source_index(&metadata, "blk.0.attn_q_norm.weight").is_err());
        // The divisors: 32 F32, directly after the output norm, which follows every layer's norms.
        let output_norm = source("output_norm.weight");
        assert_eq!(
            (output_norm.destination_span, output_norm.destination_offset),
            (1, 16 * 2 * 2048 * 4)
        );
        let divisors = source("rope_freqs.weight");
        assert_eq!(layout("rope_freqs.weight"), (0, 0, 4, vec![32]));
        assert_eq!(
            (
                divisors.destination_span,
                divisors.destination_offset,
                divisors.destination_length
            ),
            (1, output_norm.destination_offset + 2048 * 4, 128)
        );
        assert!(metadata.layers.iter().all(|layer| layer.layer_kind == 2));
        assert_eq!(metadata.schedule_class, 1);
        assert!(metadata.shape.recurrence.is_none());
        assert!(metadata.regions.iter().all(|region| region.state_role == 1));
        // A 256-byte boundary between planes, as in the mixed profiles.
        assert!(
            metadata
                .sources
                .iter()
                .filter(|source| source.destination_span == 0)
                .all(|source| source.destination_offset % 256 == 0)
        );
        for other in [
            "amd-dense-native",
            "amd-qwen38-mixed",
            "amd-qwen36-nvfp4",
            "amd-qwen3-dense",
        ] {
            assert!(
                admitted(&metadata, other).is_err(),
                "admitted under {other}"
            );
        }
    }

    /// **One closed shape, and it is this profile's alone**: the Nemotron shape is admitted under
    /// `amd-llama-bidirectional` and under no other profile; the dense Bielik `llama` shapes stay
    /// admitted under `amd-dense-native` and are refused here; and every scalar of the closed
    /// shape is held, the architecture name included.
    ///
    /// **Mutation caught.** The new shape added to the dense `llama` list, the dense shapes added
    /// to the new one, or a scalar of the tuple loosened.
    #[test]
    fn the_llama_bidirectional_shape_is_closed_and_its_own() {
        let nemotron = typed_producer_metadata(ResidentProfileKind::LlamaBidirectional);
        assert!(validate_shape(&nemotron, ResidentProfileKind::LlamaBidirectional).is_ok());
        for other in [
            ResidentProfileKind::DenseNative,
            ResidentProfileKind::Qwen38Mixed,
            ResidentProfileKind::Qwen36Nvfp4Mixed,
            ResidentProfileKind::Qwen3Dense,
        ] {
            assert!(validate_shape(&nemotron, other).is_err(), "{other:?}");
        }
        for golden in [DENSE_7B, DENSE_11B] {
            let dense = ResidentMetadata::decode_wire(golden).expect("dense golden");
            assert_eq!(dense.architecture_name, "llama");
            assert!(validate_shape(&dense, ResidentProfileKind::DenseNative).is_ok());
            assert!(validate_shape(&dense, ResidentProfileKind::LlamaBidirectional).is_err());
        }
        let changes: [fn(&mut ResidentMetadata); 11] = [
            |metadata| metadata.shape.rope_base = 1_000_000.0,
            |metadata| metadata.shape.epsilon = 1.0e-6,
            |metadata| metadata.shape.context = 32_768,
            |metadata| metadata.shape.vocabulary = 128_000,
            |metadata| metadata.shape.layers = 28,
            |metadata| metadata.shape.query_heads = 16,
            |metadata| {
                metadata.shape.head_dim = 128;
                metadata.shape.kv_elements = 1024;
                metadata.shape.rotary_dim = 128;
            },
            |metadata| metadata.shape.rotary_dim = 32,
            |metadata| {
                metadata.shape.recurrence = Some(RecurrenceShape {
                    gdp: None,
                    state: 128,
                    key_heads: 16,
                    value_heads: 48,
                    conv_kernel: 4,
                    full_attention_interval: 4,
                });
            },
            |metadata| metadata.architecture_name = "qwen3".to_owned(),
            |metadata| metadata.architecture_name = "llama_bidirec".to_owned(),
        ];
        for (index, change) in changes.into_iter().enumerate() {
            let mut changed = nemotron.clone();
            change(&mut changed);
            assert!(
                validate_shape(&changed, ResidentProfileKind::LlamaBidirectional).is_err(),
                "change {index}"
            );
        }
    }

    /// **Layer kind 2 — attention with no mask — is this profile's and only this profile's**:
    /// every layer of a Llama bidirectional model declares it, a causal (0), recurrent (1) or
    /// unknown kind there is refused, and kind 2 in any other profile's model is refused.
    ///
    /// **Mutation caught.** `expected_layer_kind` answering 0 for the new profile, or 2 for any
    /// other: one of the refusals below disappears.
    #[test]
    fn layer_kind_two_is_required_here_and_refused_everywhere_else() {
        let metadata = typed_producer_metadata(ResidentProfileKind::LlamaBidirectional);
        for (layer, kind) in [(0, 0), (5, 1), (15, 3)] {
            let mut changed = metadata.clone();
            changed.layers[layer].layer_kind = kind;
            assert_eq!(
                refusal_reason(&changed, LLAMA_BIDIRECTIONAL),
                "layer kind is invalid",
                "layer {layer} kind {kind}"
            );
        }
        for (profile_kind, name, layer) in [
            (ResidentProfileKind::DenseNative, "amd-dense-native", 0),
            (ResidentProfileKind::Qwen3Dense, "amd-qwen3-dense", 7),
            // A full-attention layer and a recurrent one.
            (ResidentProfileKind::Qwen38Mixed, "amd-qwen38-mixed", 3),
            (ResidentProfileKind::Qwen38Mixed, "amd-qwen38-mixed", 0),
            (ResidentProfileKind::Qwen36Nvfp4Mixed, "amd-qwen36-nvfp4", 3),
        ] {
            let mut changed = typed_producer_metadata(profile_kind);
            changed.layers[layer].layer_kind = 2;
            assert_eq!(
                refusal_reason(&changed, name),
                "layer kind is invalid",
                "{name} layer {layer}"
            );
        }
    }

    /// **The rotary divisors are one F32 constant of 32, directly after the output norm**, and a
    /// source of this profile's name set alone: metadata without them, with them under another
    /// name, anywhere else in the constants span, in the weights span, with other dimensions or
    /// another encoding is refused, and another profile's metadata that carries them is refused.
    ///
    /// **Mutation caught.** The divisors dropped from the name set, their placement check
    /// removed or moved before the output norm, or their dimension taken from another field.
    #[test]
    fn the_rotary_divisors_are_one_constant_after_the_output_norm() {
        let metadata = typed_producer_metadata(ResidentProfileKind::LlamaBidirectional);
        let divisors = source_index(&metadata, ROTARY_DIVISORS_SOURCE).expect("divisors");

        let mut missing = metadata.clone();
        missing.sources.remove(divisors);
        // The embedding sorts after the divisors; keep both associations on it.
        missing.head_source_index -= 1;
        missing.embedding_source_index -= 1;
        assert_eq!(
            refusal_reason(&missing, LLAMA_BIDIRECTIONAL),
            "source count does not match shape"
        );

        let mut renamed = metadata.clone();
        renamed.sources[divisors].name = "rope_freqs.bias".to_owned();
        assert_eq!(
            refusal_reason(&renamed, LLAMA_BIDIRECTIONAL),
            "source name set is not canonical"
        );

        let mut gap = metadata.clone();
        gap.sources[divisors].destination_offset += 8;
        assert_eq!(
            refusal_reason(&gap, LLAMA_BIDIRECTIONAL),
            "rotary divisor layout is invalid"
        );

        let mut weights = metadata.clone();
        weights.sources[divisors].destination_span = 0;
        assert_eq!(
            refusal_reason(&weights, LLAMA_BIDIRECTIONAL),
            "rotary divisor layout is invalid"
        );

        // Before the output norm instead of after it.
        let mut swapped = metadata.clone();
        let output_norm = metadata.output_norm_source_index as usize;
        let output_offset = swapped.sources[output_norm].destination_offset;
        swapped.sources[divisors].destination_offset = output_offset;
        swapped.sources[output_norm].destination_offset = output_offset + 128;
        assert_eq!(
            refusal_reason(&swapped, LLAMA_BIDIRECTIONAL),
            "final norm layout is invalid"
        );

        // One divisor per head element instead of per rotary pair, and a second axis.
        let mut wide = metadata.clone();
        let source = &mut wide.sources[divisors];
        source.source_dimensions = vec![64];
        source.source_byte_length = 256;
        source.destination_length = 256;
        source.destination_rows = 64;
        assert_eq!(
            refusal_reason(&wide, LLAMA_BIDIRECTIONAL),
            "source encoding or layout is invalid"
        );
        let mut matrix = metadata.clone();
        matrix.sources[divisors].source_dimensions = vec![32, 1];
        assert_eq!(
            refusal_reason(&matrix, LLAMA_BIDIRECTIONAL),
            "source encoding or layout is invalid"
        );

        for (source_encoding, destination_encoding) in [(9, 0), (0, 6), (2, 0)] {
            let mut encoded = metadata.clone();
            encoded.sources[divisors].source_encoding = source_encoding;
            encoded.sources[divisors].destination_encoding = destination_encoding;
            assert_eq!(
                refusal_reason(&encoded, LLAMA_BIDIRECTIONAL),
                "source encoding or layout is invalid",
                "{source_encoding} -> {destination_encoding}"
            );
        }

        // Under the dense `qwen3` profile, the same constant is a source no role names.
        let qwen3 = with_extra_source(
            &typed_producer_metadata(ResidentProfileKind::Qwen3Dense),
            "output_norm.weight",
            ROTARY_DIVISORS_SOURCE,
        );
        assert_eq!(
            refusal_reason(&qwen3, "amd-qwen3-dense"),
            "source count does not match shape"
        );
    }

    /// **No Q/K norm under this profile**: roles 14 and 15 have no name here (they do under the
    /// dense `qwen3` profile), a layer that declares either is refused, and a file that carries
    /// `attn_q_norm` tensors is not this profile's file.
    ///
    /// **Mutation caught.** The `qwen3` norm roles reused for the new profile.
    #[test]
    fn q_and_k_norm_roles_are_refused_under_the_llama_bidirectional_profile() {
        for role in [14, 15] {
            assert!(
                expected_name_for_role(0, role, ResidentProfileKind::LlamaBidirectional).is_err()
            );
            assert!(expected_name_for_role(0, role, ResidentProfileKind::Qwen3Dense).is_ok());
        }
        let metadata = typed_producer_metadata(ResidentProfileKind::LlamaBidirectional);

        let mut extra = metadata.clone();
        let norm = extra.layers[0].norms[0].clone();
        extra.layers[0].norms.push(ResidentNormReference {
            field_role: 14,
            ..norm
        });
        assert_eq!(
            refusal_reason(&extra, LLAMA_BIDIRECTIONAL),
            "layer role cardinality is invalid"
        );

        let mut renamed = metadata.clone();
        renamed.layers[2].norms[1].field_role = 15;
        assert_eq!(
            refusal_reason(&renamed, LLAMA_BIDIRECTIONAL),
            "norm role order is invalid"
        );

        let carried = with_extra_source(
            &metadata,
            "blk.0.attn_norm.weight",
            "blk.0.attn_q_norm.weight",
        );
        assert_eq!(
            refusal_reason(&carried, LLAMA_BIDIRECTIONAL),
            "source count does not match shape"
        );
    }

    /// **The tied head under this profile**: the head association must name `token_embd.weight`,
    /// the embedding association too, and a file that also carries `output.weight` is not this
    /// profile's file.
    ///
    /// **Mutation caught.** The new profile left out of `ties_head`: the head is then looked for as
    /// `output.weight` and the admitted fixture is refused.
    #[test]
    fn the_llama_bidirectional_head_is_tied_to_the_embedding() {
        let metadata = typed_producer_metadata(ResidentProfileKind::LlamaBidirectional);
        let divisors = source_index(&metadata, ROTARY_DIVISORS_SOURCE).expect("divisors") as u32;
        for head in [metadata.output_norm_source_index, divisors] {
            let mut untied = metadata.clone();
            untied.head_source_index = head;
            assert_eq!(
                refusal_reason(&untied, LLAMA_BIDIRECTIONAL),
                "tied head source association is invalid"
            );
        }

        let mut moved = metadata.clone();
        moved.embedding_source_index = metadata.output_norm_source_index;
        assert_eq!(
            refusal_reason(&moved, LLAMA_BIDIRECTIONAL),
            "special source association is invalid"
        );

        let separate = with_extra_source(&metadata, "token_embd.weight", "output.weight");
        assert_eq!(
            refusal_reason(&separate, LLAMA_BIDIRECTIONAL),
            "source count does not match shape"
        );
    }

    /// **The NVFP4 profile keeps every matrix in its own encoding and carries the scale records.**
    ///
    /// Its NVFP4 planes are code 5 at the 144-byte step and 128-row padding, its `Q8_0` planes —
    /// the head and the embedding included — code 6, and each scaled NVFP4 plane has its one-element
    /// F32 scale in the constants span under role `20 + r`; the recurrent `attn_qkv` has none.
    #[test]
    fn the_nvfp4_profile_admits_its_own_encodings_and_scale_records() {
        let metadata = typed_producer_metadata(ResidentProfileKind::Qwen36Nvfp4Mixed);
        let encoding = |name: &str| {
            let source = &metadata.sources[source_index(&metadata, name).expect(name)];
            (
                source.source_encoding,
                source.destination_encoding,
                source.destination_block_bytes,
                source.source_byte_length,
            )
        };
        assert_eq!(
            encoding("blk.3.ffn_down.weight"),
            (5, 5, 144, 17408 * 5120 / 64 * 36)
        );
        assert_eq!(encoding("blk.0.attn_qkv.weight").1, 5);
        assert_eq!(encoding("blk.3.attn_q.weight").1, 5);
        assert_eq!(encoding("blk.0.attn_gate.weight").1, 6);
        assert_eq!(encoding("output.weight").1, 6);
        assert_eq!(encoding("token_embd.weight").1, 6);
        assert_eq!(encoding("blk.3.attn_q.scale"), (0, 0, 4, 4));
        assert!(source_index(&metadata, "blk.0.attn_qkv.scale").is_err());
        let full = &metadata.layers[3];
        let roles: Vec<u32> = full.norms.iter().map(|norm| norm.field_role).collect();
        assert_eq!(roles, [12, 13, 14, 15, 20, 21, 22, 23, 29, 30, 31, 38, 39]);
        assert_eq!(encoding("blk.3.attn_k.cache_scale"), (0, 0, 4, 4));
        assert!(source_index(&metadata, "blk.0.attn_k.cache_scale").is_err());
        let recurrent = &metadata.layers[0];
        let roles: Vec<u32> = recurrent.norms.iter().map(|norm| norm.field_role).collect();
        assert_eq!(roles, [12, 13, 16, 17, 18, 19, 29, 30, 31]);

        // Every scale role names its own plane's tensor with `.scale` for `.weight`.
        for (layer, kind) in [(3_u32, 0_u32), (0, 1)] {
            let (planes, norms) = expected_roles(ResidentProfileKind::Qwen36Nvfp4Mixed, kind);
            for role in norms.iter().filter(|role| {
                **role >= TENSOR_SCALE_ROLE_BASE && !CACHE_SCALE_ROLES.contains(role)
            }) {
                let plane = role - TENSOR_SCALE_ROLE_BASE;
                assert!(
                    planes.contains(&plane),
                    "role {role} scales a plane of its layer"
                );
                let scale =
                    expected_name_for_role(layer, *role, ResidentProfileKind::Qwen36Nvfp4Mixed)
                        .expect("scale name");
                let weight =
                    expected_name_for_role(layer, plane, ResidentProfileKind::Qwen36Nvfp4Mixed)
                        .expect("plane name");
                assert_eq!(scale, weight.replace(".weight", ".scale"));
            }
        }
        // The other two profiles know none of the new roles or codes.
        assert!(expected_name_for_role(3, 20, ResidentProfileKind::Qwen38Mixed).is_err());
        assert!(expected_name_for_role(3, 31, ResidentProfileKind::DenseNative).is_err());
        assert!(
            expected_destination_encoding(
                "blk.0.ffn_up.weight",
                5,
                ResidentProfileKind::Qwen38Mixed
            )
            .is_err()
        );
    }

    /// **A layer of the NVFP4 profile carries the tensor scales its file holds, and only beside an
    /// NVFP4 matrix** (ADR-0016 amendment of 2026-11-12): a release that published some matrices at
    /// eight bits stores them `Q8_0` with no scale, and the expected names and norm roles follow.
    #[test]
    fn the_nvfp4_profile_carries_only_the_scales_its_file_holds() {
        let profile = ResidentProfileKind::Qwen36Nvfp4Mixed;
        let metadata = typed_producer_metadata(profile);
        let (_, norms) = expected_roles(profile, expected_layer_kind(profile, 3));
        assert_eq!(
            present_norm_roles(&metadata, profile, 3, norms).expect("every scale"),
            norms
        );
        let mut fewer = metadata.clone();
        fewer.sources.retain(|source| {
            source.name != "blk.3.attn_q.scale" && source.name != "blk.3.ffn_up.scale"
        });
        assert_eq!(
            present_norm_roles(&fewer, profile, 3, norms).expect("the held scales"),
            [12, 13, 14, 15, 21, 22, 23, 29, 31, 38, 39]
        );
        // a release without static cache scales carries neither (ADR-0050 amendment of 2026-12-16)
        let mut unscaled = fewer.clone();
        unscaled
            .sources
            .retain(|source| !source.name.ends_with(".cache_scale"));
        assert_eq!(
            present_norm_roles(&unscaled, profile, 3, norms).expect("no cache scale"),
            [12, 13, 14, 15, 21, 22, 23, 29, 31]
        );
        // a layer that declares one of its two cache scales is refused, never read as unscaled
        let mut lone = fewer.clone();
        lone.sources
            .retain(|source| source.name != "blk.3.attn_v.cache_scale");
        assert!(present_norm_roles(&lone, profile, 3, norms).is_err());
        let held = |name: &str| source_index(&fewer, name).is_ok();
        let names = expected_source_names(
            fewer.shape.layers as u32,
            profile,
            Qwen3Form::Published,
            false,
            &held,
        )
        .expect("names");
        assert!(!names.iter().any(|name| name == "blk.3.attn_q.scale"));
        assert!(names.iter().any(|name| name == "blk.3.attn_k.scale"));
        assert_eq!(names.len(), metadata.sources.len() - 2);
        // a scale beside a matrix that is not NVFP4 means nothing, and is refused
        let mut foreign = metadata.clone();
        let index = source_index(&foreign, "blk.3.attn_q.weight").expect("query");
        foreign.sources[index].source_encoding = 9;
        assert!(present_norm_roles(&foreign, profile, 3, norms).is_err());
        // no other profile has a tensor scale to leave out
        assert!(!is_tensor_scale(ResidentProfileKind::Qwen38Mixed, 20));
        assert!(is_tensor_scale(profile, 31) && !is_tensor_scale(profile, 32));
    }

    /// **An FP8 channel or BF16 matrix of the NVFP4 profile keeps its own encoding resident** (owner
    /// rule of 2026-11-13): `fp8-e4m3-channel` as the resident FP8 step (256 codes a step, rows padded
    /// to 128, then an `f32` scale a stored row) and BF16 as the resident BF16 step, wherever the
    /// profile has a matrix (the attention, the recurrence's gates and output, the head; BF16 the
    /// embedding too). The temporary `Q8_0` bridge (a record naming code 6) is admitted in their
    /// place; the embedding is never FP8 (a gather), and no other profile expects either form.
    #[test]
    fn an_fp8_or_bf16_matrix_of_the_nvfp4_profile_keeps_its_encoding_or_takes_the_bridge() {
        let profile = ResidentProfileKind::Qwen36Nvfp4Mixed;
        let metadata = typed_producer_metadata(profile);
        let formats = crate::profile_recipe(profile).1;
        let names = [
            "blk.3.attn_q.weight",
            "blk.0.attn_gate.weight",
            "output.weight",
        ];
        for (encoding, native, step, per_element) in [
            (FP8_CHANNEL_SOURCE, FP8_CHANNEL_RESIDENT, 256_u32, 1_u64),
            (1, BF16_RESIDENT, 512, 2),
        ] {
            for name in names
                .iter()
                .chain((encoding == 1).then_some(&"token_embd.weight"))
            {
                let index = source_index(&metadata, name).expect(name);
                let mut source = metadata.sources[index].clone();
                source.source_encoding = encoding;
                source.destination_encoding = native;
                let expected = expected_source(&metadata, &source, profile, &formats).expect(name);
                let elements: u64 = expected.dimensions.iter().product();
                assert_eq!(expected.source_encoding, encoding, "{name}");
                assert_eq!(
                    expected.source_byte_length,
                    elements * per_element,
                    "{name}"
                );
                assert_eq!(expected.destination_encoding, native, "{name}");
                assert_eq!(expected.destination_block_bytes, step, "{name}");
                let rows = u64::from(expected.destination_rows);
                let steps = u64::from(expected.destination_columns) / 256;
                let tail = if encoding == 1 { 0 } else { rows * 4 };
                assert_eq!(rows % 128, 0, "{name}");
                assert_eq!(
                    expected.destination_length,
                    rows * steps * u64::from(step) + tail,
                    "{name}"
                );
                // the temporary bridge: the resident `Q8_0` step
                source.destination_encoding = 6;
                let bridged = expected_source(&metadata, &source, profile, &formats).expect(name);
                assert_eq!(bridged.destination_encoding, 6, "{name}");
                assert_eq!(bridged.destination_block_bytes, 272, "{name}");
            }
        }
        let index = source_index(&metadata, "token_embd.weight").expect("embedding");
        let mut embedding = metadata.sources[index].clone();
        embedding.source_encoding = FP8_CHANNEL_SOURCE;
        assert!(expected_source(&metadata, &embedding, profile, &formats).is_err());
        // no other profile reads the channel form
        let mixed = ResidentProfileKind::Qwen38Mixed;
        let other = typed_producer_metadata(mixed);
        let index = source_index(&other, "blk.3.attn_q.weight").expect("query");
        let mut source = other.sources[index].clone();
        source.source_encoding = FP8_CHANNEL_SOURCE;
        assert_ne!(
            expected_source(&other, &source, mixed, &crate::profile_recipe(mixed).1)
                .expect("the mixed profile's own layout")
                .source_encoding,
            FP8_CHANNEL_SOURCE
        );
    }

    /// Every way the NVFP4 metadata can drift from the file is refused before an allocation.
    #[test]
    fn the_nvfp4_profile_refuses_a_changed_encoding_a_missing_scale_or_a_foreign_one() {
        let metadata = typed_producer_metadata(ResidentProfileKind::Qwen36Nvfp4Mixed);
        let nvfp4 = profile("amd-qwen36-nvfp4");
        assert!(metadata.encode(&producer_context(&metadata, nvfp4)).is_ok());

        // an NVFP4 matrix declared as the qwen38 file's Q4_K
        let mut changed = metadata.clone();
        let index = source_index(&changed, "blk.0.ffn_up.weight").expect("ffn up");
        changed.sources[index].source_encoding = 3;
        assert!(changed.encode(&producer_context(&metadata, nvfp4)).is_err());

        // a scaled plane whose scale record is dropped from its layer
        let mut changed = metadata.clone();
        changed.layers[3].norms.retain(|norm| norm.field_role != 21);
        assert!(changed.encode(&producer_context(&metadata, nvfp4)).is_err());

        // a scale record for the unscaled recurrent projection
        let mut changed = metadata.clone();
        let norm = changed.layers[0].norms[0].clone();
        changed.layers[0].norms.push(ResidentNormReference {
            field_role: 24,
            ..norm
        });
        assert!(changed.encode(&producer_context(&metadata, nvfp4)).is_err());

        // the same metadata under the qwen38 profile
        let other = profile("amd-qwen38-mixed");
        assert!(
            metadata
                .encode(&producer_context(&metadata, other))
                .is_err()
        );
    }

    struct BoundaryCursor<'a> {
        bytes: &'a [u8],
        position: usize,
    }

    impl<'a> BoundaryCursor<'a> {
        fn take(&mut self, length: usize, boundaries: &mut Vec<usize>) {
            self.position = self.position.checked_add(length).expect("fixture offset");
            boundaries.push(self.position);
        }

        fn u16(&mut self, boundaries: &mut Vec<usize>) -> usize {
            let offset = self.position;
            self.take(2, boundaries);
            u16::from_le_bytes(
                self.bytes
                    .get(offset..offset + 2)
                    .expect("fixture integer")
                    .try_into()
                    .expect("fixture integer width"),
            ) as usize
        }

        fn u32(&mut self, boundaries: &mut Vec<usize>) -> u32 {
            let offset = self.position;
            self.take(4, boundaries);
            u32::from_le_bytes(
                self.bytes
                    .get(offset..offset + 4)
                    .expect("fixture integer")
                    .try_into()
                    .expect("fixture integer width"),
            )
        }

        fn u64(&mut self, boundaries: &mut Vec<usize>) {
            self.take(8, boundaries);
        }

        fn string(&mut self, boundaries: &mut Vec<usize>) {
            let length = self.u16(boundaries);
            self.take(length, boundaries);
        }

        fn hash(&mut self, boundaries: &mut Vec<usize>) {
            self.take(72, boundaries);
        }
    }

    fn field_boundaries(bytes: &[u8]) -> (Vec<usize>, Vec<usize>) {
        let mut cursor = BoundaryCursor { bytes, position: 0 };
        let mut boundaries = Vec::new();
        let mut source_offset_positions = Vec::new();
        cursor.take(RESIDENT_METADATA_DOMAIN.len(), &mut boundaries);
        cursor.u32(&mut boundaries);
        cursor.hash(&mut boundaries);
        cursor.string(&mut boundaries);
        for _ in 0..8 {
            cursor.u32(&mut boundaries);
        }
        cursor.u64(&mut boundaries);
        cursor.u32(&mut boundaries);
        cursor.u32(&mut boundaries);
        cursor.u32(&mut boundaries);
        let recurrence_flag = *bytes.get(cursor.position).expect("fixture recurrence flag");
        cursor.take(1, &mut boundaries);
        if recurrence_flag == 1 {
            for _ in 0..5 {
                cursor.u32(&mut boundaries);
            }
        }
        let source_count = cursor.u32(&mut boundaries) as usize;
        for _ in 0..source_count {
            cursor.string(&mut boundaries);
            cursor.hash(&mut boundaries);
            source_offset_positions.push(cursor.position);
            cursor.u64(&mut boundaries);
            cursor.u64(&mut boundaries);
            let rank = cursor.u16(&mut boundaries);
            for _ in 0..rank {
                cursor.u64(&mut boundaries);
            }
            cursor.u32(&mut boundaries);
            cursor.hash(&mut boundaries);
            cursor.u32(&mut boundaries);
            cursor.u64(&mut boundaries);
            cursor.u64(&mut boundaries);
            for _ in 0..7 {
                cursor.u32(&mut boundaries);
            }
            cursor.u64(&mut boundaries);
        }
        let layer_count = cursor.u32(&mut boundaries) as usize;
        for _ in 0..layer_count {
            cursor.u32(&mut boundaries);
            cursor.u32(&mut boundaries);
            let plane_count = cursor.u32(&mut boundaries) as usize;
            for _ in 0..plane_count {
                cursor.u32(&mut boundaries);
                cursor.u32(&mut boundaries);
            }
            let norm_count = cursor.u32(&mut boundaries) as usize;
            for _ in 0..norm_count {
                cursor.u32(&mut boundaries);
                cursor.u32(&mut boundaries);
                cursor.u64(&mut boundaries);
                cursor.u64(&mut boundaries);
            }
        }
        for _ in 0..4 {
            cursor.u32(&mut boundaries);
        }
        let region_count = cursor.u32(&mut boundaries) as usize;
        for _ in 0..region_count {
            for _ in 0..5 {
                cursor.u32(&mut boundaries);
            }
        }
        assert_eq!(cursor.position, bytes.len());
        (boundaries, source_offset_positions)
    }

    #[test]
    fn every_encoded_field_boundary_is_rejected_when_truncated() {
        for (label, bytes) in [
            ("dense-7b", DENSE_7B),
            ("dense-11b", DENSE_11B),
            ("mixed-qwen38", MIXED),
        ] {
            let (boundaries, _) = field_boundaries(bytes);
            for boundary in boundaries {
                if boundary > 0 {
                    assert!(
                        ResidentMetadata::decode_wire(&bytes[..boundary - 1]).is_err(),
                        "{label} boundary {boundary}"
                    );
                }
            }
            assert!(ResidentMetadata::decode_wire(&bytes[..bytes.len() - 1]).is_err());
        }
    }

    #[test]
    fn public_decoder_rejects_overlapping_source_ranges() {
        let (boundaries, source_offsets) = field_boundaries(DENSE_7B);
        assert!(!boundaries.is_empty());
        let mut bytes = DENSE_7B.to_vec();
        let first = *source_offsets.first().expect("first source offset");
        let second = *source_offsets.get(1).expect("second source offset");
        let first_offset = bytes
            .get(first..first + 8)
            .expect("first source range")
            .to_owned();
        bytes
            .get_mut(second..second + 8)
            .expect("second source range")
            .copy_from_slice(&first_offset);
        let wire = ResidentMetadata::decode_wire(&bytes).expect("mutated wire");
        let context = context(&wire, &bytes, profile("amd-dense-native"));
        assert!(ResidentMetadata::decode(&bytes, &context).is_err());
    }

    #[test]
    fn structural_associations_and_identity_mutations_are_refused() {
        let wire = ResidentMetadata::decode_wire(MIXED).expect("wire golden");
        let profile = profile("amd-qwen38-mixed");
        let context = context(&wire, MIXED, profile);
        let mut mutated = wire.clone();
        mutated.layers[0].planes[0].field_role = 5;
        assert!(mutated.validate_structure(&context).is_err());
        let mut mutated = wire.clone();
        mutated.sources[0].destination_row_padding = u32::MAX;
        assert!(mutated.validate_structure(&context).is_err());
        let mut mutated = wire.clone();
        mutated.model_snapshot_hash = hash("model-snapshot", 33);
        assert!(mutated.validate_structure(&context).is_err());
    }

    #[test]
    fn pre_finalization_encoding_refuses_constructor_mapping_mutations() {
        let wire = ResidentMetadata::decode_wire(DENSE_7B).expect("wire golden");
        let profile = profile("amd-dense-native");
        let producer_context = producer_context(&wire, profile);
        let mut mutated = wire.clone();
        mutated.layers[0].planes[0].source_index = mutated.layers[0].planes[1].source_index;
        assert!(mutated.encode(&producer_context).is_err());
        let mut mutated = wire.clone();
        let source_index = mutated.layers[0].planes[0].source_index as usize;
        mutated.sources[source_index].destination_offset += 256;
        assert!(mutated.encode(&producer_context).is_err());
    }

    #[test]
    fn count_overflow_and_trailing_bytes_are_refused() {
        let mut count_overflow = DENSE_7B.to_vec();
        let source_count_offset = 27 + 4 + 72 + 2 + 5 + 44 + 8 + 1;
        let count_end = source_count_offset + 4;
        count_overflow
            .get_mut(source_count_offset..count_end)
            .expect("golden offset")
            .copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(ResidentMetadata::decode_wire(&count_overflow).is_err());
        let mut trailing = DENSE_7B.to_vec();
        trailing.push(0);
        assert!(ResidentMetadata::decode_wire(&trailing).is_err());
    }
}
