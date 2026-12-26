// =============================================================================
// File: voice.rs
// Description: The Piper resident profile's metadata (ADR-0016 amendment of 2026-11-01): the voice block of metadata version 4, the structural validation that holds a manifest to it, and the builders of its metadata and manifest.
// Example: let metadata = voice_resident_metadata(voice, snapshot, &identity, &spans)?;
// =============================================================================

//! **What this module is.** `piper-vits` (profile kind 9, schedule class 3): every `F32` initializer
//! of a Piper VITS graph under its own name, kept as a constant exactly as the ONNX file stores
//! it, and a voice block that carries what the graph cannot say: the sample rate, the vocoder's
//! upsample factor, the duration bound, the default scales, the phoneme map, the language, the
//! licence and the table of convolutions (their weight and bias sources and their geometry). A
//! voice has no layers, no regions and no seat. Every rule here is the amendment's.
//!
//! **What a source's range addresses.** The canonical little-endian stream of the tensors in name
//! order, which the builder derives from the voice files (the graph's own bytes, plus the
//! exponentials of an unfolded export); the admitted source's identity names the files.

use super::{
    CONSTANTS_SPAN_KIND, ConstructorLayout, MAX_SOURCES, ResidentMetadata, ResidentMetadataContext,
    ResidentMetadataSource, WEIGHTS_SPAN_KIND, align_up, is_zero,
};
use crate::{
    ExecutionArtifactResult, Reader, ResidentFormatRecipe, Writer, checked_add, refusal,
    try_vec_with_capacity,
};
use tenta_core_types::{ContentHash, ModelShape, SchemaId};

/// The domain of metadata version 4, which only this profile carries.
pub const VOICE_METADATA_DOMAIN: &[u8; 27] = b"tentaforge-model-metadata/4";
/// The architecture name a voice manifest declares.
pub const VOICE_ARCHITECTURE: &str = "piper-vits";
/// The voice schedule (ADR-0016 amendment of 2026-11-01).
pub const VOICE_SCHEDULE_CLASS: u32 = 3;
/// The domain a voice is admitted under: SHA-256 of the ONNX file followed by its config file.
pub const VOICE_SOURCE_DOMAIN: &str = "piper-onnx-artifact";
/// The encoding of a constant: `F32`, fixed code 0.
const CONSTANT_ENCODING: u32 = 0;
/// The widest sample rate, upsample factor and duration bound the block admits.
const MAX_SAMPLE_RATE: u32 = 192_000;
const MAX_HOP: u32 = 4096;
const MAX_FRAMES_PER_ID: u32 = 1 << 16;
/// The widest phoneme alphabet the block admits.
const MAX_SYMBOLS: u32 = 4096;
/// The most ids one phoneme maps to.
const MAX_IDS_PER_PHONEME: usize = 8;
/// The most convolutions the table admits.
const MAX_CONVOLUTIONS: usize = 4096;
/// The longest language or licence text.
const MAX_TEXT: usize = 64;
/// The constants cursor's metadata alignment.
const METADATA_ALIGNMENT: u64 = 8;
/// The weights and constants spans' alignment.
const SPAN_ALIGNMENT: u64 = 256;

/// **One convolution of the graph**, found by the scope of its node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceConv {
    pub scope: String,
    /// The source holding the weight.
    pub weight: String,
    /// The source holding the bias, empty for none.
    pub bias: String,
    pub dilation: u32,
    pub pad: u32,
    pub stride: u32,
    pub groups: u32,
    pub transposed: bool,
}

/// **The voice block of metadata version 4.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceMetadata {
    pub sample_rate: u32,
    /// The vocoder's total upsample factor: `samples = frames * hop`.
    pub hop: u32,
    /// The duration bound of ADR-0013's group 34, per id.
    pub max_frames_per_id: u32,
    pub symbol_count: u32,
    pub speaker_count: u32,
    pub noise_scale_bits: u32,
    pub length_scale_bits: u32,
    pub noise_w_bits: u32,
    pub language: String,
    pub license: String,
    /// Phoneme (one Unicode scalar) to ids, sorted by scalar.
    pub phonemes: Vec<(u32, Vec<u32>)>,
    /// Convolutions sorted by scope.
    pub convs: Vec<VoiceConv>,
}

fn text_ok(text: &str, empty: bool) -> bool {
    (empty || !text.is_empty())
        && text.len() <= MAX_TEXT
        && text.bytes().all(|byte| byte.is_ascii_graphic())
}

impl VoiceMetadata {
    /// Admits a block: every count and rate bounded, one speaker, the scales finite, the texts
    /// printable ASCII, the phoneme map sorted with every id inside the alphabet, and the
    /// convolution table sorted with a sound geometry.
    pub fn admit(&self) -> ExecutionArtifactResult<()> {
        let scales = [
            f32::from_bits(self.noise_scale_bits),
            f32::from_bits(self.length_scale_bits),
            f32::from_bits(self.noise_w_bits),
        ];
        if self.sample_rate == 0
            || self.sample_rate > MAX_SAMPLE_RATE
            || self.hop == 0
            || self.hop > MAX_HOP
            || self.max_frames_per_id == 0
            || self.max_frames_per_id > MAX_FRAMES_PER_ID
            || self.symbol_count == 0
            || self.symbol_count > MAX_SYMBOLS
            || u64::from(self.hop) * u64::from(self.max_frames_per_id) > u64::from(u32::MAX)
        {
            return Err(refusal("the voice block is outside the profile's bounds"));
        }
        if self.speaker_count != 1 {
            return Err(refusal(
                "a voice with several speakers is not admitted yet (ADR-0013 amendment of 2026-11-01)",
            ));
        }
        if scales
            .iter()
            .any(|scale| !scale.is_finite() || *scale < 0.0)
            || scales[1] <= 0.0
        {
            return Err(refusal("a voice scale is not a finite, positive length"));
        }
        if !text_ok(&self.language, false) || !text_ok(&self.license, false) {
            return Err(refusal("the voice language or licence is not plain text"));
        }
        if self.phonemes.is_empty()
            || self.phonemes.len() > MAX_SYMBOLS as usize
            || self
                .phonemes
                .windows(2)
                .any(|pair| matches!(pair, [left, right] if left.0 >= right.0))
            || self.phonemes.iter().any(|(scalar, ids)| {
                char::from_u32(*scalar).is_none()
                    || ids.is_empty()
                    || ids.len() > MAX_IDS_PER_PHONEME
                    || ids.iter().any(|id| *id >= self.symbol_count)
            })
        {
            return Err(refusal("the voice phoneme map is not canonical"));
        }
        if self.convs.len() > MAX_CONVOLUTIONS
            || self
                .convs
                .windows(2)
                .any(|pair| matches!(pair, [left, right] if left.scope >= right.scope))
            || self.convs.iter().any(|conv| {
                conv.scope.is_empty()
                    || conv.scope.len() > 256
                    || conv.weight.is_empty()
                    || conv.weight.len() > 256
                    || conv.bias.len() > 256
                    || conv.dilation == 0
                    || conv.stride == 0
                    || conv.groups == 0
            })
        {
            return Err(refusal("the voice convolution table is not canonical"));
        }
        Ok(())
    }

    /// **The model shape the block determines**: the nominal geometry of a VITS text encoder (six
    /// layers of 192 channels over two heads, a 768-wide feed-forward, layer-norm epsilon 1e-5, no
    /// rotary), with the alphabet as the context and the vocabulary. The shape admission every load
    /// passes states positive counts; this is the voice's, and no backend reads a layer from it.
    pub fn model_shape(&self) -> ExecutionArtifactResult<ModelShape> {
        self.admit()?;
        Ok(ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 6,
            hidden: 192,
            feed_forward: 768,
            query_heads: 2,
            kv_heads: 2,
            head_dim: 96,
            kv_elements: 192,
            rotary_dim: 0,
            rope_base: 0.0,
            epsilon: f32::from_bits(0x3727_c5ac),
            context: self.symbol_count as usize,
            vocabulary: self.symbol_count as usize,
            recurrence: None,
        })
    }

    pub(super) fn encode(&self, writer: &mut Writer) -> ExecutionArtifactResult<()> {
        for value in [
            self.sample_rate,
            self.hop,
            self.max_frames_per_id,
            self.symbol_count,
            self.speaker_count,
            self.noise_scale_bits,
            self.length_scale_bits,
            self.noise_w_bits,
        ] {
            writer.u32(value);
        }
        for text in [&self.language, &self.license] {
            writer.bytes(&[
                u8::try_from(text.len()).map_err(|_| refusal("a voice text is too long"))?
            ]);
            writer.bytes(text.as_bytes());
        }
        writer.u32(
            u32::try_from(self.phonemes.len())
                .map_err(|_| refusal("the voice phoneme map is too large"))?,
        );
        for (scalar, ids) in &self.phonemes {
            writer.u32(*scalar);
            writer.bytes(&[
                u8::try_from(ids.len()).map_err(|_| refusal("a phoneme has too many ids"))?
            ]);
            for id in ids {
                writer.u32(*id);
            }
        }
        writer.u32(
            u32::try_from(self.convs.len())
                .map_err(|_| refusal("the voice convolution table is too large"))?,
        );
        for conv in &self.convs {
            writer.string_u16(&conv.scope)?;
            writer.string_u16(&conv.weight)?;
            writer.string_u16(&conv.bias)?;
            for value in [conv.dilation, conv.pad, conv.stride, conv.groups] {
                writer.u32(value);
            }
            writer.bytes(&[u8::from(conv.transposed)]);
        }
        Ok(())
    }

    pub(super) fn decode(reader: &mut Reader<'_>) -> ExecutionArtifactResult<Self> {
        let mut fields = [0_u32; 8];
        for field in &mut fields {
            *field = reader.u32()?;
        }
        let [
            sample_rate,
            hop,
            max_frames_per_id,
            symbol_count,
            speaker_count,
            noise_scale_bits,
            length_scale_bits,
            noise_w_bits,
        ] = fields;
        let text = |reader: &mut Reader<'_>| -> ExecutionArtifactResult<String> {
            let length = usize::from(
                reader
                    .take(1)?
                    .first()
                    .copied()
                    .ok_or_else(|| refusal("a voice text is truncated"))?,
            );
            String::from_utf8(reader.take(length)?.to_vec())
                .map_err(|_| refusal("a voice text is not text"))
        };
        let language = text(reader)?;
        let license = text(reader)?;
        let count = reader.u32()? as usize;
        // Five bytes at least an entry: a claim past the remaining bytes is refused before
        // anything is allocated for it.
        if count > MAX_SYMBOLS as usize || count.saturating_mul(5) > reader.remaining() {
            return Err(refusal("the voice phoneme count is invalid"));
        }
        let mut phonemes = try_vec_with_capacity(count, "phoneme allocation failed")?;
        for _ in 0..count {
            let scalar = reader.u32()?;
            let id_count = usize::from(
                reader
                    .take(1)?
                    .first()
                    .copied()
                    .ok_or_else(|| refusal("a phoneme is truncated"))?,
            );
            if id_count > MAX_IDS_PER_PHONEME || id_count.saturating_mul(4) > reader.remaining() {
                return Err(refusal("a phoneme's id count is invalid"));
            }
            let mut ids = try_vec_with_capacity(id_count, "phoneme id allocation failed")?;
            for _ in 0..id_count {
                ids.push(reader.u32()?);
            }
            phonemes.push((scalar, ids));
        }
        let count = reader.u32()? as usize;
        if count > MAX_CONVOLUTIONS || count.saturating_mul(6 + 17) > reader.remaining() {
            return Err(refusal("the voice convolution count is invalid"));
        }
        let mut convs = try_vec_with_capacity(count, "convolution allocation failed")?;
        for _ in 0..count {
            let scope = reader.string_u16()?;
            let weight = reader.string_u16()?;
            let bias = reader.string_u16()?;
            let dilation = reader.u32()?;
            let pad = reader.u32()?;
            let stride = reader.u32()?;
            let groups = reader.u32()?;
            let transposed = match reader
                .take(1)?
                .first()
                .copied()
                .ok_or_else(|| refusal("a convolution is truncated"))?
            {
                0 => false,
                1 => true,
                _ => return Err(refusal("a convolution's transposed flag is unknown")),
            };
            convs.push(VoiceConv {
                scope,
                weight,
                bias,
                dilation,
                pad,
                stride,
                groups,
                transposed,
            });
        }
        Ok(Self {
            sample_rate,
            hop,
            max_frames_per_id,
            symbol_count,
            speaker_count,
            noise_scale_bits,
            length_scale_bits,
            noise_w_bits,
            language,
            license,
            phonemes,
            convs,
        })
    }

    pub(super) fn encoded_len(&self, length: &mut usize) -> ExecutionArtifactResult<()> {
        checked_add(
            length,
            8 * 4 + 2 + self.language.len() + self.license.len() + 4,
        )?;
        for (_, ids) in &self.phonemes {
            checked_add(length, 4 + 1 + ids.len() * 4)?;
        }
        checked_add(length, 4)?;
        for conv in &self.convs {
            checked_add(
                length,
                3 * 2 + conv.scope.len() + conv.weight.len() + conv.bias.len() + 4 * 4 + 1,
            )?;
        }
        Ok(())
    }
}

/// **Where a source lands**: `(rows, columns, block_bytes, alignment, length)` of an `F32`
/// constant of `product` rows of one.
fn destination(dimensions: &[u64]) -> ExecutionArtifactResult<(u64, u64, u32, u64, u64)> {
    let product = dimensions
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
        .filter(|product| *product > 0)
        .ok_or_else(|| refusal("a voice tensor has no elements or overflows"))?;
    let length = product
        .checked_mul(4)
        .ok_or_else(|| refusal("a constant's length overflows"))?;
    Ok((product, 1, 4, 4, length))
}

/// **Holds a voice metadata section to the amendment** and answers the constructor layout.
pub(super) fn validate_structure(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<ConstructorLayout> {
    let voice = metadata
        .voice
        .as_ref()
        .ok_or_else(|| refusal("a voice manifest carries the voice block"))?;
    if metadata.metadata_version != 4
        || metadata.speech.is_some()
        || !metadata.attention_kinds.is_empty()
        || metadata.embedding_scale_bits != 1.0_f32.to_bits()
        || metadata.per_layer_input != 0
        || metadata.architecture_name != VOICE_ARCHITECTURE
        || metadata.schedule_class != VOICE_SCHEDULE_CLASS
        || metadata.shape != voice.model_shape()?
        || formats.len() != 1
        || !metadata.layers.is_empty()
        || !metadata.regions.is_empty()
        || metadata.head_source_index != 0
        || metadata.output_norm_source_index != 0
        || metadata.embedding_source_index != 0
    {
        return Err(refusal("the voice metadata header is not canonical"));
    }
    if metadata.sources.is_empty() || metadata.sources.len() > MAX_SOURCES {
        return Err(refusal("the voice source count is invalid"));
    }
    let mut cursor = 0_u64;
    for (index, source) in metadata.sources.iter().enumerate() {
        if let Some(previous) = index
            .checked_sub(1)
            .and_then(|previous| metadata.sources.get(previous))
            && previous.name >= source.name
        {
            return Err(refusal("the voice source names are not sorted and unique"));
        }
        let (rows, columns, block_bytes, alignment, length) =
            destination(&source.source_dimensions)?;
        let end = source
            .source_byte_offset
            .checked_add(source.source_byte_length)
            .filter(|end| *end <= context.admitted_source.length)
            .ok_or_else(|| refusal("source identity or bounds are invalid"))?;
        if source.name.is_empty()
            || source.source_artifact_hash != context.admitted_source.identity
            || source.source_content_hash.domain().name() != "tentaforge-model-source"
            || source.source_content_hash.domain().version() != SchemaId::SOURCE_DIGEST_VERSION
            || is_zero(source.source_content_hash.digest())
            || source.source_encoding != CONSTANT_ENCODING
            || source.destination_encoding != CONSTANT_ENCODING
            || source.destination_span != CONSTANTS_SPAN_KIND
            || u64::from(source.destination_rows) != rows
            || u64::from(source.destination_columns) != columns
            || source.destination_groups != 0
            || source.destination_group_shift != 0
            || source.destination_row_padding != 0
            || source.destination_block_bytes != block_bytes
            || source.destination_alignment != alignment
            || source.destination_length != length
            || source.source_byte_length != length
            || source.destination_offset != cursor
            // The canonical stream: the tensors back to back in name order.
            || source.source_byte_offset != cursor
            || end > context.admitted_source.length
        {
            return Err(refusal("the voice source encoding or layout is invalid"));
        }
        cursor = cursor
            .checked_add(length)
            .ok_or_else(|| refusal("constants offset overflow"))?;
    }
    if cursor != context.admitted_source.length {
        return Err(refusal(
            "the admitted source is not the canonical stream of the tensors",
        ));
    }
    for conv in &voice.convs {
        let source = |name: &str| {
            metadata
                .sources
                .binary_search_by(|source| source.name.as_str().cmp(name))
                .ok()
                .and_then(|at| metadata.sources.get(at))
        };
        let weight = source(&conv.weight)
            .ok_or_else(|| refusal("a convolution names a weight the voice lacks"))?;
        if weight.source_dimensions.len() != 3
            || (!conv.bias.is_empty() && source(&conv.bias).is_none())
        {
            return Err(refusal("a convolution's weight or bias is invalid"));
        }
    }
    Ok(ConstructorLayout {
        weight_length: 0,
        metadata_offset: align_up(cursor, METADATA_ALIGNMENT)?,
    })
}

/// **One source as the canonical stream holds it**: its name, its dimensions and the
/// `tentaforge-model-source`/1 hash of its payload bytes. Its offset and length follow from the
/// dimensions and the name order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceSourceSpan {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub content_hash: ContentHash,
}

/// **The length of the canonical stream** of `spans`: every tensor's `F32` payload back to back.
pub fn voice_stream_length(spans: &[VoiceSourceSpan]) -> ExecutionArtifactResult<u64> {
    spans.iter().try_fold(0_u64, |total, span| {
        destination(&span.dimensions)?
            .4
            .checked_add(total)
            .ok_or_else(|| refusal("the canonical stream overflows"))
    })
}

/// **The resident metadata of a voice**: every source of `spans` in name order, placed in the
/// constants span. The result still passes through [`ResidentMetadata::encode`], which checks
/// every rule again.
pub fn voice_resident_metadata(
    voice: VoiceMetadata,
    model_snapshot_hash: ContentHash,
    source_artifact_hash: &ContentHash,
    spans: &[VoiceSourceSpan],
) -> ExecutionArtifactResult<ResidentMetadata> {
    let mut ordered: Vec<&VoiceSourceSpan> = spans.iter().collect();
    ordered.sort_by(|left, right| left.name.cmp(&right.name));
    let mut sources = try_vec_with_capacity(ordered.len(), "source allocation failed")?;
    let mut cursor = 0_u64;
    for span in ordered {
        let (rows, columns, block_bytes, alignment, length) = destination(&span.dimensions)?;
        sources.push(ResidentMetadataSource {
            name: span.name.clone(),
            source_artifact_hash: source_artifact_hash.clone(),
            source_byte_offset: cursor,
            source_byte_length: length,
            source_dimensions: span.dimensions.clone(),
            source_encoding: CONSTANT_ENCODING,
            source_content_hash: span.content_hash.clone(),
            destination_span: CONSTANTS_SPAN_KIND,
            destination_offset: cursor,
            destination_length: length,
            destination_rows: u32::try_from(rows).map_err(|_| refusal("rows exceed limit"))?,
            destination_columns: u32::try_from(columns)
                .map_err(|_| refusal("columns exceed limit"))?,
            destination_groups: 0,
            destination_encoding: CONSTANT_ENCODING,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: block_bytes,
            destination_alignment: alignment,
        });
        cursor = cursor
            .checked_add(length)
            .ok_or_else(|| refusal("a cursor overflows"))?;
    }
    Ok(ResidentMetadata {
        metadata_version: 4,
        model_snapshot_hash,
        architecture_name: VOICE_ARCHITECTURE.to_owned(),
        shape: voice.model_shape()?,
        attention_kinds: Vec::new(),
        embedding_scale_bits: 1.0_f32.to_bits(),
        per_layer_input: 0,
        speech: None,
        voice: Some(voice),
        vision: None,
        audio: None,
        routed_stream: None,
        post_norm: None,
        gemma4: None,
        vox: None,
        nemochonk: None,
        muse_glimmer: None,
        moe: None,
        sources,
        layers: Vec::new(),
        head_source_index: 0,
        output_norm_source_index: 0,
        embedding_source_index: 0,
        schedule_class: VOICE_SCHEDULE_CLASS,
        regions: Vec::new(),
    })
}

/// **Where the metadata section starts** in the constants span, for metadata
/// [`voice_resident_metadata`] laid out.
pub fn voice_layout(metadata: &ResidentMetadata) -> ExecutionArtifactResult<u64> {
    let length = metadata.sources.iter().try_fold(0_u64, |total, source| {
        total
            .checked_add(source.destination_length)
            .ok_or_else(|| refusal("constants offset overflow"))
    })?;
    align_up(length, METADATA_ALIGNMENT)
}

/// **The finalized manifest of voice metadata**: an empty weights span, the constants span (one
/// tensor a source, `leaves` in source order, each the `TREE_CHUNK_BYTES` leaves of the source's
/// bytes), the metadata section, and no region.
pub fn voice_manifest(
    metadata: &ResidentMetadata,
    metadata_bytes: &[u8],
    profile: &crate::ResidentProfile,
    binding: &super::BindingSchemaExpectation,
    leaves: Vec<Vec<crate::ChunkDigest>>,
) -> ExecutionArtifactResult<crate::ExecutionManifest> {
    use crate::{ManifestTensorDescriptor, SectionDescriptor, SpanDescriptor};
    use sha2::{Digest, Sha256};
    use tenta_core_types::SchemaId;
    let derived = |name: &str, version: u32| -> ExecutionArtifactResult<ContentHash> {
        Ok(ContentHash::new(
            SchemaId::new(name, version).map_err(|_| refusal("a manifest schema is invalid"))?,
            [0; 32],
        ))
    };
    let metadata_offset = voice_layout(metadata)?;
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
            length: 0,
            alignment: SPAN_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
        SpanDescriptor {
            ordinal: 1,
            kind: CONSTANTS_SPAN_KIND,
            arena_offset: 0,
            length: metadata_offset
                .checked_add(metadata_length)
                .ok_or_else(|| refusal("constants span overflow"))?,
            alignment: SPAN_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
    ];
    let mut tensors = try_vec_with_capacity(metadata.sources.len(), "tensor allocation failed")?;
    for (source, chunks) in metadata.sources.iter().zip(leaves) {
        tensors.push(ManifestTensorDescriptor {
            role: 1,
            name: source.name.clone(),
            dimensions: source.source_dimensions.clone(),
            encoding: source.destination_encoding,
            span: source.destination_span,
            offset: source.destination_offset,
            length: source.destination_length,
            alignment: source.destination_alignment,
            chunks,
            hash: derived("tentaforge-model-tensor", 2)?,
            provenance: "onnx".to_owned(),
        });
    }
    let metadata_hash = ContentHash::new(
        SchemaId::new("tentaforge-model-section", 1)
            .map_err(|_| refusal("metadata section schema is invalid"))?,
        Sha256::digest(metadata_bytes).into(),
    );
    crate::ExecutionManifest {
        profile: profile.descriptor(),
        model_snapshot_hash: metadata.model_snapshot_hash.clone(),
        binding_schema_id: binding.id.clone(),
        binding_schema_version: binding.version,
        binding_schema_hash: binding.hash.clone(),
        schedule_class: VOICE_SCHEDULE_CLASS,
        schedule_hash: metadata_hash.clone(),
        spans,
        tensors,
        sections: vec![SectionDescriptor {
            kind: super::METADATA_SECTION_KIND,
            span: 1,
            offset: metadata_offset,
            length: metadata_length,
            alignment: 8,
            hash: metadata_hash,
        }],
        regions: Vec::new(),
    }
    .with_derived_hashes()
}

#[cfg(test)]
#[path = "voice_tests.rs"]
mod tests;
