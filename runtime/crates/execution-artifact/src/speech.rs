// =============================================================================
// File: speech.rs
// Description: The Whisper resident profile's metadata (ADR-0016 amendment of 2026-10-27): the speech block of metadata version 3, the closed source, role and layer table of an encoder-decoder, and the structural validation that holds a manifest to it.
// Example: let names = whisper_source_names(&speech)?;
// =============================================================================

//! **What this module is.** `whisper-encoder-decoder` (profile kind 8, schedule class 2): every
//! tensor of the GGML file under its own name, half-precision matrices row-major in the weights
//! span exactly as stored, `F32` tensors in the constants span, the encoder's blocks as layer kind 2
//! and the decoder's as layer kind 4 (causal self-attention, then attention over the seat's cross
//! region), and the two stacks' geometry and the file's byte vocabulary in the speech block. Every
//! rule here is the amendment's; nothing reads a model name beyond the architecture `whisper`.

use super::{
    BIDIRECTIONAL_ATTENTION_LAYER, CONSTANTS_SPAN_KIND, ConstructorLayout,
    MAX_RESIDENT_LAYER_RECORDS, MAX_SOURCES, ResidentMetadata, ResidentMetadataContext,
    ResidentMetadataSource, WEIGHTS_SPAN_KIND, align_up, is_zero, mark_used, source_index,
};
use crate::{
    ExecutionArtifactResult, Reader, ResidentFormatRecipe, Writer, checked_add, refusal,
    try_vec_with_capacity,
};
use tenta_core_types::{ContentHash, ModelShape, SchemaId};

/// The domain of metadata version 3, which only this profile carries.
pub const SPEECH_METADATA_DOMAIN: &[u8; 27] = b"tentaforge-model-metadata/3";
/// The architecture name a Whisper manifest declares.
pub const WHISPER_ARCHITECTURE: &str = "whisper";
/// The encoder-decoder speech schedule (ADR-0060).
pub const ENCODER_DECODER_SCHEDULE_CLASS: u32 = 2;
/// **Layer kind 4**: causal self-attention over the seat's cache, then attention over the seat's
/// cross region. A Whisper decoder block, refused under every other profile.
pub const CROSS_ATTENTION_LAYER: u32 = 4;
/// **State role 4**: the cross region, every decoder layer's cross keys and values of one window.
pub const CROSS_REGION_STATE_ROLE: u32 = 4;
/// The source that carries the file's mel filter table, `[201, mel_bins]`, `F32`.
pub const MEL_FILTERS_SOURCE: &str = "mel_filters";
/// The domain a Whisper GGML file is admitted under: SHA-256 of the whole file.
pub const WHISPER_SOURCE_DOMAIN: &str = "whisper-ggml-artifact";
/// The spectrum bins of one mel filter (a 400-point FFT).
pub const MEL_SPECTRUM_BINS: u64 = 201;
/// The encoding of a constant: `F32`, fixed code 0.
const CONSTANT_ENCODING: u32 = 0;
/// `fp16` row-major, fixed code 2.
const PLANE_ENCODING: u32 = 2;
/// **Weight form 0**: every plane half precision, row-major, as the GGML file stores it.
pub const WEIGHT_FORM_FP16: u8 = 0;
/// **Weight form 1, reserved**: the MLX affine 4-bit, group-64 planes of
/// `PROPOSAL-ADR-0016-amendment-whisper-mlx-affine-4bit`. Refused by name until its recipe row and
/// adapter exist.
pub const WEIGHT_FORM_MLX_AFFINE_4_64: u8 = 1;
/// The widest state, context and mel-bin count the block admits: every size product then fits
/// `u64` with room to spare, and every row count fits the `u32` a destination carries.
const MAX_WIDTH: u32 = 1 << 16;
/// The widest vocabulary the block admits.
const MAX_VOCABULARY: u32 = 1 << 24;
/// The most stored vocabulary entries the block admits.
const MAX_VOCABULARY_ENTRIES: usize = 1 << 20;
/// The weights cursor's alignment.
const WEIGHT_ALIGNMENT: u64 = 256;
/// LayerNorm's epsilon, `1e-5`.
const EPSILON_BITS: u32 = 0x3727_c5ac;

/// The encoder block's plane roles, in constructor order.
pub const ENCODER_PLANE_ROLES: &[u32] = &[0, 1, 2, 3, 10, 11];
/// The decoder block's plane roles, in constructor order.
pub const DECODER_PLANE_ROLES: &[u32] = &[0, 1, 2, 3, 38, 39, 40, 41, 10, 11];
/// The encoder block's `F32` vector roles, in constructor order.
pub const ENCODER_NORM_ROLES: &[u32] = &[12, 42, 44, 45, 46, 13, 43, 47, 48];
/// The decoder block's `F32` vector roles, in constructor order.
pub const DECODER_NORM_ROLES: &[u32] = &[12, 42, 44, 45, 46, 49, 50, 51, 52, 53, 13, 43, 47, 48];

/// The weights span's globals after the layers, in constructor order.
pub const WEIGHT_GLOBALS: [&str; 3] = [
    "encoder.conv1.weight",
    "encoder.conv2.weight",
    "decoder.token_embedding.weight",
];
/// The constants span's globals after the layers, in constructor order.
pub const CONSTANT_GLOBALS: [&str; 9] = [
    "decoder.ln.weight",
    "decoder.ln.bias",
    "encoder.ln_post.weight",
    "encoder.ln_post.bias",
    "encoder.conv1.bias",
    "encoder.conv2.bias",
    "encoder.positional_embedding",
    "decoder.positional_embedding",
    MEL_FILTERS_SOURCE,
];

/// **The speech block of metadata version 3**: the two stacks' geometry and the file's byte
/// vocabulary in token-id order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeechMetadata {
    pub mel_bins: u32,
    pub audio_context: u32,
    pub audio_state: u32,
    pub audio_heads: u32,
    pub audio_layers: u32,
    pub text_context: u32,
    pub text_state: u32,
    pub text_heads: u32,
    pub text_layers: u32,
    /// The logits width (51,865 for base), not the stored entry count.
    pub vocabulary: u32,
    /// What the planes are: [`WEIGHT_FORM_FP16`] (half precision, row-major, as stored). The value
    /// [`WEIGHT_FORM_MLX_AFFINE_4_64`] is reserved for the MLX affine variant and refused by name.
    pub weight_form: u8,
    /// The stored byte vocabulary, empty and non-UTF-8 entries kept.
    pub vocabulary_entries: Vec<Vec<u8>>,
}

impl SpeechMetadata {
    /// **What a seat holds, in half precision** (ADR-0013 amendment of 2026-10-27, section 2): the
    /// cross region, every decoder layer's keys and values over `audio_context` positions, and the
    /// self cache, the same over the decoder's `text_context`. A seat's placement bytes are their
    /// sum and `get_cross_region` answers the first; every backend states the rule from here.
    #[must_use]
    pub fn seat_bytes(&self) -> (u64, u64) {
        let plane = |positions: u32| {
            u64::from(self.text_layers) * 2 * u64::from(positions) * u64::from(self.text_state) * 2
        };
        (plane(self.audio_context), plane(self.text_context))
    }

    /// Admits a geometry the profile describes: every count positive, the heads dividing the
    /// widths, every width within [`MAX_WIDTH`], the layers within the record bound, a stored
    /// vocabulary no wider than the model's, and the fp16 weight form.
    pub fn admit(&self) -> ExecutionArtifactResult<()> {
        match self.weight_form {
            WEIGHT_FORM_FP16 => {}
            WEIGHT_FORM_MLX_AFFINE_4_64 => {
                return Err(refusal(
                    "the Whisper weight form mlx-affine-4/64 is reserved and not admitted yet",
                ));
            }
            _ => return Err(refusal("the Whisper weight form is unknown")),
        }
        let widths = [
            self.mel_bins,
            self.audio_context,
            self.audio_state,
            self.text_context,
            self.text_state,
        ];
        if widths.iter().any(|width| *width > MAX_WIDTH) || self.vocabulary > MAX_VOCABULARY {
            return Err(refusal("the speech block is wider than the profile admits"));
        }
        let positive = [
            self.mel_bins,
            self.audio_context,
            self.audio_state,
            self.audio_heads,
            self.audio_layers,
            self.text_context,
            self.text_state,
            self.text_heads,
            self.text_layers,
            self.vocabulary,
        ];
        let layers = u64::from(self.audio_layers) + u64::from(self.text_layers);
        if positive.contains(&0)
            || !self.audio_state.is_multiple_of(self.audio_heads)
            || !self.text_state.is_multiple_of(self.text_heads)
            || layers > MAX_RESIDENT_LAYER_RECORDS as u64
            || self.vocabulary_entries.len() > self.vocabulary as usize
            || self.vocabulary_entries.len() > MAX_VOCABULARY_ENTRIES
            || self
                .vocabulary_entries
                .iter()
                .any(|entry| entry.len() > usize::from(u16::MAX))
        {
            return Err(refusal("the speech block is not a Whisper geometry"));
        }
        Ok(())
    }

    /// **The model shape the block determines** (the amendment's §2): the decoder's geometry, the
    /// two stacks' layers, no rotary and no recurrence.
    pub fn model_shape(&self) -> ExecutionArtifactResult<ModelShape> {
        self.admit()?;
        let text_state = self.text_state as usize;
        let heads = self.text_heads as usize;
        Ok(ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: (self.audio_layers + self.text_layers) as usize,
            hidden: text_state,
            feed_forward: 4 * text_state,
            query_heads: heads,
            kv_heads: heads,
            head_dim: text_state / heads,
            kv_elements: text_state,
            rotary_dim: 0,
            rope_base: 0.0,
            epsilon: f32::from_bits(EPSILON_BITS),
            context: self.text_context as usize,
            vocabulary: self.vocabulary as usize,
            recurrence: None,
        })
    }

    pub(super) fn encode(&self, writer: &mut Writer) -> ExecutionArtifactResult<()> {
        for value in [
            self.mel_bins,
            self.audio_context,
            self.audio_state,
            self.audio_heads,
            self.audio_layers,
            self.text_context,
            self.text_state,
            self.text_heads,
            self.text_layers,
            self.vocabulary,
        ] {
            writer.u32(value);
        }
        writer.bytes(&[self.weight_form]);
        writer.u32(
            u32::try_from(self.vocabulary_entries.len())
                .map_err(|_| refusal("the stored vocabulary is too large"))?,
        );
        for entry in &self.vocabulary_entries {
            writer.u16(
                u16::try_from(entry.len())
                    .map_err(|_| refusal("a vocabulary entry is too long"))?,
            );
            writer.bytes(entry);
        }
        Ok(())
    }

    pub(super) fn decode(reader: &mut Reader<'_>) -> ExecutionArtifactResult<Self> {
        let mut fields = [0_u32; 10];
        for field in &mut fields {
            *field = reader.u32()?;
        }
        let [
            mel_bins,
            audio_context,
            audio_state,
            audio_heads,
            audio_layers,
            text_context,
            text_state,
            text_heads,
            text_layers,
            vocabulary,
        ] = fields;
        let weight_form = reader
            .take(1)?
            .first()
            .copied()
            .ok_or_else(|| refusal("the weight form is truncated"))?;
        let count = reader.u32()? as usize;
        // Two bytes of length at least an entry: a claim past the remaining bytes is refused
        // before anything is allocated for it.
        if count > MAX_VOCABULARY_ENTRIES || count.saturating_mul(2) > reader.remaining() {
            return Err(refusal("the stored vocabulary count is invalid"));
        }
        let mut vocabulary_entries = try_vec_with_capacity(count, "vocabulary allocation failed")?;
        for _ in 0..count {
            let length = usize::from(reader.u16()?);
            let bytes = reader.take(length)?;
            let mut entry = try_vec_with_capacity(length, "vocabulary entry allocation failed")?;
            entry.extend_from_slice(bytes);
            vocabulary_entries.push(entry);
        }
        Ok(Self {
            mel_bins,
            audio_context,
            audio_state,
            audio_heads,
            audio_layers,
            text_context,
            text_state,
            text_heads,
            text_layers,
            vocabulary,
            weight_form,
            vocabulary_entries,
        })
    }

    pub(super) fn encoded_len(&self, length: &mut usize) -> ExecutionArtifactResult<()> {
        checked_add(length, 11 * 4 + 1)?;
        for entry in &self.vocabulary_entries {
            checked_add(length, 2)?;
            checked_add(length, entry.len())?;
        }
        Ok(())
    }

    /// Whether layer record `ordinal` is a decoder block.
    #[must_use]
    pub const fn is_decoder(&self, ordinal: u32) -> bool {
        ordinal >= self.audio_layers
    }

    /// The tensor-name prefix of layer record `ordinal`.
    fn block_prefix(&self, ordinal: u32) -> String {
        if self.is_decoder(ordinal) {
            format!("decoder.blocks.{}", ordinal - self.audio_layers)
        } else {
            format!("encoder.blocks.{ordinal}")
        }
    }
}

/// The layer kind of record `ordinal`: 2 for an encoder block, 4 for a decoder block.
#[must_use]
pub const fn whisper_layer_kind(speech: &SpeechMetadata, ordinal: u32) -> u32 {
    if speech.is_decoder(ordinal) {
        CROSS_ATTENTION_LAYER
    } else {
        BIDIRECTIONAL_ATTENTION_LAYER
    }
}

/// The plane and vector roles of record `ordinal`, in constructor order.
#[must_use]
pub const fn whisper_roles(
    speech: &SpeechMetadata,
    ordinal: u32,
) -> (&'static [u32], &'static [u32]) {
    if speech.is_decoder(ordinal) {
        (DECODER_PLANE_ROLES, DECODER_NORM_ROLES)
    } else {
        (ENCODER_PLANE_ROLES, ENCODER_NORM_ROLES)
    }
}

/// **The file's tensor a role of record `ordinal` names** (the amendment's §3 table).
pub fn whisper_tensor_name(
    speech: &SpeechMetadata,
    ordinal: u32,
    role: u32,
) -> ExecutionArtifactResult<String> {
    let suffix = match role {
        0 => "attn.query.weight",
        1 => "attn.key.weight",
        2 => "attn.value.weight",
        3 => "attn.out.weight",
        10 => "mlp.0.weight",
        11 => "mlp.2.weight",
        12 => "attn_ln.weight",
        13 => "mlp_ln.weight",
        38 => "cross_attn.query.weight",
        39 => "cross_attn.key.weight",
        40 => "cross_attn.value.weight",
        41 => "cross_attn.out.weight",
        42 => "attn_ln.bias",
        43 => "mlp_ln.bias",
        44 => "attn.query.bias",
        45 => "attn.value.bias",
        46 => "attn.out.bias",
        47 => "mlp.0.bias",
        48 => "mlp.2.bias",
        49 => "cross_attn_ln.weight",
        50 => "cross_attn_ln.bias",
        51 => "cross_attn.query.bias",
        52 => "cross_attn.value.bias",
        53 => "cross_attn.out.bias",
        _ => return Err(refusal("a role Whisper does not name")),
    };
    let (planes, norms) = whisper_roles(speech, ordinal);
    if !planes.contains(&role) && !norms.contains(&role) {
        return Err(refusal("a role this Whisper block does not carry"));
    }
    Ok(format!("{}.{suffix}", speech.block_prefix(ordinal)))
}

/// **Every source a Whisper manifest carries**, sorted by name bytes: the blocks' tensors, the
/// globals and the mel filters.
pub fn whisper_source_names(speech: &SpeechMetadata) -> ExecutionArtifactResult<Vec<String>> {
    speech.admit()?;
    let layers = speech.audio_layers + speech.text_layers;
    let mut names = Vec::new();
    for ordinal in 0..layers {
        let (planes, norms) = whisper_roles(speech, ordinal);
        for role in planes.iter().chain(norms) {
            names.push(whisper_tensor_name(speech, ordinal, *role)?);
        }
    }
    names.extend(WEIGHT_GLOBALS.iter().map(|name| (*name).to_owned()));
    names.extend(CONSTANT_GLOBALS.iter().map(|name| (*name).to_owned()));
    names.sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    Ok(names)
}

/// **A source's dimensions (storage order, innermost first) and encoding**, from its name and the
/// speech block alone.
pub fn whisper_source_dimensions(
    speech: &SpeechMetadata,
    name: &str,
) -> ExecutionArtifactResult<(Vec<u64>, u32)> {
    let (mel, d, t) = (
        u64::from(speech.mel_bins),
        u64::from(speech.audio_state),
        u64::from(speech.text_state),
    );
    let global = match name {
        "encoder.conv1.weight" => Some((vec![3, mel, d], PLANE_ENCODING)),
        "encoder.conv2.weight" => Some((vec![3, d, d], PLANE_ENCODING)),
        "encoder.conv1.bias" | "encoder.conv2.bias" => Some((vec![1, d], CONSTANT_ENCODING)),
        "encoder.positional_embedding" => {
            Some((vec![d, u64::from(speech.audio_context)], CONSTANT_ENCODING))
        }
        "encoder.ln_post.weight" | "encoder.ln_post.bias" => Some((vec![d], CONSTANT_ENCODING)),
        "decoder.token_embedding.weight" => {
            Some((vec![t, u64::from(speech.vocabulary)], PLANE_ENCODING))
        }
        "decoder.positional_embedding" => {
            Some((vec![t, u64::from(speech.text_context)], CONSTANT_ENCODING))
        }
        "decoder.ln.weight" | "decoder.ln.bias" => Some((vec![t], CONSTANT_ENCODING)),
        MEL_FILTERS_SOURCE => Some((vec![MEL_SPECTRUM_BINS, mel], CONSTANT_ENCODING)),
        _ => None,
    };
    if let Some(found) = global {
        return Ok(found);
    }
    let (width, suffix, source) = if let Some(rest) = name.strip_prefix("encoder.blocks.") {
        let (_, suffix) = rest
            .split_once('.')
            .ok_or_else(|| refusal("a Whisper source name is not canonical"))?;
        (d, suffix, d)
    } else if let Some(rest) = name.strip_prefix("decoder.blocks.") {
        let (_, suffix) = rest
            .split_once('.')
            .ok_or_else(|| refusal("a Whisper source name is not canonical"))?;
        (t, suffix, d)
    } else {
        return Err(refusal("a Whisper source name is not canonical"));
    };
    Ok(match suffix {
        "attn.query.weight"
        | "attn.key.weight"
        | "attn.value.weight"
        | "attn.out.weight"
        | "cross_attn.query.weight"
        | "cross_attn.out.weight" => (vec![width, width], PLANE_ENCODING),
        // The cross keys and values read the encoder's output: `source` columns, `width` rows.
        "cross_attn.key.weight" | "cross_attn.value.weight" => {
            (vec![source, width], PLANE_ENCODING)
        }
        "mlp.0.weight" => (vec![width, 4 * width], PLANE_ENCODING),
        "mlp.2.weight" => (vec![4 * width, width], PLANE_ENCODING),
        "mlp.0.bias" => (vec![4 * width], CONSTANT_ENCODING),
        "attn_ln.weight"
        | "attn_ln.bias"
        | "mlp_ln.weight"
        | "mlp_ln.bias"
        | "attn.query.bias"
        | "attn.value.bias"
        | "attn.out.bias"
        | "mlp.2.bias"
        | "cross_attn_ln.weight"
        | "cross_attn_ln.bias"
        | "cross_attn.query.bias"
        | "cross_attn.value.bias"
        | "cross_attn.out.bias" => (vec![width], CONSTANT_ENCODING),
        _ => return Err(refusal("a Whisper source name is not canonical")),
    })
}

/// **Where a source lands**: `(span, rows, columns, block_bytes, alignment, length)`. A
/// half-precision matrix is its last dimension's rows of the product of the others, in the weights
/// span on a 256-byte boundary; an `F32` tensor is a constant of `product` rows of one, as every
/// profile's constants are.
pub fn whisper_destination(
    dimensions: &[u64],
    encoding: u32,
) -> ExecutionArtifactResult<(u32, u64, u64, u32, u64, u64)> {
    let product = dimensions
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
        .ok_or_else(|| refusal("source dimension product overflow"))?;
    match encoding {
        CONSTANT_ENCODING => Ok((
            CONSTANTS_SPAN_KIND,
            product,
            1,
            4,
            4,
            product
                .checked_mul(4)
                .ok_or_else(|| refusal("a constant's length overflows"))?,
        )),
        PLANE_ENCODING => {
            let (rows, columns) = match dimensions.split_last() {
                Some((rows, rest)) if !rest.is_empty() => (*rows, rest.iter().product::<u64>()),
                _ => return Err(refusal("a half-precision Whisper tensor is not a matrix")),
            };
            Ok((
                WEIGHTS_SPAN_KIND,
                rows,
                columns,
                2,
                WEIGHT_ALIGNMENT,
                product
                    .checked_mul(2)
                    .ok_or_else(|| refusal("a plane's length overflows"))?,
            ))
        }
        _ => Err(refusal("a Whisper source encoding is invalid")),
    }
}

/// **Holds a Whisper metadata section to the amendment** and answers the constructor layout.
pub(super) fn validate_structure(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<ConstructorLayout> {
    let speech = metadata
        .speech
        .as_ref()
        .ok_or_else(|| refusal("a Whisper manifest carries the speech block"))?;
    if metadata.metadata_version != 3
        || !metadata.attention_kinds.is_empty()
        || metadata.embedding_scale_bits != 1.0_f32.to_bits()
        || metadata.per_layer_input != 0
        || metadata.architecture_name != WHISPER_ARCHITECTURE
        || metadata.schedule_class != ENCODER_DECODER_SCHEDULE_CLASS
        || metadata.shape != speech.model_shape()?
        || formats.len() != 1
    {
        return Err(refusal("the Whisper metadata header is not canonical"));
    }
    validate_sources(metadata, context, speech)?;
    validate_layers(metadata, speech)?;
    let layout = constructor_layout(metadata, speech)?;
    validate_regions(metadata, speech)?;
    Ok(layout)
}

fn validate_sources(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    speech: &SpeechMetadata,
) -> ExecutionArtifactResult<()> {
    let names = whisper_source_names(speech)?;
    if metadata.sources.len() != names.len() || metadata.sources.len() > MAX_SOURCES {
        return Err(refusal("the Whisper source count does not match its shape"));
    }
    let mut ranges = try_vec_with_capacity(names.len(), "source range allocation failed")?;
    for (source, name) in metadata.sources.iter().zip(&names) {
        if &source.name != name {
            return Err(refusal("the Whisper source name set is not canonical"));
        }
        let end = source
            .source_byte_offset
            .checked_add(source.source_byte_length)
            .filter(|end| *end <= context.admitted_source.length)
            .ok_or_else(|| refusal("source identity or bounds are invalid"))?;
        if source.source_artifact_hash != context.admitted_source.identity
            || source.source_content_hash.domain().name() != "tentaforge-model-source"
            || source.source_content_hash.domain().version() != SchemaId::SOURCE_DIGEST_VERSION
            || is_zero(source.source_content_hash.digest())
        {
            return Err(refusal("source identity or bounds are invalid"));
        }
        let (dimensions, encoding) = whisper_source_dimensions(speech, name)?;
        let (span, rows, columns, block_bytes, alignment, length) =
            whisper_destination(&dimensions, encoding)?;
        if source.source_dimensions != dimensions
            || source.source_encoding != encoding
            || source.destination_encoding != encoding
            || source.destination_span != span
            || u64::from(source.destination_rows) != rows
            || u64::from(source.destination_columns) != columns
            || source.destination_groups != 0
            || source.destination_group_shift != 0
            || source.destination_row_padding != 0
            || source.destination_block_bytes != block_bytes
            || source.destination_alignment != alignment
            || source.destination_length != length
            || source.source_byte_length != length
        {
            return Err(refusal("the Whisper source encoding or layout is invalid"));
        }
        ranges.push((source.source_byte_offset, end));
    }
    ranges.sort_unstable_by_key(|(offset, _)| *offset);
    if ranges
        .windows(2)
        .any(|pair| matches!(pair, [left, right] if left.1 > right.0))
    {
        return Err(refusal("source ranges overlap"));
    }
    Ok(())
}

fn validate_layers(
    metadata: &ResidentMetadata,
    speech: &SpeechMetadata,
) -> ExecutionArtifactResult<()> {
    let layers = speech.audio_layers + speech.text_layers;
    if metadata.layers.len() != layers as usize {
        return Err(refusal("the Whisper layer count does not match its shape"));
    }
    for (ordinal, layer) in (0..layers).zip(&metadata.layers) {
        let (planes, norms) = whisper_roles(speech, ordinal);
        if layer.layer_ordinal != ordinal
            || layer.layer_kind != whisper_layer_kind(speech, ordinal)
            || layer.planes.len() != planes.len()
            || layer.norms.len() != norms.len()
            || layer
                .planes
                .iter()
                .zip(planes)
                .any(|(plane, role)| plane.field_role != *role)
            || layer
                .norms
                .iter()
                .zip(norms)
                .any(|(norm, role)| norm.field_role != *role)
        {
            return Err(refusal("a Whisper layer record is not canonical"));
        }
    }
    Ok(())
}

fn mark(
    metadata: &ResidentMetadata,
    used: &mut [bool],
    index: u32,
    name: &str,
) -> ExecutionArtifactResult<usize> {
    let index = index as usize;
    let source = metadata
        .sources
        .get(index)
        .ok_or_else(|| refusal("a source index is out of range"))?;
    if source.name != name {
        return Err(refusal("source role association is invalid"));
    }
    mark_used(used, index)?;
    Ok(index)
}

fn constructor_layout(
    metadata: &ResidentMetadata,
    speech: &SpeechMetadata,
) -> ExecutionArtifactResult<ConstructorLayout> {
    let mut used = vec![false; metadata.sources.len()];
    let mut weights = 0_u64;
    let place_weight = |index: usize, weights: &mut u64| -> ExecutionArtifactResult<()> {
        let source = metadata
            .sources
            .get(index)
            .ok_or_else(|| refusal("a source index is out of range"))?;
        if source.destination_offset != *weights {
            return Err(refusal("weight constructor order is invalid"));
        }
        *weights = align_up(
            weights
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("weight cursor overflow"))?,
            WEIGHT_ALIGNMENT,
        )?;
        Ok(())
    };
    for layer in &metadata.layers {
        for plane in &layer.planes {
            let name = whisper_tensor_name(speech, layer.layer_ordinal, plane.field_role)?;
            let index = mark(metadata, &mut used, plane.source_index, &name)?;
            place_weight(index, &mut weights)?;
        }
    }
    for name in WEIGHT_GLOBALS {
        let index = source_index(metadata, name)?;
        mark_used(&mut used, index)?;
        place_weight(index, &mut weights)?;
    }
    let embedding = source_index(metadata, "decoder.token_embedding.weight")? as u32;
    let output_norm = source_index(metadata, "decoder.ln.weight")? as u32;
    if metadata.embedding_source_index != embedding
        || metadata.head_source_index != embedding
        || metadata.output_norm_source_index != output_norm
    {
        return Err(refusal("special source association is invalid"));
    }
    let mut constants = 0_u64;
    for layer in &metadata.layers {
        for norm in &layer.norms {
            let name = whisper_tensor_name(speech, layer.layer_ordinal, norm.field_role)?;
            let index = mark(metadata, &mut used, norm.source_index, &name)?;
            let source = metadata
                .sources
                .get(index)
                .ok_or_else(|| refusal("a source index is out of range"))?;
            if source.destination_offset != constants
                || norm.destination_offset != constants
                || norm.destination_length != source.destination_length
            {
                return Err(refusal("norm constructor order is invalid"));
            }
            constants = constants
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("constants offset overflow"))?;
        }
    }
    for name in CONSTANT_GLOBALS {
        let index = source_index(metadata, name)?;
        mark_used(&mut used, index)?;
        let source = metadata
            .sources
            .get(index)
            .ok_or_else(|| refusal("a source index is out of range"))?;
        if source.destination_offset != constants {
            return Err(refusal("constant constructor order is invalid"));
        }
        constants = constants
            .checked_add(source.destination_length)
            .ok_or_else(|| refusal("constants offset overflow"))?;
    }
    if used.iter().any(|used| !used) {
        return Err(refusal("source associations are incomplete"));
    }
    Ok(ConstructorLayout {
        weight_length: weights,
        metadata_offset: align_up(constants, 8)?,
    })
}

fn validate_regions(
    metadata: &ResidentMetadata,
    speech: &SpeechMetadata,
) -> ExecutionArtifactResult<()> {
    let expected = [(0, 1), (1, CROSS_REGION_STATE_ROLE)];
    if metadata.regions.len() != expected.len() {
        return Err(refusal("region count is invalid"));
    }
    for (region, (kind, role)) in metadata.regions.iter().zip(expected) {
        if region.region_ordinal != kind
            || region.region_kind != kind
            || region.state_role != role
            || region.layer_start != speech.audio_layers
            || region.layer_count != speech.text_layers
        {
            return Err(refusal("region coverage is invalid"));
        }
    }
    Ok(())
}

/// **One source as the file holds it**: its name, where its payload is, its dimensions (storage
/// order) and encoding, and the `tentaforge-model-source`/1 hash of its payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhisperSourceSpan {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub dimensions: Vec<u64>,
    pub encoding: u32,
    pub content_hash: ContentHash,
}

/// **The resident metadata of a Whisper file**: every source of `spans` held to the speech block's
/// names, dimensions and encodings, then placed in the amendment's constructor order. The result
/// still passes through [`ResidentMetadata::encode`], which checks every rule again.
pub fn whisper_resident_metadata(
    speech: SpeechMetadata,
    model_snapshot_hash: ContentHash,
    source_artifact_hash: &ContentHash,
    spans: &[WhisperSourceSpan],
) -> ExecutionArtifactResult<ResidentMetadata> {
    let names = whisper_source_names(&speech)?;
    if spans.len() != names.len() {
        return Err(refusal(
            "the file's tensors are not the set the Whisper shape names",
        ));
    }
    let mut sources = try_vec_with_capacity(names.len(), "source allocation failed")?;
    for name in &names {
        let span = spans
            .iter()
            .find(|span| &span.name == name)
            .ok_or_else(|| refusal("the file lacks a tensor the Whisper shape names"))?;
        let (dimensions, encoding) = whisper_source_dimensions(&speech, name)?;
        if span.dimensions != dimensions || span.encoding != encoding {
            return Err(refusal(
                "a Whisper tensor is not the shape's dimensions or storage",
            ));
        }
        let (span_kind, rows, columns, block_bytes, alignment, length) =
            whisper_destination(&dimensions, encoding)?;
        if span.length != length {
            return Err(refusal("a Whisper tensor's payload is not its dimensions"));
        }
        sources.push(ResidentMetadataSource {
            name: name.clone(),
            source_artifact_hash: source_artifact_hash.clone(),
            source_byte_offset: span.offset,
            source_byte_length: span.length,
            source_dimensions: dimensions,
            source_encoding: encoding,
            source_content_hash: span.content_hash.clone(),
            destination_span: span_kind,
            destination_offset: 0,
            destination_length: length,
            destination_rows: u32::try_from(rows).map_err(|_| refusal("rows exceed limit"))?,
            destination_columns: u32::try_from(columns)
                .map_err(|_| refusal("columns exceed limit"))?,
            destination_groups: 0,
            destination_encoding: encoding,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: block_bytes,
            destination_alignment: alignment,
        });
    }
    let index = |name: &str| -> ExecutionArtifactResult<u32> {
        names
            .iter()
            .position(|candidate| candidate == name)
            .map(|position| position as u32)
            .ok_or_else(|| refusal("a Whisper source is missing"))
    };
    let layers_total = speech.audio_layers + speech.text_layers;
    let mut layers = try_vec_with_capacity(layers_total as usize, "layer allocation failed")?;
    let mut weights = 0_u64;
    let mut constants = 0_u64;
    let place = |sources: &mut [ResidentMetadataSource],
                 at: u32,
                 weights: &mut u64,
                 constants: &mut u64|
     -> ExecutionArtifactResult<u64> {
        let source = sources
            .get_mut(at as usize)
            .ok_or_else(|| refusal("a source index is out of range"))?;
        let cursor = if source.destination_span == WEIGHTS_SPAN_KIND {
            weights
        } else {
            constants
        };
        source.destination_offset = *cursor;
        let end = cursor
            .checked_add(source.destination_length)
            .ok_or_else(|| refusal("a cursor overflows"))?;
        *cursor = if source.destination_span == WEIGHTS_SPAN_KIND {
            align_up(end, WEIGHT_ALIGNMENT)?
        } else {
            end
        };
        Ok(source.destination_offset)
    };
    for ordinal in 0..layers_total {
        let (plane_roles, _) = whisper_roles(&speech, ordinal);
        let mut planes = Vec::with_capacity(plane_roles.len());
        for role in plane_roles {
            let at = index(&whisper_tensor_name(&speech, ordinal, *role)?)?;
            place(&mut sources, at, &mut weights, &mut constants)?;
            planes.push(super::ResidentPlaneReference {
                field_role: *role,
                source_index: at,
            });
        }
        layers.push(super::ResidentLayerMetadata {
            layer_ordinal: ordinal,
            layer_kind: whisper_layer_kind(&speech, ordinal),
            planes,
            norms: Vec::new(),
        });
    }
    for name in WEIGHT_GLOBALS {
        let at = index(name)?;
        place(&mut sources, at, &mut weights, &mut constants)?;
    }
    for (ordinal, layer) in (0..layers_total).zip(layers.iter_mut()) {
        let (_, norm_roles) = whisper_roles(&speech, ordinal);
        for role in norm_roles {
            let at = index(&whisper_tensor_name(&speech, ordinal, *role)?)?;
            let offset = place(&mut sources, at, &mut weights, &mut constants)?;
            let length = sources
                .get(at as usize)
                .map(|source| source.destination_length)
                .ok_or_else(|| refusal("a source index is out of range"))?;
            layer.norms.push(super::ResidentNormReference {
                field_role: *role,
                source_index: at,
                destination_offset: offset,
                destination_length: length,
            });
        }
    }
    for name in CONSTANT_GLOBALS {
        let at = index(name)?;
        place(&mut sources, at, &mut weights, &mut constants)?;
    }
    let embedding = index("decoder.token_embedding.weight")?;
    let regions = [(0, 1), (1, CROSS_REGION_STATE_ROLE)]
        .into_iter()
        .map(|(kind, role)| super::ResidentRegionMetadata {
            region_ordinal: kind,
            region_kind: kind,
            state_role: role,
            layer_start: speech.audio_layers,
            layer_count: speech.text_layers,
        })
        .collect();
    Ok(ResidentMetadata {
        metadata_version: 3,
        model_snapshot_hash,
        architecture_name: WHISPER_ARCHITECTURE.to_owned(),
        shape: speech.model_shape()?,
        attention_kinds: Vec::new(),
        embedding_scale_bits: 1.0_f32.to_bits(),
        per_layer_input: 0,
        speech: Some(speech),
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
        sources,
        layers,
        head_source_index: embedding,
        output_norm_source_index: index("decoder.ln.weight")?,
        embedding_source_index: embedding,
        schedule_class: ENCODER_DECODER_SCHEDULE_CLASS,
        regions,
    })
}

/// **The weights arena's length and where the metadata section starts** in the constants span, for
/// metadata [`whisper_resident_metadata`] laid out.
pub fn whisper_layout(metadata: &ResidentMetadata) -> ExecutionArtifactResult<(u64, u64)> {
    let speech = metadata
        .speech
        .as_ref()
        .ok_or_else(|| refusal("a Whisper manifest carries the speech block"))?;
    let layout = constructor_layout(metadata, speech)?;
    Ok((layout.weight_length, layout.metadata_offset))
}

/// **The finalized manifest of Whisper metadata**: the two spans, one tensor a source (`leaves` in
/// source order, each the `TREE_CHUNK_BYTES` leaves of the source's bytes, which are its
/// destination's: the profile copies them), the metadata section, and the two regions.
#[allow(clippy::too_many_arguments)]
pub fn whisper_manifest(
    metadata: &ResidentMetadata,
    metadata_bytes: &[u8],
    profile: &crate::ResidentProfile,
    binding: &super::BindingSchemaExpectation,
    leaves: Vec<Vec<crate::ChunkDigest>>,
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
    let (weight_length, metadata_offset) = whisper_layout(metadata)?;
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
            alignment: WEIGHT_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
        SpanDescriptor {
            ordinal: 1,
            kind: CONSTANTS_SPAN_KIND,
            arena_offset: align_up(weight_length, WEIGHT_ALIGNMENT)?,
            length: metadata_offset
                .checked_add(metadata_length)
                .ok_or_else(|| refusal("constants span overflow"))?,
            alignment: WEIGHT_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
    ];
    let mut tensors = try_vec_with_capacity(metadata.sources.len(), "tensor allocation failed")?;
    for (source, chunks) in metadata.sources.iter().zip(leaves) {
        tensors.push(ManifestTensorDescriptor {
            role: u32::from(source.source_encoding == CONSTANT_ENCODING),
            name: source.name.clone(),
            dimensions: source.source_dimensions.clone(),
            encoding: source.destination_encoding,
            span: source.destination_span,
            offset: source.destination_offset,
            length: source.destination_length,
            alignment: source.destination_alignment,
            chunks,
            hash: derived("tentaforge-model-tensor", 2)?,
            provenance: "ggml".to_owned(),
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
        schedule_class: ENCODER_DECODER_SCHEDULE_CLASS,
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
        regions,
    }
    .with_derived_hashes()
}

#[cfg(test)]
#[path = "speech_tests.rs"]
mod tests;
