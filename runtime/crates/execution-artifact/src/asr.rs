// =============================================================================
// File: asr.rs
// Description: The Qwen3-ASR resident profile's metadata (ADR-0016 amendment of 2026-11-05, TF-P02-104): the audio block of metadata version 7, the closed source table of the audio tower, the structural validation that holds a manifest to it and the decoder's dense `qwen3` table, and the builders of its metadata.
// Example: let metadata = asr_resident_metadata(audio, decoder_shape, snapshot, &artifact, &spans)?;
// =============================================================================

//! **What this module is.** `qwen3-asr` (profile kind 12, schedule class 2, the schedule of the
//! Whisper encoder): one model made of the Qwen3 dense decoder, held to the same table as the
//! dense `qwen3` profile's converted files (every matrix and the embedding `Q8_0`, the head tied to
//! the embedding), and an audio tower whose tensors are sources by name: the `BF16` matrices
//! row-major in the weights span exactly as stored (code 1), every other tensor `F32` in the
//! constants span. The audio block carries the geometry the tensors cannot say alone: the mel bins,
//! the convolution chunk, the attention block, the tokens that frame the audio in a prompt and the
//! most frames one window holds. A tower has no layer records; a seat holds the audio rows of
//! group 32 (ABI 37), sized by this block.
//!
//! **Source order.** The decoder's sources come first in byte order of their names, the tower's
//! (every name starts `a.`) follow in byte order, so every source index of the decoder's layer
//! records is its index in the dense `qwen3` table. The decoder's planes and constants are placed
//! as that table places them; the tower's planes follow at the next 256-byte boundary of the weights
//! span and its constants at the next 8-byte boundary of the constants span, in source order.

use super::{
    ConstructorLayout, MAX_SOURCES, ResidentMetadata, ResidentMetadataContext,
    ResidentMetadataSource, WEIGHTS_SPAN_KIND, align_up, is_zero,
};
use crate::{
    ExecutionArtifactResult, Reader, ResidentFormatRecipe, ResidentProfileKind, Writer, refusal,
};
use tenta_core_types::{ContentHash, ModelShape, SchemaId};

/// The domain of metadata version 7, which only this profile carries.
pub const ASR_METADATA_DOMAIN: &[u8; 27] = b"tentaforge-model-metadata/7";
/// The architecture name a Qwen3-ASR manifest declares.
pub const ASR_ARCHITECTURE: &str = "qwen3-asr";
/// Qwen3-ASR runs on the Whisper encoder's schedule class.
pub const ASR_SCHEDULE_CLASS: u32 = super::ENCODER_DECODER_SCHEDULE_CLASS;
/// Every tower source name starts with this prefix; no decoder name does.
pub const ASR_TOWER_PREFIX: &str = "a.";
/// The encoding of a constant: `F32`, fixed code 0.
const CONSTANT_ENCODING: u32 = 0;
/// The encoding of a tower matrix: `BF16` row-major as stored, fixed code 1.
const PLANE_ENCODING: u32 = 1;
const WEIGHT_ALIGNMENT: u64 = 256;
const METADATA_ALIGNMENT: u64 = 8;
const BLOCK_WORDS: usize = 14;
/// The most frames one window of ABI 31 holds.
const MAX_WINDOW_FRAMES: u32 = 3_000;
const MAX_WIDTH: u32 = 1 << 16;
const MAX_LAYERS: u32 = 256;

/// One stride-2, kernel-3, padding-1 convolution's output length.
const fn halve(length: u32) -> u32 {
    if length == 0 { 0 } else { (length - 1) / 2 + 1 }
}

/// **The audio block of metadata version 7**: the geometry of the audio tower and the prompt
/// framing of a Qwen3-ASR model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsrMetadata {
    /// Mel bins of one frame (128).
    pub mel_bins: u32,
    /// Transformer layers of the tower (24).
    pub tower_layers: u32,
    /// The tower's width (1024).
    pub tower_state: u32,
    /// The tower's attention heads (16).
    pub tower_heads: u32,
    /// The tower's feed-forward width (4096).
    pub tower_feed_forward: u32,
    /// Channels of the three convolutions (480).
    pub conv_channels: u32,
    /// Frames of one convolution chunk (100, `2 * n_window`).
    pub chunk_frames: u32,
    /// Chunks one attention block spans (8, `n_window_infer / chunk_frames`).
    pub window_chunks: u32,
    /// The width of one audio row, the decoder's hidden width (2048).
    pub projection: u32,
    /// `<|audio_start|>` (151669).
    pub audio_start_token: u32,
    /// `<|audio_end|>` (151670).
    pub audio_end_token: u32,
    /// `<|audio_pad|>` (151676): the token an audio row replaces.
    pub audio_pad_token: u32,
    /// The most frames one window holds (3,000).
    pub max_window_frames: u32,
    /// The LayerNorm epsilon of the tower as `f32` bits (1e-5).
    pub epsilon_bits: u32,
}

impl AsrMetadata {
    /// Rows one full convolution chunk leaves: `chunk_frames` halved three times (13).
    #[must_use]
    pub const fn rows_per_chunk(&self) -> u32 {
        halve(halve(halve(self.chunk_frames)))
    }

    /// Frequency positions after the convolutions: `mel_bins` halved three times (16).
    #[must_use]
    pub const fn frequency_bins(&self) -> u32 {
        halve(halve(halve(self.mel_bins)))
    }

    /// The input width of `conv_out`: `conv_channels · frequency_bins` (7,680).
    #[must_use]
    pub const fn conv_out_width(&self) -> u32 {
        self.conv_channels.saturating_mul(self.frequency_bins())
    }

    /// Rows a window of `frames` frames leaves: the full chunks' rows and the halvings of the rest.
    #[must_use]
    pub const fn rows_for_frames(&self, frames: u32) -> u32 {
        let (chunks, rest) = match (
            frames.checked_div(self.chunk_frames),
            frames.checked_rem(self.chunk_frames),
        ) {
            (Some(chunks), Some(rest)) => (chunks, rest),
            _ => (0, 0),
        };
        self.rows_per_chunk()
            .saturating_mul(chunks)
            .saturating_add(halve(halve(halve(rest))))
    }

    /// The most rows one window leaves: what a seat's region of rows holds (390).
    #[must_use]
    pub const fn max_rows(&self) -> u32 {
        self.rows_for_frames(self.max_window_frames)
    }

    /// Admits a geometry the profile describes: positive bounded counts, the heads dividing the
    /// width, a window inside ABI 31's frame bound, distinct framing tokens and a positive finite
    /// epsilon.
    pub fn admit(&self) -> ExecutionArtifactResult<()> {
        let widths = [
            self.tower_state,
            self.tower_feed_forward,
            self.conv_channels,
            self.projection,
        ];
        let tokens = [
            self.audio_start_token,
            self.audio_end_token,
            self.audio_pad_token,
        ];
        let epsilon = f32::from_bits(self.epsilon_bits);
        if widths.contains(&0)
            || widths.iter().any(|width| *width > MAX_WIDTH)
            || self.mel_bins == 0
            || self.mel_bins > 512
            || self.tower_heads == 0
            || !self.tower_state.is_multiple_of(self.tower_heads)
            || self.tower_layers == 0
            || self.tower_layers > MAX_LAYERS
            || self.chunk_frames == 0
            || self.chunk_frames > 1_024
            || self.window_chunks == 0
            || self.window_chunks > 64
            || self.rows_per_chunk() == 0
            || self.max_window_frames < self.chunk_frames
            || self.max_window_frames > MAX_WINDOW_FRAMES
            || tokens[0] == tokens[1]
            || tokens[0] == tokens[2]
            || tokens[1] == tokens[2]
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(refusal("the audio block is not a Qwen3-ASR geometry"));
        }
        Ok(())
    }

    fn words(&self) -> [u32; BLOCK_WORDS] {
        [
            self.mel_bins,
            self.tower_layers,
            self.tower_state,
            self.tower_heads,
            self.tower_feed_forward,
            self.conv_channels,
            self.chunk_frames,
            self.window_chunks,
            self.projection,
            self.audio_start_token,
            self.audio_end_token,
            self.audio_pad_token,
            self.max_window_frames,
            self.epsilon_bits,
        ]
    }

    pub(super) fn encode(&self, writer: &mut Writer) {
        for word in self.words() {
            writer.u32(word);
        }
    }

    pub(super) fn decode(reader: &mut Reader<'_>) -> ExecutionArtifactResult<Self> {
        let mut words = [0_u32; BLOCK_WORDS];
        for word in &mut words {
            *word = reader.u32()?;
        }
        let [
            mel_bins,
            tower_layers,
            tower_state,
            tower_heads,
            tower_feed_forward,
            conv_channels,
            chunk_frames,
            window_chunks,
            projection,
            audio_start_token,
            audio_end_token,
            audio_pad_token,
            max_window_frames,
            epsilon_bits,
        ] = words;
        Ok(Self {
            mel_bins,
            tower_layers,
            tower_state,
            tower_heads,
            tower_feed_forward,
            conv_channels,
            chunk_frames,
            window_chunks,
            projection,
            audio_start_token,
            audio_end_token,
            audio_pad_token,
            max_window_frames,
            epsilon_bits,
        })
    }

    /// The block's encoded length: fourteen words.
    pub(super) const fn encoded_len() -> usize {
        BLOCK_WORDS * 4
    }
}

/// **Qwen3-ASR 1.7B's decoder shape**: 28 layers of 2,048 with 16 query and 8 key-value heads of 128. The 1.7B
/// release's row of [`registered_shapes`] and the tests' golden; a file is admitted by [`admit_asr_decoder`] over its
/// own shape and laid out over it.
#[must_use]
pub fn asr_shapes() -> [ModelShape; 1] {
    [ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 28,
        hidden: 2_048,
        feed_forward: 6_144,
        query_heads: 16,
        kv_heads: 8,
        head_dim: 128,
        kv_elements: 1_024,
        rotary_dim: 128,
        rope_base: 1_000_000.0,
        epsilon: 1.0e-6,
        context: 65_536,
        vocabulary: 151_936,
        recurrence: None,
    }]
}

/// **A Qwen3-ASR decoder shape the kernels compute** (ADR-0070, 6c): the decoder is the dense `qwen3` block laid out as
/// a converted `Q8_0` file, so any shape of that block whose widths the products and the attention take is admitted,
/// whatever release it comes from: no recurrence, routed experts or residual stream; at most 256 layers; the model and
/// feed-forward widths whole `Q8_0` blocks; a head width a multiple of 32 up to 256 rotated whole; the query heads a
/// multiple of the key heads; a positive vocabulary and window; a finite positive rotary base and epsilon. Every
/// refusal names the fact that failed. [`asr_shapes`] is the 1.7B release's shape, the tests' golden.
///
/// # Errors
///
/// A shape outside that rule, named.
pub fn admit_asr_decoder(shape: &ModelShape) -> ExecutionArtifactResult<()> {
    let fail = |fact: String| Err(refusal(&format!("a Qwen3-ASR decoder whose {fact}")));
    if shape.recurrence.is_some() || shape.moe.is_some() || shape.stream.is_some() {
        return fail("block declares a recurrence, routed experts or a residual stream".into());
    }
    if shape.kv_layout.is_some() {
        return fail("key/value layout is not the dense block's".into());
    }
    if shape.layers == 0 || shape.layers > MAX_LAYERS as usize {
        return fail(format!(
            "layer count {} is not 1 to {MAX_LAYERS}",
            shape.layers
        ));
    }
    for (name, width) in [
        ("model width", shape.hidden),
        ("feed-forward width", shape.feed_forward),
    ] {
        if width == 0 || !width.is_multiple_of(32) || width > MAX_WIDTH as usize {
            return fail(format!(
                "{name} {width} is not a positive multiple of 32 up to {MAX_WIDTH}"
            ));
        }
    }
    if shape.head_dim == 0 || !shape.head_dim.is_multiple_of(32) || shape.head_dim > 256 {
        return fail(format!(
            "head width {} is not a multiple of 32 up to 256",
            shape.head_dim
        ));
    }
    if shape.rotary_dim != shape.head_dim {
        return fail(format!(
            "rotary width {} is not its head width {}",
            shape.rotary_dim, shape.head_dim
        ));
    }
    if shape.query_heads == 0
        || shape.kv_heads == 0
        || !shape.query_heads.is_multiple_of(shape.kv_heads)
    {
        return fail(format!(
            "{} query heads are not a positive multiple of its {} key heads",
            shape.query_heads, shape.kv_heads
        ));
    }
    if shape.kv_heads.checked_mul(shape.head_dim) != Some(shape.kv_elements) {
        return fail(format!(
            "key/value width {} is not {} heads of {}",
            shape.kv_elements, shape.kv_heads, shape.head_dim
        ));
    }
    if shape.vocabulary == 0 || shape.context == 0 {
        return fail("vocabulary or window is empty".into());
    }
    if !(shape.rope_base.is_finite() && shape.rope_base > 0.0)
        || !(shape.epsilon.is_finite() && shape.epsilon > 0.0)
    {
        return fail("rotary base or epsilon is not finite and positive".into());
    }
    Ok(())
}

/// **Every tower source name the block determines**, in byte order.
#[must_use]
pub fn asr_tower_source_names(audio: &AsrMetadata) -> Vec<String> {
    let mut names = Vec::with_capacity(audio.tower_layers as usize * 20 + 16);
    for layer in 0..audio.tower_layers {
        for suffix in [
            "attn_k.bias",
            "attn_k.weight",
            "attn_out.bias",
            "attn_out.weight",
            "attn_q.bias",
            "attn_q.weight",
            "attn_v.bias",
            "attn_v.weight",
            "ffn_down.bias",
            "ffn_down.weight",
            "ffn_up.bias",
            "ffn_up.weight",
            "ln1.bias",
            "ln1.weight",
            "ln2.bias",
            "ln2.weight",
        ] {
            names.push(format!("{ASR_TOWER_PREFIX}blk.{layer}.{suffix}"));
        }
    }
    for name in [
        "conv1.bias",
        "conv1.weight",
        "conv2.bias",
        "conv2.weight",
        "conv3.bias",
        "conv3.weight",
        "conv_out.weight",
        "ln_post.bias",
        "ln_post.weight",
        "position_embd.weight",
        "proj1.bias",
        "proj1.weight",
        "proj2.bias",
        "proj2.weight",
    ] {
        names.push(format!("{ASR_TOWER_PREFIX}{name}"));
    }
    names.sort_unstable();
    names
}

/// **A tower source's dimensions (GGUF order, innermost first) and class**: a matrix
/// `[inputs, outputs]` (`PLANE_ENCODING`, the `BF16` the file stores), every other tensor `F32`.
pub fn asr_tower_source_dimensions(
    audio: &AsrMetadata,
    name: &str,
) -> ExecutionArtifactResult<(Vec<u64>, u32)> {
    let (d, f, c, p) = (
        u64::from(audio.tower_state),
        u64::from(audio.tower_feed_forward),
        u64::from(audio.conv_channels),
        u64::from(audio.projection),
    );
    let plane = |inputs: u64, outputs: u64| (vec![inputs, outputs], PLANE_ENCODING);
    let vector = |count: u64| (vec![count], CONSTANT_ENCODING);
    let rest = name
        .strip_prefix(ASR_TOWER_PREFIX)
        .ok_or_else(|| refusal("a tower source name is not canonical"))?;
    Ok(match rest {
        "conv1.weight" => plane(9, c),
        "conv2.weight" | "conv3.weight" => plane(9 * c, c),
        "conv1.bias" | "conv2.bias" | "conv3.bias" => vector(c),
        "conv_out.weight" => plane(u64::from(audio.conv_out_width()), d),
        "position_embd.weight" => (
            vec![d, u64::from(audio.rows_per_chunk())],
            CONSTANT_ENCODING,
        ),
        "ln_post.bias" | "ln_post.weight" => vector(d),
        "proj1.weight" => plane(d, d),
        "proj1.bias" => vector(d),
        "proj2.weight" => plane(d, p),
        "proj2.bias" => vector(p),
        _ => {
            let suffix = rest
                .strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'))
                .filter(|(text, _)| {
                    text.parse::<u32>()
                        .is_ok_and(|layer| layer < audio.tower_layers && layer.to_string() == *text)
                })
                .map(|(_, suffix)| suffix)
                .ok_or_else(|| refusal("a tower source name is not canonical"))?;
            match suffix {
                "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_out.weight" => {
                    plane(d, d)
                }
                "ffn_up.weight" => plane(d, f),
                "ffn_down.weight" => plane(f, d),
                "ffn_up.bias" => vector(f),
                "attn_q.bias" | "attn_k.bias" | "attn_v.bias" | "attn_out.bias"
                | "ffn_down.bias" | "ln1.bias" | "ln1.weight" | "ln2.bias" | "ln2.weight" => {
                    vector(d)
                }
                _ => return Err(refusal("a tower source name is not canonical")),
            }
        }
    })
}

/// **The sources of the tower, in order, with their destination offsets**: planes at the weights
/// cursor `weights`, each rounded up to 256 bytes after, constants back to back from `constants`.
fn place_tower(
    sources: &mut [ResidentMetadataSource],
    mut weights: u64,
    mut constants: u64,
) -> ExecutionArtifactResult<ConstructorLayout> {
    for source in sources {
        if source.destination_span == WEIGHTS_SPAN_KIND {
            source.destination_offset = weights;
            weights = align_up(
                weights
                    .checked_add(source.destination_length)
                    .ok_or_else(|| refusal("weight cursor overflow"))?,
                WEIGHT_ALIGNMENT,
            )?;
        } else {
            source.destination_offset = constants;
            constants = constants
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("constants offset overflow"))?;
        }
    }
    Ok(ConstructorLayout {
        weight_length: weights,
        metadata_offset: align_up(constants, METADATA_ALIGNMENT)?,
    })
}

/// **Holds a Qwen3-ASR metadata section to the amendment** and answers the constructor layout.
pub(super) fn validate_structure(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<ConstructorLayout> {
    let audio = metadata
        .audio
        .as_ref()
        .ok_or_else(|| refusal("a Qwen3-ASR manifest carries the audio block"))?;
    audio.admit()?;
    if metadata.metadata_version != 7
        || metadata.speech.is_some()
        || metadata.voice.is_some()
        || metadata.vision.is_some()
        || metadata.moe.is_some()
        || !metadata.attention_kinds.is_empty()
        || metadata.embedding_scale_bits != 1.0_f32.to_bits()
        || metadata.per_layer_input != 0
        || metadata.architecture_name != ASR_ARCHITECTURE
        || metadata.schedule_class != ASR_SCHEDULE_CLASS
        || admit_asr_decoder(&metadata.shape).is_err()
        || metadata.shape.hidden != audio.projection as usize
        || formats.len() != 2
        || formats.first().is_none_or(|row| row.source_encoding != 9)
        || formats.get(1).is_none_or(|row| {
            row.source_encoding != PLANE_ENCODING || row.destination_encoding != PLANE_ENCODING
        })
    {
        return Err(refusal("the Qwen3-ASR metadata header is not canonical"));
    }
    let tower_names = asr_tower_source_names(audio);
    let decoder_count = metadata
        .sources
        .len()
        .checked_sub(tower_names.len())
        .filter(|_| metadata.sources.len() <= MAX_SOURCES)
        .ok_or_else(|| refusal("the Qwen3-ASR source count does not match its shape"))?;
    let (decoder_sources, tower_sources) = metadata.sources.split_at(decoder_count);
    if decoder_sources
        .iter()
        .any(|source| source.name.starts_with(ASR_TOWER_PREFIX))
    {
        return Err(refusal("a decoder source carries the tower prefix"));
    }
    let view = ResidentMetadata {
        metadata_version: 1,
        architecture_name: "qwen3".to_owned(),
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
        sources: decoder_sources.to_vec(),
        schedule_class: 1,
        ..metadata.clone()
    };
    let decoder_formats = formats.get(..1).unwrap_or_default();
    super::validate_sources(
        &view,
        context,
        ResidentProfileKind::Qwen3Dense,
        decoder_formats,
    )?;
    super::validate_layers(&view, ResidentProfileKind::Qwen3Dense)?;
    let decoder_layout =
        super::validate_constructor_layout(&view, ResidentProfileKind::Qwen3Dense)?;
    super::validate_regions(&view, ResidentProfileKind::Qwen3Dense)?;

    let mut expected = Vec::with_capacity(tower_names.len());
    let mut ranges = Vec::with_capacity(metadata.sources.len());
    for source in decoder_sources {
        ranges.push((
            source.source_byte_offset,
            source
                .source_byte_offset
                .checked_add(source.source_byte_length)
                .ok_or_else(|| refusal("source identity or bounds are invalid"))?,
        ));
    }
    for (source, name) in tower_sources.iter().zip(&tower_names) {
        if &source.name != name {
            return Err(refusal(
                "the Qwen3-ASR tower source name set is not canonical",
            ));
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
        let (dimensions, class) = asr_tower_source_dimensions(audio, name)?;
        let (span, rows, columns, block_bytes, alignment, length) =
            super::vision_destination(&dimensions, class)?;
        if source.source_dimensions != dimensions
            || source.source_encoding != class
            || source.destination_encoding != class
            || source.destination_span != span
            || u64::from(source.destination_rows) != rows
            || u64::from(source.destination_columns) != columns
            || source.destination_groups != 0
            || source.destination_group_shift != 0
            || source.destination_row_padding != 0
            || source.destination_block_bytes != block_bytes
            || source.destination_alignment != alignment
            || source.destination_length != length
            || source.source_byte_length != super::vision_source_length(&dimensions, class)?
        {
            return Err(refusal(
                "the Qwen3-ASR tower source encoding or layout is invalid",
            ));
        }
        ranges.push((source.source_byte_offset, end));
        expected.push(source.clone());
    }
    let layout = place_tower(
        &mut expected,
        decoder_layout.weight_length,
        decoder_layout.metadata_offset,
    )?;
    if expected
        .iter()
        .zip(tower_sources)
        .any(|(want, have)| want.destination_offset != have.destination_offset)
    {
        return Err(refusal("the Qwen3-ASR tower constructor order is invalid"));
    }
    ranges.sort_unstable_by_key(|(offset, _)| *offset);
    if ranges
        .windows(2)
        .any(|pair| matches!(pair, [left, right] if left.1 > right.0))
    {
        return Err(refusal("source ranges overlap"));
    }
    Ok(layout)
}

/// **One tower tensor as the file holds it**: its name, where its payload is, its dimensions (GGUF
/// order) and encoding, and the `tentaforge-model-source`/1 hash of its payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsrSourceSpan {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub dimensions: Vec<u64>,
    pub encoding: u32,
    pub content_hash: ContentHash,
}

/// The dense `qwen3` profile the decoder is held to.
const DECODER: ResidentProfileKind = ResidentProfileKind::Qwen3Dense;

/// **The decoder's sources, laid out as the dense `qwen3` table lays out a converted file**: every
/// matrix `Q8_0` interleaved, the head tied to the embedding, planes in layer and role order and
/// then the embedding at the weights cursor, constants in layer order and then the output norm.
/// Answers the metadata shell (shape, sources, layers, regions, the three associations) and the
/// two cursors the tower continues from.
fn decoder_metadata(
    shape: ModelShape,
    snapshot: ContentHash,
    artifact: &ContentHash,
    spans: &[&AsrSourceSpan],
) -> ExecutionArtifactResult<(ResidentMetadata, u64, u64)> {
    let formats = crate::profile_recipe(DECODER).1;
    let names = super::expected_source_names(
        shape.layers as u32,
        DECODER,
        super::Qwen3Form::Converted,
        true,
        &|_| true,
    )?;
    if spans.len() != names.len() {
        return Err(refusal(
            "the file's decoder tensors are not the set the shape names",
        ));
    }
    let mut sources = Vec::with_capacity(names.len());
    for name in &names {
        let span = spans
            .iter()
            .find(|span| &span.name == name)
            .ok_or_else(|| {
                refusal(&format!(
                    "the file lacks the decoder tensor `{name}` its shape names"
                ))
            })?;
        sources.push(ResidentMetadataSource {
            name: name.clone(),
            source_artifact_hash: artifact.clone(),
            source_byte_offset: span.offset,
            source_byte_length: span.length,
            source_dimensions: span.dimensions.clone(),
            source_encoding: span.encoding,
            source_content_hash: span.content_hash.clone(),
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
        });
    }
    let mut metadata = ResidentMetadata {
        metadata_version: 1,
        model_snapshot_hash: snapshot,
        architecture_name: "qwen3".to_owned(),
        shape,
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
        sources,
        layers: Vec::new(),
        head_source_index: 0,
        output_norm_source_index: 0,
        embedding_source_index: 0,
        schedule_class: 1,
        regions: Vec::new(),
    };
    for index in 0..metadata.sources.len() {
        let expected = super::expected_source(
            &metadata,
            metadata
                .sources
                .get(index)
                .ok_or_else(|| refusal("source index"))?,
            DECODER,
            &formats,
        )?;
        let source = metadata
            .sources
            .get_mut(index)
            .ok_or_else(|| refusal("source index"))?;
        source.destination_length = expected.destination_length;
        source.destination_rows = expected.destination_rows;
        source.destination_columns = expected.destination_columns;
        source.destination_groups = expected.destination_groups;
        source.destination_encoding = expected.destination_encoding;
        source.destination_group_shift = expected.destination_group_shift;
        source.destination_row_padding = expected.destination_row_padding;
        source.destination_block_bytes = expected.destination_block_bytes;
        source.destination_alignment = expected.destination_alignment;
    }
    let index_of = |metadata: &ResidentMetadata, name: &str| super::source_index(metadata, name);
    let (plane_roles, norm_roles) = super::expected_roles(DECODER, 0);
    let (mut weights, mut constants) = (0_u64, 0_u64);
    for ordinal in 0..metadata.shape.layers as u32 {
        let mut planes = Vec::with_capacity(plane_roles.len());
        for role in plane_roles {
            let name = super::expected_name_for_role(ordinal, *role, DECODER)?;
            let index = index_of(&metadata, &name)?;
            let source = metadata
                .sources
                .get_mut(index)
                .ok_or_else(|| refusal("source index"))?;
            source.destination_span = WEIGHTS_SPAN_KIND;
            source.destination_offset = weights;
            weights = super::advance_weight_cursor(weights, source.destination_length, DECODER)?;
            planes.push(crate::ResidentPlaneReference {
                field_role: *role,
                source_index: index as u32,
            });
        }
        let mut norms = Vec::with_capacity(norm_roles.len());
        for role in norm_roles {
            let name = super::expected_name_for_role(ordinal, *role, DECODER)?;
            let index = index_of(&metadata, &name)?;
            let source = metadata
                .sources
                .get_mut(index)
                .ok_or_else(|| refusal("source index"))?;
            source.destination_span = 1;
            source.destination_offset = constants;
            norms.push(crate::ResidentNormReference {
                field_role: *role,
                source_index: index as u32,
                destination_offset: constants,
                destination_length: source.destination_length,
            });
            constants = constants
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("constants offset overflow"))?;
        }
        metadata.layers.push(crate::ResidentLayerMetadata {
            layer_ordinal: ordinal,
            layer_kind: super::expected_layer_kind(DECODER, ordinal),
            planes,
            norms,
        });
    }
    let embedding = index_of(&metadata, "token_embd.weight")?;
    let source = metadata
        .sources
        .get_mut(embedding)
        .ok_or_else(|| refusal("source index"))?;
    source.destination_span = WEIGHTS_SPAN_KIND;
    source.destination_offset = weights;
    weights = super::advance_weight_cursor(weights, source.destination_length, DECODER)?;
    metadata.head_source_index = embedding as u32;
    metadata.embedding_source_index = embedding as u32;
    let output_norm = index_of(&metadata, "output_norm.weight")?;
    let source = metadata
        .sources
        .get_mut(output_norm)
        .ok_or_else(|| refusal("source index"))?;
    source.destination_span = 1;
    source.destination_offset = constants;
    constants = constants
        .checked_add(source.destination_length)
        .ok_or_else(|| refusal("constants offset overflow"))?;
    metadata.output_norm_source_index = output_norm as u32;
    let layers = metadata.shape.layers as u32;
    metadata.regions = (0..2)
        .map(|ordinal| crate::ResidentRegionMetadata {
            region_ordinal: ordinal,
            region_kind: ordinal,
            state_role: 1,
            layer_start: 0,
            layer_count: layers,
        })
        .collect();
    Ok((metadata, weights, align_up(constants, METADATA_ALIGNMENT)?))
}

/// **The resident metadata of a Qwen3-ASR file**: `spans` holds every tensor of the file (the
/// decoder's under the dense `qwen3` GGUF names, the tower's under `a.`), each held to the names,
/// dimensions and encodings the shape and the block name; the decoder is laid out as the dense
/// `qwen3` table lays out a converted file and the tower follows it. The result still passes
/// through [`ResidentMetadata::encode`], which checks every rule again.
pub fn asr_resident_metadata(
    audio: AsrMetadata,
    decoder_shape: ModelShape,
    model_snapshot_hash: ContentHash,
    source_artifact_hash: &ContentHash,
    spans: &[AsrSourceSpan],
) -> ExecutionArtifactResult<ResidentMetadata> {
    audio.admit()?;
    admit_asr_decoder(&decoder_shape)?;
    if decoder_shape.hidden != audio.projection as usize {
        return Err(refusal(&format!(
            "the audio block projects to {} and the decoder's width is {}",
            audio.projection, decoder_shape.hidden
        )));
    }
    let names = asr_tower_source_names(&audio);
    let (tower_spans, decoder_spans): (Vec<&AsrSourceSpan>, Vec<&AsrSourceSpan>) = spans
        .iter()
        .partition(|span| span.name.starts_with(ASR_TOWER_PREFIX));
    if tower_spans.len() != names.len() {
        return Err(refusal(
            "the file's tensors are not the set the audio block names",
        ));
    }
    let (mut decoder, weights, constants) = decoder_metadata(
        decoder_shape,
        model_snapshot_hash,
        source_artifact_hash,
        &decoder_spans,
    )?;
    let mut tower = Vec::with_capacity(names.len());
    for name in &names {
        let span = tower_spans
            .iter()
            .find(|span| &span.name == name)
            .ok_or_else(|| {
                refusal(&format!(
                    "the file lacks the tower tensor `{name}` its audio block names"
                ))
            })?;
        let (dimensions, class) = asr_tower_source_dimensions(&audio, name)?;
        if span.dimensions != dimensions || span.encoding != class {
            return Err(refusal(&format!(
                "the tower tensor `{name}` is {:?} in encoding {}, the audio block names {dimensions:?} in encoding {class}",
                span.dimensions, span.encoding
            )));
        }
        let (span_kind, rows, columns, block_bytes, alignment, length) =
            super::vision_destination(&dimensions, class)?;
        if span.length != super::vision_source_length(&dimensions, class)? {
            return Err(refusal("a tower tensor's payload is not its dimensions"));
        }
        tower.push(ResidentMetadataSource {
            name: name.clone(),
            source_artifact_hash: source_artifact_hash.clone(),
            source_byte_offset: span.offset,
            source_byte_length: span.length,
            source_dimensions: dimensions,
            source_encoding: class,
            source_content_hash: span.content_hash.clone(),
            destination_span: span_kind,
            destination_offset: 0,
            destination_length: length,
            destination_rows: u32::try_from(rows).map_err(|_| refusal("rows exceed limit"))?,
            destination_columns: u32::try_from(columns)
                .map_err(|_| refusal("columns exceed limit"))?,
            destination_groups: 0,
            destination_encoding: class,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: block_bytes,
            destination_alignment: alignment,
        });
    }
    place_tower(&mut tower, weights, constants)?;
    decoder.metadata_version = 7;
    decoder.architecture_name = ASR_ARCHITECTURE.to_owned();
    decoder.schedule_class = ASR_SCHEDULE_CLASS;
    decoder.audio = Some(audio);
    decoder.sources.extend(tower);
    Ok(decoder)
}

/// **The weights arena's length and where the metadata section starts** in the constants span.
pub fn asr_layout(metadata: &ResidentMetadata) -> ExecutionArtifactResult<(u64, u64)> {
    let mut weights = 0_u64;
    let mut constants = 0_u64;
    for source in &metadata.sources {
        let end = source
            .destination_offset
            .checked_add(source.destination_length)
            .ok_or_else(|| refusal("destination offset overflow"))?;
        if source.destination_span == WEIGHTS_SPAN_KIND {
            weights = weights.max(align_up(end, WEIGHT_ALIGNMENT)?);
        } else {
            constants = constants.max(end);
        }
    }
    Ok((weights, align_up(constants, METADATA_ALIGNMENT)?))
}
/// **The finalized manifest of Qwen3-ASR metadata**: the two spans, one tensor a source
/// (`leaves` in source order, each the `TREE_CHUNK_BYTES` leaves of the source's resident bytes,
/// the decoder's interleaved and the tower's the file's), the metadata section and the two KV
/// regions of the decoder.
pub fn asr_manifest(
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
    let (weight_length, metadata_offset) = asr_layout(metadata)?;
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
            kind: super::CONSTANTS_SPAN_KIND,
            arena_offset: align_up(weight_length, WEIGHT_ALIGNMENT)?,
            length: metadata_offset
                .checked_add(metadata_length)
                .ok_or_else(|| refusal("constants span overflow"))?,
            alignment: WEIGHT_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
    ];
    let mut tensors = Vec::with_capacity(metadata.sources.len());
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
            provenance: "gguf".to_owned(),
        });
    }
    // the manifest lists tensors by name, and the tower's `a.` names sort before the decoder's
    tensors.sort_by(|left, right| {
        (left.name.as_str(), left.role).cmp(&(right.name.as_str(), right.role))
    });
    let metadata_hash = ContentHash::new(
        SchemaId::new("tentaforge-model-section", 1)
            .map_err(|_| refusal("metadata section schema is invalid"))?,
        Sha256::digest(metadata_bytes).into(),
    );
    let state_role = metadata
        .regions
        .first()
        .map_or(1, |region| region.state_role);
    crate::ExecutionManifest {
        profile: profile.descriptor(),
        model_snapshot_hash: metadata.model_snapshot_hash.clone(),
        binding_schema_id: binding.id.clone(),
        binding_schema_version: binding.version,
        binding_schema_hash: binding.hash.clone(),
        schedule_class: ASR_SCHEDULE_CLASS,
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
        regions: (0..2)
            .map(|ordinal| {
                Ok(RegionDescriptor {
                    ordinal,
                    kind: ordinal,
                    section_start: 0,
                    section_count: 1,
                    state_role,
                    hash: derived("tentaforge-execution-region", 2)?,
                })
            })
            .collect::<ExecutionArtifactResult<Vec<_>>>()?,
    }
    .with_derived_hashes()
}
