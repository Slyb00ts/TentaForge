// =============================================================================
// File: post_norm.rs
// Description: The post-norm cross-encoder's resident profile metadata (ADR-0043 amendment of 2026-12-01): the post-norm block of metadata version 9, the closed source table of a converted RoBERTa file, the structural validation that holds a manifest to it, and the builders of its metadata and manifest.
// Example: let metadata = post_norm_resident_metadata(block, snapshot, &identity, &spans)?;
// =============================================================================

//! **What this module is.** `post-norm-encoder` (profile kind 15, schedule class 1): every tensor of the converted
//! GGUF under its own name, every one `F32` as the release stores it. A matrix (two dimensions) lies row-major in the
//! weights span on a 256-byte boundary; a vector lies in the constants span. The post-norm block carries what the
//! tensors cannot say alone: the heads, the LayerNorm epsilon and the window. The encoder has no layer records and no
//! regions: its tensors are found by name, and a seat holds no state between calls (one encode word answers a whole
//! sequence). Every rule here is the amendment's.

use super::{
    CONSTANTS_SPAN_KIND, ConstructorLayout, MAX_SOURCES, ResidentMetadata, ResidentMetadataContext,
    ResidentMetadataSource, WEIGHTS_SPAN_KIND, align_up, is_zero,
};
use crate::{ExecutionArtifactResult, Reader, ResidentFormatRecipe, Writer, refusal};
use tenta_core_types::{ContentHash, ModelShape, SchemaId};

/// The domain of metadata version 9, which only this profile carries.
pub const POST_NORM_METADATA_DOMAIN: &[u8; 27] = b"tentaforge-model-metadata/9";
/// The architecture name a post-norm manifest declares (the converted file's `general.architecture`).
pub const POST_NORM_ARCHITECTURE: &str = "roberta";
/// The post-norm encoder runs on the encoders' schedule class, the dense one (kind 15's).
pub const POST_NORM_SCHEDULE_CLASS: u32 = 1;
/// Every tensor's encoding: `F32`, fixed code 0, as source and as destination.
pub const POST_NORM_ENCODING: u32 = 0;
/// **The most rows one pass of the post-norm encoder holds beside a window shorter than it** (ADR-0043 amendment of
/// 2026-12-01): a whole `/v1/rerank` request of sixteen pairs of up to 1,024 tokens in one pass. A function of the window
/// alone, never of the batch.
pub const POST_NORM_PASS_ROWS: usize = 16_384;
/// **The sequences of a window's length one pass of the post-norm encoder holds**, up to [`POST_NORM_PASS_ROWS`] rows
/// (ADR-0043 amendment of 2026-12-01). A function of the window alone, never of the batch.
pub const POST_NORM_PASS_SEQUENCES: usize = 16;

/// **The rows one pass of the post-norm encoder holds at a window of `window` tokens** (ADR-0043 amendment of
/// 2026-12-01): [`POST_NORM_PASS_SEQUENCES`] sequences of the window, at most [`POST_NORM_PASS_ROWS`], never fewer than
/// the window: 8,192 at a window of 512, 16,384 at 1,024 and at 8,192, 40,960 at 40,960. A function of the window alone,
/// never of the batch; every backend's engine cut and working-set word read it.
#[must_use]
pub const fn post_norm_pass_rows(window: usize) -> usize {
    let sequences = window.saturating_mul(POST_NORM_PASS_SEQUENCES);
    let pass = if sequences < POST_NORM_PASS_ROWS {
        sequences
    } else {
        POST_NORM_PASS_ROWS
    };
    if window > pass { window } else { pass }
}
/// The weights span's planes start on this boundary.
const WEIGHT_ALIGNMENT: u64 = 256;
/// The constants cursor's metadata alignment.
const METADATA_ALIGNMENT: u64 = 8;
/// The widest width the block admits.
const MAX_WIDTH: u32 = 1 << 16;
/// The most layers the block admits.
const MAX_LAYERS: u32 = 256;
/// The longest window the block admits.
const MAX_POSITIONS: u32 = 1 << 16;
/// The largest vocabulary the block admits.
const MAX_VOCABULARY: u32 = 1 << 20;
/// The words of the block.
const BLOCK_WORDS: usize = 8;

/// **The post-norm block of metadata version 9**: a RoBERTa encoder's geometry and its classifier's width.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostNormMetadata {
    /// `roberta.embedding_length` (1024).
    pub hidden: u32,
    /// `roberta.attention.head_count` (16).
    pub heads: u32,
    /// `roberta.feed_forward_length` (4096).
    pub feed_forward: u32,
    /// `roberta.block_count` (24).
    pub layers: u32,
    /// `roberta.context_length` (8192): the rows of the position table, which starts at the release's row 2.
    pub positions: u32,
    /// The rows of the word table (128,064).
    pub vocabulary: u32,
    /// `roberta.attention.layer_norm_epsilon` as `f32` bits.
    pub epsilon_bits: u32,
    /// The classifier's outputs (1: one logit).
    pub classes: u32,
}

impl PostNormMetadata {
    /// Admits a geometry the profile describes: every count positive and bounded, the heads dividing the width, and
    /// the epsilon finite and positive.
    pub fn admit(&self) -> ExecutionArtifactResult<()> {
        let widths = [self.hidden, self.feed_forward];
        if widths.contains(&0)
            || widths.iter().any(|width| *width > MAX_WIDTH)
            || self.heads == 0
            || !self.hidden.is_multiple_of(self.heads)
            || self.layers == 0
            || self.layers > MAX_LAYERS
            || self.positions == 0
            || self.positions > MAX_POSITIONS
            || self.vocabulary == 0
            || self.vocabulary > MAX_VOCABULARY
            || self.classes == 0
            || self.classes > self.hidden
        {
            return Err(refusal("the post-norm block is not a RoBERTa geometry"));
        }
        let epsilon = f32::from_bits(self.epsilon_bits);
        if !(epsilon.is_finite() && epsilon > 0.0) {
            return Err(refusal(
                "the post-norm block's epsilon is not finite and positive",
            ));
        }
        Ok(())
    }

    /// **The model shape the block determines**: the encoder's layers, widths and heads, no rotary, the window as the
    /// context and the word table's rows as the vocabulary.
    pub fn model_shape(&self) -> ExecutionArtifactResult<ModelShape> {
        self.admit()?;
        let hidden = self.hidden as usize;
        let heads = self.heads as usize;
        Ok(ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: self.layers as usize,
            hidden,
            feed_forward: self.feed_forward as usize,
            query_heads: heads,
            kv_heads: heads,
            head_dim: hidden / heads,
            kv_elements: hidden,
            rotary_dim: 0,
            rope_base: 0.0,
            epsilon: f32::from_bits(self.epsilon_bits),
            context: self.positions as usize,
            vocabulary: self.vocabulary as usize,
            recurrence: None,
        })
    }

    fn words(&self) -> [u32; BLOCK_WORDS] {
        [
            self.hidden,
            self.heads,
            self.feed_forward,
            self.layers,
            self.positions,
            self.vocabulary,
            self.epsilon_bits,
            self.classes,
        ]
    }

    /// The block's words as little-endian bytes, in wire order (a snapshot hash covers them).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.words()
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect()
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
            hidden,
            heads,
            feed_forward,
            layers,
            positions,
            vocabulary,
            epsilon_bits,
            classes,
        ] = words;
        Ok(Self {
            hidden,
            heads,
            feed_forward,
            layers,
            positions,
            vocabulary,
            epsilon_bits,
            classes,
        })
    }

    /// The block's encoded length: eight words.
    pub(super) const fn encoded_len() -> usize {
        BLOCK_WORDS * 4
    }
}

/// The suffixes of one layer's sixteen tensors.
const LAYER_SUFFIXES: [&str; 16] = [
    "attn_k.bias",
    "attn_k.weight",
    "attn_output.bias",
    "attn_output.weight",
    "attn_output_norm.bias",
    "attn_output_norm.weight",
    "attn_q.bias",
    "attn_q.weight",
    "attn_v.bias",
    "attn_v.weight",
    "ffn_down.bias",
    "ffn_down.weight",
    "ffn_up.bias",
    "ffn_up.weight",
    "layer_output_norm.bias",
    "layer_output_norm.weight",
];

/// The tensors outside the layers.
const MODEL_TENSORS: [&str; 8] = [
    "cls.dense.bias",
    "cls.dense.weight",
    "cls.output.bias",
    "cls.output.weight",
    "position_embd.weight",
    "token_embd.weight",
    "token_embd_norm.bias",
    "token_embd_norm.weight",
];

/// **Every source name the block determines**, in byte order (the order the metadata holds them).
#[must_use]
pub fn post_norm_source_names(block: &PostNormMetadata) -> Vec<String> {
    let mut names = Vec::with_capacity(block.layers as usize * LAYER_SUFFIXES.len() + 8);
    for layer in 0..block.layers {
        for suffix in LAYER_SUFFIXES {
            names.push(format!("blk.{layer}.{suffix}"));
        }
    }
    names.extend(MODEL_TENSORS.iter().map(|name| (*name).to_owned()));
    names.sort_unstable();
    names
}

/// **A source's dimensions** (GGUF order, innermost first), as the block determines them: a matrix
/// `[inputs, outputs]`, a table `[width, rows]`, a vector `[count]`. Every source is `F32`.
pub fn post_norm_source_dimensions(
    block: &PostNormMetadata,
    name: &str,
) -> ExecutionArtifactResult<Vec<u64>> {
    let (h, f) = (u64::from(block.hidden), u64::from(block.feed_forward));
    Ok(match name {
        "token_embd.weight" => vec![h, u64::from(block.vocabulary)],
        "position_embd.weight" => vec![h, u64::from(block.positions)],
        "cls.dense.weight" => vec![h, h],
        "cls.output.weight" => vec![h, u64::from(block.classes)],
        "cls.output.bias" => vec![u64::from(block.classes)],
        "cls.dense.bias" | "token_embd_norm.bias" | "token_embd_norm.weight" => vec![h],
        _ => {
            let suffix = name
                .strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'))
                .filter(|(text, _)| {
                    text.parse::<u32>()
                        .is_ok_and(|layer| layer < block.layers && layer.to_string() == *text)
                })
                .map(|(_, suffix)| suffix)
                .ok_or_else(|| refusal("a post-norm source name is not canonical"))?;
            match suffix {
                "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight" => {
                    vec![h, h]
                }
                "ffn_up.weight" => vec![h, f],
                "ffn_up.bias" => vec![f],
                "ffn_down.weight" => vec![f, h],
                "attn_q.bias"
                | "attn_k.bias"
                | "attn_v.bias"
                | "attn_output.bias"
                | "attn_output_norm.bias"
                | "attn_output_norm.weight"
                | "ffn_down.bias"
                | "layer_output_norm.bias"
                | "layer_output_norm.weight" => vec![h],
                _ => return Err(refusal("a post-norm source name is not canonical")),
            }
        }
    })
}

/// **Where a source lands**: `(span, rows, columns, alignment, length)`. A matrix (two dimensions) is its last
/// dimension's rows of its first, in the weights span on a 256-byte boundary; a vector is a constant of `count` rows of
/// one. Four bytes a value either way.
pub fn post_norm_destination(
    dimensions: &[u64],
) -> ExecutionArtifactResult<(u32, u64, u64, u64, u64)> {
    let product = dimensions
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
        .filter(|product| *product > 0)
        .ok_or_else(|| refusal("a post-norm tensor has no elements or overflows"))?;
    let length = product
        .checked_mul(4)
        .ok_or_else(|| refusal("a post-norm tensor's length overflows"))?;
    match dimensions {
        [count] => Ok((CONSTANTS_SPAN_KIND, *count, 1, 4, length)),
        [columns, rows] => Ok((WEIGHTS_SPAN_KIND, *rows, *columns, WEIGHT_ALIGNMENT, length)),
        _ => Err(refusal(
            "a post-norm tensor is neither a vector nor a matrix",
        )),
    }
}

/// **The constructor layout of `sources` in name order**: every plane at the weights cursor, each rounded up to 256
/// bytes after, every constant at the constants cursor, back to back. Answers the expected destination offset of each
/// source and the layout.
fn constructor_offsets(
    sources: &[ResidentMetadataSource],
) -> ExecutionArtifactResult<(Vec<u64>, ConstructorLayout)> {
    let mut offsets = Vec::with_capacity(sources.len());
    let (mut weights, mut constants) = (0_u64, 0_u64);
    for source in sources {
        if source.destination_span == WEIGHTS_SPAN_KIND {
            offsets.push(weights);
            weights = align_up(
                weights
                    .checked_add(source.destination_length)
                    .ok_or_else(|| refusal("weight cursor overflow"))?,
                WEIGHT_ALIGNMENT,
            )?;
        } else {
            offsets.push(constants);
            constants = constants
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("constants offset overflow"))?;
        }
    }
    Ok((
        offsets,
        ConstructorLayout {
            weight_length: weights,
            metadata_offset: align_up(constants, METADATA_ALIGNMENT)?,
        },
    ))
}

/// **Holds a post-norm metadata section to the amendment** and answers the constructor layout.
pub(super) fn validate_structure(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<ConstructorLayout> {
    let block = metadata
        .post_norm
        .as_ref()
        .ok_or_else(|| refusal("a post-norm manifest carries the post-norm block"))?;
    if metadata.metadata_version != 9
        || metadata.speech.is_some()
        || metadata.voice.is_some()
        || metadata.vision.is_some()
        || metadata.audio.is_some()
        || metadata.moe.is_some()
        || metadata.routed_stream.is_some()
        || !metadata.attention_kinds.is_empty()
        || metadata.embedding_scale_bits != 1.0_f32.to_bits()
        || metadata.per_layer_input != 0
        || metadata.architecture_name != POST_NORM_ARCHITECTURE
        || metadata.schedule_class != POST_NORM_SCHEDULE_CLASS
        || metadata.shape != block.model_shape()?
        || formats.len() != 1
        || formats.iter().any(|format| {
            format.source_encoding != POST_NORM_ENCODING
                || format.destination_encoding != POST_NORM_ENCODING
        })
        || !metadata.layers.is_empty()
        || !metadata.regions.is_empty()
        || metadata.head_source_index != 0
        || metadata.output_norm_source_index != 0
        || metadata.embedding_source_index != 0
    {
        return Err(refusal("the post-norm metadata header is not canonical"));
    }
    if metadata.model_snapshot_hash != *context.expected_model_snapshot
        || context.manifest.is_some_and(|manifest| {
            manifest.profile != context.profile.descriptor()
                || metadata.schedule_class != manifest.schedule_class
        })
    {
        return Err(refusal("resident metadata identity is inconsistent"));
    }
    let names = post_norm_source_names(block);
    if metadata.sources.len() != names.len() || metadata.sources.len() > MAX_SOURCES {
        return Err(refusal(
            "the post-norm source count does not match its shape",
        ));
    }
    let (offsets, layout) = constructor_offsets(&metadata.sources)?;
    let mut ranges = Vec::with_capacity(names.len());
    for ((source, name), offset) in metadata.sources.iter().zip(&names).zip(offsets) {
        if &source.name != name {
            return Err(refusal("the post-norm source name set is not canonical"));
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
        let dimensions = post_norm_source_dimensions(block, name)?;
        let (span, rows, columns, alignment, length) = post_norm_destination(&dimensions)?;
        if source.source_dimensions != dimensions
            || source.source_encoding != POST_NORM_ENCODING
            || source.destination_encoding != POST_NORM_ENCODING
            || source.destination_span != span
            || u64::from(source.destination_rows) != rows
            || u64::from(source.destination_columns) != columns
            || source.destination_groups != 0
            || source.destination_group_shift != 0
            || source.destination_row_padding != 0
            || source.destination_block_bytes != 4
            || source.destination_alignment != alignment
            || source.destination_length != length
            || source.source_byte_length != length
            || source.destination_offset != offset
        {
            return Err(refusal(
                "the post-norm source encoding or layout is invalid",
            ));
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
    Ok(layout)
}

/// **One tensor as the file holds it**: its name, where its payload is, its dimensions (GGUF order), and the
/// `tentaforge-model-source`/1 hash of its payload bytes. Every one is `F32`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostNormSourceSpan {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub dimensions: Vec<u64>,
    pub content_hash: ContentHash,
}

/// **The resident metadata of a post-norm file**: every source of `spans` held to the block's names and dimensions,
/// then placed in name order. The result still passes through [`ResidentMetadata::encode`], which checks every rule
/// again.
pub fn post_norm_resident_metadata(
    block: PostNormMetadata,
    model_snapshot_hash: ContentHash,
    source_artifact_hash: &ContentHash,
    spans: &[PostNormSourceSpan],
) -> ExecutionArtifactResult<ResidentMetadata> {
    block.admit()?;
    let names = post_norm_source_names(&block);
    if spans.len() != names.len() {
        return Err(refusal(
            "the file's tensors are not the set the post-norm block names",
        ));
    }
    let mut sources = Vec::with_capacity(names.len());
    for name in &names {
        let span = spans
            .iter()
            .find(|span| &span.name == name)
            .ok_or_else(|| refusal("the file lacks a tensor the post-norm block names"))?;
        let dimensions = post_norm_source_dimensions(&block, name)?;
        if span.dimensions != dimensions {
            return Err(refusal("a post-norm tensor is not the block's dimensions"));
        }
        let (span_kind, rows, columns, alignment, length) = post_norm_destination(&dimensions)?;
        if span.length != length {
            return Err(refusal(
                "a post-norm tensor's payload is not its dimensions",
            ));
        }
        sources.push(ResidentMetadataSource {
            name: name.clone(),
            source_artifact_hash: source_artifact_hash.clone(),
            source_byte_offset: span.offset,
            source_byte_length: span.length,
            source_dimensions: dimensions,
            source_encoding: POST_NORM_ENCODING,
            source_content_hash: span.content_hash.clone(),
            destination_span: span_kind,
            destination_offset: 0,
            destination_length: length,
            destination_rows: u32::try_from(rows).map_err(|_| refusal("rows exceed limit"))?,
            destination_columns: u32::try_from(columns)
                .map_err(|_| refusal("columns exceed limit"))?,
            destination_groups: 0,
            destination_encoding: POST_NORM_ENCODING,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: 4,
            destination_alignment: alignment,
        });
    }
    let (offsets, _) = constructor_offsets(&sources)?;
    for (source, offset) in sources.iter_mut().zip(offsets) {
        source.destination_offset = offset;
    }
    Ok(ResidentMetadata {
        metadata_version: 9,
        model_snapshot_hash,
        architecture_name: POST_NORM_ARCHITECTURE.to_owned(),
        shape: block.model_shape()?,
        attention_kinds: Vec::new(),
        embedding_scale_bits: 1.0_f32.to_bits(),
        per_layer_input: 0,
        speech: None,
        voice: None,
        vision: None,
        audio: None,
        routed_stream: None,
        moe: None,
        post_norm: Some(block),
        gemma4: None,
        vox: None,
        nemochonk: None,
        muse_glimmer: None,
        sources,
        layers: Vec::new(),
        head_source_index: 0,
        output_norm_source_index: 0,
        embedding_source_index: 0,
        schedule_class: POST_NORM_SCHEDULE_CLASS,
        regions: Vec::new(),
    })
}

/// **The weights arena's length and where the metadata section starts** in the constants span, for metadata
/// [`post_norm_resident_metadata`] laid out.
pub fn post_norm_layout(metadata: &ResidentMetadata) -> ExecutionArtifactResult<(u64, u64)> {
    let (_, layout) = constructor_offsets(&metadata.sources)?;
    Ok((layout.weight_length, layout.metadata_offset))
}

/// **The finalized manifest of post-norm metadata**: the two spans, one tensor a source (`leaves` in source order,
/// each the `TREE_CHUNK_BYTES` leaves of the source's bytes, which are its destination's: the profile copies them), the
/// metadata section, and no region.
pub fn post_norm_manifest(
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
    let (weight_length, metadata_offset) = post_norm_layout(metadata)?;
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
    let mut tensors = Vec::with_capacity(metadata.sources.len());
    for (source, chunks) in metadata.sources.iter().zip(leaves) {
        tensors.push(ManifestTensorDescriptor {
            // the manifest's role is the generic rule's (an `F32` source is role 1), every tensor here
            role: u32::from(source.source_encoding == POST_NORM_ENCODING),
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
    crate::ExecutionManifest {
        profile: profile.descriptor(),
        model_snapshot_hash: metadata.model_snapshot_hash.clone(),
        binding_schema_id: binding.id.clone(),
        binding_schema_version: binding.version,
        binding_schema_hash: binding.hash.clone(),
        schedule_class: POST_NORM_SCHEDULE_CLASS,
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
#[path = "post_norm_tests.rs"]
mod tests;
