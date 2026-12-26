// =============================================================================
// File: vision.rs
// Description: The Qwen3-VL vision tower's resident profile metadata (ADR-0016 amendment of 2026-11-01, ADR-0065): the vision block of metadata version 5, the closed source table of a `qwen3vl_merger` mmproj, the structural validation that holds a manifest to it, and the builders of its metadata and manifest.
// Example: let metadata = vision_resident_metadata(vision, snapshot, &identity, &spans)?;
// =============================================================================

//! **What this module is.** `qwen3vl-vision-tower` (profile kind 10, schedule class 2, the schedule
//! of the Whisper encoder, ADR-0065 §1): every tensor of the mmproj GGUF under its own name, the
//! `BF16` matrices row-major in the weights span exactly as stored (code 1), the `F32` tensors in the
//! constants span, and a vision block that carries the geometry the tensors cannot say alone: the
//! heads, the patch, the spatial merge, the LayerNorm epsilon, the rotary base, the image mean and
//! standard deviation and the row bounds of one image. A tower has no layer records and no regions:
//! its tensors are found by name, and the image rows a seat holds are group 32's seat state, sized
//! by this block (`max_rows` rows of `projection` values). Every rule here is the amendment's.

use super::{
    CONSTANTS_SPAN_KIND, ConstructorLayout, MAX_SOURCES, ResidentMetadata, ResidentMetadataContext,
    ResidentMetadataSource, WEIGHTS_SPAN_KIND, align_up, is_zero,
};
use crate::{ExecutionArtifactResult, Reader, ResidentFormatRecipe, Writer, refusal};
use tenta_core_types::{ContentHash, ModelShape, SchemaId};

/// The domain of metadata version 5, which only this profile carries.
pub const VISION_METADATA_DOMAIN: &[u8; 27] = b"tentaforge-model-metadata/5";
/// The architecture name a vision tower manifest declares (the mmproj's `clip.projector_type`).
pub const VISION_ARCHITECTURE: &str = "qwen3vl-merger";
/// The vision tower runs on the Whisper encoder's schedule class (ADR-0065 §1).
pub const VISION_SCHEDULE_CLASS: u32 = super::ENCODER_DECODER_SCHEDULE_CLASS;
/// The encoding of a constant: `F32`, fixed code 0.
const CONSTANT_ENCODING: u32 = 0;
/// The encoding of a matrix: `BF16` row-major as stored, fixed code 1.
pub const VISION_PLANE_ENCODING: u32 = 1;
/// A matrix of profile version 2 kept as `F16` row-major as stored, fixed code 2 (also the
/// destination of a widened `Q8_0` matrix).
pub const VISION_HALF_ENCODING: u32 = 2;
/// The source encoding of a matrix the file stores as raw `Q8_0` (ggml's blocks of 32: an `F16`
/// scale, then 32 `i8`), fixed code 9, which profile version 2 widens to `F16` (code 2).
pub const VISION_Q8_ENCODING: u32 = 9;
/// Values in one `Q8_0` block, and its bytes.
pub const VISION_Q8_BLOCK_VALUES: u64 = 32;
pub const VISION_Q8_BLOCK_BYTES: u64 = 34;

/// Whether `encoding` is how a file stores a matrix (one of the three the profile's versions read).
const fn is_plane_encoding(encoding: u32) -> bool {
    matches!(
        encoding,
        VISION_PLANE_ENCODING | VISION_HALF_ENCODING | VISION_Q8_ENCODING
    )
}

/// **The destination encoding of a source encoding**: a stored `BF16`, `F16` or `F32` matrix is kept
/// as it is; raw `Q8_0` is widened to `F16`.
#[must_use]
pub const fn vision_destination_encoding(source_encoding: u32) -> u32 {
    if source_encoding == VISION_Q8_ENCODING {
        VISION_HALF_ENCODING
    } else {
        source_encoding
    }
}

/// **Whether every block of a raw `Q8_0` payload has a finite `F16` scale.** An infinite scale times any non-zero code is infinite and times a zero
/// code is `NaN`, so a block with one makes 32 values that are not weights; the host refuses the file by name instead of widening it.
#[must_use]
pub fn vision_q8_scales_are_finite(payload: &[u8]) -> bool {
    payload
        .as_chunks::<34>()
        .0
        .iter()
        .all(|block| (u16::from_le_bytes([block[0], block[1]]) >> 10) & 0x1f != 0x1f)
}

/// **A raw `Q8_0` matrix widened to `F16` row-major**, little-endian bytes: each value is
/// `f16(f32(scale) * f32(code))` rounded to nearest even. The product is exact in `f32` (an 11-bit
/// significand times an 8-bit one), so the only rounding is the final one; the result is what a
/// backend that widens `Q8_0` itself and rounds to half precision would hold. A trailing partial
/// block is ignored (the caller has checked the length).
#[must_use]
pub fn vision_widen_q8_to_f16(payload: &[u8]) -> Vec<u8> {
    let mut widened = Vec::with_capacity(payload.len() / 34 * 64);
    for block in payload.as_chunks::<34>().0 {
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for code in &block[2..] {
            let value = scale * f32::from(*code as i8);
            widened.extend_from_slice(&f32_to_f16(value).to_le_bytes());
        }
    }
    widened
}

/// `f16` bits widened to `f32` (exact).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);
    let value = match (exponent, mantissa) {
        (0, 0) => sign,
        (0, m) => {
            // a subnormal: normalise
            let shift = m.leading_zeros() - 21;
            let m = (m << shift) & 0x03ff;
            sign | ((113 - shift) << 23) | (m << 13)
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(value)
}

/// `f32` rounded to `f16` bits, round to nearest even; overflow is infinity, `NaN` stays `NaN`.
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        // a normal half: drop 13 bits with nearest-even rounding (a carry may bump the exponent)
        let half_exponent = (unbiased + 15) as u32;
        let mut half = (half_exponent << 10) | (mantissa >> 13);
        let rest = mantissa & 0x1fff;
        if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) {
            half += 1;
        }
        return sign | half as u16;
    }
    if unbiased < -25 {
        return sign;
    }
    // a subnormal half: the significand (with its implicit bit) shifted right, nearest even
    let significand = mantissa | 0x0080_0000;
    let shift = (-unbiased - 14 + 13) as u32;
    let mut half = significand >> shift;
    let rest = significand & ((1 << shift) - 1);
    let middle = 1 << (shift - 1);
    if rest > middle || (rest == middle && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

/// **The bytes a source occupies in the file**, from its dimensions and storage: a stored matrix of
/// `BF16` or `F16` is two bytes a value, `F32` four, and raw `Q8_0` is whole blocks of 32 values (its
/// rows must be a multiple of 32: ggml keeps another tensor in another type).
pub fn vision_source_length(
    dimensions: &[u64],
    source_encoding: u32,
) -> ExecutionArtifactResult<u64> {
    let product = dimensions
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
        .filter(|product| *product > 0)
        .ok_or_else(|| refusal("a vision tensor has no elements or overflows"))?;
    if source_encoding != VISION_Q8_ENCODING {
        return vision_destination(dimensions, vision_destination_encoding(source_encoding))
            .map(|destination| destination.5);
    }
    let row = match dimensions.split_first() {
        Some((row, rest)) if !rest.is_empty() => *row,
        _ => return Err(refusal("a Q8_0 vision tensor is not a matrix")),
    };
    if row % VISION_Q8_BLOCK_VALUES != 0 {
        return Err(refusal("a Q8_0 vision row is not a whole number of blocks"));
    }
    (product / VISION_Q8_BLOCK_VALUES)
        .checked_mul(VISION_Q8_BLOCK_BYTES)
        .ok_or_else(|| refusal("a plane's length overflows"))
}
/// The weights span's planes start on this boundary.
const WEIGHT_ALIGNMENT: u64 = 256;
/// The constants cursor's metadata alignment.
const METADATA_ALIGNMENT: u64 = 8;
/// The widest width the block admits.
const MAX_WIDTH: u32 = 1 << 16;
/// The most blocks the block admits.
const MAX_BLOCKS: u32 = 256;
/// The most values one patch vector holds (ABI 37's image window bound).
const MAX_PATCH_VALUES: u32 = 1_024;
/// The most rows one image leaves (ABI 37's region bound for image windows).
const MAX_ROWS: u32 = 4_096;
/// The most patches one image holds (ABI 37's image window bound).
const MAX_PATCHES: u64 = 16_384;
/// The words of the block.
const BLOCK_WORDS: usize = 19;

/// **The vision block of metadata version 5**: a `qwen3vl_merger` tower's geometry and the image
/// preprocessing constants the host must use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionMetadata {
    /// `clip.vision.embedding_length` (1152).
    pub hidden: u32,
    /// `clip.vision.attention.head_count` (16).
    pub heads: u32,
    /// `clip.vision.feed_forward_length` (4304).
    pub feed_forward: u32,
    /// `clip.vision.block_count` (27).
    pub blocks: u32,
    /// Colour channels of a patch (3).
    pub channels: u32,
    /// `clip.vision.patch_size` (16): a patch vector holds `channels · patch · patch` values.
    pub patch_size: u32,
    /// The side of the learned position table (48: `v.position_embd.weight` has `48 · 48` rows).
    pub position_side: u32,
    /// `clip.vision.spatial_merge_size` (2): one image row is a `merge × merge` group of patches.
    pub spatial_merge: u32,
    /// `clip.vision.projection_dim` (5120): the width of one image row, the text model's hidden.
    pub projection: u32,
    /// The fewest rows one image is resized to (8).
    pub min_rows: u32,
    /// The most rows one image leaves (4096): a seat's region holds this many rows.
    pub max_rows: u32,
    /// `clip.vision.attention.layer_norm_epsilon` as `f32` bits.
    pub epsilon_bits: u32,
    /// The vision rotary's frequency base as `f32` bits (10,000).
    pub rope_theta_bits: u32,
    /// `clip.vision.image_mean` as `f32` bits, one a channel.
    pub image_mean_bits: [u32; 3],
    /// `clip.vision.image_std` as `f32` bits, one a channel.
    pub image_std_bits: [u32; 3],
}

impl VisionMetadata {
    /// Values in one patch vector: `channels · patch · patch` (768).
    #[must_use]
    pub const fn patch_values(&self) -> u32 {
        self.channels * self.patch_size * self.patch_size
    }

    /// The width of one merge group's row before `mm.0`: `merge² · hidden` (4608).
    #[must_use]
    pub const fn merged_width(&self) -> u32 {
        self.spatial_merge * self.spatial_merge * self.hidden
    }

    /// The most patches one image holds: `max_rows · merge²` (16,384).
    #[must_use]
    pub const fn max_patches(&self) -> u64 {
        self.max_rows as u64 * (self.spatial_merge as u64 * self.spatial_merge as u64)
    }

    /// Admits a geometry the profile describes: every count positive and bounded, the heads
    /// dividing the hidden width, three channels, a patch vector and an image inside ABI 37's image
    /// window, the row bounds ordered, and every float finite (the epsilon, the rotary base and
    /// every standard deviation positive).
    pub fn admit(&self) -> ExecutionArtifactResult<()> {
        let widths = [
            self.hidden,
            self.feed_forward,
            self.projection,
            self.patch_size,
            self.position_side,
        ];
        if widths.contains(&0)
            || widths.iter().any(|width| *width > MAX_WIDTH)
            || self.heads == 0
            || !self.hidden.is_multiple_of(self.heads)
            || self.blocks == 0
            || self.blocks > MAX_BLOCKS
            || self.channels != 3
            || self.patch_size > 32
            || self.patch_values() > MAX_PATCH_VALUES
            || self.position_side < 2
            || self.spatial_merge == 0
            || self.spatial_merge > 4
            || u64::from(self.merged_width()) > u64::from(MAX_WIDTH)
            || self.min_rows == 0
            || self.min_rows > self.max_rows
            || self.max_rows > MAX_ROWS
            || self.max_patches() > MAX_PATCHES
        {
            return Err(refusal("the vision block is not a qwen3vl_merger geometry"));
        }
        let positive = |bits: u32| {
            let value = f32::from_bits(bits);
            value.is_finite() && value > 0.0
        };
        if !positive(self.epsilon_bits)
            || !positive(self.rope_theta_bits)
            || self
                .image_mean_bits
                .iter()
                .any(|bits| !f32::from_bits(*bits).is_finite())
            || !self.image_std_bits.iter().all(|bits| positive(*bits))
        {
            return Err(refusal(
                "a vision block constant is not finite and positive",
            ));
        }
        Ok(())
    }

    /// **The model shape the block determines**: the tower's blocks, widths and heads, no rotary
    /// in the shape (the vision rotary is the block's), the most patches of one image as the
    /// context and the row width as the vocabulary. The shape admission every load passes states
    /// positive counts; this is the tower's, and it has no vocabulary head.
    pub fn model_shape(&self) -> ExecutionArtifactResult<ModelShape> {
        self.admit()?;
        let hidden = self.hidden as usize;
        let heads = self.heads as usize;
        Ok(ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: self.blocks as usize,
            hidden,
            feed_forward: self.feed_forward as usize,
            query_heads: heads,
            kv_heads: heads,
            head_dim: hidden / heads,
            kv_elements: hidden,
            rotary_dim: 0,
            rope_base: 0.0,
            epsilon: f32::from_bits(self.epsilon_bits),
            context: usize::try_from(self.max_patches())
                .map_err(|_| refusal("the vision context does not fit"))?,
            vocabulary: self.projection as usize,
            recurrence: None,
        })
    }

    fn words(&self) -> [u32; BLOCK_WORDS] {
        [
            self.hidden,
            self.heads,
            self.feed_forward,
            self.blocks,
            self.channels,
            self.patch_size,
            self.position_side,
            self.spatial_merge,
            self.projection,
            self.min_rows,
            self.max_rows,
            self.epsilon_bits,
            self.rope_theta_bits,
            self.image_mean_bits[0],
            self.image_mean_bits[1],
            self.image_mean_bits[2],
            self.image_std_bits[0],
            self.image_std_bits[1],
            self.image_std_bits[2],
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
            hidden,
            heads,
            feed_forward,
            blocks,
            channels,
            patch_size,
            position_side,
            spatial_merge,
            projection,
            min_rows,
            max_rows,
            epsilon_bits,
            rope_theta_bits,
            mean_0,
            mean_1,
            mean_2,
            std_0,
            std_1,
            std_2,
        ] = words;
        Ok(Self {
            hidden,
            heads,
            feed_forward,
            blocks,
            channels,
            patch_size,
            position_side,
            spatial_merge,
            projection,
            min_rows,
            max_rows,
            epsilon_bits,
            rope_theta_bits,
            image_mean_bits: [mean_0, mean_1, mean_2],
            image_std_bits: [std_0, std_1, std_2],
        })
    }

    /// The block's encoded length: nineteen words.
    pub(super) const fn encoded_len() -> usize {
        BLOCK_WORDS * 4
    }
}

/// **Every source name the block determines**, in byte order (the order the metadata holds them).
pub fn vision_source_names(vision: &VisionMetadata) -> Vec<String> {
    let mut names = Vec::with_capacity(vision.blocks as usize * 12 + 10);
    for block in 0..vision.blocks {
        for suffix in [
            "attn_out.bias",
            "attn_out.weight",
            "attn_qkv.bias",
            "attn_qkv.weight",
            "ffn_down.bias",
            "ffn_down.weight",
            "ffn_up.bias",
            "ffn_up.weight",
            "ln1.bias",
            "ln1.weight",
            "ln2.bias",
            "ln2.weight",
        ] {
            names.push(format!("v.blk.{block}.{suffix}"));
        }
    }
    for name in [
        "mm.0.bias",
        "mm.0.weight",
        "mm.2.bias",
        "mm.2.weight",
        "v.patch_embd.bias",
        "v.patch_embd.weight",
        "v.patch_embd.weight.1",
        "v.position_embd.weight",
        "v.post_ln.bias",
        "v.post_ln.weight",
    ] {
        names.push(name.to_owned());
    }
    names.sort_unstable();
    names
}

/// **A source's dimensions (GGUF order, innermost first) and encoding**, as the block determines
/// them: a matrix `[inputs, outputs]` (`VISION_PLANE_ENCODING` stands for "a matrix": the file's
/// own storage, `BF16`, `F16` or raw `Q8_0`, is chosen per source within the profile's rows),
/// every other tensor `F32`.
pub fn vision_source_dimensions(
    vision: &VisionMetadata,
    name: &str,
) -> ExecutionArtifactResult<(Vec<u64>, u32)> {
    let (h, f, p) = (
        u64::from(vision.hidden),
        u64::from(vision.feed_forward),
        u64::from(vision.patch_size),
    );
    let (m, out) = (
        u64::from(vision.merged_width()),
        u64::from(vision.projection),
    );
    let side = u64::from(vision.position_side);
    let plane = |inputs: u64, outputs: u64| (vec![inputs, outputs], VISION_PLANE_ENCODING);
    let vector = |count: u64| (vec![count], CONSTANT_ENCODING);
    Ok(match name {
        "mm.0.weight" => plane(m, m),
        "mm.0.bias" => vector(m),
        "mm.2.weight" => plane(m, out),
        "mm.2.bias" => vector(out),
        "v.patch_embd.weight" | "v.patch_embd.weight.1" => {
            (vec![p, p, u64::from(vision.channels), h], CONSTANT_ENCODING)
        }
        "v.patch_embd.bias" | "v.post_ln.bias" | "v.post_ln.weight" => vector(h),
        "v.position_embd.weight" => (vec![h, side * side], CONSTANT_ENCODING),
        _ => {
            let suffix = name
                .strip_prefix("v.blk.")
                .and_then(|rest| rest.split_once('.'))
                .filter(|(text, _)| {
                    text.parse::<u32>()
                        .is_ok_and(|block| block < vision.blocks && block.to_string() == *text)
                })
                .map(|(_, suffix)| suffix)
                .ok_or_else(|| refusal("a vision source name is not canonical"))?;
            match suffix {
                "attn_qkv.weight" => plane(h, 3 * h),
                "attn_qkv.bias" => vector(3 * h),
                "attn_out.weight" => plane(h, h),
                "ffn_up.weight" => plane(h, f),
                "ffn_up.bias" => vector(f),
                "ffn_down.weight" => plane(f, h),
                "attn_out.bias" | "ffn_down.bias" | "ln1.bias" | "ln1.weight" | "ln2.bias"
                | "ln2.weight" => vector(h),
                _ => return Err(refusal("a vision source name is not canonical")),
            }
        }
    })
}

/// **Where a source lands**: `(span, rows, columns, block_bytes, alignment, length)`. A `BF16`
/// matrix is its last dimension's rows of the product of the others, in the weights span on a
/// 256-byte boundary; an `F32` tensor is a constant of `product` rows of one.
pub fn vision_destination(
    dimensions: &[u64],
    encoding: u32,
) -> ExecutionArtifactResult<(u32, u64, u64, u32, u64, u64)> {
    let product = dimensions
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
        .filter(|product| *product > 0)
        .ok_or_else(|| refusal("a vision tensor has no elements or overflows"))?;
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
        VISION_PLANE_ENCODING | VISION_HALF_ENCODING => {
            let (rows, columns) = match dimensions.split_last() {
                Some((rows, rest)) if !rest.is_empty() => (
                    *rows,
                    rest.iter()
                        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
                        .ok_or_else(|| refusal("a vision tensor's columns overflow"))?,
                ),
                _ => return Err(refusal("a BF16 or F16 vision tensor is not a matrix")),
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

        _ => Err(refusal("a vision source encoding is invalid")),
    }
}

/// **The constructor layout of `sources` in name order**: every plane at the weights cursor, each
/// rounded up to 256 bytes after, every constant at the constants cursor, back to back. Answers the
/// expected destination offset of each source and the layout.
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

/// **Holds a vision tower metadata section to the amendment** and answers the constructor layout.
pub(super) fn validate_structure(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<ConstructorLayout> {
    let vision = metadata
        .vision
        .as_ref()
        .ok_or_else(|| refusal("a vision tower manifest carries the vision block"))?;
    if metadata.metadata_version != 5
        || metadata.speech.is_some()
        || metadata.voice.is_some()
        || !metadata.attention_kinds.is_empty()
        || metadata.embedding_scale_bits != 1.0_f32.to_bits()
        || metadata.per_layer_input != 0
        || metadata.architecture_name != VISION_ARCHITECTURE
        || metadata.schedule_class != VISION_SCHEDULE_CLASS
        || metadata.shape != vision.model_shape()?
        // version 1 keeps the one BF16 row; version 2 keeps BF16, F16 and raw Q8_0 (the registry's two bodies, nothing in between)
        || match context.profile.version {
            1 => formats.len() != 1,
            _ => formats.len() != 3,
        }
        || formats.first().is_none_or(|format| {
            format.source_encoding != VISION_PLANE_ENCODING
                || format.destination_encoding != VISION_PLANE_ENCODING
        })
        || formats.iter().any(|format| {
            !is_plane_encoding(format.source_encoding)
                || format.destination_encoding
                    != vision_destination_encoding(format.source_encoding)
        })
        || !metadata.layers.is_empty()
        || !metadata.regions.is_empty()
        || metadata.head_source_index != 0
        || metadata.output_norm_source_index != 0
        || metadata.embedding_source_index != 0
    {
        return Err(refusal("the vision metadata header is not canonical"));
    }
    let names = vision_source_names(vision);
    if metadata.sources.len() != names.len() || metadata.sources.len() > MAX_SOURCES {
        return Err(refusal("the vision source count does not match its shape"));
    }
    let (offsets, layout) = constructor_offsets(&metadata.sources)?;
    let mut ranges = Vec::with_capacity(names.len());
    for ((source, name), offset) in metadata.sources.iter().zip(&names).zip(offsets) {
        if &source.name != name {
            return Err(refusal("the vision source name set is not canonical"));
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
        let (dimensions, class) = vision_source_dimensions(vision, name)?;
        // a matrix is stored as any source of the rows of the profile's version and kept as that row's destination; a constant is F32
        let encoding = if class == VISION_PLANE_ENCODING {
            source.source_encoding
        } else {
            class
        };
        let destination_encoding = vision_destination_encoding(encoding);
        if class == VISION_PLANE_ENCODING
            && !formats.iter().any(|format| {
                format.source_encoding == encoding
                    && format.destination_encoding == destination_encoding
            })
        {
            return Err(refusal("the vision source encoding or layout is invalid"));
        }
        let (span, rows, columns, block_bytes, alignment, length) =
            vision_destination(&dimensions, destination_encoding)?;
        let source_length = vision_source_length(&dimensions, encoding)?;
        if source.source_dimensions != dimensions
            || source.source_encoding != encoding
            || source.destination_encoding != destination_encoding
            || source.destination_span != span
            || u64::from(source.destination_rows) != rows
            || u64::from(source.destination_columns) != columns
            || source.destination_groups != 0
            || source.destination_group_shift != 0
            || source.destination_row_padding != 0
            || source.destination_block_bytes != block_bytes
            || source.destination_alignment != alignment
            || source.destination_length != length
            || source.source_byte_length != source_length
            || source.destination_offset != offset
        {
            return Err(refusal("the vision source encoding or layout is invalid"));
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

/// **One tensor as the file holds it**: its name, where its payload is, its dimensions (GGUF order)
/// and encoding, and the `tentaforge-model-source`/1 hash of its payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionSourceSpan {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub dimensions: Vec<u64>,
    pub encoding: u32,
    pub content_hash: ContentHash,
}

/// **The resident metadata of a vision tower file**: every source of `spans` held to the block's
/// names, dimensions and encodings, then placed in name order. The result still passes through
/// [`ResidentMetadata::encode`], which checks every rule again.
pub fn vision_resident_metadata(
    vision: VisionMetadata,
    model_snapshot_hash: ContentHash,
    source_artifact_hash: &ContentHash,
    spans: &[VisionSourceSpan],
) -> ExecutionArtifactResult<ResidentMetadata> {
    vision.admit()?;
    let names = vision_source_names(&vision);
    if spans.len() != names.len() {
        return Err(refusal(
            "the file's tensors are not the set the vision block names",
        ));
    }
    let mut sources = Vec::with_capacity(names.len());
    for name in &names {
        let span = spans
            .iter()
            .find(|span| &span.name == name)
            .ok_or_else(|| refusal("the file lacks a tensor the vision block names"))?;
        let (dimensions, class) = vision_source_dimensions(&vision, name)?;
        let encoding = span.encoding;
        if span.dimensions != dimensions
            || if class == VISION_PLANE_ENCODING {
                !is_plane_encoding(encoding)
            } else {
                encoding != class
            }
        {
            return Err(refusal(
                "a vision tensor is not the block's dimensions or storage",
            ));
        }
        let destination_encoding = vision_destination_encoding(encoding);
        let (span_kind, rows, columns, block_bytes, alignment, length) =
            vision_destination(&dimensions, destination_encoding)?;
        if span.length != vision_source_length(&dimensions, encoding)? {
            return Err(refusal("a vision tensor's payload is not its dimensions"));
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
            destination_encoding,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: block_bytes,
            destination_alignment: alignment,
        });
    }
    let (offsets, _) = constructor_offsets(&sources)?;
    for (source, offset) in sources.iter_mut().zip(offsets) {
        source.destination_offset = offset;
    }
    Ok(ResidentMetadata {
        metadata_version: 5,
        model_snapshot_hash,
        architecture_name: VISION_ARCHITECTURE.to_owned(),
        shape: vision.model_shape()?,
        attention_kinds: Vec::new(),
        embedding_scale_bits: 1.0_f32.to_bits(),
        per_layer_input: 0,
        speech: None,
        voice: None,
        vision: Some(vision),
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
        schedule_class: VISION_SCHEDULE_CLASS,
        regions: Vec::new(),
    })
}

/// **The weights arena's length and where the metadata section starts** in the constants span, for
/// metadata [`vision_resident_metadata`] laid out.
pub fn vision_layout(metadata: &ResidentMetadata) -> ExecutionArtifactResult<(u64, u64)> {
    let (_, layout) = constructor_offsets(&metadata.sources)?;
    Ok((layout.weight_length, layout.metadata_offset))
}

/// **The finalized manifest of vision tower metadata**: the two spans, one tensor a source
/// (`leaves` in source order, each the `TREE_CHUNK_BYTES` leaves of the source's bytes, which are
/// its destination's: the profile copies them), the metadata section, and no region.
pub fn vision_manifest(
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
    let (weight_length, metadata_offset) = vision_layout(metadata)?;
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
        schedule_class: VISION_SCHEDULE_CLASS,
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
#[path = "vision_tests.rs"]
mod tests;
