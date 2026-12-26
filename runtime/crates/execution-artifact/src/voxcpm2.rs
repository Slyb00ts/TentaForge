// =============================================================================
// File: voxcpm2.rs
// Description: VoxCPM2's resident profile metadata (ADR-0016 amendment of 2026-12-18, ADR-0071): the VoxCPM2 block of metadata version 12, the one placement rule of a tensor in the weights span (a GGUF's or an MLX release's), the structural validation that holds a manifest to them, and the builders of its metadata and manifest.
// Example: let placement = vox_placement(VOX_Q8_0, &[2048, 6144], length)?;
// =============================================================================

//! **What this module is.** `voxcpm2` (profile kind 17, schedule class 6): every tensor of a `voxcpm2` GGUF or MLX
//! release in one weights span, in the order `tenta_voxcpm2::resident::ResidentArena` lays them, each on a 256-byte
//! boundary. A `Q8_0` matrix whose rows are whole 256-value steps is resident in ADR-0016's Q8 step, and a `Q4_K` matrix
//! (always whole steps) in the mixed profile's `Q4_K` step, both with rows interleaved by 32 and padded to 32; an MLX
//! affine matrix (4 bits at a group of 64, version 3) whose rows are whole 128-value steps is resident in the affine
//! layout with its pairs in the release's own half width ([`vox_affine_placement`]), its `.scales` and `.biases` owning
//! no bytes; every other tensor is kept as the file stores it (`Q8_0`, `Q4_0`, `F16`, `F32`, an affine matrix's code
//! words with its two sidecars beside them). The constants span holds the metadata alone.
//! The VoxCPM2 block carries what a backend needs to cut its engine with no file reader: the four stacks' shapes, the
//! patch, the scalar quantizer, the AudioVAE, the sample rates, the special tokens and the rotation's LongRoPE short
//! factors (metadata version 12: the GGUF's `tslm.rope_short_factors` plane, or `config.json`'s). There are no layer
//! records and no regions: a backend finds a plane by its own name, and a seat's keys, values and stream state are
//! records of `P`.
//!
//! **One placement rule.** [`vox_placement`] decides where a tensor lands from the profile's recipe rows; the arena's
//! builder and this validation both call it, and [`vox_plane_offset`] is the one packing rule. The order of the planes is
//! the builder's (a layer's `q`, `k`, `v`, then `gate`, `up`, side by side); the validation holds the packing, not the
//! order.

use super::{
    ConstructorLayout, MAX_SOURCES, ResidentMetadata, ResidentMetadataContext,
    ResidentMetadataSource, WEIGHTS_SPAN_KIND, affine_setting, affine_sidecar_names, align_up,
    is_affine_sidecar, is_zero,
};
use crate::{
    AFFINE_STEP_COLUMNS, AffineResident, AffineScaleEncoding, ExecutionArtifactResult, Reader,
    ResidentFormatRecipe, Writer, refusal,
};
use tenta_core_types::{ContentHash, ModelShape, SchemaId};

/// The domain of metadata version 12, which only this profile carries: one byte longer than the domains of versions 1
/// to 9, as version 10's.
pub const VOX_METADATA_DOMAIN: &[u8; 28] = b"tentaforge-model-metadata/12";
/// The metadata version of the VoxCPM2 block.
pub const VOX_METADATA_VERSION: u32 = 12;
/// The family a VoxCPM2 file declares (`general.architecture`) and its manifest names.
pub const VOX_ARCHITECTURE: &str = "voxcpm2";
/// The speech-patch schedule (ADR-0016 amendment of 2026-12-18).
pub const VOX_SCHEDULE_CLASS: u32 = 6;
/// The profile's codes of the tensor types a VoxCPM2 file stores, and of the Q8 and `Q4_K` steps.
pub const VOX_F32: u32 = 0;
pub const VOX_F16: u32 = 2;
pub const VOX_Q8_0: u32 = 9;
pub const VOX_Q8_STEP: u32 = 6;
pub const VOX_Q4_K: u32 = 3;
pub const VOX_Q4K_STEP: u32 = 7;
pub const VOX_Q4_0: u32 = tenta_core_types::encoding_code::Q4_0_SOURCE;
/// An MLX affine matrix's code words as stored (`u32` words, eight 4-bit codes each), and the affine resident layout.
pub const VOX_AFFINE_CODES: u32 = tenta_core_types::encoding_code::MLX_AFFINE_SOURCE;
pub const VOX_AFFINE: u32 = tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT;
/// **The one affine setting the profile lays out** (version 3): 4 bits a code at a group of 64, aufklarer's
/// `VoxCPM2-MLX-int4`. A release of another setting is refused by tensor.
pub const VOX_AFFINE_BITS: u32 = 4;
pub const VOX_AFFINE_GROUP: usize = 64;
/// Every plane starts on this boundary.
pub const VOX_PLANE_ALIGNMENT: u64 = 256;
/// The metadata's alignment in the constants span.
const METADATA_ALIGNMENT: u64 = 8;
/// The block's bounds.
const MAX_LAYERS: u32 = 256;
const MAX_WIDTH: u32 = 1 << 16;
const MAX_HEADS: u32 = 256;
const MAX_HEAD_DIM: u32 = 1024;
const MAX_FFN: u32 = 1 << 18;
const MAX_VOCABULARY: u32 = 1 << 20;
const MAX_PATCH_FRAMES: u32 = 64;
const MAX_LENGTH: u32 = 1 << 20;
const MAX_RATES: usize = 16;
const MAX_RATE: u32 = 64;
const MAX_SAMPLE_RATE: u32 = 192_000;
/// The most rotation factors a block lists: half the widest head.
const MAX_FACTORS: usize = MAX_HEAD_DIM as usize / 2;
/// The words of a stack, and of the block before its first list.
const STACK_WORDS: usize = 8;
const HEADER_WORDS: usize = 4 * STACK_WORDS + 8 + 4;

/// **One MiniCPM-4 stack's shape**: pre-norm attention and a SiLU-gated feed-forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxStackMetadata {
    pub layers: u32,
    pub width: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub ffn: u32,
    pub eps_bits: u32,
    /// Whether the stack rotates its queries and keys (every stack but the residual LM).
    pub rope: bool,
}

impl VoxStackMetadata {
    fn words(&self) -> [u32; STACK_WORDS] {
        [
            self.layers,
            self.width,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.ffn,
            self.eps_bits,
            u32::from(self.rope),
        ]
    }

    fn of_words(words: &[u32]) -> ExecutionArtifactResult<Self> {
        let &[
            layers,
            width,
            heads,
            kv_heads,
            head_dim,
            ffn,
            eps_bits,
            rope,
        ] = words
        else {
            return Err(refusal("a VoxCPM2 stack is truncated"));
        };
        Ok(Self {
            layers,
            width,
            heads,
            kv_heads,
            head_dim,
            ffn,
            eps_bits,
            rope: match rope {
                0 => false,
                1 => true,
                _ => return Err(refusal("a VoxCPM2 stack's rotary flag is unknown")),
            },
        })
    }

    fn admit(&self) -> bool {
        let eps = f32::from_bits(self.eps_bits);
        (1..=MAX_LAYERS).contains(&self.layers)
            && (1..=MAX_WIDTH).contains(&self.width)
            && (1..=MAX_HEADS).contains(&self.heads)
            && self.kv_heads > 0
            && self.heads.is_multiple_of(self.kv_heads)
            && (2..=MAX_HEAD_DIM).contains(&self.head_dim)
            && self.head_dim.is_multiple_of(2)
            && (1..=MAX_FFN).contains(&self.ffn)
            && eps.is_finite()
            && eps > 0.0
    }
}

/// **The VoxCPM2 block of metadata version 12.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoxMetadata {
    /// The base LM (`tslm`), the residual LM (`ralm`), the local encoder (`locenc`) and the local DiT (`locdit`).
    pub base_lm: VoxStackMetadata,
    pub residual_lm: VoxStackMetadata,
    pub encoder: VoxStackMetadata,
    pub dit: VoxStackMetadata,
    pub vocab: u32,
    /// Latent frames a patch (4).
    pub patch_frames: u32,
    /// Values a latent frame (64).
    pub latent_width: u32,
    /// The scalar quantizer's width (512) and scale (9).
    pub fsq_latent: u32,
    pub fsq_scale_bits: u32,
    /// Upstream's `max_length`: the most positions a seat holds.
    pub max_length: u32,
    pub rope_theta_bits: u32,
    /// The guidance a request names none of (2.0).
    pub inference_cfg_bits: u32,
    pub vae_latent_dim: u32,
    pub vae_decoder_dim: u32,
    /// The decoder's transposed convolutions' rates, in order.
    pub vae_decoder_rates: Vec<u32>,
    pub vae_depthwise: bool,
    pub vae_encoder_dim: u32,
    /// The encoder's strided convolutions' rates, in order.
    pub vae_encoder_rates: Vec<u32>,
    /// The reference's rate (16 kHz) and the output's (48 kHz).
    pub reference_rate: u32,
    pub out_rate: u32,
    /// The sample-rate condition's bucket boundaries, ascending.
    pub sr_boundaries: Vec<u32>,
    pub audio_start: u32,
    pub audio_end: u32,
    pub ref_start: u32,
    pub ref_end: u32,
    /// The base LM's LongRoPE short factors as `f32` bits, `head_dim / 2` of them: the GGUF's
    /// `tslm.rope_short_factors` plane, or the release's `config.json` (`lm_config.rope_scaling.short_factor`).
    pub rope_short_factors: Vec<u32>,
}

impl VoxMetadata {
    /// Admits a block: every count and width bounded, every stack sound, the two LMs one key/value kind (their keys and
    /// values are one block table, ADR-0071 §4), the decoder's latent width the patch's, the scales finite and positive, the rate lists bounded and the
    /// boundaries ascending, the four special tokens distinct words of the vocabulary, and a finite positive rotation
    /// factor for every pair of the base LM's head.
    pub fn admit(&self) -> ExecutionArtifactResult<()> {
        if ![self.base_lm, self.residual_lm, self.encoder, self.dit]
            .iter()
            .all(VoxStackMetadata::admit)
        {
            return Err(refusal("a VoxCPM2 stack is outside the profile's bounds"));
        }
        if self.residual_lm.width != self.base_lm.width
            || self.residual_lm.kv_heads != self.base_lm.kv_heads
            || self.residual_lm.head_dim != self.base_lm.head_dim
            || u64::from(self.base_lm.layers) + u64::from(self.residual_lm.layers)
                > u64::from(MAX_LAYERS)
        {
            return Err(refusal(
                "VoxCPM2's two language models are not one key/value kind",
            ));
        }
        let positive = |bits: u32| {
            let value = f32::from_bits(bits);
            value.is_finite() && value > 0.0
        };
        if !(1..=MAX_VOCABULARY).contains(&self.vocab)
            || !(1..=MAX_PATCH_FRAMES).contains(&self.patch_frames)
            || !(1..=MAX_WIDTH).contains(&self.latent_width)
            || !(1..=MAX_WIDTH).contains(&self.fsq_latent)
            || !positive(self.fsq_scale_bits)
            || !(1..=MAX_LENGTH).contains(&self.max_length)
            || !positive(self.rope_theta_bits)
            || !f32::from_bits(self.inference_cfg_bits).is_finite()
            || f32::from_bits(self.inference_cfg_bits) < 0.0
            || !(1..=MAX_WIDTH).contains(&self.vae_latent_dim)
            || !(1..=MAX_WIDTH).contains(&self.vae_decoder_dim)
            || !(1..=MAX_WIDTH).contains(&self.vae_encoder_dim)
            || !(1..=MAX_SAMPLE_RATE).contains(&self.reference_rate)
            || !(1..=MAX_SAMPLE_RATE).contains(&self.out_rate)
        {
            return Err(refusal("the VoxCPM2 block is outside the profile's bounds"));
        }
        // the decoder reads a seat's patch as `latent_width` values a frame: a decoder of another latent width would read
        // across the seats of a round
        if self.vae_latent_dim != self.latent_width {
            return Err(refusal(
                "the VoxCPM2 decoder's latent width is not the patch's latent width",
            ));
        }
        let rates_ok = |rates: &[u32]| {
            (1..=MAX_RATES).contains(&rates.len())
                && rates.iter().all(|rate| (1..=MAX_RATE).contains(rate))
        };
        if !rates_ok(&self.vae_decoder_rates)
            || !rates_ok(&self.vae_encoder_rates)
            || self.sr_boundaries.len() > MAX_RATES
            || self
                .sr_boundaries
                .windows(2)
                .any(|pair| matches!(pair, [left, right] if left >= right))
        {
            return Err(refusal("the VoxCPM2 block's rate lists are not canonical"));
        }
        let tokens = [
            self.audio_start,
            self.audio_end,
            self.ref_start,
            self.ref_end,
        ];
        if tokens.iter().any(|token| *token >= self.vocab)
            || tokens
                .iter()
                .enumerate()
                .any(|(index, token)| tokens.iter().skip(index + 1).any(|other| other == token))
        {
            return Err(refusal(
                "the VoxCPM2 special tokens are not distinct words of the vocabulary",
            ));
        }
        if self.rope_short_factors.len() * 2 != self.base_lm.head_dim as usize
            || !self.rope_short_factors.iter().copied().all(positive)
        {
            return Err(refusal(
                "the VoxCPM2 rotation factors are not one finite positive value a pair of the head",
            ));
        }
        Ok(())
    }

    /// **The model shape the block determines** (ADR-0071 §4): the base LM's geometry over both LMs' layers, which are
    /// one key/value kind of `kv_heads × head_dim` and own their keys and values (so no layer table), the base LM's
    /// rotary over its whole head, `max_length` positions and the text vocabulary. No recurrence is stated: the seat's
    /// stream state is group 51's (`stream_state_bytes`), not a recurrent layer's.
    pub fn model_shape(&self) -> ExecutionArtifactResult<ModelShape> {
        self.admit()?;
        let base = &self.base_lm;
        Ok(ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: (base.layers + self.residual_lm.layers) as usize,
            hidden: base.width as usize,
            feed_forward: base.ffn as usize,
            query_heads: base.heads as usize,
            kv_heads: base.kv_heads as usize,
            head_dim: base.head_dim as usize,
            kv_elements: (base.kv_heads * base.head_dim) as usize,
            rotary_dim: base.head_dim as usize,
            rope_base: f32::from_bits(self.rope_theta_bits),
            epsilon: f32::from_bits(base.eps_bits),
            context: self.max_length as usize,
            vocabulary: self.vocab as usize,
            recurrence: None,
        })
    }

    fn words(&self) -> Vec<u32> {
        let mut words = Vec::with_capacity(self.encoded_len() / 4);
        for stack in [self.base_lm, self.residual_lm, self.encoder, self.dit] {
            words.extend(stack.words());
        }
        words.extend([
            self.vocab,
            self.patch_frames,
            self.latent_width,
            self.fsq_latent,
            self.fsq_scale_bits,
            self.max_length,
            self.rope_theta_bits,
            self.inference_cfg_bits,
            self.vae_latent_dim,
            self.vae_decoder_dim,
            u32::from(self.vae_depthwise),
            self.vae_encoder_dim,
        ]);
        for list in [&self.vae_decoder_rates, &self.vae_encoder_rates] {
            words.push(list.len() as u32);
            words.extend(list);
        }
        words.extend([self.reference_rate, self.out_rate]);
        words.push(self.sr_boundaries.len() as u32);
        words.extend(&self.sr_boundaries);
        words.extend([
            self.audio_start,
            self.audio_end,
            self.ref_start,
            self.ref_end,
        ]);
        words.push(self.rope_short_factors.len() as u32);
        words.extend(&self.rope_short_factors);
        words
    }

    /// The block's words as little-endian bytes, in wire order (a snapshot hash covers them).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.words()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    pub(super) fn encode(&self, writer: &mut Writer) {
        for word in self.words() {
            writer.u32(word);
        }
    }

    pub(super) fn decode(reader: &mut Reader<'_>) -> ExecutionArtifactResult<Self> {
        let mut header = [0_u32; HEADER_WORDS];
        for word in &mut header {
            *word = reader.u32()?;
        }
        let (stacks, rest) = header.split_at(4 * STACK_WORDS);
        let stack = |index: usize| {
            VoxStackMetadata::of_words(
                stacks
                    .get(index * STACK_WORDS..(index + 1) * STACK_WORDS)
                    .unwrap_or_default(),
            )
        };
        let &[
            vocab,
            patch_frames,
            latent_width,
            fsq_latent,
            fsq_scale_bits,
            max_length,
            rope_theta_bits,
            inference_cfg_bits,
            vae_latent_dim,
            vae_decoder_dim,
            depthwise,
            vae_encoder_dim,
        ] = rest
        else {
            return Err(refusal("the VoxCPM2 block is truncated"));
        };
        // A list's count is bounded before anything is allocated for it.
        let list = |reader: &mut Reader<'_>, most: usize| -> ExecutionArtifactResult<Vec<u32>> {
            let count = reader.u32()? as usize;
            if count > most || count.saturating_mul(4) > reader.remaining() {
                return Err(refusal("a VoxCPM2 list's count is invalid"));
            }
            (0..count).map(|_| reader.u32()).collect()
        };
        let vae_decoder_rates = list(reader, MAX_RATES)?;
        let vae_encoder_rates = list(reader, MAX_RATES)?;
        let reference_rate = reader.u32()?;
        let out_rate = reader.u32()?;
        let sr_boundaries = list(reader, MAX_RATES)?;
        let [audio_start, audio_end, ref_start, ref_end] =
            [reader.u32()?, reader.u32()?, reader.u32()?, reader.u32()?];
        let rope_short_factors = list(reader, MAX_FACTORS)?;
        Ok(Self {
            base_lm: stack(0)?,
            residual_lm: stack(1)?,
            encoder: stack(2)?,
            dit: stack(3)?,
            vocab,
            patch_frames,
            latent_width,
            fsq_latent,
            fsq_scale_bits,
            max_length,
            rope_theta_bits,
            inference_cfg_bits,
            vae_latent_dim,
            vae_decoder_dim,
            vae_decoder_rates,
            vae_depthwise: match depthwise {
                0 => false,
                1 => true,
                _ => return Err(refusal("the VoxCPM2 depthwise flag is unknown")),
            },
            vae_encoder_dim,
            vae_encoder_rates,
            reference_rate,
            out_rate,
            sr_boundaries,
            audio_start,
            audio_end,
            ref_start,
            ref_end,
            rope_short_factors,
        })
    }

    /// The block's encoded length: the header, the three lists behind their counts, the two rates, the four tokens and
    /// the rotation factors behind their count.
    #[must_use]
    pub fn encoded_len(&self) -> usize {
        (HEADER_WORDS
            + 3
            + self.vae_decoder_rates.len()
            + self.vae_encoder_rates.len()
            + 2
            + self.sr_boundaries.len()
            + 4
            + 1
            + self.rope_short_factors.len())
            * 4
    }
}

/// **Where one VoxCPM2 tensor lands** in the weights span: its destination encoding, its rows (padded) and columns, its
/// groups, group shift and padding rows, its block's bytes and its length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxPlacement {
    pub encoding: u32,
    pub rows: u32,
    pub columns: u32,
    pub groups: u32,
    pub group_shift: u32,
    pub row_padding: u32,
    pub block_bytes: u32,
    pub length: u64,
}

/// **The one placement rule** (ADR-0016 amendment of 2026-12-18): a tensor of `dimensions` (the file's order, the first
/// the columns, the rest the rows) stored in `source_encoding` as `source_length` bytes. A source row whose columns are
/// whole blocks of a recipe row that groups (`3 → 7`, `9 → 6`) is resident in that row's step; any other is kept by the row that
/// keeps its encoding. The source's length must be its rows of whole blocks of its kept row. An MLX affine matrix's code
/// words (`184`, its first dimension words) are kept here as stored; whether they are instead resident in the affine
/// layout is [`vox_affine_placement`]'s, which reads their sidecars too.
///
/// # Errors
///
/// An encoding the profile does not keep, a tensor of no element or whose columns are not whole blocks, a length that is
/// not the tensor's, or a figure past a word.
pub fn vox_placement(
    source_encoding: u32,
    dimensions: &[u64],
    source_length: u64,
) -> ExecutionArtifactResult<VoxPlacement> {
    let recipes = crate::vox_format_recipes();
    let kept = recipes
        .iter()
        .find(|row| {
            row.source_encoding == source_encoding && row.destination_encoding == source_encoding
        })
        .ok_or_else(|| refusal("a VoxCPM2 tensor's encoding is not kept"))?;
    let (&columns, rest) = dimensions
        .split_first()
        .ok_or_else(|| refusal("a VoxCPM2 tensor has no dimension"))?;
    let rows = rest
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
        .ok_or_else(|| refusal("a VoxCPM2 tensor's rows overflow"))?;
    let whole = |row: &ResidentFormatRecipe| {
        columns > 0 && columns.is_multiple_of(u64::from(row.block_elements))
    };
    if rows == 0 || !whole(kept) || dimensions.len() > 4 {
        return Err(refusal(
            "a VoxCPM2 tensor's rows are not whole blocks of its encoding",
        ));
    }
    let stored = (columns / u64::from(kept.block_elements))
        .checked_mul(u64::from(kept.block_bytes))
        .and_then(|row| row.checked_mul(rows))
        .ok_or_else(|| refusal("a VoxCPM2 tensor's length overflows"))?;
    if stored != source_length {
        return Err(refusal(
            "a VoxCPM2 tensor's length is not its rows of whole blocks",
        ));
    }
    let word = |value: u64| {
        u32::try_from(value).map_err(|_| refusal("a VoxCPM2 tensor's figure is past a word"))
    };
    let step = recipes.iter().find(|row| {
        row.source_encoding == source_encoding
            && row.destination_encoding != VOX_AFFINE
            && row.group_shift != 0
            && whole(row)
    });
    Ok(match step {
        Some(row) => {
            let padded = rows.next_multiple_of(u64::from(row.row_padding_multiple));
            let groups = columns / u64::from(row.block_elements);
            VoxPlacement {
                encoding: row.destination_encoding,
                rows: word(padded)?,
                columns: word(columns)?,
                groups: word(groups)?,
                group_shift: row.group_shift,
                row_padding: word(padded - rows)?,
                block_bytes: row.block_bytes,
                length: padded
                    .checked_mul(groups)
                    .and_then(|steps| steps.checked_mul(u64::from(row.block_bytes)))
                    .ok_or_else(|| refusal("a VoxCPM2 tensor's length overflows"))?,
            }
        }
        None => VoxPlacement {
            encoding: source_encoding,
            rows: word(rows)?,
            columns: word(columns)?,
            groups: 0,
            group_shift: 0,
            row_padding: 0,
            block_bytes: kept.block_bytes,
            length: stored,
        },
    })
}

/// **Where an MLX affine matrix lands** (profile version 3): its code words of `codes_dimensions` (`[words, rows]`, the
/// file's order) stored as `codes_length` bytes, its `.scales` and `.biases` of `scale_dimensions` (`[groups, rows]`) in
/// `scale_encoding`. The setting is the profile's one ([`VOX_AFFINE_BITS`] at [`VOX_AFFINE_GROUP`]) and the pairs stay in
/// the release's own half width (`F16` or `BF16`; an `F32` pair has no row). A matrix whose columns are whole 128-value
/// steps is resident in the affine layout, rows interleaved by 32 and padded to 128 (`Some`); any other (the 64-wide
/// in-projections) is kept as stored, its sidecars kept beside it (`None`, [`vox_placement`] places each).
///
/// # Errors
///
/// Codes or scales that are not the profile's setting over one matrix, pairs in another width, a length that is not the
/// codes', or a figure past a word.
pub fn vox_affine_placement(
    codes_dimensions: &[u64],
    codes_length: u64,
    scale_dimensions: &[u64],
    scale_encoding: u32,
) -> ExecutionArtifactResult<Option<VoxPlacement>> {
    let (&[words, rows], &[groups, scale_rows]) = (codes_dimensions, scale_dimensions) else {
        return Err(refusal("a VoxCPM2 affine matrix's dimensions are invalid"));
    };
    let columns = words
        .checked_mul(32)
        .map(|bits| bits / u64::from(VOX_AFFINE_BITS))
        .ok_or_else(|| refusal("a VoxCPM2 affine matrix's columns overflow"))?;
    if rows == 0
        || scale_rows != rows
        || columns == 0
        || groups.checked_mul(VOX_AFFINE_GROUP as u64) != Some(columns)
        || words
            .checked_mul(rows)
            .and_then(|value| value.checked_mul(4))
            != Some(codes_length)
    {
        return Err(refusal(
            "a VoxCPM2 affine matrix is not 4 bits at a group of 64, the one setting the profile lays out",
        ));
    }
    let header = header_of(scale_encoding).ok_or_else(|| {
        refusal(
            "a VoxCPM2 affine matrix's scales are not half values: the profile keeps the release's half pairs",
        )
    })?;
    if !columns.is_multiple_of(AFFINE_STEP_COLUMNS as u64) {
        return Ok(None);
    }
    let layout = affine_setting(columns, codes_dimensions, scale_dimensions)?.with_header(header);
    let recipes = crate::vox_format_recipes();
    let row = recipes
        .iter()
        .find(|row| {
            row.source_encoding == VOX_AFFINE_CODES
                && row.destination_encoding == VOX_AFFINE
                && row.block_elements as usize == AFFINE_STEP_COLUMNS
                && row.block_bytes as usize == layout.step_bytes()
                && row.scale_prefix_bytes as usize == layout.header_bytes()
                && row.value_bytes as usize == layout.code_bytes()
        })
        .ok_or_else(|| refusal("a VoxCPM2 affine matrix's setting has no profile row"))?;
    let word = |value: u64| {
        u32::try_from(value).map_err(|_| refusal("a VoxCPM2 tensor's figure is past a word"))
    };
    let padded = rows.next_multiple_of(u64::from(row.row_padding_multiple));
    let steps = columns / AFFINE_STEP_COLUMNS as u64;
    Ok(Some(VoxPlacement {
        encoding: VOX_AFFINE,
        rows: word(padded)?,
        columns: word(columns)?,
        groups: word(steps)?,
        group_shift: row.group_shift,
        row_padding: word(padded - rows)?,
        block_bytes: row.block_bytes,
        length: padded
            .checked_mul(steps)
            .and_then(|value| value.checked_mul(u64::from(row.block_bytes)))
            .ok_or_else(|| refusal("a VoxCPM2 tensor's length overflows"))?,
    }))
}

/// **A resident affine matrix's sidecar's place**: no bytes of its own (its pairs are written into its codes' steps), at
/// its codes' offset.
#[must_use]
pub const fn vox_sidecar_placement() -> VoxPlacement {
    VoxPlacement {
        encoding: VOX_AFFINE,
        rows: 0,
        columns: 0,
        groups: 0,
        group_shift: 0,
        row_padding: 0,
        block_bytes: 0,
        length: 0,
    }
}

/// The header of an affine matrix whose sidecars are of the profile's code `encoding`: their own half width.
const fn header_of(encoding: u32) -> Option<AffineScaleEncoding> {
    match encoding {
        VOX_F16 => Some(AffineScaleEncoding::F16),
        1 => Some(AffineScaleEncoding::Bf16),
        _ => None,
    }
}

/// **Writes the resident affine matrix `codes`** (its record, of destination [`VOX_AFFINE`]) from its code `words` and
/// its sidecars' bytes, `scales` and `biases` (of the record `sidecar`, either of the two), into `destination`, its
/// record's `destination_length` bytes, by the shared writer (`write_affine_resident`). The arena's builder and the
/// serving chunk stream both write through it.
///
/// # Errors
///
/// A record that is not a resident affine matrix, sidecars of another width, or bytes the shared writer refuses.
pub fn write_vox_affine(
    codes: &ResidentMetadataSource,
    sidecar: &ResidentMetadataSource,
    (words, scales, biases): (&[u8], &[u8], &[u8]),
    destination: &mut [u8],
) -> ExecutionArtifactResult<usize> {
    let header = header_of(sidecar.source_encoding)
        .filter(|_| {
            codes.source_encoding == VOX_AFFINE_CODES && codes.destination_encoding == VOX_AFFINE
        })
        .ok_or_else(|| refusal("a VoxCPM2 record is not a resident affine matrix"))?;
    let layout = affine_setting(
        u64::from(codes.destination_columns),
        &codes.source_dimensions,
        &sidecar.source_dimensions,
    )?
    .with_header(header);
    let host = |value: u64| {
        usize::try_from(value).map_err(|_| refusal("a VoxCPM2 tensor's figure is past this host"))
    };
    let rows = host(codes.source_dimensions.get(1).copied().unwrap_or(0))?;
    crate::write_affine_resident(
        &crate::AffineSource {
            layout,
            rows,
            columns: host(u64::from(codes.destination_columns))?,
            words,
            scales,
            biases,
            encoding: header,
        },
        destination,
    )
}

/// **The setting of the resident affine matrix `codes`** among `sources` (listed by name): the profile's, its pairs in its
/// sidecars' width. `None` for a source that is not one.
fn resident_affine(
    sources: &[ResidentMetadataSource],
    codes: &ResidentMetadataSource,
) -> Option<AffineResident> {
    if codes.source_encoding != VOX_AFFINE_CODES || codes.destination_encoding != VOX_AFFINE {
        return None;
    }
    let (scales, _) = sidecars(sources, codes).ok()?;
    let header = header_of(scales.source_encoding)?;
    affine_setting(
        u64::from(codes.destination_columns),
        &codes.source_dimensions,
        &scales.source_dimensions,
    )
    .ok()
    .map(|setting| setting.with_header(header))
}

/// **An affine matrix's two sidecars** among `sources` (listed by name): its `.scales` and `.biases`, of one encoding and
/// shape.
fn sidecars<'a>(
    sources: &'a [ResidentMetadataSource],
    codes: &ResidentMetadataSource,
) -> ExecutionArtifactResult<(&'a ResidentMetadataSource, &'a ResidentMetadataSource)> {
    let (scales, biases) = affine_sidecar_names(&codes.name)
        .ok_or_else(|| refusal("a VoxCPM2 affine matrix is not named `<m>.weight`"))?;
    let find = |name: &str| {
        sources
            .binary_search_by(|source| source.name.as_str().cmp(name))
            .ok()
            .and_then(|at| sources.get(at))
    };
    match (find(&scales), find(&biases)) {
        (Some(scales), Some(biases))
            if scales.source_encoding == biases.source_encoding
                && scales.source_dimensions == biases.source_dimensions =>
        {
            Ok((scales, biases))
        }
        _ => Err(refusal(
            "a VoxCPM2 affine matrix lacks its scales and biases of one type and shape",
        )),
    }
}

/// **The one packing rule**: where the plane after one ending at `end` starts, the next 256-byte boundary.
///
/// # Errors
///
/// An offset past `u64`.
pub fn vox_plane_offset(end: u64) -> ExecutionArtifactResult<u64> {
    align_up(end, VOX_PLANE_ALIGNMENT)
}

/// **Holds a VoxCPM2 metadata section to the amendment** and answers the constructor layout.
pub(super) fn validate_structure(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<ConstructorLayout> {
    let block = metadata
        .vox
        .as_ref()
        .ok_or_else(|| refusal("a VoxCPM2 manifest carries the VoxCPM2 block"))?;
    if metadata.metadata_version != VOX_METADATA_VERSION
        || metadata.speech.is_some()
        || metadata.voice.is_some()
        || metadata.vision.is_some()
        || metadata.audio.is_some()
        || metadata.moe.is_some()
        || metadata.routed_stream.is_some()
        || metadata.post_norm.is_some()
        || metadata.gemma4.is_some()
        || !metadata.attention_kinds.is_empty()
        || metadata.embedding_scale_bits != 1.0_f32.to_bits()
        || metadata.per_layer_input != 0
        || metadata.architecture_name != VOX_ARCHITECTURE
        || metadata.schedule_class != VOX_SCHEDULE_CLASS
        || metadata.shape != block.model_shape()?
        || formats != crate::vox_format_recipes().as_slice()
        || !metadata.layers.is_empty()
        || !metadata.regions.is_empty()
        || metadata.head_source_index != 0
        || metadata.output_norm_source_index != 0
        || metadata.embedding_source_index != 0
    {
        return Err(refusal("the VoxCPM2 metadata header is not canonical"));
    }
    if metadata.model_snapshot_hash != *context.expected_model_snapshot
        || context.manifest.is_some_and(|manifest| {
            manifest.profile != context.profile.descriptor()
                || metadata.schedule_class != manifest.schedule_class
        })
    {
        return Err(refusal("resident metadata identity is inconsistent"));
    }
    if metadata.sources.is_empty() || metadata.sources.len() > MAX_SOURCES {
        return Err(refusal("the VoxCPM2 source count is invalid"));
    }
    if metadata
        .sources
        .windows(2)
        .any(|pair| matches!(pair, [left, right] if left.name >= right.name))
    {
        return Err(refusal(
            "the VoxCPM2 sources are not listed by name, or a name repeats",
        ));
    }
    // every source's identity and bytes in the file, a resident affine matrix's sidecars' included
    let mut ranges = Vec::with_capacity(metadata.sources.len());
    for source in &metadata.sources {
        let end = source
            .source_byte_offset
            .checked_add(source.source_byte_length)
            .filter(|end| *end <= context.admitted_source.length)
            .ok_or_else(|| refusal("source identity or bounds are invalid"))?;
        if source.name.is_empty()
            || source.name.len() > 256
            || source.source_artifact_hash != context.admitted_source.identity
            || source.source_content_hash.domain().name() != "tentaforge-model-source"
            || source.source_content_hash.domain().version() != SchemaId::SOURCE_DIGEST_VERSION
            || is_zero(source.source_content_hash.digest())
        {
            return Err(refusal("source identity or bounds are invalid"));
        }
        ranges.push((source.source_byte_offset, end));
    }
    let layout_is = |source: &ResidentMetadataSource, placement: &VoxPlacement, offset: u64| {
        source.destination_span == WEIGHTS_SPAN_KIND
            && source.destination_encoding == placement.encoding
            && source.destination_rows == placement.rows
            && source.destination_columns == placement.columns
            && source.destination_groups == placement.groups
            && source.destination_group_shift == placement.group_shift
            && source.destination_row_padding == placement.row_padding
            && source.destination_block_bytes == placement.block_bytes
            && source.destination_alignment == VOX_PLANE_ALIGNMENT
            && source.destination_length == placement.length
            && source.destination_offset == offset
    };
    // a resident affine matrix's sidecar owns no bytes: it lies at its codes' offset, of its codes' pairs
    for sidecar in metadata
        .sources
        .iter()
        .filter(|source| is_affine_sidecar(source))
    {
        let codes_name = sidecar
            .name
            .strip_suffix(".scales")
            .or_else(|| sidecar.name.strip_suffix(".biases"))
            .map(|base| format!("{base}.weight"))
            .ok_or_else(|| refusal("a VoxCPM2 affine sidecar is not `.scales` or `.biases`"))?;
        let codes = metadata
            .sources
            .binary_search_by(|source| source.name.as_str().cmp(&codes_name))
            .ok()
            .and_then(|at| metadata.sources.get(at))
            .filter(|codes| {
                codes.source_encoding == VOX_AFFINE_CODES
                    && codes.destination_encoding == VOX_AFFINE
            })
            .ok_or_else(|| refusal("a VoxCPM2 affine sidecar has no resident codes"))?;
        let values = sidecar
            .source_dimensions
            .iter()
            .try_fold(2_u64, |product, dimension| product.checked_mul(*dimension));
        if values != Some(sidecar.source_byte_length)
            || !layout_is(sidecar, &vox_sidecar_placement(), codes.destination_offset)
        {
            return Err(refusal(
                "a VoxCPM2 affine sidecar's encoding or layout is invalid",
            ));
        }
    }
    // every other source is placed in the file's order: the layout is checked in placement order
    let mut placed: Vec<&ResidentMetadataSource> = metadata
        .sources
        .iter()
        .filter(|source| !is_affine_sidecar(source))
        .collect();
    placed.sort_by_key(|source| source.destination_offset);
    let mut cursor = 0_u64;
    for source in placed {
        let placement = if source.source_encoding == VOX_AFFINE_CODES {
            let (scales, biases) = sidecars(&metadata.sources, source)?;
            let resident = vox_affine_placement(
                &source.source_dimensions,
                source.source_byte_length,
                &scales.source_dimensions,
                scales.source_encoding,
            )?;
            // the one rule: a matrix of whole steps is resident, its sidecars owning nothing; any other is kept, its
            // sidecars kept as stored
            if resident.is_some() != (is_affine_sidecar(scales) && is_affine_sidecar(biases)) {
                return Err(refusal(
                    "a VoxCPM2 affine matrix's sidecars are not placed as its codes are",
                ));
            }
            match resident {
                Some(placement) => placement,
                None => vox_placement(
                    source.source_encoding,
                    &source.source_dimensions,
                    source.source_byte_length,
                )?,
            }
        } else {
            vox_placement(
                source.source_encoding,
                &source.source_dimensions,
                source.source_byte_length,
            )?
        };
        let offset = vox_plane_offset(cursor)?;
        if !layout_is(source, &placement, offset) {
            return Err(refusal("the VoxCPM2 source encoding or layout is invalid"));
        }
        cursor = offset
            .checked_add(placement.length)
            .ok_or_else(|| refusal("weights offset overflow"))?;
    }
    ranges.sort_unstable_by_key(|(offset, _)| *offset);
    if ranges
        .windows(2)
        .any(|pair| matches!(pair, [left, right] if left.1 > right.0))
    {
        return Err(refusal("source ranges overlap"));
    }
    Ok(ConstructorLayout {
        weight_length: vox_plane_offset(cursor)?,
        metadata_offset: 0,
    })
}

/// **The resident metadata of a VoxCPM2 file**: `block`, and `sources` as the arena's builder laid them (every one in
/// the weights span, placed in the file's order), listed by name as every profile lists them. The result still passes
/// through [`ResidentMetadata::encode`], which checks every rule again.
///
/// # Errors
///
/// A block the profile does not admit.
pub fn vox_resident_metadata(
    block: VoxMetadata,
    model_snapshot_hash: ContentHash,
    mut sources: Vec<ResidentMetadataSource>,
) -> ExecutionArtifactResult<ResidentMetadata> {
    sources.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(ResidentMetadata {
        metadata_version: VOX_METADATA_VERSION,
        model_snapshot_hash,
        architecture_name: VOX_ARCHITECTURE.to_owned(),
        shape: block.model_shape()?,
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
        vox: Some(block),
        nemochonk: None,
        muse_glimmer: None,
        moe: None,
        sources,
        layers: Vec::new(),
        head_source_index: 0,
        output_norm_source_index: 0,
        embedding_source_index: 0,
        schedule_class: VOX_SCHEDULE_CLASS,
        regions: Vec::new(),
    })
}

/// **How a resident plane is held**, read off its source's destination and source encodings: a Q8 step or a `Q4_K`
/// step plane (rows interleaved by `1 << destination_group_shift`, padded to whole groups), an affine plane (rows
/// interleaved by 32, padded to 128, its setting and pair width named), or the release's own `Q8_0`, `Q4_0`, `F16`,
/// `F32` or affine code words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoxPlaneForm {
    Q8Step,
    Q4kStep,
    Affine(AffineResident),
    Q8_0,
    Q4_0,
    /// An MLX affine matrix's code words as stored, its `.scales` and `.biases` kept beside it as planes.
    AffineCodes,
    F16,
    F32,
}

impl VoxPlaneForm {
    /// The form of a plane placed in `destination_encoding` from `source_encoding`, `affine` its setting where it is
    /// resident affine.
    #[must_use]
    pub const fn of(
        destination_encoding: u32,
        source_encoding: u32,
        affine: Option<AffineResident>,
    ) -> Self {
        match (destination_encoding, source_encoding, affine) {
            (VOX_Q8_STEP, _, _) => Self::Q8Step,
            (VOX_Q4K_STEP, _, _) => Self::Q4kStep,
            (VOX_AFFINE, _, Some(setting)) => Self::Affine(setting),
            (_, VOX_Q8_0, _) => Self::Q8_0,
            (_, VOX_Q4_0, _) => Self::Q4_0,
            (_, VOX_AFFINE_CODES, _) => Self::AffineCodes,
            (_, VOX_F16, _) => Self::F16,
            _ => Self::F32,
        }
    }

    /// The type name a refusal states for a plane of this form: the release's own type, a step's included.
    #[must_use]
    pub const fn type_name(self) -> &'static str {
        match self {
            Self::Q8Step | Self::Q8_0 => "Q8_0",
            Self::Q4kStep => "Q4_K",
            Self::Affine(_) | Self::AffineCodes => "MLX affine",
            Self::Q4_0 => "Q4_0",
            Self::F16 => "F16",
            Self::F32 => "F32",
        }
    }

    /// The rows this form's resident plane is padded to (a group of the interleave, the affine layout's padding), one for
    /// a plane kept as stored: planes side by side read as one only where each is whole such rows.
    #[must_use]
    pub const fn row_padding(self) -> usize {
        match self {
            Self::Q8Step | Self::Q4kStep => crate::INTERLEAVE_ROWS,
            Self::Affine(_) => crate::AFFINE_ROW_PADDING,
            _ => 1,
        }
    }

    /// Whether `self` is the kind `other` is: the same form, an affine plane of any setting.
    #[must_use]
    pub fn is_kind_of(self, other: Self) -> bool {
        core::mem::discriminant(&self) == core::mem::discriminant(&other)
    }
}

/// **One plane as a backend reads it**: its name, its offset in the weights span and its bytes, its form and group
/// shift, and its matrix shape (`rows × cols`, padding rows taken off; a vector is one row).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxPlane<'a> {
    pub name: &'a str,
    pub offset: u64,
    pub bytes: u64,
    pub form: VoxPlaneForm,
    pub group_shift: u32,
    pub rows: u64,
    pub cols: u64,
}

/// **Every plane of VoxCPM2 metadata**, in its sources' order (a resident affine matrix's sidecars, which own no bytes,
/// are not planes): the one reading a backend's cut makes of them.
pub fn vox_planes(metadata: &ResidentMetadata) -> impl Iterator<Item = VoxPlane<'_>> {
    metadata
        .sources
        .iter()
        .filter(|source| !is_affine_sidecar(source))
        .map(|source| VoxPlane {
            name: &source.name,
            offset: source.destination_offset,
            bytes: source.destination_length,
            form: VoxPlaneForm::of(
                source.destination_encoding,
                source.source_encoding,
                resident_affine(&metadata.sources, source),
            ),
            group_shift: source.destination_group_shift,
            rows: u64::from(
                source
                    .destination_rows
                    .saturating_sub(source.destination_row_padding),
            ),
            cols: u64::from(source.destination_columns),
        })
}

impl VoxMetadata {
    /// The sample-rate condition's bucket of the output rate: the boundaries below it.
    #[must_use]
    pub fn sr_bucket(&self) -> usize {
        self.sr_boundaries
            .iter()
            .filter(|boundary| **boundary < self.out_rate)
            .count()
    }
}

/// **The weights span's length** of VoxCPM2 metadata: its last plane's end on a 256-byte boundary.
///
/// # Errors
///
/// An end past `u64`.
pub fn vox_weight_length(metadata: &ResidentMetadata) -> ExecutionArtifactResult<u64> {
    metadata.sources.iter().try_fold(0_u64, |length, source| {
        let end = source
            .destination_offset
            .checked_add(source.destination_length)
            .ok_or_else(|| refusal("weights offset overflow"))?;
        Ok(length.max(vox_plane_offset(end)?))
    })
}

/// **The finalized manifest of VoxCPM2 metadata**: the weights span (one tensor a source that owns bytes, `leaves` in
/// source order, each the `TREE_CHUNK_BYTES` leaves of the source's resident bytes; a resident affine matrix's sidecars
/// have no tensor, their pairs lying in their codes'), the constants span holding the metadata section alone at its start,
/// and no region. `provenance` names the release's format (`gguf`, `mlx`).
pub fn vox_manifest(
    metadata: &ResidentMetadata,
    metadata_bytes: &[u8],
    profile: &crate::ResidentProfile,
    binding: &super::BindingSchemaExpectation,
    leaves: Vec<Vec<crate::ChunkDigest>>,
    provenance: &str,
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
    let owners: Vec<&ResidentMetadataSource> = metadata
        .sources
        .iter()
        .filter(|source| !is_affine_sidecar(source))
        .collect();
    if leaves.len() != owners.len() {
        return Err(refusal("a source has no destination leaves"));
    }
    let weight_length = vox_weight_length(metadata)?;
    let metadata_length =
        u64::try_from(metadata_bytes.len()).map_err(|_| refusal("metadata length"))?;
    let spans = vec![
        SpanDescriptor {
            ordinal: 0,
            kind: WEIGHTS_SPAN_KIND,
            arena_offset: 0,
            length: weight_length,
            alignment: VOX_PLANE_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
        SpanDescriptor {
            ordinal: 1,
            kind: super::CONSTANTS_SPAN_KIND,
            arena_offset: align_up(weight_length, VOX_PLANE_ALIGNMENT)?,
            length: align_up(0, METADATA_ALIGNMENT)?
                .checked_add(metadata_length)
                .ok_or_else(|| refusal("constants span overflow"))?,
            alignment: VOX_PLANE_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
    ];
    let mut tensors = Vec::with_capacity(owners.len());
    for (source, chunks) in owners.into_iter().zip(leaves) {
        tensors.push(ManifestTensorDescriptor {
            // the codec's rule: an `F32` source's tensor is of role 1, wherever it lies
            role: u32::from(source.source_encoding == VOX_F32),
            name: source.name.clone(),
            dimensions: source.source_dimensions.clone(),
            encoding: source.destination_encoding,
            span: source.destination_span,
            offset: source.destination_offset,
            length: source.destination_length,
            alignment: source.destination_alignment,
            chunks,
            hash: derived("tentaforge-model-tensor", 2)?,
            provenance: provenance.to_owned(),
        });
    }
    // the manifest lists its tensors by name
    tensors.sort_by(|left, right| {
        (left.name.as_str(), left.role).cmp(&(right.name.as_str(), right.role))
    });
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
        schedule_class: VOX_SCHEDULE_CLASS,
        schedule_hash: metadata_hash.clone(),
        spans,
        tensors,
        sections: vec![SectionDescriptor {
            kind: super::METADATA_SECTION_KIND,
            span: 1,
            offset: 0,
            length: metadata_length,
            alignment: METADATA_ALIGNMENT,
            hash: metadata_hash,
        }],
        regions: Vec::new(),
    }
    .with_derived_hashes()
}

#[cfg(test)]
#[path = "voxcpm2_tests.rs"]
mod tests;
