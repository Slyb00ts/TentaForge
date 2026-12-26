// =============================================================================
// File: gemma4.rs
// Description: Gemma 4's text decoder's resident profile metadata (ADR-0016 amendment of 2026-12-02): the Gemma 4 text block of metadata version 10 (the model's constants and the per-layer table), the closed source table of Google's QAT file, every tensor kept in its file's encoding, the two weights parts, the structural validation that holds a manifest to them, and the builders of its metadata and manifest.
// Example: let metadata = gemma4_resident_metadata(block, snapshot, &identity, &spans)?;
// =============================================================================

//! **What this module is.** `gemma4-text` (profile kind 16, schedule class 1, no recurrence): Gemma 4's causal text
//! decoder. Every tensor of the file is a source under its own name, kept in the encoding the file stores it in, byte
//! for byte (decision 2): `Q4_0` for every matrix of every layer, `Q6_K` for the word table (which is also the head)
//! and the per-layer token table, `F16` for the per-layer input projection, `F32` for the norms, the layer scalars and
//! the full layers' rotary factors (`rope_freqs`, kept as a weight). A matrix (two dimensions) lies row-major in the
//! weights span on a 256-byte boundary; a vector lies in the constants span.
//!
//! **The block** carries what the tensors cannot say alone (decision 3): per layer, its attention (sliding or full),
//! the layer whose keys and values it reads (itself where it owns them), its feed-forward and head widths, its key/value
//! heads and whether its values are its own projection or read from its keys; and the model's constants: both rotary
//! bases, the sliding window, the soft-cap, the embedding scale, the per-layer input width, the query heads and the RMS
//! epsilon. A layer that reads another layer's keys and values carries no `attn_k`, `attn_v` or `attn_k_norm`; a layer
//! whose values are read from its keys carries no `attn_v` (the 12B's and 31B's full layers: the value is the key
//! projection before its norm and rotary, under a norm with no weight). A model with no per-layer input (a width of
//! zero: the 12B and 31B) carries no per-layer token table, input projection or norm, and its layers no `inp_gate`,
//! `proj` or `post_norm`.
//!
//! **Two weights parts** (decision 5): the per-layer token table is read by gather, one row a token, so it lies last in
//! the weights span, on a 4 KiB page, and [`gemma4_weight_parts`] names it apart from the rest with its row's bytes. The
//! rule that sends it to host memory first and whole and prices its gather is written and tested
//! (`tenta_placement_host::place_gather_part`), but no planner calls it yet: AMD, NVIDIA and the Apple GPU adopt it in
//! slices 5 to 7, beside `tenta_pool_runtime::KvRows` and `tenta_schedule::shared_kv`.
//!
//! There are no layer records: the sources are found by name and the block's table, as the post-norm encoder's are. Two
//! regions (prefill and decode) cover every layer with the key/value cache's state role.

use super::{
    CONSTANTS_SPAN_KIND, ConstructorLayout, MAX_SOURCES, ResidentMetadata, ResidentMetadataContext,
    ResidentMetadataSource, ResidentRegionMetadata, WEIGHTS_SPAN_KIND, align_up, is_zero,
};
use crate::{ExecutionArtifactResult, Reader, ResidentFormatRecipe, Writer, refusal};
use tenta_core_types::encoding_code::{
    BF16_RESIDENT, MLX_AFFINE_RESIDENT, MLX_AFFINE_SOURCE, MXFP4_RESIDENT, MXFP4_SOURCE,
    NVFP4_RESIDENT, Q4_0_SOURCE,
};
use tenta_core_types::{AttentionWidths, ContentHash, KvLayout, ModelShape, SchemaId};

/// The domain of metadata version 10, which only this profile carries: one byte longer than the domains of versions 1
/// to 9.
pub const GEMMA4_METADATA_DOMAIN: &[u8; 28] = b"tentaforge-model-metadata/10";
/// The architecture name a Gemma 4 text manifest declares (the file's `general.architecture`).
pub const GEMMA4_ARCHITECTURE: &str = "gemma4";
/// Gemma 4's causal decoder runs on the mixed engine's schedule, with no recurrent layer.
pub const GEMMA4_SCHEDULE_CLASS: u32 = 1;
/// A layer's attention in the block's table: causal, over the last [`Gemma4Metadata::sliding_window`] positions.
pub const GEMMA4_SLIDING_ATTENTION: u32 = 0;
/// A layer's attention in the block's table: causal, over every earlier position, the proportional rotary.
pub const GEMMA4_FULL_ATTENTION: u32 = 1;
/// The per-layer token table's source: the one tensor of the [`GEMMA4_TABLE_PART`].
pub const GEMMA4_TABLE_SOURCE: &str = "per_layer_token_embd.weight";
/// **The weights part of every matrix but the per-layer token table**: the arena's head.
pub const GEMMA4_WEIGHTS_PART: &str = "weights";
/// **The weights part of the per-layer token table** (decision 5): the arena's tail, read one row a token.
pub const GEMMA4_TABLE_PART: &str = "per-layer-token-table";
/// The encodings the profile keeps, each as the file stores it: `F32`, `F16`, `Q6_K` and `Q4_0` row-major.
pub const GEMMA4_F32: u32 = 0;
pub const GEMMA4_F16: u32 = 2;
pub const GEMMA4_Q6_K: u32 = 4;
pub const GEMMA4_Q4_0: u32 = Q4_0_SOURCE;
/// **A `BF16` vector kept as stored** (profile version 2, 2026-12-07): the norms and scalars of a safetensors release.
pub const GEMMA4_BF16: u32 = 1;
/// The state role of the two regions: the key/value cache (the dense decoders').
const KV_STATE_ROLE: u32 = 1;
/// The weights span's matrices start on this boundary.
const WEIGHT_ALIGNMENT: u64 = 256;
/// The per-layer token table starts on a page, so the part boundary is a page boundary.
const TABLE_ALIGNMENT: u64 = 4096;
/// The constants cursor's metadata alignment.
const METADATA_ALIGNMENT: u64 = 8;
/// The widest width the block admits.
const MAX_WIDTH: u32 = 1 << 16;
/// The most layers the block admits.
const MAX_LAYERS: u32 = 256;
/// The longest context the block admits.
const MAX_CONTEXT: u32 = 1 << 24;
/// The largest vocabulary the block admits.
const MAX_VOCABULARY: u32 = 1 << 20;
/// The words of the block's header.
const HEADER_WORDS: usize = 12;
/// The words of one layer's row.
const LAYER_WORDS: usize = 6;
/// A layer's values in the block's table: its own projection (`attn_v`).
pub const GEMMA4_VALUES_OWN: u32 = 0;
/// A layer's values in the block's table: read from its key projection before the key's norm and rotary, under a norm
/// with no weight (the file carries no `attn_v` for the layer).
pub const GEMMA4_VALUES_FROM_KEYS: u32 = 1;

/// **One layer's row of the block's table.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4Layer {
    /// [`GEMMA4_SLIDING_ATTENTION`] or [`GEMMA4_FULL_ATTENTION`].
    pub attention: u32,
    /// The layer whose keys and values this layer reads: itself where it owns them, else the last owning layer of its
    /// own attention.
    pub producer: u32,
    /// The feed-forward width (`gemma4.feed_forward_length`'s entry).
    pub feed_forward: u32,
    /// The head width of the layer's attention (`key_length_swa` sliding, `key_length` full).
    pub head_width: u32,
    /// The layer's key/value heads (`gemma4.attention.head_count_kv`, its entry where the file states one a layer).
    pub kv_heads: u32,
    /// [`GEMMA4_VALUES_OWN`] or [`GEMMA4_VALUES_FROM_KEYS`] (the file carries no `attn_v` for the layer).
    pub values: u32,
}

/// **The Gemma 4 text block of metadata version 10.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4Metadata {
    /// `gemma4.embedding_length` (1,536).
    pub hidden: u32,
    /// `gemma4.attention.head_count` (8).
    pub query_heads: u32,
    /// The rows of the word table (262,144).
    pub vocabulary: u32,
    /// `gemma4.context_length` (131,072).
    pub context: u32,
    /// `gemma4.attention.sliding_window` (512): a sliding layer's query sees the last this many positions, its own
    /// included.
    pub sliding_window: u32,
    /// `gemma4.embedding_length_per_layer_input` (256): the per-layer input a layer reads; zero for a model with none.
    pub per_layer_input: u32,
    /// `gemma4.rope.freq_base_swa` (1e4) as `f32` bits: the sliding layers rotate their whole head.
    pub sliding_rope_base_bits: u32,
    /// `gemma4.rope.freq_base` (1e6) as `f32` bits: the full layers' rotary, its pairs' factors in `rope_freqs`.
    pub full_rope_base_bits: u32,
    /// `gemma4.final_logit_softcapping` (30) as `f32` bits: the head answers `cap * tanh(z / cap)`.
    pub soft_cap_bits: u32,
    /// The word embedding's scale, `sqrt(hidden)` rounded to `bfloat16` (39.25), as `f32` bits.
    pub embedding_scale_bits: u32,
    /// `gemma4.attention.layer_norm_rms_epsilon` (1e-6) as `f32` bits.
    pub epsilon_bits: u32,
    /// One row a layer, in layer order.
    pub layers: Vec<Gemma4Layer>,
}

/// **`sqrt(hidden)` rounded to `bfloat16`, ties to even**, as `f32` bits: the scale the release multiplies the word
/// embedding by (39.25 at a width of 1,536).
#[must_use]
pub fn gemma4_embedding_scale_bits(hidden: u32) -> u32 {
    let bits = (hidden as f32).sqrt().to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    rounded & 0xffff_0000
}

/// **The per-layer table a file's keys determine** (decision 3): a layer is sliding where
/// `gemma4.attention.sliding_window_pattern` says so and full elsewhere; the first `layers - shared_kv_layers` layers own
/// their keys and values, and every later layer reads the last owning layer of its own attention. Its feed-forward width
/// is its entry of `feed_forward`, its head width its attention's, its key/value heads its entry of `kv_heads`, and its
/// values read from its keys where `values_from_keys` says so (the file has no `attn_v` for it).
///
/// # Errors
///
/// A table whose lengths disagree, more shared layers than layers, or a shared layer whose attention no owning layer has.
pub fn gemma4_layer_table(
    sliding: &[bool],
    shared_kv_layers: u32,
    (feed_forward, kv_heads, values_from_keys): (&[u32], &[u32], &[bool]),
    (sliding_width, full_width): (u32, u32),
) -> ExecutionArtifactResult<Vec<Gemma4Layer>> {
    if sliding.len() != feed_forward.len()
        || sliding.len() != kv_heads.len()
        || sliding.len() != values_from_keys.len()
        || sliding.is_empty()
    {
        return Err(refusal(
            "the Gemma 4 layer pattern, feed-forward widths, key/value heads and values are not one per layer",
        ));
    }
    let owning = sliding
        .len()
        .checked_sub(shared_kv_layers as usize)
        .filter(|owning| *owning > 0)
        .ok_or_else(|| refusal("the Gemma 4 shared key/value layers leave no owning layer"))?;
    let mut layers = Vec::with_capacity(sliding.len());
    for (index, ((&is_sliding, &width), (&heads, &from_keys))) in sliding
        .iter()
        .zip(feed_forward)
        .zip(kv_heads.iter().zip(values_from_keys))
        .enumerate()
    {
        let producer = if index < owning {
            index
        } else {
            (0..owning)
                .rev()
                .find(|earlier| sliding.get(*earlier) == Some(&is_sliding))
                .ok_or_else(|| {
                    refusal("a shared Gemma 4 layer's attention has no owning layer before it")
                })?
        };
        layers.push(Gemma4Layer {
            attention: if is_sliding {
                GEMMA4_SLIDING_ATTENTION
            } else {
                GEMMA4_FULL_ATTENTION
            },
            producer: u32::try_from(producer).map_err(|_| refusal("Gemma 4 layer count"))?,
            feed_forward: width,
            head_width: if is_sliding {
                sliding_width
            } else {
                full_width
            },
            kv_heads: heads,
            values: if from_keys {
                GEMMA4_VALUES_FROM_KEYS
            } else {
                GEMMA4_VALUES_OWN
            },
        });
    }
    Ok(layers)
}

/// **Gemma 4 E2B's block**, the one file the profile admits today (Google's QAT `Q4_0` GGUF, the amendment's first file):
/// 35 layers of width 1,536, four sliding layers then one full, seven times, the last 20 reading the keys and values of
/// layers 13 and 14; heads of 256 sliding and 512 full; feed-forward 6,144 on the owning layers and 12,288 on the shared
/// ones; the file's constants. `gemma4_artifact::gemma4_block` reads the same block from the file's keys.
///
/// # Errors
///
/// None for these figures; the table's own refusals otherwise.
pub fn gemma4_e2b_block() -> ExecutionArtifactResult<Gemma4Metadata> {
    let sliding: Vec<bool> = (0..35).map(|layer| layer % 5 != 4).collect();
    let feed_forward: Vec<u32> = (0..35)
        .map(|layer| if layer < 15 { 6144 } else { 12_288 })
        .collect();
    Ok(Gemma4Metadata {
        hidden: 1536,
        query_heads: 8,
        vocabulary: 262_144,
        context: 131_072,
        sliding_window: 512,
        per_layer_input: 256,
        sliding_rope_base_bits: 10_000.0_f32.to_bits(),
        full_rope_base_bits: 1_000_000.0_f32.to_bits(),
        soft_cap_bits: 30.0_f32.to_bits(),
        embedding_scale_bits: gemma4_embedding_scale_bits(1536),
        epsilon_bits: 1e-6_f32.to_bits(),
        layers: gemma4_layer_table(
            &sliding,
            20,
            (&feed_forward, &[1; 35], &[false; 35]),
            (256, 512),
        )?,
    })
}

/// **Gemma 4 E4B's block** (the amendment's slice 9, Google's QAT `Q4_0` GGUF): 42 layers of width 2,560, five sliding
/// layers then one full, seven times, the last 18 reading the keys and values of layers 22 and 23; 8 query heads over 2
/// key/value heads; heads of 256 sliding and 512 full; one feed-forward width of 10,240 on every layer; E2B's other
/// constants. `gemma4_artifact::gemma4_block` reads the same block from the file's keys.
///
/// # Errors
///
/// None for these figures; the table's own refusals otherwise.
pub fn gemma4_e4b_block() -> ExecutionArtifactResult<Gemma4Metadata> {
    let sliding: Vec<bool> = (0..42).map(|layer| layer % 6 != 5).collect();
    Ok(Gemma4Metadata {
        hidden: 2560,
        query_heads: 8,
        vocabulary: 262_144,
        context: 131_072,
        sliding_window: 512,
        per_layer_input: 256,
        sliding_rope_base_bits: 10_000.0_f32.to_bits(),
        full_rope_base_bits: 1_000_000.0_f32.to_bits(),
        soft_cap_bits: 30.0_f32.to_bits(),
        embedding_scale_bits: gemma4_embedding_scale_bits(2560),
        epsilon_bits: 1e-6_f32.to_bits(),
        layers: gemma4_layer_table(
            &sliding,
            18,
            (&[10_240; 42], &[2; 42], &[false; 42]),
            (256, 512),
        )?,
    })
}

/// **A Gemma 4 block of the 12B's and 31B's family** (Google's QAT `Q4_0` GGUFs): `layers` layers of width `hidden`,
/// five sliding layers then one full; `query_heads` query heads over `sliding_kv` key/value heads of 256 on a sliding
/// layer and `full_kv` of 512 on a full layer, whose values are read from its keys; every layer owning its keys and
/// values; no per-layer input; a window of 1,024 and a context of 262,144; one feed-forward width.
fn gemma4_large_block(
    (layers, hidden, feed_forward): (usize, u32, u32),
    (query_heads, sliding_kv, full_kv): (u32, u32, u32),
) -> ExecutionArtifactResult<Gemma4Metadata> {
    let sliding: Vec<bool> = (0..layers).map(|layer| layer % 6 != 5).collect();
    let kv_heads: Vec<u32> = sliding
        .iter()
        .map(|is_sliding| if *is_sliding { sliding_kv } else { full_kv })
        .collect();
    let from_keys: Vec<bool> = sliding.iter().map(|is_sliding| !is_sliding).collect();
    Ok(Gemma4Metadata {
        hidden,
        query_heads,
        vocabulary: 262_144,
        context: 262_144,
        sliding_window: 1024,
        per_layer_input: 0,
        sliding_rope_base_bits: 10_000.0_f32.to_bits(),
        full_rope_base_bits: 1_000_000.0_f32.to_bits(),
        soft_cap_bits: 30.0_f32.to_bits(),
        embedding_scale_bits: gemma4_embedding_scale_bits(hidden),
        epsilon_bits: 1e-6_f32.to_bits(),
        layers: gemma4_layer_table(
            &sliding,
            0,
            (&vec![feed_forward; layers], &kv_heads, &from_keys),
            (256, 512),
        )?,
    })
}

/// **Gemma 4 12B's block** (`google/gemma-4-12B-it-qat-q4_0-gguf`): 48 layers of width 3,840, feed-forward 15,360, 16
/// query heads over 8 key/value heads sliding and 1 full. `gemma4_artifact::gemma4_block` reads the same block from the
/// file's keys.
///
/// # Errors
///
/// None for these figures; the table's own refusals otherwise.
pub fn gemma4_12b_block() -> ExecutionArtifactResult<Gemma4Metadata> {
    gemma4_large_block((48, 3840, 15_360), (16, 8, 1))
}

/// **Gemma 4 31B's block** (`google/gemma-4-31B-it-qat-q4_0-gguf`): 60 layers of width 5,376, feed-forward 21,504, 32
/// query heads over 16 key/value heads sliding and 4 full. `gemma4_artifact::gemma4_block` reads the same block from
/// the file's keys.
///
/// # Errors
///
/// None for these figures; the table's own refusals otherwise.
pub fn gemma4_31b_block() -> ExecutionArtifactResult<Gemma4Metadata> {
    gemma4_large_block((60, 5376, 21_504), (32, 16, 4))
}

/// The names of the closed shapes of [`gemma4_text_shapes`], in its order.
pub const GEMMA4_TEXT_SHAPE_NAMES: [&str; 4] =
    ["gemma4-e2b", "gemma4-e4b", "gemma4-12b", "gemma4-31b"];

/// **The closed shapes of the profile's files, each with its block**: a backend that is handed only a shape (the
/// placement words, asked before any load, carry `ModelShapeRepr`, whose layout block since ABI 75 states the per-layer
/// table but not the rest of the block) finds the honest shape there, its [`KvLayout`] included, and the block beside
/// it. One row a file the profile admits, in the order of [`GEMMA4_TEXT_SHAPE_NAMES`]: E2B's, E4B's, the 12B's and the
/// 31B's.
///
/// # Errors
///
/// None for the admitted files' figures.
pub fn gemma4_text_shapes() -> ExecutionArtifactResult<Vec<(ModelShape, Gemma4Metadata)>> {
    [
        gemma4_e2b_block()?,
        gemma4_e4b_block()?,
        gemma4_12b_block()?,
        gemma4_31b_block()?,
    ]
    .into_iter()
    .map(|block| Ok((block.model_shape()?, block)))
    .collect()
}

impl Gemma4Metadata {
    /// How many layers own their keys and values: the table's owning prefix.
    #[must_use]
    pub fn owning_layers(&self) -> u32 {
        self.layers
            .iter()
            .enumerate()
            .take_while(|(index, layer)| layer.producer as usize == *index)
            .count() as u32
    }

    /// Whether any layer is full (it reads `rope_freqs`): the model shape's rotary base is then the full layers'.
    #[must_use]
    pub fn has_full_layer(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| layer.attention == GEMMA4_FULL_ATTENTION)
    }

    /// **Whether the model reads a per-layer input** (a width above zero): the per-layer token table, its projection and
    /// norm, and every layer's `inp_gate`, `proj` and `post_norm`.
    #[must_use]
    pub const fn has_per_layer_input(&self) -> bool {
        self.per_layer_input > 0
    }

    /// **The key/value heads every layer holds**, where every layer holds the same; `None` where the two attentions
    /// differ (the 12B and 31B).
    #[must_use]
    pub fn uniform_kv_heads(&self) -> Option<u32> {
        let first = self.layers.first()?.kv_heads;
        self.layers
            .iter()
            .all(|layer| layer.kv_heads == first)
            .then_some(first)
    }

    /// The widest key/value heads of any layer.
    #[must_use]
    pub fn widest_kv_heads(&self) -> u32 {
        self.layers
            .iter()
            .map(|layer| layer.kv_heads)
            .max()
            .unwrap_or(0)
    }

    /// The full layers' head width, where there is one.
    fn full_head_width(&self) -> Option<u32> {
        self.layers
            .iter()
            .find(|layer| layer.attention == GEMMA4_FULL_ATTENTION)
            .map(|layer| layer.head_width)
    }

    /// **Admits a block the amendment describes**: every count positive and bounded, the query heads a multiple of the
    /// key/value heads, the window inside the context, each float finite and positive, the embedding scale
    /// `sqrt(hidden)` rounded to `bfloat16`, and a per-layer table whose owning layers come first, each owning layer its
    /// own producer, each shared layer reading the last owning layer of its own attention, one head width per attention.
    pub fn admit(&self) -> ExecutionArtifactResult<()> {
        let layers = u32::try_from(self.layers.len()).unwrap_or(u32::MAX);
        if self.hidden == 0
            || self.hidden > MAX_WIDTH
            || layers == 0
            || layers > MAX_LAYERS
            || self.query_heads == 0
            || self.vocabulary == 0
            || self.vocabulary > MAX_VOCABULARY
            || self.context == 0
            || self.context > MAX_CONTEXT
            || self.sliding_window == 0
            || self.sliding_window > self.context
            || self.per_layer_input > MAX_WIDTH
        {
            return Err(refusal("the Gemma 4 text block is not a Gemma 4 geometry"));
        }
        for bits in [
            self.sliding_rope_base_bits,
            self.full_rope_base_bits,
            self.soft_cap_bits,
            self.epsilon_bits,
        ] {
            let value = f32::from_bits(bits);
            if !(value.is_finite() && value > 0.0) {
                return Err(refusal(
                    "a Gemma 4 text block constant is not finite and positive",
                ));
            }
        }
        if self.embedding_scale_bits != gemma4_embedding_scale_bits(self.hidden) {
            return Err(refusal(
                "the Gemma 4 embedding scale is not sqrt(hidden) rounded to bfloat16",
            ));
        }
        let owning = self.owning_layers() as usize;
        // one head width, one key/value head count and one value road an attention
        let mut widths = [None::<(u32, u32, u32)>; 2];
        for (index, layer) in self.layers.iter().enumerate() {
            let kind = match layer.attention {
                GEMMA4_SLIDING_ATTENTION => 0,
                GEMMA4_FULL_ATTENTION => 1,
                _ => return Err(refusal("a Gemma 4 layer's attention is unknown")),
            };
            if layer.feed_forward == 0
                || layer.feed_forward > MAX_WIDTH
                || layer.head_width == 0
                || layer.head_width > MAX_WIDTH
                || !layer.head_width.is_multiple_of(2)
                || layer.kv_heads == 0
                || !self.query_heads.is_multiple_of(layer.kv_heads)
                || !matches!(layer.values, GEMMA4_VALUES_OWN | GEMMA4_VALUES_FROM_KEYS)
                || (layer.values == GEMMA4_VALUES_FROM_KEYS && kind != 1)
            {
                return Err(refusal("a Gemma 4 layer's widths are not admitted"));
            }
            let figures = (layer.head_width, layer.kv_heads, layer.values);
            match widths.get_mut(kind) {
                Some(slot @ None) => *slot = Some(figures),
                Some(Some(held)) if *held == figures => {}
                _ => {
                    return Err(refusal(
                        "a Gemma 4 attention has more than one head width, key/value head count or value road",
                    ));
                }
            }
            let expected = if index < owning {
                index
            } else {
                (0..owning)
                    .rev()
                    .find(|earlier| {
                        self.layers
                            .get(*earlier)
                            .is_some_and(|it| it.attention == layer.attention)
                    })
                    .ok_or_else(|| {
                        refusal("a shared Gemma 4 layer's attention has no owning layer")
                    })?
            };
            if layer.producer as usize != expected {
                return Err(refusal(
                    "a Gemma 4 layer does not read the last owning layer of its attention",
                ));
            }
        }
        Ok(())
    }

    /// **The key/value layers the block's table states** (slice 4): each layer sliding (the windowed kind, the block's
    /// window) or full, the first [`Gemma4Metadata::owning_layers`] owning their keys and values of `kv_heads` heads of
    /// their kind's width, every later one reading the last owning layer of its kind. Each kind rotates every pair of its
    /// head: the full layers' factors (`rope_freqs`, a weight, not a block word) leave 64 of E2B's 256 pairs turning and
    /// the rest at an angle of about `10^-30`, which the CPU oracle turns as llama.cpp does, so the statement is the
    /// definition's.
    ///
    /// # Errors
    ///
    /// A block [`Gemma4Metadata::admit`] refuses, or one past the layout's bounds.
    pub fn kv_layout(&self) -> ExecutionArtifactResult<KvLayout> {
        self.admit()?;
        let kind = |attention: u32, window: Option<usize>| {
            self.layers
                .iter()
                .find(|layer| layer.attention == attention)
                .map(|layer| {
                    let head = layer.head_width as usize;
                    AttentionWidths {
                        kv_elements: layer.kv_heads as usize * head,
                        head_dim: head,
                        rotated_pairs: head / 2,
                        window,
                    }
                })
        };
        let sliding = kind(GEMMA4_SLIDING_ATTENTION, Some(self.sliding_window as usize));
        let full = kind(GEMMA4_FULL_ATTENTION, None);
        // a kind no layer has takes the other's figures: no layer reads them
        let (sliding, full) = match (sliding, full) {
            (Some(sliding), Some(full)) => (sliding, full),
            (Some(sliding), None) => (
                sliding,
                AttentionWidths {
                    window: None,
                    ..sliding
                },
            ),
            (None, Some(full)) => (
                AttentionWidths {
                    window: Some(self.sliding_window as usize),
                    ..full
                },
                full,
            ),
            (None, None) => return Err(refusal("the Gemma 4 text block has no layer")),
        };
        let windowed: Vec<bool> = self
            .layers
            .iter()
            .map(|layer| layer.attention == GEMMA4_SLIDING_ATTENTION)
            .collect();
        KvLayout::new(&windowed, self.owning_layers() as usize, sliding, full)
            .ok_or_else(|| refusal("the Gemma 4 per-layer table is not a key/value layout"))
    }

    /// **The model shape the block determines**: the per-layer table as its [`KvLayout`]
    /// ([`Gemma4Metadata::kv_layout`]), which is what a pool and a working set are priced by (E2B: 15 owning layers,
    /// 12 sliding of 256 and 3 full of 512, 4,608 key/value elements a position), and beside it the widest of each
    /// per-layer figure, which `ModelShapeRepr` carries across the Plugin ABI and a backend recognises the closed shape
    /// by: the widest feed-forward and head, the full layers' rotary base (the sliding layers' where there is no full
    /// layer), no recurrence. The widest figures are never a price (35 layers of 512 would over-state E2B 3.9 times).
    pub fn model_shape(&self) -> ExecutionArtifactResult<ModelShape> {
        self.admit()?;
        let head_dim = self
            .layers
            .iter()
            .map(|layer| layer.head_width)
            .max()
            .unwrap_or(0) as usize;
        let rope_base = if self.has_full_layer() {
            self.full_rope_base_bits
        } else {
            self.sliding_rope_base_bits
        };
        Ok(ModelShape {
            kv_layout: Some(self.kv_layout()?),
            moe: None,
            stream: None,
            layers: self.layers.len(),
            hidden: self.hidden as usize,
            feed_forward: self
                .layers
                .iter()
                .map(|layer| layer.feed_forward)
                .max()
                .unwrap_or(0) as usize,
            query_heads: self.query_heads as usize,
            kv_heads: self.widest_kv_heads() as usize,
            head_dim,
            // the widest heads times the widest head, as `ModelShapeRepr` holds its figures (never a price: the 12B's 8
            // sliding heads of 256 and 1 full head of 512 state 4,096 where no layer holds more than 2,048)
            kv_elements: self.widest_kv_heads() as usize * head_dim,
            rotary_dim: head_dim,
            rope_base: f32::from_bits(rope_base),
            epsilon: f32::from_bits(self.epsilon_bits),
            context: self.context as usize,
            vocabulary: self.vocabulary as usize,
            recurrence: None,
        })
    }

    fn header(&self) -> [u32; HEADER_WORDS] {
        [
            self.hidden,
            u32::try_from(self.layers.len()).unwrap_or(u32::MAX),
            self.query_heads,
            self.vocabulary,
            self.context,
            self.sliding_window,
            self.per_layer_input,
            self.sliding_rope_base_bits,
            self.full_rope_base_bits,
            self.soft_cap_bits,
            self.embedding_scale_bits,
            self.epsilon_bits,
        ]
    }

    fn words(&self) -> impl Iterator<Item = u32> + '_ {
        self.header()
            .into_iter()
            .chain(self.layers.iter().flat_map(|layer| {
                [
                    layer.attention,
                    layer.producer,
                    layer.feed_forward,
                    layer.head_width,
                    layer.kv_heads,
                    layer.values,
                ]
            }))
    }

    /// The block's words as little-endian bytes, in wire order (a snapshot hash covers them).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.words().flat_map(u32::to_le_bytes).collect()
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
        let [
            hidden,
            layer_count,
            query_heads,
            vocabulary,
            context,
            sliding_window,
            per_layer_input,
            sliding_rope_base_bits,
            full_rope_base_bits,
            soft_cap_bits,
            embedding_scale_bits,
            epsilon_bits,
        ] = header;
        if layer_count == 0 || layer_count > MAX_LAYERS {
            return Err(refusal("the Gemma 4 text block's layer count is invalid"));
        }
        let mut layers = Vec::with_capacity(layer_count as usize);
        for _ in 0..layer_count {
            layers.push(Gemma4Layer {
                attention: reader.u32()?,
                producer: reader.u32()?,
                feed_forward: reader.u32()?,
                head_width: reader.u32()?,
                kv_heads: reader.u32()?,
                values: reader.u32()?,
            });
        }
        Ok(Self {
            hidden,
            query_heads,
            vocabulary,
            context,
            sliding_window,
            per_layer_input,
            sliding_rope_base_bits,
            full_rope_base_bits,
            soft_cap_bits,
            embedding_scale_bits,
            epsilon_bits,
            layers,
        })
    }

    /// The block's encoded length: the header's words and six words a layer.
    #[must_use]
    pub fn encoded_len(&self) -> usize {
        (HEADER_WORDS + LAYER_WORDS * self.layers.len()) * 4
    }
}

/// The suffixes of every layer's tensors.
const LAYER_SUFFIXES: [&str; 11] = [
    "attn_norm.weight",
    "attn_output.weight",
    "attn_q.weight",
    "attn_q_norm.weight",
    "ffn_down.weight",
    "ffn_gate.weight",
    "ffn_norm.weight",
    "ffn_up.weight",
    "layer_output_scale.weight",
    "post_attention_norm.weight",
    "post_ffw_norm.weight",
];

/// The suffixes of a layer's per-layer input tensors, which a model with no per-layer input does not carry.
const PER_LAYER_SUFFIXES: [&str; 3] = ["inp_gate.weight", "post_norm.weight", "proj.weight"];

/// The suffixes of an owning layer's key tensors, which a shared layer does not carry.
const OWNING_SUFFIXES: [&str; 2] = ["attn_k.weight", "attn_k_norm.weight"];

/// The value projection of an owning layer whose values are its own.
const VALUE_SUFFIX: &str = "attn_v.weight";

/// The tensors outside the layers every model carries, `rope_freqs` beside them where a layer is full.
const MODEL_TENSORS: [&str; 2] = ["output_norm.weight", "token_embd.weight"];

/// The tensors outside the layers of a model with a per-layer input.
const PER_LAYER_MODEL_TENSORS: [&str; 3] = [
    "per_layer_model_proj.weight",
    "per_layer_proj_norm.weight",
    GEMMA4_TABLE_SOURCE,
];

/// The full layers' rotary factors, one `F32` a frequency pair of a full head.
const ROTARY_FACTORS: &str = "rope_freqs.weight";

/// **Every source name the block determines**, in byte order (the order the metadata holds them): eleven a layer, three
/// more a layer where the model has a per-layer input, two more an owning layer and its value projection where its
/// values are its own, and the model's own.
#[must_use]
pub fn gemma4_source_names(block: &Gemma4Metadata) -> Vec<String> {
    let owning = block.owning_layers();
    let per_layer = block.has_per_layer_input();
    let mut names = Vec::with_capacity(
        block.layers.len() * (LAYER_SUFFIXES.len() + PER_LAYER_SUFFIXES.len())
            + owning as usize * 3
            + MODEL_TENSORS.len()
            + PER_LAYER_MODEL_TENSORS.len()
            + 1,
    );
    for (layer, row) in (0_u32..).zip(&block.layers) {
        for suffix in LAYER_SUFFIXES {
            names.push(format!("blk.{layer}.{suffix}"));
        }
        if per_layer {
            for suffix in PER_LAYER_SUFFIXES {
                names.push(format!("blk.{layer}.{suffix}"));
            }
        }
        if layer < owning {
            for suffix in OWNING_SUFFIXES {
                names.push(format!("blk.{layer}.{suffix}"));
            }
            if row.values == GEMMA4_VALUES_OWN {
                names.push(format!("blk.{layer}.{VALUE_SUFFIX}"));
            }
        }
    }
    names.extend(MODEL_TENSORS.iter().map(|name| (*name).to_owned()));
    if per_layer {
        names.extend(
            PER_LAYER_MODEL_TENSORS
                .iter()
                .map(|name| (*name).to_owned()),
        );
    }
    if block.has_full_layer() {
        names.push(ROTARY_FACTORS.to_owned());
    }
    names.sort_unstable();
    names
}

/// **A source's dimensions (GGUF order, innermost first) and its encoding**, as the block determines them: a matrix
/// `[inputs, outputs]` and a table `[width, rows]`, every layer matrix `Q4_0`, the two token tables `Q6_K`, the
/// per-layer input projection `F16`, every vector `F32`.
///
/// # Errors
///
/// A name the block does not determine.
pub fn gemma4_source_tensor(
    block: &Gemma4Metadata,
    name: &str,
) -> ExecutionArtifactResult<(Vec<u64>, u32)> {
    let hidden = u64::from(block.hidden);
    let per_layer = u64::from(block.per_layer_input);
    let layers = block.layers.len() as u64;
    let not_canonical = || refusal("a Gemma 4 source name is not canonical");
    let with_input = block.has_per_layer_input();
    Ok(match name {
        "token_embd.weight" => (vec![hidden, u64::from(block.vocabulary)], GEMMA4_Q6_K),
        GEMMA4_TABLE_SOURCE | "per_layer_model_proj.weight" | "per_layer_proj_norm.weight"
            if !with_input =>
        {
            return Err(not_canonical());
        }
        GEMMA4_TABLE_SOURCE => (
            vec![layers * per_layer, u64::from(block.vocabulary)],
            GEMMA4_Q6_K,
        ),
        "per_layer_model_proj.weight" => (vec![hidden, layers * per_layer], GEMMA4_F16),
        "per_layer_proj_norm.weight" => (vec![per_layer], GEMMA4_F32),
        "output_norm.weight" => (vec![hidden], GEMMA4_F32),
        ROTARY_FACTORS => (
            vec![u64::from(
                block.full_head_width().ok_or_else(not_canonical)? / 2,
            )],
            GEMMA4_F32,
        ),
        _ => {
            let (index, suffix) = name
                .strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'))
                .and_then(|(text, suffix)| {
                    text.parse::<u32>()
                        .ok()
                        .filter(|index| index.to_string() == text)
                        .map(|index| (index, suffix))
                })
                .ok_or_else(not_canonical)?;
            let layer = block.layers.get(index as usize).ok_or_else(not_canonical)?;
            let owns = layer.producer == index;
            let head = u64::from(layer.head_width);
            let queries = u64::from(block.query_heads) * head;
            let keys = u64::from(layer.kv_heads) * head;
            let feed_forward = u64::from(layer.feed_forward);
            let own_values = owns && layer.values == GEMMA4_VALUES_OWN;
            match suffix {
                "inp_gate.weight" | "proj.weight" | "post_norm.weight" if !with_input => {
                    return Err(not_canonical());
                }
                "attn_q.weight" => (vec![hidden, queries], GEMMA4_Q4_0),
                "attn_k.weight" if owns => (vec![hidden, keys], GEMMA4_Q4_0),
                "attn_v.weight" if own_values => (vec![hidden, keys], GEMMA4_Q4_0),
                "attn_output.weight" => (vec![queries, hidden], GEMMA4_Q4_0),
                "ffn_gate.weight" | "ffn_up.weight" => (vec![hidden, feed_forward], GEMMA4_Q4_0),
                "ffn_down.weight" => (vec![feed_forward, hidden], GEMMA4_Q4_0),
                "inp_gate.weight" => (vec![hidden, per_layer], GEMMA4_Q4_0),
                "proj.weight" => (vec![per_layer, hidden], GEMMA4_Q4_0),
                "attn_q_norm.weight" => (vec![head], GEMMA4_F32),
                "attn_k_norm.weight" if owns => (vec![head], GEMMA4_F32),
                "layer_output_scale.weight" => (vec![1], GEMMA4_F32),
                // an NVFP4 feed-forward matrix's global scale and its activations' static one (profile version 4,
                // ModelOpt's release): one `f32` multiplier each, beside the matrix
                "ffn_gate.scale"
                | "ffn_up.scale"
                | "ffn_down.scale"
                | "ffn_gate.input_scale"
                | "ffn_up.input_scale"
                | "ffn_down.input_scale" => (vec![1], GEMMA4_F32),
                "attn_norm.weight"
                | "post_attention_norm.weight"
                | "ffn_norm.weight"
                | "post_ffw_norm.weight"
                | "post_norm.weight" => (vec![hidden], GEMMA4_F32),
                _ => return Err(not_canonical()),
            }
        }
    })
}

/// **Where a source lands, as the file stores it** ([`gemma4_stored`]): its span, rows, columns, groups and group
/// shift, block bytes, alignment, length and destination encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gemma4Placement {
    pub span: u32,
    pub rows: u64,
    pub columns: u64,
    pub groups: u64,
    pub group_shift: u32,
    pub block_bytes: u32,
    pub alignment: u64,
    pub length: u64,
    pub encoding: u32,
}

/// **A tensor the block names, as the file stores it** (profile version 2): kept in the block's own encoding
/// ([`gemma4_destination`]); a vector the block keeps as `F32` stored `BF16`, kept so; or a matrix stored as MLX
/// affine (code 184, its scales' dimensions `scales`) in the affine resident layout (code 185, ADR-0016 amendment of
/// 2026-10-07): 128-column steps, rows interleaved in 32s, no padding row (its rows whole multiples of 128), exact.
///
/// # Errors
///
/// A name the block does not determine, or a tensor that is none of the three.
pub(crate) fn gemma4_stored(
    block: &Gemma4Metadata,
    name: &str,
    stored_dimensions: &[u64],
    stored: u32,
    scales: Option<&[u64]>,
) -> ExecutionArtifactResult<Gemma4Placement> {
    let (dimensions, encoding) = gemma4_source_tensor(block, name)?;
    if stored == encoding && stored_dimensions == dimensions.as_slice() {
        let (span, rows, columns, block_bytes, alignment, length) =
            gemma4_destination(name, &dimensions, encoding)?;
        return Ok(Gemma4Placement {
            span,
            rows,
            columns,
            groups: 0,
            group_shift: 0,
            block_bytes,
            alignment,
            length,
            encoding,
        });
    }
    match (encoding, stored, dimensions.as_slice(), scales) {
        (GEMMA4_F32, GEMMA4_BF16, [count], None) if stored_dimensions == dimensions.as_slice() => {
            Ok(Gemma4Placement {
                span: CONSTANTS_SPAN_KIND,
                rows: *count,
                columns: 1,
                groups: 0,
                group_shift: 0,
                block_bytes: 2,
                alignment: 2,
                length: count
                    .checked_mul(2)
                    .ok_or_else(|| refusal("a Gemma 4 tensor's length overflows"))?,
                encoding: GEMMA4_BF16,
            })
        }
        (_, MLX_AFFINE_SOURCE, [columns, rows], Some(scales))
            if encoding != GEMMA4_F32 && stored_dimensions.get(1) == Some(rows) =>
        {
            let setting = super::affine_setting(*columns, stored_dimensions, scales)?;
            if !rows.is_multiple_of(crate::AFFINE_ROW_PADDING as u64) {
                return Err(refusal(
                    "a Gemma 4 affine matrix's rows are not whole multiples of 128",
                ));
            }
            let rows_usize =
                usize::try_from(*rows).map_err(|_| refusal("a Gemma 4 tensor's rows overflow"))?;
            let columns_usize = usize::try_from(*columns)
                .map_err(|_| refusal("a Gemma 4 tensor's columns overflow"))?;
            let length = setting.tensor_bytes(rows_usize, columns_usize)? as u64;
            Ok(Gemma4Placement {
                span: WEIGHTS_SPAN_KIND,
                rows: *rows,
                columns: *columns,
                groups: rows / crate::INTERLEAVE_ROWS as u64,
                group_shift: 5,
                block_bytes: setting.step_bytes() as u32,
                alignment: if name == GEMMA4_TABLE_SOURCE {
                    TABLE_ALIGNMENT
                } else {
                    WEIGHT_ALIGNMENT
                },
                length,
                encoding: MLX_AFFINE_RESIDENT,
            })
        }
        // version 3 (ADR-0012 amendment of 2026-12-07, AMD's Quark MXFP4 release): a matrix stored as ggml `MXFP4`
        // blocks (code 180, the release's E2M1 codes and E8M0 scales as the door lays them) in the MXFP4 resident layout
        // (code 95), and a word table stored `BF16` in the BF16 resident layout (code 71): 256-column steps, rows
        // interleaved in 32s, no padding row (its rows whole multiples of 128), every code and scale kept; version 4
        // (ADR-0012 amendment of 2026-12-11, NVIDIA's ModelOpt NVFP4 release): a matrix stored as ggml `NVFP4` blocks
        // (code 5, the release's E2M1 codes and E4M3 group scales as the door lays them) in the NVFP4 resident layout
        // (code 5), and a layer matrix the release keeps in 16 bits (its attention) `BF16` resident like the table
        (
            expected,
            stored @ (MXFP4_SOURCE | NVFP4_RESIDENT | GEMMA4_BF16),
            [columns, rows],
            None,
        ) if expected != GEMMA4_F32
            && stored_dimensions == dimensions.as_slice()
            && name != GEMMA4_TABLE_SOURCE =>
        {
            if !rows.is_multiple_of(crate::AFFINE_ROW_PADDING as u64)
                || !columns.is_multiple_of(crate::BLOCK_ELEMENTS as u64)
            {
                return Err(refusal(
                    "a Gemma 4 resident matrix's rows are not whole multiples of 128, or its columns of 256",
                ));
            }
            let (encoding, step) = match stored {
                MXFP4_SOURCE => (MXFP4_RESIDENT, crate::MXFP4_STEP_BYTES as u64),
                NVFP4_RESIDENT => (NVFP4_RESIDENT, crate::transcode::NVFP4_STEP_BYTES as u64),
                _ => (BF16_RESIDENT, crate::BF16_STEP_BYTES as u64),
            };
            let length = (columns / crate::BLOCK_ELEMENTS as u64)
                .checked_mul(step)
                .and_then(|row| row.checked_mul(*rows))
                .ok_or_else(|| refusal("a Gemma 4 tensor's length overflows"))?;
            Ok(Gemma4Placement {
                span: WEIGHTS_SPAN_KIND,
                rows: *rows,
                columns: *columns,
                groups: rows / crate::INTERLEAVE_ROWS as u64,
                group_shift: 5,
                block_bytes: step as u32,
                alignment: WEIGHT_ALIGNMENT,
                length,
                encoding,
            })
        }
        _ => Err(refusal(
            "a Gemma 4 tensor is not the block's dimensions in an encoding the profile keeps",
        )),
    }
}

/// **An affine sidecar's place**: its codes' encoding, no bytes of its own (its scales or biases are written into its
/// codes' steps), in the weights span.
const fn sidecar_placement() -> Gemma4Placement {
    Gemma4Placement {
        span: WEIGHTS_SPAN_KIND,
        rows: 0,
        columns: 0,
        groups: 0,
        group_shift: 0,
        block_bytes: 0,
        alignment: WEIGHT_ALIGNMENT,
        length: 0,
        encoding: MLX_AFFINE_RESIDENT,
    }
}

/// **The bytes a source holds as stored**: an affine matrix's code words, a sidecar's values in its own type, every
/// other source its placement's length (kept as stored).
fn stored_length(
    source_dimensions: &[u64],
    stored: u32,
    placement: &Gemma4Placement,
) -> Option<u64> {
    let elements = || {
        source_dimensions
            .iter()
            .try_fold(1_u64, |total, dimension| total.checked_mul(*dimension))
    };
    match stored {
        MLX_AFFINE_SOURCE => elements()?.checked_mul(4),
        _ if placement.encoding == MLX_AFFINE_RESIDENT => {
            elements()?.checked_mul(if stored == GEMMA4_F32 { 4 } else { 2 })
        }
        _ => Some(placement.length),
    }
}

/// **The names of a source list's affine sidecars**: the scales and biases of every matrix stored as MLX affine.
fn sidecar_names(sources: &[ResidentMetadataSource]) -> ExecutionArtifactResult<Vec<String>> {
    let mut names = Vec::new();
    for source in sources
        .iter()
        .filter(|source| source.source_encoding == MLX_AFFINE_SOURCE)
    {
        let (scales, biases) = super::affine_sidecar_names(&source.name)
            .ok_or_else(|| refusal("an affine Gemma 4 record is not a matrix"))?;
        names.push(scales);
        names.push(biases);
    }
    Ok(names)
}

/// **The names of an NVFP4 matrix's companions** (profile version 4, ADR-0012 amendment of 2026-12-11): its global scale
/// `<m>.scale`, always, and its activations' static scale `<m>.input_scale` where `present` names it.
fn nvfp4_companion_names(matrix: &str, present: impl Fn(&str) -> bool) -> Vec<String> {
    let stem = matrix.strip_suffix(".weight").unwrap_or(matrix);
    let input = format!("{stem}.input_scale");
    let mut names = vec![format!("{stem}.scale")];
    if present(&input) {
        names.push(input);
    }
    names
}

/// **The companions of a source list's NVFP4 matrices** ([`nvfp4_companion_names`]).
fn companion_names(sources: &[ResidentMetadataSource]) -> Vec<String> {
    sources
        .iter()
        .filter(|source| source.source_encoding == NVFP4_RESIDENT)
        .flat_map(|source| {
            nvfp4_companion_names(&source.name, |name| {
                sources.iter().any(|other| other.name == name)
            })
        })
        .collect()
}

/// **The scales' dimensions of the affine codes record `codes`** in `sources`.
fn scales_of<'a>(
    sources: &'a [ResidentMetadataSource],
    codes: &str,
) -> ExecutionArtifactResult<&'a [u64]> {
    let (scales, biases) = super::affine_sidecar_names(codes)
        .ok_or_else(|| refusal("an affine Gemma 4 record is not a matrix"))?;
    let find = |name: &str| sources.iter().find(|source| source.name == name);
    match (find(&scales), find(&biases)) {
        (Some(scales), Some(biases))
            if scales.source_dimensions == biases.source_dimensions
                && scales.source_encoding == biases.source_encoding
                && matches!(
                    scales.source_encoding,
                    GEMMA4_F32 | GEMMA4_BF16 | GEMMA4_F16
                ) =>
        {
            Ok(&scales.source_dimensions)
        }
        _ => Err(refusal(
            "an affine Gemma 4 matrix lacks its scales and biases of one type and shape",
        )),
    }
}

/// **An encoding's block**: `(values, bytes)` of one block of a row.
const fn encoding_block(encoding: u32) -> Option<(u64, u64)> {
    match encoding {
        GEMMA4_F32 => Some((1, 4)),
        GEMMA4_F16 => Some((1, 2)),
        GEMMA4_Q6_K => Some((256, 210)),
        GEMMA4_Q4_0 => Some((32, tenta_core_types::encoding_code::Q4_0_BLOCK_BYTES as u64)),
        _ => None,
    }
}

/// **Where a source lands**, kept as stored: `(span, rows, columns, block bytes, alignment, length)`. A matrix (two
/// dimensions) is its last dimension's rows of its first, row-major in the weights span on a 256-byte boundary (the
/// per-layer token table on a 4 KiB page), its rows whole blocks of its encoding; a vector is an `F32` constant of
/// `count` rows of one.
///
/// # Errors
///
/// An encoding the profile does not keep, a row that is not whole blocks, a vector that is not `F32`, or a tensor of
/// another rank.
pub fn gemma4_destination(
    name: &str,
    dimensions: &[u64],
    encoding: u32,
) -> ExecutionArtifactResult<(u32, u64, u64, u32, u64, u64)> {
    let (values, bytes) =
        encoding_block(encoding).ok_or_else(|| refusal("a Gemma 4 encoding is not kept"))?;
    match dimensions {
        [count] if encoding == GEMMA4_F32 && *count > 0 => Ok((
            CONSTANTS_SPAN_KIND,
            *count,
            1,
            4,
            4,
            count
                .checked_mul(4)
                .ok_or_else(|| refusal("a Gemma 4 tensor's length overflows"))?,
        )),
        [columns, rows]
            if encoding != GEMMA4_F32
                && *columns > 0
                && *rows > 0
                && columns.is_multiple_of(values) =>
        {
            let length = (columns / values)
                .checked_mul(bytes)
                .and_then(|row| row.checked_mul(*rows))
                .ok_or_else(|| refusal("a Gemma 4 tensor's length overflows"))?;
            let alignment = if name == GEMMA4_TABLE_SOURCE {
                TABLE_ALIGNMENT
            } else {
                WEIGHT_ALIGNMENT
            };
            Ok((
                WEIGHTS_SPAN_KIND,
                *rows,
                *columns,
                bytes as u32,
                alignment,
                length,
            ))
        }
        _ => Err(refusal(
            "a Gemma 4 tensor is not a vector or matrix its encoding keeps",
        )),
    }
}

/// Destination spans copied as 16-byte quads by the layered text weight loader.
/// Constants, the vocabulary and the per-layer input table never occupy a layer slot.
///
/// # Errors
/// A source outside the declared layers or arena, or a copy end past a word.
pub fn layered_copy_spans(
    metadata: &ResidentMetadata,
) -> ExecutionArtifactResult<Vec<Option<(u64, u64)>>> {
    let (layers, arena) = if let Some(block) = &metadata.muse_glimmer {
        (block.layers.len(), super::muse_glimmer_layout(metadata)?.0)
    } else if let Some(block) = &metadata.gemma4 {
        (block.layers.len(), gemma4_layout(metadata)?.0)
    } else {
        return Err(refusal("layer copies require Gemma 4 or Muse metadata"));
    };
    let mut spans: Vec<Option<(u64, u64)>> = vec![None; layers];
    for source in &metadata.sources {
        if source.destination_span != WEIGHTS_SPAN_KIND || source.destination_length == 0 {
            continue;
        }
        let offset = source.destination_offset;
        let end = offset
            .checked_add(source.destination_length)
            .filter(|&end| end <= arena)
            .ok_or_else(|| refusal("layered weight past its arena"))?;
        let Some(name) = source.name.strip_prefix("blk.") else {
            continue;
        };
        let index = name
            .split_once('.')
            .and_then(|(number, _)| number.parse::<usize>().ok())
            .ok_or_else(|| refusal("invalid layer number in weight source"))?;
        let span = spans
            .get_mut(index)
            .ok_or_else(|| refusal("weight past the declared layers"))?;
        let lo = offset - offset % 16;
        let hi = end
            .checked_next_multiple_of(16)
            .ok_or_else(|| refusal("layer copy end overflow"))?;
        *span = Some(span.map_or((lo, hi), |(first, last)| (first.min(lo), last.max(hi))));
    }
    Ok(spans)
}

/// The widest layer's copied span on whole pages.
///
/// # Errors
/// An invalid layer span or a page rounding overflow.
pub fn layered_slot_bytes(metadata: &ResidentMetadata, page: u64) -> ExecutionArtifactResult<u64> {
    layered_copy_spans(metadata)?
        .into_iter()
        .flatten()
        .map(|(lo, hi)| hi - lo)
        .max()
        .unwrap_or(0)
        .checked_next_multiple_of(page)
        .ok_or_else(|| refusal("invalid layer slot alignment or size"))
}

/// **Where a source stands in the constructor order**: a layer's query, key and value matrices first and in that
/// order, so the three lie back to back in the weights span as one plane of their rows (a backend may read them as
/// one product), then the layer's other tensors in name order; the layers and the model's own tensors in name order.
fn constructor_key(name: &str) -> (&str, u8, &str) {
    let Some(rest) = name.strip_prefix("blk.") else {
        return (name, 3, name);
    };
    let Some(dot) = rest.find('.') else {
        return (name, 3, name);
    };
    let (prefix, suffix) = name.split_at("blk.".len() + dot + 1);
    let rank = match suffix {
        "attn_q.weight" => 0,
        "attn_k.weight" => 1,
        "attn_v.weight" => 2,
        _ => 3,
    };
    (prefix, rank, name)
}

/// **The constructor layout of `sources`** (held in name order) **in the constructor order** ([`constructor_key`]):
/// every matrix but the per-layer token table at the weights cursor, each rounded up to 256 bytes after; then the
/// table on the next 4 KiB page, the weights span's last tensor; every constant at the constants cursor, back to back.
/// Answers each source's expected destination offset, in the sources' own order, and the layout.
fn constructor_offsets(
    sources: &[ResidentMetadataSource],
) -> ExecutionArtifactResult<(Vec<u64>, ConstructorLayout)> {
    let mut offsets = vec![0_u64; sources.len()];
    let (mut weights, mut constants) = (0_u64, 0_u64);
    let mut table = None;
    let mut order: Vec<(usize, &ResidentMetadataSource)> = sources.iter().enumerate().collect();
    order.sort_by(|left, right| constructor_key(&left.1.name).cmp(&constructor_key(&right.1.name)));
    let mut place = |index: usize, offset: u64| -> ExecutionArtifactResult<()> {
        *offsets
            .get_mut(index)
            .ok_or_else(|| refusal("a source past its list"))? = offset;
        Ok(())
    };
    for (index, source) in order {
        if source.destination_span == WEIGHTS_SPAN_KIND {
            if source.name == GEMMA4_TABLE_SOURCE {
                table = Some((index, source.destination_length));
                continue;
            }
            place(index, weights)?;
            weights = align_up(
                weights
                    .checked_add(source.destination_length)
                    .ok_or_else(|| refusal("weight cursor overflow"))?,
                WEIGHT_ALIGNMENT,
            )?;
        } else {
            // each constant at its own alignment: a release's `BF16` vectors leave the cursor on two bytes past an `F32`
            // word after an odd count of scalars (a GGUF file's constants are all `F32`, so this moves none of them)
            constants = align_up(constants, source.destination_alignment.max(1))?;
            place(index, constants)?;
            constants = constants
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("constants offset overflow"))?;
        }
    }
    if let Some((index, length)) = table {
        let at = align_up(weights, TABLE_ALIGNMENT)?;
        place(index, at)?;
        weights = align_up(
            at.checked_add(length)
                .ok_or_else(|| refusal("weight cursor overflow"))?,
            WEIGHT_ALIGNMENT,
        )?;
    }
    Ok((
        offsets,
        ConstructorLayout {
            weight_length: weights,
            metadata_offset: align_up(constants, METADATA_ALIGNMENT)?,
        },
    ))
}

/// **One weights part of a Gemma 4 arena** (decision 5): its name and the bytes of the weights span it covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4WeightPart {
    /// [`GEMMA4_WEIGHTS_PART`] or [`GEMMA4_TABLE_PART`].
    pub name: &'static str,
    pub offset: u64,
    pub length: u64,
    /// **The bytes a gather reads of it a row** (a token's row of the per-layer token table); zero for the part read
    /// as matrices. `tenta_placement_host::place_gather_part` prices a pass's gathered rows by it (written and tested; no
    /// planner calls it until slices 5 to 7).
    pub row_bytes: u64,
}

/// **The two weights parts of laid-out Gemma 4 metadata**, in arena order: every matrix but the per-layer token table,
/// then the table, the span's tail from its page to the span's end, with the bytes of one of its rows. The table is a
/// gather part (decision 5): `tenta_placement_host::place_gather_part` is the rule that sends it to host memory first and
/// whole when the card cannot hold the arena and prices a pass's gathered rows; it is written and tested, no planner
/// calls it yet, and the backends adopt it in slices 5 to 7. A model with no per-layer input has no table: its table part
/// is empty, at the span's end.
///
/// # Errors
///
/// Metadata whose per-layer token table is not whole rows in the weights span, or a model with a per-layer input and no
/// table.
pub fn gemma4_weight_parts(
    metadata: &ResidentMetadata,
) -> ExecutionArtifactResult<[Gemma4WeightPart; 2]> {
    let (offsets, layout) = constructor_offsets(&metadata.sources)?;
    if metadata
        .gemma4
        .as_ref()
        .is_some_and(|block| !block.has_per_layer_input())
    {
        return Ok([
            Gemma4WeightPart {
                name: GEMMA4_WEIGHTS_PART,
                offset: 0,
                length: layout.weight_length,
                row_bytes: 0,
            },
            Gemma4WeightPart {
                name: GEMMA4_TABLE_PART,
                offset: layout.weight_length,
                length: 0,
                row_bytes: 0,
            },
        ]);
    }
    let (table, row_bytes) = metadata
        .sources
        .iter()
        .zip(&offsets)
        .find(|(source, _)| {
            source.name == GEMMA4_TABLE_SOURCE && source.destination_span == WEIGHTS_SPAN_KIND
        })
        .and_then(|(source, offset)| {
            let rows = u64::from(source.destination_rows);
            (rows > 0 && source.destination_length.is_multiple_of(rows))
                .then(|| (*offset, source.destination_length / rows))
        })
        .ok_or_else(|| {
            refusal("the Gemma 4 metadata holds no per-layer token table of whole rows")
        })?;
    Ok([
        Gemma4WeightPart {
            name: GEMMA4_WEIGHTS_PART,
            offset: 0,
            length: table,
            row_bytes: 0,
        },
        Gemma4WeightPart {
            name: GEMMA4_TABLE_PART,
            offset: table,
            length: layout.weight_length - table,
            row_bytes,
        },
    ])
}

/// The two regions of a decoder: prefill and decode, each over every layer with the key/value cache's state role.
fn regions(block: &Gemma4Metadata) -> Vec<ResidentRegionMetadata> {
    (0..2)
        .map(|ordinal| ResidentRegionMetadata {
            region_ordinal: ordinal,
            region_kind: ordinal,
            state_role: KV_STATE_ROLE,
            layer_start: 0,
            layer_count: block.layers.len() as u32,
        })
        .collect()
}

/// The index of the source named `name` in name-ordered `sources`.
fn index_of(sources: &[ResidentMetadataSource], name: &str) -> ExecutionArtifactResult<u32> {
    sources
        .iter()
        .position(|source| source.name == name)
        .and_then(|index| u32::try_from(index).ok())
        .ok_or_else(|| refusal("a Gemma 4 model tensor is missing"))
}

/// **Holds Gemma 4 text metadata to the amendment** and answers the constructor layout.
pub(super) fn validate_structure(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<ConstructorLayout> {
    let block = metadata
        .gemma4
        .as_ref()
        .ok_or_else(|| refusal("a Gemma 4 text manifest carries the Gemma 4 text block"))?;
    let kept = |encoding: u32| {
        formats.iter().any(|format| {
            format.source_encoding == encoding && format.destination_encoding == encoding
        })
    };
    if metadata.metadata_version != 10
        || metadata.speech.is_some()
        || metadata.voice.is_some()
        || metadata.vision.is_some()
        || metadata.audio.is_some()
        || metadata.moe.is_some()
        || metadata.routed_stream.is_some()
        || metadata.post_norm.is_some()
        || !metadata.attention_kinds.is_empty()
        || metadata.embedding_scale_bits != 1.0_f32.to_bits()
        || metadata.per_layer_input != 0
        || metadata.architecture_name != GEMMA4_ARCHITECTURE
        || metadata.schedule_class != GEMMA4_SCHEDULE_CLASS
        || metadata.shape != block.model_shape()?
        || formats.len()
            != 6 + crate::affine_format_recipes().len() + crate::mxfp4_format_recipes().len()
        || ![
            GEMMA4_F32,
            GEMMA4_BF16,
            GEMMA4_F16,
            GEMMA4_Q6_K,
            GEMMA4_Q4_0,
        ]
        .into_iter()
        .all(kept)
        || !crate::affine_format_recipes()
            .iter()
            .chain(&crate::mxfp4_format_recipes())
            .chain(&[crate::nvfp4_resident_recipe()])
            .all(|row| formats.contains(row))
        || !metadata.layers.is_empty()
        || metadata.regions != regions(block)
    {
        return Err(refusal("the Gemma 4 text metadata header is not canonical"));
    }
    if metadata.model_snapshot_hash != *context.expected_model_snapshot
        || context.manifest.is_some_and(|manifest| {
            manifest.profile != context.profile.descriptor()
                || metadata.schedule_class != manifest.schedule_class
        })
    {
        return Err(refusal("resident metadata identity is inconsistent"));
    }
    let sidecars = sidecar_names(&metadata.sources)?;
    let mut names = gemma4_source_names(block);
    names.extend(sidecars.iter().cloned());
    names.extend(companion_names(&metadata.sources));
    names.sort_unstable();
    if metadata.sources.len() != names.len() || metadata.sources.len() > MAX_SOURCES {
        return Err(refusal("the Gemma 4 source count does not match its block"));
    }
    if metadata.head_source_index != index_of(&metadata.sources, "token_embd.weight")?
        || metadata.embedding_source_index != metadata.head_source_index
        || metadata.output_norm_source_index != index_of(&metadata.sources, "output_norm.weight")?
    {
        return Err(refusal(
            "the Gemma 4 head, embedding or output norm index is not canonical",
        ));
    }
    let (offsets, layout) = constructor_offsets(&metadata.sources)?;
    let mut ranges = Vec::with_capacity(names.len());
    for ((source, name), offset) in metadata.sources.iter().zip(&names).zip(offsets) {
        if &source.name != name {
            return Err(refusal("the Gemma 4 source name set is not canonical"));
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
        let placement = if sidecars.contains(name) {
            if !matches!(
                source.source_encoding,
                GEMMA4_F32 | GEMMA4_BF16 | GEMMA4_F16
            ) {
                return Err(refusal("an affine Gemma 4 sidecar is not a float tensor"));
            }
            sidecar_placement()
        } else {
            let scales = (source.source_encoding == MLX_AFFINE_SOURCE)
                .then(|| scales_of(&metadata.sources, name))
                .transpose()?;
            gemma4_stored(
                block,
                name,
                &source.source_dimensions,
                source.source_encoding,
                scales,
            )?
        };
        if source.destination_encoding != placement.encoding
            || source.destination_span != placement.span
            || u64::from(source.destination_rows) != placement.rows
            || u64::from(source.destination_columns) != placement.columns
            || u64::from(source.destination_groups) != placement.groups
            || source.destination_group_shift != placement.group_shift
            || source.destination_row_padding != 0
            || source.destination_block_bytes != placement.block_bytes
            || source.destination_alignment != placement.alignment
            || source.destination_length != placement.length
            || Some(source.source_byte_length)
                != stored_length(
                    &source.source_dimensions,
                    source.source_encoding,
                    &placement,
                )
            || source.destination_offset != offset
        {
            return Err(refusal("the Gemma 4 source encoding or layout is invalid"));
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

/// **One tensor as the file holds it**: its name, where its payload is, its dimensions (GGUF order), its encoding (the
/// profile's code of the file's type) and the `tentaforge-model-source`/1 hash of its payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4SourceSpan {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub dimensions: Vec<u64>,
    pub encoding: u32,
    pub content_hash: ContentHash,
}

/// **The resident metadata of a Gemma 4 text file**: every source of `spans` held to the block's names, dimensions and
/// encodings, then placed in name order. The result still passes through [`ResidentMetadata::encode`], which checks
/// every rule again.
///
/// # Errors
///
/// A block the amendment does not admit, or a file whose tensors are not the block's set, dimensions or encodings.
pub fn gemma4_resident_metadata(
    block: Gemma4Metadata,
    model_snapshot_hash: ContentHash,
    source_artifact_hash: &ContentHash,
    spans: &[Gemma4SourceSpan],
) -> ExecutionArtifactResult<ResidentMetadata> {
    block.admit()?;
    let names = gemma4_source_names(&block);
    let find = |name: &str| {
        spans
            .iter()
            .find(|span| span.name == name)
            .ok_or_else(|| refusal("the file lacks a tensor the Gemma 4 text block names"))
    };
    let record = |span: &Gemma4SourceSpan,
                  placement: Gemma4Placement|
     -> ExecutionArtifactResult<ResidentMetadataSource> {
        if Some(span.length) != stored_length(&span.dimensions, span.encoding, &placement) {
            return Err(refusal("a Gemma 4 tensor's payload is not its dimensions"));
        }
        Ok(ResidentMetadataSource {
            name: span.name.clone(),
            source_artifact_hash: source_artifact_hash.clone(),
            source_byte_offset: span.offset,
            source_byte_length: span.length,
            source_dimensions: span.dimensions.clone(),
            source_encoding: span.encoding,
            source_content_hash: span.content_hash.clone(),
            destination_span: placement.span,
            destination_offset: 0,
            destination_length: placement.length,
            destination_rows: u32::try_from(placement.rows)
                .map_err(|_| refusal("rows exceed limit"))?,
            destination_columns: u32::try_from(placement.columns)
                .map_err(|_| refusal("columns exceed limit"))?,
            destination_groups: u32::try_from(placement.groups)
                .map_err(|_| refusal("groups exceed limit"))?,
            destination_encoding: placement.encoding,
            destination_group_shift: placement.group_shift,
            destination_row_padding: 0,
            destination_block_bytes: placement.block_bytes,
            destination_alignment: placement.alignment,
        })
    };
    let mut sources = Vec::with_capacity(spans.len());
    for name in &names {
        let span = find(name)?;
        if span.encoding == MLX_AFFINE_SOURCE {
            let (scales_name, biases_name) = super::affine_sidecar_names(name)
                .ok_or_else(|| refusal("an affine Gemma 4 record is not a matrix"))?;
            let (scales, biases) = (find(&scales_name)?, find(&biases_name)?);
            if scales.dimensions != biases.dimensions
                || scales.encoding != biases.encoding
                || !matches!(scales.encoding, GEMMA4_F32 | GEMMA4_BF16 | GEMMA4_F16)
            {
                return Err(refusal(
                    "an affine Gemma 4 matrix lacks its scales and biases of one type and shape",
                ));
            }
            let placement = gemma4_stored(
                &block,
                name,
                &span.dimensions,
                span.encoding,
                Some(&scales.dimensions),
            )?;
            sources.push(record(span, placement)?);
            sources.push(record(scales, sidecar_placement())?);
            sources.push(record(biases, sidecar_placement())?);
        } else {
            let placement = gemma4_stored(&block, name, &span.dimensions, span.encoding, None)?;
            sources.push(record(span, placement)?);
            if span.encoding == NVFP4_RESIDENT {
                for companion in
                    nvfp4_companion_names(name, |name| spans.iter().any(|span| span.name == name))
                {
                    let span = find(&companion)?;
                    let placement =
                        gemma4_stored(&block, &companion, &span.dimensions, span.encoding, None)?;
                    sources.push(record(span, placement)?);
                }
            }
        }
    }
    if sources.len() != spans.len() {
        return Err(refusal(
            "the file's tensors are not the set the Gemma 4 text block names",
        ));
    }
    sources.sort_unstable_by(|left, right| left.name.cmp(&right.name));
    let (offsets, _) = constructor_offsets(&sources)?;
    for (source, offset) in sources.iter_mut().zip(offsets) {
        source.destination_offset = offset;
    }
    let head = index_of(&sources, "token_embd.weight")?;
    let output_norm = index_of(&sources, "output_norm.weight")?;
    Ok(ResidentMetadata {
        metadata_version: 10,
        model_snapshot_hash,
        architecture_name: GEMMA4_ARCHITECTURE.to_owned(),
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
        post_norm: None,
        regions: regions(&block),
        gemma4: Some(block),
        vox: None,
        nemochonk: None,
        muse_glimmer: None,
        sources,
        layers: Vec::new(),
        head_source_index: head,
        output_norm_source_index: output_norm,
        embedding_source_index: head,
        schedule_class: GEMMA4_SCHEDULE_CLASS,
    })
}

/// **The weights arena's length and where the metadata section starts** in the constants span, for metadata
/// [`gemma4_resident_metadata`] laid out.
pub fn gemma4_layout(metadata: &ResidentMetadata) -> ExecutionArtifactResult<(u64, u64)> {
    let (_, layout) = constructor_offsets(&metadata.sources)?;
    Ok((layout.weight_length, layout.metadata_offset))
}

/// **The finalized manifest of Gemma 4 text metadata**: the two spans, one tensor a source (`leaves` in source order,
/// each the `TREE_CHUNK_BYTES` leaves of the source's bytes, which are its destination's: the profile keeps every
/// encoding as stored), the metadata section, and the two regions.
pub fn gemma4_manifest(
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
    let (weight_length, metadata_offset) = gemma4_layout(metadata)?;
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
        // an affine sidecar has no manifest tensor: its bytes lie in its codes' destination
        if super::is_affine_sidecar(source) {
            continue;
        }
        tensors.push(ManifestTensorDescriptor {
            // the manifest's role is the generic rule's: an `F32` source is role 1
            role: u32::from(source.source_encoding == GEMMA4_F32),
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
        schedule_class: GEMMA4_SCHEDULE_CLASS,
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
pub(super) fn check_layer_slots(mut metadata: ResidentMetadata) {
    use crate::{WEIGHTS_SPAN_KIND, layered_copy_spans, layered_slot_bytes};
    let spans = layered_copy_spans(&metadata).unwrap();
    assert!(spans.iter().flatten().count() > 1);
    let widest = spans
        .into_iter()
        .flatten()
        .map(|(lo, hi)| hi - lo)
        .max()
        .unwrap();
    assert_eq!(
        layered_slot_bytes(&metadata, 4096).unwrap(),
        widest.next_multiple_of(4096)
    );
    assert!(layered_slot_bytes(&metadata, 0).is_err());
    let first = metadata
        .sources
        .iter()
        .position(|s| s.destination_span == WEIGHTS_SPAN_KIND && s.name.starts_with("blk.0."))
        .unwrap();
    for s in &mut metadata.sources {
        if s.name.starts_with("blk.0.") && s.destination_span == WEIGHTS_SPAN_KIND {
            s.destination_offset = 17;
        }
    }
    let end = metadata
        .sources
        .iter()
        .filter(|s| s.destination_span == WEIGHTS_SPAN_KIND && s.name.starts_with("blk.0."))
        .map(|s| 17 + s.destination_length)
        .max()
        .unwrap();
    assert_eq!(
        layered_copy_spans(&metadata).unwrap()[0],
        Some((16, end.next_multiple_of(16)))
    );
    metadata.sources[first].destination_offset = u64::MAX;
    assert!(layered_copy_spans(&metadata).is_err());
    metadata.sources[first].destination_offset = 17;
    metadata.sources[first].name = "blk.999999999.unknown".into();
    assert!(layered_copy_spans(&metadata).is_err());
}

#[cfg(test)]
#[path = "gemma4_tests.rs"]
mod tests;
