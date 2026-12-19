// =============================================================================
// File: engine/gemma4.rs
// Description: Gemma 4's text decoder as a program of the Apple GPU's dense engine (ADR-0016 amendment of 2026-12-02,
//              slice 7): the dense engine's seats, pool, chunking, batching and picks over Gemma 4's walk of its layers,
//              in the CPU oracle's order (`tenta_backend_cpu::gemma4_oracle`), its pool a `KvRows` row a buffer pair.
// Example: let (program, output_norm) = Gemma4Program::new(&device, &metadata, &constants)?;
// =============================================================================

//! **What a pass computes**, row by row (each operation a row's own; the products are the only ones that see several
//! rows, and their reduction order does not depend on how many):
//! - `h = E[tok] · s` (the `Q6_K` word table gathered, times the block's embedding scale), and the per-layer inputs
//!   `P = (rms(W·h · hidden^−½)·w_n + T[tok] · √per_layer) · 2^−½` (`W` the `F16` projection, `T` the `Q6_K` per-layer
//!   token table).
//! - Each layer: `x = rms(h)·w_attn`; `q = Q·x`, each head `rms(q)·w_q` then rotated; on an owning layer `k = K·x`
//!   (`rms(k)·w_k`, rotated) and `v = V·x` (`rms(v)`, no weight; a full layer of the 12B and 31B, which carries no `V`,
//!   takes `v = K·x` before the key's norm and rotary) written to the pool at the layer's place, each layer its own key
//!   heads; the
//!   attention over the producer's place (a sliding layer its last `window` positions), scale one, a run of
//!   [`ATTENTION_PROMPT_MIN_ROWS`] rows or more by the prompt walk, a shorter one by the partials and their combine;
//!   `h += rms(O·a)·w_post_attn`; `h += rms(D·(gelu(G·x') ⊙ U·x'))·w_post_ffn` with `x' = rms(h)·w_ffn`;
//!   `h = (h + rms(Pr·(gelu(Gi·h) ⊙ P[l]))·w_post) · layer_output_scale`; a model with no per-layer input (the 12B and
//!   31B) scales the feed-forward's sum: `h = (h + rms(D·…)·w_post_ffn) · layer_output_scale`.
//! - **The prefill skip** (decision 7): from the first layer past the last owning one only the last row of each run goes
//!   on (those layers write no state); a pass that answers nothing stops there.
//! - The last rows' `rms(h)·w_out`, the tied `Q6_K` head and the engine's picks. The engine answers the raw head: the
//!   soft cap is the pick definition's (decision 8), never the engine's.
//!
//! **Muse Glimmer's text decoder runs the same program** (ADR-0016 amendment of 2026-12-19, kind 18), its block read as a
//! Gemma 4 sizing block of one head width, every layer owning its rows, no per-layer input
//! ([`crate::placement::muse_glimmer_sizing`]), and these deltas: `h = rms(E[tok])` (the `Q4_K` word table, a norm with no weight, no
//! scale); every matrix `Q4_K` as the file stores it; the query's norm weight is the file's (its 3.87 folded in), the
//! value has no norm; the attention's scale is `head^−½`; a full layer turns nothing (NoPE), a sliding one turns adjacent
//! pairs (a GGUF's); the attention's output is gated, `O·(a ⊙ σ(Ga·x))`; the feed-forward's gate is SiLU; the post norms
//! take their own epsilon and no layer scales its sum; the head is the untied `Q4_K` `output` times the block's
//! `logit_scale` (the soft cap still the pick definition's).

use super::chained::PassOutcome;
use super::{
    ATTENTION_PROMPT_MIN_ROWS, ArenaView, DenseEngine, EngineProgram, LayerSource, PassAnswers,
    Pick, PickBuffers, encode_picks, floats, kernel_block_bytes, narrow, read_answers, stage_picks,
    uploaded,
};
use crate::device::{MetalBatch, MetalBuffer, MetalDevice, MetalView, MetalViewMut};
use crate::hybrid::{DflashDrive, FLUSH_LAYERS, FLUSH_MAX_ROWS};
use crate::kernels::{GateActivation, GateOutput};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::shape::{
    ElementwiseShape, GatherShape, Gemma4AttentionShape, RmsNormShape, RotaryPairing, RotaryShape,
};
use tenta_core_types::encoding_code::Q4_0_SOURCE;
use tenta_execution_artifact::{
    GEMMA4_F16, GEMMA4_F32, GEMMA4_FULL_ATTENTION, GEMMA4_Q6_K, GEMMA4_VALUES_FROM_KEYS,
    Gemma4Metadata, MUSE_GLIMMER_FULL_ATTENTION, MUSE_GLIMMER_PAIRS_INTERLEAVED, MUSE_GLIMMER_Q4_K,
    ResidentMetadata,
};
use tenta_pool_runtime::{KvRows, RowPlace};
use tenta_schedule::plane::{Kind, Plane};
use tenta_schedule::rotary::{PerLayerScales, divided_frequencies, half_frequencies};

/// The pass's scratch roles under Gemma 4's program (`crate::placement::GEMMA4_PASS_SCRATCH_ROLES`).
pub(crate) const GEMMA4_PASS_ROLES: usize = crate::placement::GEMMA4_PASS_SCRATCH_ROLES.len();

/// What only the Llama-family program runs (its drafter's widths, its embedding, its stream window).
pub(crate) const GEMMA4_LLAMA_ONLY_REFUSED: &str = "an operation of the Llama-family program, which Gemma 4's program of the Metal dense engine does not run";
/// The pool's cache is half precision: Gemma 4's attention reads half rows (`--kv-cache fp8` is refused by the block word
/// first).
pub(crate) const GEMMA4_FP8_CACHE_REFUSED: &str =
    "Gemma 4's program of the Metal dense engine reads a half-precision key/value cache alone";

/// The figures the engine reads of the program.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Figures {
    pub(crate) hidden: usize,
    pub(crate) query_heads: u32,
    /// The most key/value heads of any layer.
    pub(crate) kv_heads: u32,
    pub(crate) widest_head: u32,
    /// The widest key/value row of any layer (its key heads times its head width).
    pub(crate) key_values: usize,
    /// Elements a position holds in one pool row, one side.
    pub(crate) row_elements: u32,
    /// **The pool's arena slots**: a lane's rows `g` (`KvLanes::width`, ADR-0069 amendment of 2026-12-05, decision 2), a
    /// key and a value buffer a slot; a model of one lane's every row (`KvRows::rows`).
    pub(crate) pool_rows: usize,
    pub(crate) vocabulary: usize,
    pub(crate) layers: usize,
    pub(crate) per_layer: usize,
}

/// One layer of the program: its planes, its norms on the device and where it reads and writes the pool.
struct Layer {
    sliding: bool,
    /// Whether the layer turns its queries and keys (every Gemma 4 layer; a Muse Glimmer sliding layer, its full ones
    /// NoPE).
    rotates: bool,
    place: RowPlace,
    /// **The lane and the slot of the layer's row** (`KvLanes::of_row`): it binds arenas `2 · slot` and `2 · slot + 1` and
    /// reads the table row of (the run's seat, `lane`).
    lane: usize,
    slot: usize,
    head: u32,
    /// The layer's own key/value heads.
    kv_heads: u32,
    feed_forward: usize,
    query: Plane,
    /// An owning layer's key plane, its value plane (none where its values are its keys' projection) and its key head
    /// norm.
    key_value: Option<(Plane, Option<Plane>, MetalBuffer)>,
    /// Whether the values are normed (Gemma 4's `rms(v)`, no weight; Muse Glimmer's values have no norm).
    value_normed: bool,
    /// Muse Glimmer's attention gate `Ga` (`attn_gate`, queries rows of `hidden`): the attention's rows times `σ(Ga·x)`.
    attention_gate: Option<Plane>,
    output: Plane,
    gate: Plane,
    up: Plane,
    down: Plane,
    /// The per-layer input's gate and projection and its post norm, where the model has a per-layer input.
    per_layer_input: Option<(Plane, Plane, MetalBuffer)>,
    attention_norm: MetalBuffer,
    query_norm: MetalBuffer,
    post_attention_norm: MetalBuffer,
    feed_forward_norm: MetalBuffer,
    post_feed_forward_norm: MetalBuffer,
    /// The layer's scale of its sum (Gemma 4's `layer_output_scale`); none for Muse Glimmer.
    output_scale: Option<f32>,
}

/// The per-layer inputs' tables of a model that has them: the `Q6_K` per-layer token table (`vocabulary` rows of
/// `layers · per_layer`), the `F16` per-layer projection (`layers · per_layer` rows of `hidden`) and its norm.
struct PerLayerTables {
    table: Plane,
    projection: Plane,
    norm: MetalBuffer,
}

/// **Gemma 4's text decoder as the dense engine runs it**: the planes in the weights span as the file stores them, the
/// vectors uploaded once, the rotary frequencies and the skip.
pub(crate) struct Gemma4Program {
    block: Gemma4Metadata,
    figures: Figures,
    layers: Vec<Layer>,
    /// **The lanes the pool is laid out by** (`KvRows::lanes`, ADR-0069 amendment of 2026-12-05).
    lanes: tenta_pool_runtime::KvLanes,
    /// The word table: Gemma 4's `Q6_K` (its tied head too), Muse Glimmer's `Q4_K`.
    embedding: Plane,
    /// The head: Gemma 4's tied word table, Muse Glimmer's untied `output`.
    head: Plane,
    /// The head's factor (Muse Glimmer's `logit_scale`, the backend's `m · (W h)`); none for Gemma 4.
    logit_scale: Option<f32>,
    /// The per-layer inputs' tables; none for a model with no per-layer input.
    per_layer_tables: Option<PerLayerTables>,
    /// A widest head's worth of ones (the value norm, which has no weight), a width's for Muse Glimmer's embedding norm.
    ones: MetalBuffer,
    epsilon: f32,
    /// The post norms' epsilon (Gemma 4's one epsilon; Muse Glimmer's 1e-8).
    post_epsilon: f32,
    /// The word embedding's scale (Gemma 4's); none where the embedding is normed instead (Muse Glimmer's `rms(E[tok])`).
    embedding_scale: Option<f32>,
    /// The rotary's pairing: Gemma 4's halves, a GGUF's adjacent pairs.
    pairing: RotaryPairing,
    /// The attention's scale: Gemma 4's one, Muse Glimmer's `head^−½`.
    attention_scale: f32,
    /// The feed-forward gate's activation.
    activation: GateActivation,
    window: u32,
    sliding_frequencies: Vec<f64>,
    full_frequencies: Vec<f64>,
    scales: PerLayerScales,
    /// The first layer past the last owning one (`tenta_schedule::shared_kv::skip_from`).
    skip_from: Option<usize>,
    /// **Whether a pass carries only the last rows through the shared layers** (decision 7). Always on; a test turns it
    /// off to hold the rows read to the bits of a pass that carries every row.
    skip: bool,
    /// The planes the W8A8 prompt product reads ([`gemma4_i8_candidates`]).
    i8_planes: Vec<Plane>,
}

/// **The planes Gemma 4's W8A8 prompt product reads** (`hybrid::i8`, `--prompt-precision w8a8` or the model's own
/// default): each layer's query, an owning layer's key and value, the attention's output, the gate and the up
/// projection, `Q4_0` or MLX affine. The down projection keeps its half-precision product
/// ([`crate::hybrid::i8::DOWN_IN_HALF`]), and so do the per-layer inputs' planes and the head. Read from the image's
/// metadata alone.
///
/// # Errors
///
/// [`AppleRefusal::ModelManifest`] for an image whose block or planes are not Gemma 4's as the program reads them.
pub(crate) fn gemma4_i8_candidates(metadata: &ResidentMetadata) -> AppleResult<Vec<Plane>> {
    // Muse Glimmer's `Q4_K` planes are none of the block product's
    if metadata.muse_glimmer.is_some() {
        return Ok(Vec::new());
    }
    let block = metadata
        .gemma4
        .as_ref()
        .ok_or_else(|| refused("a Gemma 4 image carries the Gemma 4 text block"))?;
    let sources = Sources {
        metadata,
        constants: &[],
    };
    let (hidden, query_heads) = (block.hidden as usize, block.query_heads as usize);
    let mut wanted = Vec::new();
    for (index, row) in block.layers.iter().enumerate() {
        let name = |suffix: &str| format!("blk.{index}.{suffix}");
        let matrix = |suffix: &str, rows: usize, columns: usize| {
            sources.matrix(&name(suffix), Q4_0_SOURCE, rows, columns)
        };
        // the block product reads `Q4_0` and MLX affine planes
        let head = row.head_width as usize;
        let (queries, keys, feed_forward) = (
            query_heads * head,
            row.kv_heads as usize * head,
            row.feed_forward as usize,
        );
        wanted.push(matrix("attn_q.weight", queries, hidden)?);
        if row.producer as usize == index {
            wanted.push(matrix("attn_k.weight", keys, hidden)?);
            if row.values != GEMMA4_VALUES_FROM_KEYS {
                wanted.push(matrix("attn_v.weight", keys, hidden)?);
            }
        }
        wanted.push(matrix("attn_output.weight", hidden, queries)?);
        wanted.push(matrix("ffn_gate.weight", feed_forward, hidden)?);
        wanted.push(matrix("ffn_up.weight", feed_forward, hidden)?);
        if !crate::hybrid::i8::DOWN_IN_HALF {
            wanted.push(matrix("ffn_down.weight", hidden, feed_forward)?);
        }
    }
    wanted.retain(|plane| matches!(plane.kind, Kind::Q40 | Kind::Affine(_)));
    Ok(wanted)
}

/// Reads an image's sources by name, each held to its span, encoding and dimensions.
struct Sources<'a> {
    metadata: &'a ResidentMetadata,
    constants: &'a [u8],
}

fn refused(reason: impl Into<String>) -> AppleRefusal {
    AppleRefusal::ModelManifest(reason.into())
}

impl Sources<'_> {
    fn source(&self, name: &str) -> AppleResult<&tenta_execution_artifact::ResidentMetadataSource> {
        self.metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .ok_or_else(|| refused(format!("the Gemma 4 image has no `{name}`")))
    }

    /// The matrix `name`: `rows` outputs of `columns` inputs in `encoding`, row-major in whole steps of the weights span.
    ///
    /// A matrix a release stores as MLX affine is its affine resident plane instead (code 185: 128-column steps, rows
    /// interleaved in 32s, read by the same products as Qwen3's), whatever `encoding` the block keeps it in.
    fn matrix(&self, name: &str, encoding: u32, rows: usize, columns: usize) -> AppleResult<Plane> {
        let source = self.source(name)?;
        if source.destination_encoding == tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT {
            let plane = tenta_schedule::dense::plane_of(source, kernel_block_bytes)
                .map_err(|error| refused(format!("`{name}`: {error}")))?;
            if source.destination_span != 0
                || plane.rows != rows
                || plane.columns != columns
                || source.destination_row_padding != 0
            {
                return Err(refused(format!(
                    "`{name}` is not {rows} rows of {columns} columns in the affine resident layout"
                )));
            }
            return Ok(plane);
        }
        let kind = match encoding {
            Q4_0_SOURCE => Kind::Q40,
            GEMMA4_Q6_K => Kind::Q6,
            GEMMA4_F16 => Kind::F16,
            MUSE_GLIMMER_Q4_K => Kind::Q4,
            _ => {
                return Err(refused(format!(
                    "`{name}`: a Gemma 4 matrix encoding the Metal engine does not read"
                )));
            }
        };
        let plane = Plane::row_major(
            source.destination_offset,
            rows,
            columns,
            kind,
            kernel_block_bytes(kind),
        );
        if source.destination_span != 0
            || source.destination_encoding != encoding
            || source.destination_rows as usize != rows
            || source.destination_columns as usize != columns
            || source.destination_row_padding != 0
            || !columns.is_multiple_of(256)
            || source.destination_length != plane.bytes as u64
        {
            return Err(refused(format!(
                "`{name}` is not {rows} rows of {columns} columns in encoding {encoding}, row-major in whole steps"
            )));
        }
        Ok(plane)
    }

    /// The `F32` vector `name` of `count` values in the constants span; a `BF16` one a release stores is widened,
    /// exactly.
    fn vector(&self, name: &str, count: usize) -> AppleResult<Vec<f32>> {
        let source = self.source(name)?;
        let start = usize::try_from(source.destination_offset)
            .map_err(|_| refused(format!("`{name}` lies past this host's addresses")))?;
        let width = match source.destination_encoding {
            GEMMA4_F32 => 4,
            tenta_execution_artifact::GEMMA4_BF16 => 2,
            _ => 0,
        };
        if source.destination_span != 1
            || width == 0
            || source.destination_length != (count * width) as u64
        {
            return Err(refused(format!(
                "`{name}` is not {count} F32 or BF16 values in the constants span"
            )));
        }
        let bytes = self
            .constants
            .get(start..start + count * width)
            .ok_or_else(|| refused(format!("`{name}` lies past the constants span")))?;
        Ok(if width == 4 {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect()
        } else {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|half| f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16))
                .collect()
        })
    }

    /// [`Self::vector`] uploaded to the device.
    fn uploaded(&self, device: &MetalDevice, name: &str, count: usize) -> AppleResult<MetalBuffer> {
        uploaded(device, &floats(&self.vector(name, count)?))
    }
}

impl Gemma4Program {
    /// **The kind of the layers' query planes** (every Gemma 4 release keeps one encoding for its layers' products): the
    /// plane [`DenseEngine::orders_rows_by_kind`] reads.
    pub(super) fn query_kind(&self) -> Option<Kind> {
        self.layers.first().map(|layer| layer.query.kind)
    }

    /// **The program of the Gemma 4 text image `metadata`** over its constants span, and the output norm the engine
    /// holds. The vectors are uploaded in `crate::placement::gemma4_vectors`'s order, the output norm last.
    ///
    /// # Errors
    /// [`AppleRefusal::ModelManifest`] for an image whose block, pool rows or sources are not Gemma 4's as this program
    /// reads them; a device refusal while uploading.
    pub(crate) fn new(
        device: &MetalDevice,
        metadata: &ResidentMetadata,
        constants: &[u8],
    ) -> AppleResult<(Self, MetalBuffer)> {
        // **Muse Glimmer's block read as its Gemma 4 sizing** (every rule its own block's admission's)
        let glimmer = metadata.muse_glimmer.as_ref();
        let block = match glimmer {
            Some(glimmer) => {
                glimmer
                    .admit()
                    .map_err(|error| refused(format!("the Muse Glimmer block: {error}")))?;
                if glimmer.rotary_pairs != MUSE_GLIMMER_PAIRS_INTERLEAVED
                    || glimmer.layers.iter().any(|layer| {
                        (layer.rotates == 1) != (layer.attention != MUSE_GLIMMER_FULL_ATTENTION)
                    })
                {
                    return Err(refused(
                        "the Metal program reads a Muse Glimmer GGUF's adjacent pairs, its sliding layers alone turning",
                    ));
                }
                crate::placement::muse_glimmer_sizing(glimmer)
            }
            None => {
                let block = metadata
                    .gemma4
                    .clone()
                    .ok_or_else(|| refused("a Gemma 4 image carries the Gemma 4 text block"))?;
                block
                    .admit()
                    .map_err(|error| refused(format!("the Gemma 4 block: {error}")))?;
                block
            }
        };
        // the layers' matrices: Gemma 4's `Q4_0` (or a release's affine planes), Muse Glimmer's `Q4_K`
        let matrices = if glimmer.is_some() {
            MUSE_GLIMMER_Q4_K
        } else {
            Q4_0_SOURCE
        };
        let size = |value: u32| value as usize;
        let (hidden, vocabulary, per_layer) = (
            size(block.hidden),
            size(block.vocabulary),
            size(block.per_layer_input),
        );
        let (query_heads, kv_heads) = (block.query_heads, block.widest_kv_heads());
        let all = block.layers.len();
        let widest_head = block
            .layers
            .iter()
            .map(|layer| layer.head_width)
            .max()
            .unwrap_or(0);
        if !hidden.is_multiple_of(256) || !per_layer.is_multiple_of(256) || widest_head == 0 {
            return Err(refused(
                "the Metal Gemma 4 program runs widths of whole 256-column steps",
            ));
        }
        let rows = KvRows::of(&metadata.shape)
            .ok_or_else(|| refused("the Gemma 4 shape states no key/value rows"))?;
        // **the pool laid out by the rows' lanes** (ADR-0069 amendment of 2026-12-05): a seat's windowed lanes are rings
        let lanes = rows.lanes();
        let sources = Sources {
            metadata,
            constants,
        };
        let mut layers = Vec::with_capacity(all);
        let (mut sliding_head, mut full_head) = (None, None);
        for (index, row) in block.layers.iter().enumerate() {
            let name = |suffix: &str| format!("blk.{index}.{suffix}");
            let head = size(row.head_width);
            let feed_forward = size(row.feed_forward);
            let sliding = row.attention != GEMMA4_FULL_ATTENTION;
            // one angle table a kind of attention: every layer of a kind rotates heads of one width
            let kind_head = if sliding {
                &mut sliding_head
            } else {
                &mut full_head
            };
            if kind_head.is_some_and(|seen| seen != head) {
                return Err(refused(
                    "the Metal Gemma 4 program reads one head width a kind of attention (sliding or full)",
                ));
            }
            *kind_head = Some(head);
            let owns = size(row.producer) == index;
            let (queries, keys) = (size(query_heads) * head, size(row.kv_heads) * head);
            let key_value = if owns {
                let value = if row.values == GEMMA4_VALUES_FROM_KEYS {
                    None
                } else {
                    Some(sources.matrix(&name("attn_v.weight"), matrices, keys, hidden)?)
                };
                Some((
                    sources.matrix(&name("attn_k.weight"), matrices, keys, hidden)?,
                    value,
                    sources.uploaded(device, &name("attn_k_norm.weight"), head)?,
                ))
            } else {
                None
            };
            let place = rows
                .place(index)
                .filter(|place| place.width == keys)
                .ok_or_else(|| {
                    refused("a Gemma 4 layer has no place of its width in the pool's rows")
                })?;
            let matrix = |suffix: &str, rows: usize, columns: usize| {
                sources.matrix(&name(suffix), matrices, rows, columns)
            };
            // the upload order of `crate::placement::gemma4_vectors`
            let attention_norm = sources.uploaded(device, &name("attn_norm.weight"), hidden)?;
            let query_norm = sources.uploaded(device, &name("attn_q_norm.weight"), head)?;
            let post_attention_norm =
                sources.uploaded(device, &name("post_attention_norm.weight"), hidden)?;
            let feed_forward_norm = sources.uploaded(device, &name("ffn_norm.weight"), hidden)?;
            let post_feed_forward_norm =
                sources.uploaded(device, &name("post_ffw_norm.weight"), hidden)?;
            let per_layer_input = if per_layer > 0 {
                Some((
                    matrix("inp_gate.weight", per_layer, hidden)?,
                    matrix("proj.weight", hidden, per_layer)?,
                    sources.uploaded(device, &name("post_norm.weight"), hidden)?,
                ))
            } else {
                None
            };
            let (lane, slot) = lanes
                .of_row(place.row)
                .ok_or_else(|| refused("a Gemma 4 layer's row is in no lane"))?;
            layers.push(Layer {
                sliding,
                rotates: glimmer.is_none_or(|_| sliding),
                place,
                lane,
                slot,
                head: row.head_width,
                kv_heads: row.kv_heads,
                feed_forward,
                query: matrix("attn_q.weight", queries, hidden)?,
                key_value,
                value_normed: glimmer.is_none(),
                attention_gate: if glimmer.is_some() {
                    Some(matrix("attn_gate.weight", queries, hidden)?)
                } else {
                    None
                },
                output: matrix("attn_output.weight", hidden, queries)?,
                gate: matrix("ffn_gate.weight", feed_forward, hidden)?,
                up: matrix("ffn_up.weight", feed_forward, hidden)?,
                down: matrix("ffn_down.weight", hidden, feed_forward)?,
                per_layer_input,
                attention_norm,
                query_norm,
                post_attention_norm,
                feed_forward_norm,
                post_feed_forward_norm,
                output_scale: if glimmer.is_some() {
                    None
                } else {
                    Some(sources.vector(&name("layer_output_scale.weight"), 1)?[0])
                },
            });
        }
        // the shared layers read an owning layer's place, and a kernel instance exists for every head
        if layers.iter().any(|layer| {
            !crate::shape::GEMMA4_ATTENTION_WIDTHS.contains(&layer.head)
                || !(size(query_heads) * size(layer.head)).is_multiple_of(256)
        }) {
            return Err(refused(
                "a Gemma 4 layer's head width is not one the Metal program reads",
            ));
        }
        let (embedding, head) = if glimmer.is_some() {
            (
                sources.matrix("token_embd.weight", MUSE_GLIMMER_Q4_K, vocabulary, hidden)?,
                sources.matrix("output.weight", MUSE_GLIMMER_Q4_K, vocabulary, hidden)?,
            )
        } else {
            let tied = sources.matrix("token_embd.weight", GEMMA4_Q6_K, vocabulary, hidden)?;
            (tied, tied)
        };
        let per_layer_tables = if per_layer > 0 {
            Some(PerLayerTables {
                table: sources.matrix(
                    tenta_execution_artifact::GEMMA4_TABLE_SOURCE,
                    GEMMA4_Q6_K,
                    vocabulary,
                    all * per_layer,
                )?,
                projection: sources.matrix(
                    "per_layer_model_proj.weight",
                    GEMMA4_F16,
                    all * per_layer,
                    hidden,
                )?,
                norm: sources.uploaded(device, "per_layer_proj_norm.weight", per_layer)?,
            })
        } else {
            None
        };
        // a width's ones where the embedding is normed with no weight
        let ones_width = if glimmer.is_some() {
            hidden.max(size(widest_head))
        } else {
            size(widest_head)
        };
        let ones = uploaded(device, &floats(&vec![1.0_f32; ones_width]))?;
        let output_norm = sources.uploaded(device, "output_norm.weight", hidden)?;
        let sliding_frequencies = sliding_head.map_or_else(Vec::new, |head| {
            half_frequencies(head, f32::from_bits(block.sliding_rope_base_bits))
        });
        let full_frequencies = match full_head {
            // Muse Glimmer's full layers turn nothing
            Some(_) if glimmer.is_some() => Vec::new(),
            Some(head) => divided_frequencies(
                head,
                f32::from_bits(block.full_rope_base_bits),
                &sources.vector("rope_freqs.weight", head / 2)?,
            ),
            None => Vec::new(),
        };
        let key_values = block
            .layers
            .iter()
            .map(|layer| size(layer.kv_heads) * size(layer.head_width))
            .max()
            .unwrap_or(0);
        let figures = Figures {
            hidden,
            query_heads,
            kv_heads,
            widest_head,
            key_values,
            row_elements: narrow(rows.row_elements(), "key-value elements")?,
            pool_rows: lanes.width(),
            vocabulary,
            layers: all,
            per_layer,
        };
        Ok((
            Self {
                figures,
                layers,
                lanes,
                embedding,
                head,
                logit_scale: glimmer.map(|glimmer| f32::from_bits(glimmer.logit_scale_bits)),
                per_layer_tables,
                ones,
                epsilon: f32::from_bits(block.epsilon_bits),
                post_epsilon: f32::from_bits(
                    glimmer.map_or(block.epsilon_bits, |glimmer| glimmer.post_epsilon_bits),
                ),
                embedding_scale: glimmer
                    .is_none()
                    .then(|| f32::from_bits(block.embedding_scale_bits)),
                pairing: if glimmer.is_some() {
                    RotaryPairing::Adjacent
                } else {
                    RotaryPairing::Split
                },
                attention_scale: glimmer
                    .map_or(1.0, |glimmer| 1.0 / (glimmer.head_width as f32).sqrt()),
                activation: if glimmer.is_some() {
                    GateActivation::Silu
                } else {
                    GateActivation::GeluTanh
                },
                window: block.sliding_window,
                sliding_frequencies,
                full_frequencies,
                scales: PerLayerScales::of(hidden, per_layer),
                skip_from: tenta_schedule::shared_kv::skip_from(&metadata.shape),
                skip: true,
                i8_planes: gemma4_i8_candidates(metadata)?,
                block,
            },
            output_norm,
        ))
    }

    /// The word table: the walk's and a DFlash drafter's block rows.
    pub(crate) const fn embedding_plane(&self) -> Plane {
        self.embedding
    }

    /// The head: Gemma 4's tied word table, Muse Glimmer's untied `output`; a DFlash drafter's head too.
    pub(crate) const fn head_plane(&self) -> Plane {
        self.head
    }

    pub(crate) const fn figures(&self) -> Figures {
        self.figures
    }

    /// **The lanes the pool is laid out by** (one a window, each `g` rows).
    pub(crate) const fn lanes(&self) -> &tenta_pool_runtime::KvLanes {
        &self.lanes
    }

    /// The planes the W8A8 prompt product reads ([`gemma4_i8_candidates`]).
    pub(crate) fn i8_planes(&self) -> &[Plane] {
        &self.i8_planes
    }

    /// Whether the program runs Muse Glimmer (its head's `logit_scale`).
    pub(crate) const fn muse_glimmer(&self) -> bool {
        self.logit_scale.is_some()
    }

    /// **The planes Muse Glimmer's per-token INT8 road reads** (`tenta_quant::token_int8`, the owner's serving default):
    /// every product of the layers and the head, each a row-major `Q4_K` plane; none for Gemma 4 or a release whose
    /// matrices are not `Q4_K`.
    pub(crate) fn token_int8_planes(&self) -> Vec<Plane> {
        if self.logit_scale.is_none() {
            return Vec::new();
        }
        let mut planes = Vec::new();
        for layer in &self.layers {
            planes.push(layer.query);
            if let Some((key, value, _)) = &layer.key_value {
                planes.push(*key);
                planes.extend(*value);
            }
            planes.extend(layer.attention_gate);
            planes.extend([layer.output, layer.gate, layer.up, layer.down]);
        }
        planes.push(self.head);
        if planes.iter().any(|plane| plane.kind != Kind::Q4) {
            return Vec::new();
        }
        planes
    }

    /// The image's Gemma 4 block, which the pass's scratch is priced from.
    pub(crate) const fn block(&self) -> &Gemma4Metadata {
        &self.block
    }

    /// The widest feed-forward of any layer.
    fn widest_feed_forward(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.feed_forward)
            .max()
            .unwrap_or(0)
    }
}

/// **The most rows of one dispatch of Gemma 4's prompt walk**: a pass of 512 rows walks its attention in one piece, within
/// the device's bound for this kernel (`capability::PromptAttentionKernel::Gemma4Walk`). On 2026-12-04 one walk of 512
/// rows took 1,882 ms of device time over a 32K prompt where two of 256 took 1,250
/// (`evidence/TF-P02-104/apple-gemma4-prompt-pass-512-20261204.md`), and pieces of 256 were the rule. Under the score
/// loop's unroll of two and the head layouts' row groups (`GEMMA4_PROMPT_TWO_ROW_GROUPS`) the walk of 512 is the faster on
/// the M5 Max (2026-12-16, diagnostic, serial). The 31B's full layers: one piece of 512 against four of 128 (what the
/// paged kernel's bound had cut them to) 60.9 against 68.0 ms at the 64K end. Pieces of 512 against 256 at each layout's
/// row form: the 31B's sliding layers +15 to +16 %, the 12B's full layers +5 to +8 % and E2B's and E4B's sliding layers
/// +10 to +14 %; E2B's and E4B's full layers are level (`evidence/TF-P02-104/apple-gemma4-prompt-by-kind-20261216.md`). A piece
/// is the attention a pass of its rows computes, each row walked to its own position, so no bit moves
/// (`a_gemma4_rows_bits_do_not_depend_on_where_the_passes_are_cut`).
const GEMMA4_PROMPT_ATTENTION_ROWS: u32 = 512;

/// The Gemma 4 pass's role of the decode attention's partials.
pub(crate) const PARTIALS_ROLE: usize = 13;

/// The Gemma 4 pass's roles of the W8A8 product: its int8 codes, their blocks' scales and their blocks' sums.
///
/// **A known gap, named**: like the Llama-family program's, these are not priced in the working set; a pass cuts them
/// for itself (the widest plane's columns by the pass's rows a byte, and a sixteenth of that for each of the two block
/// figures: about 11 MB at a 512-row pass of the 31B).
pub(crate) const I8_ROLES: [usize; 3] = [19, 20, 21];

/// **A Gemma 4 prompt pass a cut left at a layer's end** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut
/// by its layers): the call it goes on with (its seat, first position, tokens and pick), the seat's table row of every
/// lane when it stopped (a word that moved a block gives the cut up), the layer it goes on from, and the rows the layers
/// before it left, each with the role it goes back into: the residual rows (role `0`), their next layer's attention norm
/// (role `2`) and the per-layer inputs (role `16`, where the model has them). The passes between its segments write over
/// the scratch's own roles, so these live in buffers of their own ([`PromptCuts::spares`] took their places).
pub(crate) struct Gemma4Cut {
    seat: usize,
    first: usize,
    tokens: Vec<u32>,
    pick: Pick,
    rows: Vec<Vec<u8>>,
    next: usize,
    kept: Vec<(usize, MetalBuffer)>,
    /// The drafter's taps its segments captured ([`PromptCuts::capture`]), where a drafter follows the pass.
    capture: Option<MetalBuffer>,
}

/// **Gemma 4's prompt pass cut by its layers** (ABI 80): the word's budget, the segment the next pass runs, the cut held,
/// the spares its kept rows trade places with, the drafter's second capture and the last segment's time a layer.
#[derive(Default)]
pub(crate) struct PromptCuts {
    /// **The cut budget of the prompt word being run**: set by the plugin around a lone prompt chunk's `prefill_rows`,
    /// `None` otherwise.
    budget: Option<std::time::Duration>,
    /// **The layers the next pass runs** (set by `step_from` for the one pass of a chunk it cuts, taken by that pass
    /// whatever it answers), `None` every layer.
    segment_next: Option<crate::hybrid::stream::CutSegment>,
    /// **The prompt pass a cut left**, given up by any other pass naming its seat, by another cut's first segment and by
    /// every word that moves the seat ([`DenseEngine::drop_cut_of`]).
    held: Option<Gemma4Cut>,
    /// **The buffers a cut's kept rows trade places with** ([`crate::placement::gemma4_cut_spare_buffers`]): held here
    /// while no cut is held (a held cut keeps the scratch's own and the scratch these), so no pass between two segments
    /// writes over the kept rows and none allocates.
    spares: Vec<MetalBuffer>,
    /// **The drafter's capture a cut pass writes its taps into** (a DFlash drafter attached, made at its attach and priced
    /// with it): the passes between its segments capture into the scratch's own capture or the drafter's stash, and the
    /// pass's last segment hands this one to the drafter's follow, the scratch's own becoming the next cut's.
    capture: Option<MetalBuffer>,
    /// **One layer's time on the last cut segment, and the rows of its pass**: how many layers the next segment runs.
    layer_time: Option<(std::time::Duration, usize)>,
    /// **The calls whose cuts were given up, and how often** (seat, first position, give-ups; one entry a seat): after
    /// two the pass runs whole, so two calls that give each other's cuts up cannot do so for ever, and neither resets the
    /// other's count.
    given_up: Vec<(usize, usize, usize)>,
    /// Tests: the layers every cut segment runs, in place of what its budget fits.
    #[cfg(test)]
    pub(crate) segment_layers: Option<usize>,
    /// Tests: the segments the cut passes ran.
    #[cfg(test)]
    pub(crate) segments_run: usize,
}

impl PromptCuts {
    /// **Gives up the cut held**: its kept rows go back among the spares, its drafter's taps to their buffer, and its call
    /// counts one give-up more.
    fn drop_held(&mut self) {
        if let Some((seat, first)) = self.release_held() {
            match self.given_up.iter_mut().find(|(held, ..)| *held == seat) {
                Some(entry) if entry.1 == first => entry.2 += 1,
                Some(entry) => *entry = (seat, first, 1),
                None => self.given_up.push((seat, first, 1)),
            }
        }
    }

    /// **Lets the cut held go without counting it against its call**: its kept rows go back among the spares and its
    /// drafter's taps to their buffer, as [`Self::drop_held`] gives them, for a word that moves no seat (a drafter's
    /// attach or detach), so the call's next pass may cut again. Answers the call's `(seat, first position)`.
    fn release_held(&mut self) -> Option<(usize, usize)> {
        let cut = self.held.take()?;
        self.spares
            .extend(cut.kept.into_iter().map(|(_, buffer)| buffer));
        if cut.capture.is_some() {
            self.capture = cut.capture;
        }
        Some((cut.seat, cut.first))
    }

    /// Whether the cut held keeps the rows of `role`.
    fn holds_kept(&self, role: usize) -> bool {
        self.held
            .as_ref()
            .is_some_and(|cut| cut.kept.iter().any(|(at, _)| *at == role))
    }

    /// The rows of `role` the cut held keeps, taken out of it.
    fn take_kept(&mut self, role: usize) -> Option<MetalBuffer> {
        let cut = self.held.as_mut()?;
        let at = cut.kept.iter().position(|(kept, _)| *kept == role)?;
        Some(cut.kept.swap_remove(at).1)
    }

    /// **The spare that takes a kept role's place**: the smallest at least `bytes` wide (else the widest), so the spares
    /// of unequal widths (the residual rows', the per-layer inputs') each go back into a role of their own width and no
    /// later pass re-cuts a role short of its rows.
    fn take_spare(&mut self, bytes: usize) -> Option<MetalBuffer> {
        let fits = self
            .spares
            .iter()
            .enumerate()
            .filter(|(_, spare)| spare.byte_len() >= bytes)
            .min_by_key(|(_, spare)| spare.byte_len())
            .map(|(at, _)| at);
        let at = fits.or_else(|| {
            self.spares
                .iter()
                .enumerate()
                .max_by_key(|(_, spare)| spare.byte_len())
                .map(|(at, _)| at)
        })?;
        Some(self.spares.swap_remove(at))
    }

    /// The spares and the kept rows together: what the scratch was cut with.
    fn rows_held(&self) -> usize {
        self.spares.len() + self.held.as_ref().map_or(0, |cut| cut.kept.len())
    }
}

/// The kept bound of a Gemma 4 pass role: the decode attention's partials up to `partials`, their priced figure
/// (`DenseEngine::partials_kept`); the W8A8 product's roles at their placeholder, so a pass under the plan cuts them
/// for itself alone as the Llama-family program's does, except under Muse Glimmer's per-token INT8 road (`token_int8`),
/// every pass's, whose roles are priced for the load and kept whatever they asked; the drafter's capture up to `capture`
/// (`DenseEngine::capture_kept`); every other whatever it asked.
const fn kept_bound(role: usize, partials: u64, capture: u64, token_int8: bool) -> u64 {
    if role == PARTIALS_ROLE {
        partials
    } else if !token_int8 && (role == I8_ROLES[0] || role == I8_ROLES[1] || role == I8_ROLES[2]) {
        crate::placement::PASS_PLACEHOLDER_BYTES
    } else if role == super::dflash::GEMMA4_CAPTURE_ROLE {
        capture
    } else {
        u64::MAX
    }
}

/// One run's attention in a layer: the prompt walk in pieces, or the decode partials and their combine.
#[derive(Clone, Copy)]
enum RunAttention {
    /// A piece of the walk: its run, its shape, its rows' bytes in the query and output roles, and whether it follows an
    /// earlier piece of its run.
    Piece {
        run: usize,
        shape: Gemma4AttentionShape,
        at: usize,
        length: usize,
        follows: bool,
    },
    /// The decode partials and their combine over a run's rows, its partials at their own place.
    Decode {
        run: usize,
        shape: Gemma4AttentionShape,
        at: usize,
        length: usize,
        partials_at: usize,
    },
}

/// A run of a phase of the pass: where its rows start among the rows the pass holds, how many, and the position of the
/// first.
#[derive(Clone, Copy)]
struct Span {
    offset: usize,
    count: usize,
    first: usize,
}

/// **Every run's attention of a layer** of heads of `width` at the pool place `offset` (a sliding layer's `window`):
/// the shapes and the partials' places, and the partials' bytes the layer asks. A verify (`verify`) reads every run as
/// a step's rows do (the partials and their combine, never the prompt walk), so each of its rows is a step's bits. The
/// runs' partials lie side by side: a verify's are priced at the window's end
/// ([`crate::placement::verify_partials_bytes`], role 13).
fn layer_attention(
    paging: crate::shape::KvPaging,
    (query_heads, kv_heads, scale): (u32, u32, f32),
    (width, offset, window): (u32, u32, Option<u32>),
    spans: &[Span],
    (verify, pieces): (bool, bool),
) -> AppleResult<(Vec<RunAttention>, usize)> {
    let row_bytes = query_heads as usize * width as usize * 4;
    let bound = crate::capability::prompt_attention_bound(
        crate::capability::PromptAttentionKernel::Gemma4Walk,
    );
    let mut out = Vec::with_capacity(spans.len());
    let mut partials_end = 0_usize;
    for (run, span) in spans.iter().enumerate() {
        let (tokens, history) = (
            narrow(span.count, "tokens")?,
            narrow(span.first, "position")?,
        );
        let shape = |tokens: u32, history: u32| {
            Gemma4AttentionShape::new(
                paging,
                (query_heads, kv_heads, width),
                tokens,
                history,
                offset,
                window,
            )
            .and_then(|shape| shape.with_scale(scale))
        };
        if !verify && span.count >= ATTENTION_PROMPT_MIN_ROWS {
            // a streamed pass walks a run whole: its carry is the run's, one region a walk
            let piece_rows = if pieces {
                crate::kv_stream::prompt_attention_pieces(tokens, query_heads, width, bound)
                    .min(GEMMA4_PROMPT_ATTENTION_ROWS)
            } else {
                tokens
            };
            let mut done = 0_u32;
            while done < tokens {
                let piece = (tokens - done).min(piece_rows);
                out.push(RunAttention::Piece {
                    run,
                    shape: shape(piece, history + done)?,
                    at: (span.offset + done as usize) * row_bytes,
                    length: piece as usize * row_bytes,
                    follows: done > 0,
                });
                done += piece;
            }
        } else {
            let decode = shape(tokens, history)?;
            out.push(RunAttention::Decode {
                run,
                shape: decode,
                at: span.offset * row_bytes,
                length: span.count * row_bytes,
                partials_at: partials_end,
            });
            partials_end += decode.partials_bytes().next_multiple_of(256);
        }
    }
    Ok((out, partials_end))
}

/// Encodes `build` ordered where it is the first of its group, beside the group's others after.
fn grouped<'s, F>(batch: &mut MetalBatch<'s>, first: &mut bool, build: F) -> AppleResult<()>
where
    F: for<'c> FnOnce(
            crate::device::BatchSet<'c, 's>,
        )
            -> Result<crate::device::MetalDispatch<'c>, crate::error::MetalError>
        + 's,
{
    if std::mem::take(first) {
        batch.encode(build)?;
    } else {
        batch.encode_unordered(build)?;
    }
    Ok(())
}

impl DenseEngine {
    /// **One pass of Gemma 4's program over several runs at once** (tests: the engine's own roads run one multi-row run a
    /// pass, or one row a seat), each `(seat, first, tokens)` from position `first`, at or before what its seat holds.
    #[cfg(test)]
    pub(crate) fn gemma4_runs(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[(usize, usize, &[u32])],
        picked: &[Pick],
    ) -> AppleResult<PassAnswers> {
        for &(seat, first, _) in runs {
            self.pool.admit(seat)?;
            if first > self.pool.held(seat) {
                return Err(AppleRefusal::NotComputed(format!(
                    "a run from position {first} of a seat that holds {}",
                    self.pool.held(seat)
                )));
            }
        }
        for &(seat, first, _) in runs {
            self.pool.step_at(seat, first)?;
        }
        let runs: Vec<(usize, &[u32])> = runs
            .iter()
            .map(|&(seat, _, tokens)| (seat, tokens))
            .collect();
        self.run_gemma4_pass(device, arena, &runs, false, picked)
    }

    /// Turns the prefill skip off or on (tests: the rows read answer the same bits either way).
    #[cfg(test)]
    pub(crate) fn set_gemma4_skip(&mut self, on: bool) {
        if let EngineProgram::Gemma4(program) = &mut self.program {
            program.skip = on;
        }
    }

    /// **Sets the cut budget of the prompt word about to run** (ABI 80), `None` after it.
    pub(crate) fn set_prompt_cut(&mut self, budget: Option<std::time::Duration>) {
        self.cuts.budget = budget;
    }

    /// **Gives up the prompt pass a cut left on `seat`** (ABI 80): a word moved the seat, so the call's next prompt pass
    /// runs from the first layer. Nothing is given back: the cut wrote only positions past what the seat holds.
    pub(crate) fn drop_cut_of(&mut self, seat: usize) {
        if self.cuts.held.as_ref().is_some_and(|cut| cut.seat == seat) {
            self.cuts.drop_held();
        }
    }

    /// **Cuts the spares a cut pass's kept rows trade places with** ([`crate::placement::gemma4_cut_spare_buffers`], part
    /// of the pass's kept scratch), giving up any cut held; nothing for the Llama-family program.
    pub(super) fn cut_prompt_cut_spares(
        &mut self,
        device: &MetalDevice,
        chunk: u64,
    ) -> AppleResult<()> {
        let EngineProgram::Gemma4(program) = &self.program else {
            return Ok(());
        };
        let sizes = crate::placement::gemma4_cut_spare_buffers(program.block(), chunk)
            .ok_or(AppleRefusal::OutOfRange)?;
        self.cuts.drop_held();
        self.cuts.given_up.clear();
        self.cuts.spares.clear();
        for bytes in sizes {
            let bytes = usize::try_from(bytes).map_err(|_| AppleRefusal::OutOfRange)?;
            self.cuts.spares.push(device.allocate(bytes.max(4))?);
        }
        Ok(())
    }

    /// **The bytes a cut pass keeps beside the scratch**: the spares and the rows a held cut keeps.
    #[cfg(test)]
    pub(super) fn prompt_cut_bytes(&self) -> usize {
        self.cuts
            .spares
            .iter()
            .chain(
                self.cuts
                    .held
                    .iter()
                    .flat_map(|cut| cut.kept.iter().map(|(_, buffer)| buffer)),
            )
            .map(MetalBuffer::allocated_bytes)
            .sum()
    }

    /// **Keeps the drafter's second capture** a cut pass's segments write (made at the attach, priced with it), or lets
    /// it go (`None`, the drafter detached). Either way a cut held is let go (its taps were the drafter's before),
    /// counting no give-up against its call: the attach moved no seat.
    pub(super) fn keep_cut_capture(&mut self, buffer: Option<MetalBuffer>) {
        self.cuts.release_held();
        self.cuts.capture = buffer;
    }

    /// The seat's table row of every lane, as a cut compares them.
    fn seat_rows(&self, seat: usize) -> Option<Vec<Vec<u8>>> {
        let lanes = self.gemma4().ok()?.lanes.lanes().len().max(1);
        (0..lanes)
            .map(|lane| {
                self.pool
                    .lane_row(seat, lane)
                    .ok()
                    .map(|row| row.as_bytes().to_vec())
            })
            .collect()
    }

    /// **The layers a lone prompt chunk of `tokens` from `first` (answering `pick`) runs before its cut** (ABI 80): where
    /// the word carries a budget, the chunk is one pass of Gemma 4's program on a pool whole on the device (no streamed
    /// weights, no stream window, no store below), no layer instrument is on, the spares are cut, a drafter that follows
    /// has its second capture and the pass is too wide for its stash, and the call was not given up twice: the layers
    /// from where a cut of the same call (the same seat, position, tokens and pick, over the same blocks) left it (else
    /// the first) that fit the budget by the last cut's layer time, priced at this pass's rows (an eighth of the layers
    /// before one was seen), at least one; a segment that would reach the prefill skip's layer runs to the end. `None`
    /// runs every layer, as before. Read before the seat moves.
    pub(super) fn gemma4_cut_segment(
        &self,
        seat: usize,
        first: usize,
        tokens: &[u32],
        chunk: usize,
        pick: Pick,
    ) -> Option<crate::hybrid::stream::CutSegment> {
        let budget = self.cuts.budget?;
        let EngineProgram::Gemma4(program) = &self.program else {
            return None;
        };
        let chunk = if self.pool.laned() {
            chunk.min(self.pool.ring_word())
        } else {
            chunk
        };
        let figures = program.figures();
        let spares = 2 + usize::from(figures.per_layer > 0);
        let captured = self.dflash.is_none()
            || (tokens.len() > crate::hybrid::DRAFTER_STASH_PASS_ROWS
                && self
                    .cuts
                    .capture
                    .as_ref()
                    .or_else(|| self.cuts.held.as_ref().and_then(|cut| cut.capture.as_ref()))
                    .is_some_and(|own| own.byte_len() as u64 >= self.capture_kept));
        if tokens.is_empty()
            || tokens.len() > chunk
            || self.stream.is_some()
            || self.stream_window.is_some()
            || self.pool.jobs().has_store()
            || tenta_execution_artifact::gemma4_layers::on()
            || self.cuts.rows_held() != spares
            || !captured
            || self
                .cuts
                .given_up
                .iter()
                .any(|&(at, from, given)| at == seat && from == first && given >= 2)
        {
            return None;
        }
        let layers = figures.layers;
        let from = match &self.cuts.held {
            Some(cut)
                if cut.seat == seat
                    && cut.first == first
                    && self.pool.held(seat) == first
                    && cut.tokens == tokens
                    && cut.pick == pick
                    && self.seat_rows(seat).is_some_and(|rows| rows == cut.rows) =>
            {
                cut.next
            }
            _ => 0,
        };
        let fit = self.cuts.layer_time.map_or(layers / 8, |(layer, at_rows)| {
            // a layer of this pass, priced from the last cut's layer at its rows
            let layer = layer.as_nanos() * tokens.len() as u128 / at_rows.max(1) as u128;
            usize::try_from(budget.as_nanos() / layer.max(1)).unwrap_or(layers)
        });
        #[cfg(test)]
        let fit = self.cuts.segment_layers.unwrap_or(fit);
        let mut to = from.saturating_add(fit.max(1)).min(layers);
        // the layers from the skip's on run with the last segment (their rows compacted to each run's last)
        if program.skip_from.is_some_and(|skip| to >= skip) {
            to = layers;
        }
        (from > 0 || to < layers).then_some(crate::hybrid::stream::CutSegment { from, to })
    }

    /// **Sets the layers the next pass runs** (ABI 80), taken by that pass.
    pub(super) fn set_cut_segment_next(
        &mut self,
        segment: Option<crate::hybrid::stream::CutSegment>,
    ) {
        self.cuts.segment_next = segment;
    }

    /// Tests: the layers every cut segment runs from now on (`None`: what its budget fits).
    #[cfg(test)]
    pub(crate) fn set_cut_segment_layers(&mut self, layers: Option<usize>) {
        self.cuts.segment_layers = layers;
    }

    /// Tests: the segments the cut passes ran so far.
    #[cfg(test)]
    pub(crate) fn cut_segments_run(&self) -> usize {
        self.cuts.segments_run
    }

    /// Tests: whether a cut is held.
    #[cfg(test)]
    pub(crate) fn holds_a_cut(&self) -> bool {
        self.cuts.held.is_some()
    }

    /// **Gemma 4's program**, or the refusal of an operation that program alone runs.
    pub(crate) fn gemma4(&self) -> AppleResult<&Gemma4Program> {
        match &self.program {
            EngineProgram::Gemma4(program) => Ok(program),
            EngineProgram::Dense(_) => Err(AppleRefusal::NotComputed(
                "Gemma 4's walk on an engine cut for the Llama-family program".to_owned(),
            )),
        }
    }

    /// **One pass of Gemma 4's program over one run per seat** (`run_pass`'s): the shared admission and commit around
    /// Gemma 4's walk ([`Gemma4Program`]'s order), the last row of each run answered by the engine's picks; a pass whose
    /// picks answer nothing runs no head and stops at the skip. **A verify** (`verify`) answers every row of every run,
    /// in run then row order, each bit for bit what a step of that token at that position answers: the multi-row
    /// products, a step's attention for every run, no skip.
    pub(super) fn run_gemma4_pass(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[(usize, &[u32])],
        verify: bool,
        picked: &[Pick],
    ) -> AppleResult<PassAnswers> {
        match self.gemma4_pass(device, arena, runs, verify, picked, None)? {
            PassOutcome::Answered(answers) => Ok(answers),
            PassOutcome::Chained(_) => Err(AppleRefusal::NotComputed(
                "a pass that was not chained left its command buffers on the device".to_owned(),
            )),
        }
    }

    /// **[`Self::run_gemma4_pass`], or under `chain` a chained round's pass** (ABI 44 group 41): the same programs, with
    /// the host's tokens, angle tables and pick buffers in the round's lane, `chain_tokens_u32` first where a row reads
    /// the pick of the round before it (the other lane's records), and the command buffers committed and left on the
    /// device ([`PassOutcome::Chained`]); the seats hold their positions at once.
    #[allow(clippy::too_many_lines)]
    pub(super) fn gemma4_pass(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[(usize, &[u32])],
        verify: bool,
        picked: &[Pick],
        chain: Option<&super::chained::ChainRound>,
    ) -> AppleResult<PassOutcome> {
        // **(ABI 80) the layers this pass runs** where `step_from` cuts a lone prompt chunk's one pass, taken whatever the
        // pass answers
        let segment = self
            .cuts
            .segment_next
            .take()
            .filter(|_| runs.len() == 1 && !verify && chain.is_none());
        let (infos, tokens) = self.admit_pass(device, runs)?;
        let count = tokens.len();
        let segment_began = std::time::Instant::now();
        // **the target layers whose residual an attached DFlash drafter reads** (its six taps), captured after each such
        // layer: a short pass's into the drafter's stash at its row (its follow planned, run with the others before a
        // draft), a wider pass's into the capture role (followed at once); a chained round's into the stash alone
        // (a pass none of whose seats feeds the drafter, every one let go by the idle rule, captures nothing)
        let mut capture_layers = if self.dflash_follows()
            && self.dflash_pass_feeds(infos.iter().map(|info| (info.seat, info.first)))
        {
            self.dflash_capture_layers()
        } else {
            Vec::new()
        };
        self.capture_stash = None;
        let stash_at = if capture_layers.is_empty() {
            None
        } else {
            self.dflash_stash_at(device, count)
        };
        // the stash is taken where the pass's set holds it (no refusal before that leaves it taken)
        let stash_rows = stash_at;
        // a chained round's rows are read after it completes: with no stash its seats' contexts are left behind once
        // the round commits (a refused round leaves them as they were)
        // (a pipelined prompt's round keeps its capture: its follow is committed behind it, so it reads the rows after the
        // pass, `DflashDrive::dflash_follow_behind`)
        let forget_contexts = chain.is_some_and(|round| !round.prompt)
            && stash_rows.is_none()
            && !capture_layers.is_empty();
        if forget_contexts {
            capture_layers.clear();
        }
        let capture_bytes = if capture_layers.is_empty() {
            4
        } else {
            capture_layers.len() * self.gemma4()?.figures().hidden * count * 4
        };
        // a product's half copy is never one an earlier pass left
        self.half_ready.set(false);
        self.half_given.set(false);
        self.i8_ready.set(false);
        self.token_int8_ready.set(false);
        self.rows_mode = verify || runs.len() > 1;
        self.one_row_pass = !verify && count == 1;
        let figures = self.gemma4()?.figures();
        let Figures {
            hidden,
            query_heads,
            widest_head,
            key_values,
            vocabulary,
            per_layer,
            layers: layer_count,
            ..
        } = figures;
        let wide = layer_count * per_layer;
        // **A cut pass goes on, or is given up** (ABI 80): any other pass naming its seat gives it up, and so does another
        // cut pass's first segment (one set of kept rows); a pass between its segments that names another seat keeps it
        let (from, to) = segment.map_or((0, layer_count), |segment| (segment.from, segment.to));
        let cutting = to < layer_count;
        let goes_on = from > 0;
        if self.cuts.held.as_ref().is_some_and(|cut| {
            (!goes_on && infos.iter().any(|info| info.seat == cut.seat))
                || (segment.is_some() && !goes_on)
        }) {
            self.cuts.drop_held();
        }
        if goes_on && self.cuts.held.is_none() {
            return Err(AppleRefusal::NotComputed(
                "a prompt pass that goes on from a layer no cut left".to_owned(),
            ));
        }
        // the rows the cut kept stay held until each goes into its role's slot of the pass's set (the scratch's own
        // waiting among the spares), so a refusal before the set is built keeps the cut whole; and whether they hold the
        // next layer's attention norm
        let resumed_normed = goes_on
            && self
                .cuts
                .held
                .as_ref()
                .is_some_and(|cut| cut.kept.iter().any(|(role, _)| *role == 2));
        // a cut pass's taps go to its own capture, carried from segment to segment and handed to the drafter at the last
        let cuts_capture = segment.is_some() && !capture_layers.is_empty();
        let answered = if verify { count } else { runs.len() };
        let picked = picked.get(..answered.min(picked.len())).unwrap_or(&[]);
        let headless = Pick::none_answered(picked);
        crate::platform::count_headless(headless);
        let paging = self.pool.paging();
        // **a pass whose seats hold blocks on the disk tier reads them through the stream window** (ADR-0069 B3): the
        // shared plan of its rows, or nothing where no seat is on disk (today's dispatches); a streamed pass walks every
        // layer over the whole runs (no skip, no pieces)
        let stream_runs: Vec<(usize, usize, usize)> = infos
            .iter()
            .map(|info| (info.seat, info.first, info.count))
            .collect();
        // **by lane** (ADR-0069 amendment of 2026-12-08 on the one-depth tier): each lane whose seats hold a block on
        // the tier is its own plan by absolute position; a ring holds its window on the device while its request lives
        // (only an idle seat's ring spilled whole is planned, as it steps again at its end), and a lane with nothing on
        // the tier is read through its row as before
        let lane_count = self.gemma4()?.lanes.lanes().len();
        let pass_streams: Vec<Option<crate::kv_stream::StreamedPass>> = (0..lane_count)
            .map(|lane| {
                crate::kv_stream::StreamedPass::of(
                    device,
                    &self.pool,
                    self.stream_window.as_ref(),
                    &stream_runs,
                    lane,
                )
            })
            .collect::<AppleResult<_>>()?;
        let streamed = pass_streams.iter().any(Option::is_some);
        // the runs before the skip, and after it (each run's last row alone, one after another)
        let full_spans: Vec<Span> = infos
            .iter()
            .map(|info| Span {
                offset: info.offset,
                count: info.count,
                first: info.first,
            })
            .collect();
        let last_spans: Vec<Span> = infos
            .iter()
            .enumerate()
            .map(|(run, info)| Span {
                offset: run,
                count: 1,
                first: info.first + info.count - 1,
            })
            .collect();
        let (plans, partials_bytes, skip_at, sliding_table, full_table, widest_ff) = {
            let program = self.gemma4()?;
            // where the skip compacts the rows: a pass of one row a run has nothing to compact
            let skip_at = program.skip_from.filter(|_| {
                !verify
                    && !streamed
                    && program.skip
                    && capture_layers.is_empty()
                    && (count > answered || headless)
            });
            let mut plans = Vec::with_capacity(layer_count);
            let mut partials_bytes = 0_usize;
            for (index, layer) in program.layers.iter().enumerate() {
                if headless && skip_at.is_some_and(|skip| index >= skip) {
                    break;
                }
                let spans = if skip_at.is_some_and(|skip| index >= skip) {
                    &last_spans
                } else {
                    &full_spans
                };
                let (plan, bytes) = layer_attention(
                    paging,
                    (query_heads, layer.kv_heads, program.attention_scale),
                    (
                        layer.head,
                        narrow(layer.place.offset, "place")?,
                        layer.sliding.then_some(program.window),
                    ),
                    spans,
                    (verify, !streamed),
                )?;
                partials_bytes = partials_bytes.max(bytes);
                plans.push(plan);
            }
            let positions: Vec<u32> = infos
                .iter()
                .flat_map(|info| info.first..info.first + info.count)
                .map(|position| narrow(position, "position"))
                .collect::<AppleResult<_>>()?;
            let table_of = |frequencies: &[f64]| -> AppleResult<Vec<u8>> {
                if frequencies.is_empty() {
                    return Ok(vec![0; 4]);
                }
                let head = narrow(2 * frequencies.len(), "head")?;
                let shape = RotaryShape::new(
                    narrow(count, "tokens")?,
                    1,
                    head,
                    head,
                    RotaryPairing::Split,
                )?;
                Ok(floats(&shape.table_of(frequencies, &positions)?))
            };
            (
                plans,
                partials_bytes,
                skip_at,
                table_of(&program.sliding_frequencies)?,
                table_of(&program.full_frequencies)?,
                program.widest_feed_forward(),
            )
        };
        // **a streamed pass's units and carries** (`kv_stream::Gemma4Unit`, one a run's walk or partials) for every
        // layer, the carry the widest layer asks
        let units: Vec<Vec<crate::kv_stream::Gemma4Unit>> = plans
            .iter()
            .map(|plan| {
                plan.iter()
                    .map(|attention| match *attention {
                        RunAttention::Piece {
                            run,
                            shape,
                            at,
                            length,
                            ..
                        } => crate::kv_stream::Gemma4Unit {
                            run,
                            row: infos[run].offset,
                            shape,
                            at,
                            length,
                            partials_at: None,
                        },
                        RunAttention::Decode {
                            run,
                            shape,
                            at,
                            length,
                            partials_at,
                        } => crate::kv_stream::Gemma4Unit {
                            run,
                            row: infos[run].offset,
                            shape,
                            at,
                            length,
                            partials_at: Some(partials_at),
                        },
                    })
                    .collect()
            })
            .collect();
        // (each layer's carries by its lane's plan: a layer of a lane with nothing on the tier has none)
        let layer_lanes: Vec<usize> = self
            .gemma4()?
            .layers
            .iter()
            .map(|layer| layer.lane)
            .collect();
        let (carries, carry_sizes): (Vec<_>, Vec<usize>) = units
            .iter()
            .zip(&layer_lanes)
            .map(
                |(layer, &lane)| match pass_streams.get(lane).and_then(Option::as_ref) {
                    Some(stream) => crate::kv_stream::gemma4_carries(stream, layer),
                    None => (vec![None; layer.len()], 0),
                },
            )
            .unzip();
        let carry_bytes = carry_sizes.into_iter().max().unwrap_or(0);
        // the carry and the store are taken out for the pass and given back after it, whatever it answers
        let mut carry = match (streamed, self.stream_window.as_mut()) {
            (true, Some(window)) => Some(window.take_carry(device, carry_bytes)?),
            _ => None,
        };
        let sliding_width = self.gemma4()?.sliding_frequencies.len() * 2;
        let full_width = self.gemma4()?.full_frequencies.len() * 2;
        let queries = query_heads as usize * widest_head as usize;
        // where the queries' half copy starts in their role: past the pass's floats
        let query_half_at = queries * count * 4;
        let pick_list = stage_picks(picked)?;
        let held_picks = match chain {
            Some(round) => self.lanes_of(round).lane(round.lane)?.picks.take(),
            None => self.picks.take(),
        };
        let picks = PickBuffers::staged(held_picks, device, self.pool.seats(), &pick_list)?;
        let pick_params = picks.params_offset();
        let token_bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();

        // the set: the pool's rows (keys of row `r` at `2r`, values at `2r + 1`), the pick buffers, the pass's roles
        // the store is taken where nothing after can refuse before the pass's closure gives it back
        let mut store = if streamed {
            self.pool.jobs_mut().take_store()
        } else {
            None
        };
        let mut set = std::mem::take(&mut self.caches);
        let pick_capacity = picks.lend(&mut set);
        let base = set.len();
        let (pick_indices, pick_records) = (base - 2, base - 1);
        let slot = |offset: usize| base + offset;
        let (mut hidden_slot, mut spare_slot, normed) = (slot(0), slot(1), slot(2));
        let (query, attended, projected) = (slot(3), slot(4), slot(5));
        let (gate, up, activated, last_normed, logits) =
            (slot(6), slot(7), slot(8), slot(9), slot(10));
        let (token_slot, sliding_slot, partials_slot, half_slot, full_slot) =
            (slot(11), slot(12), slot(13), slot(14), slot(15));
        let (inputs_slot, wide_a, wide_b) = (slot(16), slot(17), slot(18));
        self.i8_slots
            .set((slot(I8_ROLES[0]), slot(I8_ROLES[1]), slot(I8_ROLES[2])));
        let [i8_codes, i8_scales, i8_sums] = match (&self.token_int8, &self.i8) {
            (Some(planes), _) => planes.scratch(count),
            (None, Some(planes)) => planes.scratch(count),
            (None, None) => [4; 3],
        }
        .map(|bytes| bytes.max(4));
        // the drafter's capture (the stash where a short pass captures into it), then a streamed pass's carry, the set's
        // last
        let capture_slot = slot(super::dflash::GEMMA4_CAPTURE_ROLE);
        let carry_slot = slot(super::dflash::GEMMA4_CAPTURE_ROLE + 1);
        // `--diagnostics gemma4-layers`: the rows a pass answers after each layer's two stages, read back after it
        let layers_on = tenta_execution_artifact::gemma4_layers::on()
            && !verify
            && !headless
            && chain.is_none();
        let mut layers_slot: Option<usize> = None;
        let mut layer_values: Option<Vec<f32>> = None;
        // whether the segment's last layer wrote the next one's attention norm (a cut keeps it)
        let mut segment_normed = false;
        let outcome = (|| -> AppleResult<(PassOutcome, f64)> {
            let rows_of = |elements: usize| (elements * count * 4).max(4);
            for (role, bytes) in [
                (0, rows_of(hidden)),
                (1, rows_of(hidden)),
                (2, rows_of(hidden)),
                // the queries' floats, then their half copy the prompt walk reads (`query_half_at`)
                (3, (queries * count * 6).max(4)),
                (4, rows_of(queries)),
                (5, rows_of(hidden)),
                (6, rows_of(widest_ff.max(key_values).max(per_layer))),
                (7, rows_of(widest_ff.max(key_values))),
                (8, rows_of(widest_ff.max(per_layer))),
                (9, (hidden * answered * 4).max(4)),
                (10, (vocabulary * answered * 4).max(4)),
            ] {
                // (ABI 80) a cut pass that goes on reads the rows its segment before kept
                let buffer = if goes_on && self.cuts.holds_kept(role) {
                    let own = self.scratch.take(device, role, bytes)?;
                    self.cuts.spares.push(own);
                    self.cuts.take_kept(role).ok_or(AppleRefusal::OutOfRange)?
                } else {
                    self.scratch.take(device, role, bytes)?
                };
                set.push(buffer);
            }
            // the host's own words of the pass: the scratch's, or a chained round's lane (the round before it may still
            // read the other lane on the device)
            macro_rules! upload {
                ($role:expr, $bytes:expr) => {
                    match chain {
                        Some(round) => self
                            .lanes_of(round)
                            .upload(device, round.lane, $role, $bytes),
                        None => self.scratch.upload(device, $role, $bytes),
                    }
                };
            }
            set.push(upload!(11, &token_bytes)?);
            set.push(upload!(12, &sliding_table)?);
            set.push(self.scratch.take_within(
                device,
                13,
                partials_bytes.max(4),
                self.partials_kept,
            )?);
            set.push(self.scratch.take(
                device,
                14,
                (hidden.max(queries).max(widest_ff) * count * 2).max(4),
            )?);
            set.push(upload!(15, &full_table)?);
            for role in 16..19 {
                let buffer = if goes_on && self.cuts.holds_kept(role) {
                    let own = self.scratch.take(device, role, rows_of(wide))?;
                    self.cuts.spares.push(own);
                    self.cuts.take_kept(role).ok_or(AppleRefusal::OutOfRange)?
                } else {
                    self.scratch.take(device, role, rows_of(wide))?
                };
                set.push(buffer);
            }
            // the W8A8 product's codes, their blocks' scales and their blocks' sums
            for (role, bytes) in [
                (I8_ROLES[0], i8_codes),
                (I8_ROLES[1], i8_scales),
                (I8_ROLES[2], i8_sums),
            ] {
                set.push(self.scratch.take_within(
                    device,
                    role,
                    bytes,
                    kept_bound(
                        role,
                        self.partials_kept,
                        self.capture_kept,
                        self.token_int8.is_some(),
                    ),
                )?);
            }
            set.push(match stash_rows.and_then(|_| self.dflash_take_stash()) {
                Some(stash) => stash,
                None if stash_rows.is_some() => return Err(AppleRefusal::OutOfRange),
                // (ABI 80) **the cut capture is the attach's, never one allocated while serving**: a cut pass that finds
                // none as wide is refused by name (`gemma4_cut_segment` cuts only where one is held)
                None if cuts_capture => match goes_on
                    .then(|| self.cuts.held.as_mut().and_then(|cut| cut.capture.take()))
                    .flatten()
                    .or_else(|| self.cuts.capture.take())
                {
                    Some(own) if own.byte_len() >= capture_bytes => own,
                    own => {
                        if own.is_some() {
                            self.cuts.capture = own;
                        }
                        return Err(AppleRefusal::NotComputed(
                            "a cut prompt pass with no drafter's capture as wide as its taps"
                                .to_owned(),
                        ));
                    }
                },
                None => self.scratch.take_within(
                    device,
                    super::dflash::GEMMA4_CAPTURE_ROLE,
                    capture_bytes,
                    kept_bound(
                        super::dflash::GEMMA4_CAPTURE_ROLE,
                        self.partials_kept,
                        self.capture_kept,
                        self.token_int8.is_some(),
                    ),
                )?,
            });
            // (ABI 80) the cut this pass goes on with has put its rows and taps in the set: what it still holds (a row
            // no role read) goes back among the spares, its taps to their buffer
            if goes_on && let Some(cut) = self.cuts.held.take() {
                self.cuts
                    .spares
                    .extend(cut.kept.into_iter().map(|(_, buffer)| buffer));
                if cut.capture.is_some() {
                    self.cuts.capture = cut.capture;
                }
            }
            if let Some(buffer) = carry.take() {
                set.push(buffer);
            }
            if layers_on {
                set.push(
                    device.allocate(
                        (layer_count
                            * tenta_execution_artifact::gemma4_layers::STAGES
                            * answered
                            * hidden
                            * 4)
                        .max(4),
                    )?,
                );
                layers_slot = Some(set.len() - 1);
            }
            let layers_slot = layers_slot;

            let this: &Self = self;
            let program = this.gemma4()?;
            let kernels = &this.kernels;
            // a streamed run's card table (its append's, its resident prefix's and tail's), every other run's pool row
            // a seat of ring lanes reads a row a lane (by absolute position, the head under the origin)
            // (a streamed lane's run reads its lane's card table; every other lane its row)
            let run_tables: Vec<Vec<MetalView<'_>>> = infos
                .iter()
                .enumerate()
                .map(|(run, info)| {
                    (0..lane_count)
                        .map(|lane| {
                            match pass_streams.get(lane).and_then(Option::as_ref).and_then(
                                |stream| {
                                    stream
                                        .card_table(run)
                                        .filter(|_| stream.from(run).is_some())
                                },
                            ) {
                                Some(table) => Ok(table),
                                None => this.pool.lane_row(info.seat, lane),
                            }
                        })
                        .collect()
                })
                .collect::<AppleResult<_>>()?;
            let epsilon = program.epsilon;
            let rows = narrow(count, "tokens")?;
            let mut batch = device.batch_with(&mut set, true)?;

            // **a chained round's tokens from the picks of the round before it**, on the device, first
            if let Some(round) = chain
                && !round.prompt
                && let Some(previous) = this.chain_lanes.reads_previous(round)?
            {
                let (sources, records) = previous;
                let vocabulary = narrow(vocabulary, "vocabulary")?;
                let rows_named = round.sources.len();
                batch.encode(move |set| {
                    let ([], [tokens]) = set.slots([], [token_slot])?;
                    kernels.chain_tokens_u32(
                        vocabulary,
                        crate::shape::PickRecord::Whole,
                        rows_named,
                        sources,
                        tokens,
                        records,
                    )
                })?;
            }

            // **The embedding and the per-layer inputs**: a cut pass's first segment's (the later ones read the rows kept)
            if from == 0 {
                let gather = GatherShape::new(
                    super::format_of(program.embedding.kind)?,
                    narrow(vocabulary, "vocabulary")?,
                    narrow(hidden, "width")?,
                    rows,
                )?
                .with_group_shift(program.embedding.group_shift)?;
                let embedding = this.weights(arena, program.embedding)?;
                let hidden_values = narrow(hidden * count, "hidden values")?;
                if let Some(embedding_scale) = program.embedding_scale {
                    batch.encode(move |set| {
                        let ([tokens], [output]) = set.slots([token_slot], [hidden_slot])?;
                        kernels.gather_rows_f32(gather, embedding, tokens, output)
                    })?;
                    batch.encode(move |set| {
                        let ([], [output]) = set.slots([], [hidden_slot])?;
                        kernels.scale_in_place(hidden_values, embedding_scale, output)
                    })?;
                } else {
                    // **Muse Glimmer's `rms(E[tok])`**: the rows gathered beside the stream, normed into it by ones
                    let rows_norm = RmsNormShape::new(
                        narrow(count, "rows")?,
                        narrow(hidden, "width")?,
                        epsilon,
                    )?;
                    let ones = MetalView::new(&program.ones, 0, hidden * 4)?;
                    batch.encode(move |set| {
                        let ([tokens], [output]) = set.slots([token_slot], [spare_slot])?;
                        kernels.gather_rows_f32(gather, embedding, tokens, output)
                    })?;
                    batch.encode(move |set| {
                        let ([input], [output]) = set.slots([spare_slot], [hidden_slot])?;
                        kernels.rms_norm_f32(rows_norm, input, ones, output)
                    })?;
                }
                // the per-layer inputs, where the model has them
                if let Some(tables) = &program.per_layer_tables {
                    this.encode_product(
                        &mut batch,
                        arena,
                        LayerSource::Arena,
                        tables.projection,
                        rows,
                        hidden_slot,
                        wide_a,
                        (half_slot, true),
                    )?;
                    let wide_values = narrow(wide * count, "per-layer values")?;
                    let wide_shape = ElementwiseShape::new(wide_values)?;
                    let scales = program.scales;
                    batch.encode(move |set| {
                        let ([x], [out]) = set.slots([wide_a], [wide_b])?;
                        kernels.encoder_elementwise_f32(wide_shape, 0, scales.projection, x, x, out)
                    })?;
                    let per_layer_norm = &tables.norm;
                    let segments = RmsNormShape::new(
                        narrow(layer_count * count, "per-layer segments")?,
                        narrow(per_layer, "per-layer width")?,
                        epsilon,
                    )?;
                    batch.encode(move |set| {
                        let ([input], [output]) = set.slots([wide_b], [wide_a])?;
                        kernels.rms_norm_f32(segments, input, per_layer_norm, output)
                    })?;
                    let table_gather = GatherShape::new(
                        super::format_of(tables.table.kind)?,
                        narrow(vocabulary, "vocabulary")?,
                        narrow(wide, "per-layer width")?,
                        rows,
                    )?
                    .with_group_shift(tables.table.group_shift)?;
                    let table = this.weights(arena, tables.table)?;
                    batch.encode(move |set| {
                        let ([tokens], [output]) = set.slots([token_slot], [wide_b])?;
                        kernels.gather_rows_f32(table_gather, table, tokens, output)
                    })?;
                    batch.encode(move |set| {
                        let ([], [output]) = set.slots([], [wide_b])?;
                        kernels.scale_in_place(wide_values, scales.table, output)
                    })?;
                    batch.encode(move |set| {
                        let ([left, right], [output]) =
                            set.slots([wide_a, wide_b], [inputs_slot])?;
                        kernels.residual_add_f32(wide_shape, left, right, output)
                    })?;
                    batch.encode(move |set| {
                        let ([], [output]) = set.slots([], [inputs_slot])?;
                        kernels.scale_in_place(wide_values, scales.sum, output)
                    })?;
                }
            }

            // **The layers**: `n` rows held, the per-layer inputs and the angle tables where they stand now (a cut pass's
            // segment its own, ABI 80)
            let mut n = count;
            let mut held_inputs = inputs_slot;
            let (mut sliding_at, mut full_at, mut angles_slot) = (sliding_slot, full_slot, None);
            let mut stopped = false;
            // whether the layer before wrote this layer's attention norm into `normed` (its post norm's next norm; a cut
            // pass's segment before kept it)
            let mut attention_normed = resumed_normed;
            for (index, (layer, plan)) in program
                .layers
                .iter()
                .zip(&plans)
                .enumerate()
                .take(to)
                .skip(from)
            {
                let tables: Vec<MetalView<'_>> =
                    run_tables.iter().map(|lanes| lanes[layer.lane]).collect();
                if skip_at == Some(index) {
                    if headless {
                        stopped = true;
                        break;
                    }
                    // **the prefill skip**: each run's last row of the state, its per-layer inputs and its angles go on
                    let mut first_dispatch = true;
                    for (run, info) in infos.iter().enumerate() {
                        let last = info.offset + info.count - 1;
                        for (from, to, width) in [
                            (hidden_slot, spare_slot, hidden),
                            (inputs_slot, wide_a, wide),
                        ] {
                            // a model with no per-layer input carries none
                            if width == 0 {
                                continue;
                            }
                            let words = narrow(width, "row")?;
                            grouped(&mut batch, &mut first_dispatch, move |set| {
                                let ([source], [target]) = set.slots([from], [to])?;
                                kernels.copy_f32(
                                    words,
                                    MetalView::new(source, last * width * 4, width * 4)?,
                                    MetalViewMut::new(target, run * width * 4, width * 4)?,
                                )
                            })?;
                        }
                        for (from, width, start) in [
                            (sliding_slot, sliding_width, 0),
                            (full_slot, full_width, answered * sliding_width),
                        ] {
                            if width == 0 {
                                continue;
                            }
                            let words = narrow(width, "angles")?;
                            grouped(&mut batch, &mut first_dispatch, move |set| {
                                let ([source], [target]) = set.slots([from], [wide_b])?;
                                kernels.copy_f32(
                                    words,
                                    MetalView::new(source, last * width * 4, width * 4)?,
                                    MetalViewMut::new(
                                        target,
                                        (start + run * width) * 4,
                                        width * 4,
                                    )?,
                                )
                            })?;
                        }
                    }
                    std::mem::swap(&mut hidden_slot, &mut spare_slot);
                    held_inputs = wide_a;
                    sliding_at = wide_b;
                    full_at = wide_b;
                    angles_slot = Some(answered * sliding_width * 4);
                    n = answered;
                }
                if count <= FLUSH_MAX_ROWS && index > from && index.is_multiple_of(FLUSH_LAYERS) {
                    batch.flush()?;
                }
                let n_rows = narrow(n, "rows")?;
                let head = layer.head;
                let head_usize = head as usize;
                let norm_shape = RmsNormShape::new(n_rows, narrow(hidden, "width")?, epsilon)?;
                // the angle table this layer reads, and where its rows start
                let (angles, angles_at) = if layer.sliding {
                    (sliding_at, 0)
                } else {
                    (full_at, angles_slot.unwrap_or(0))
                };
                let angles_length = n * head_usize * 4;
                let attention_norm = &layer.attention_norm;
                if !std::mem::take(&mut attention_normed) {
                    batch.encode(move |set| {
                        let ([input], [output]) = set.slots([hidden_slot], [normed])?;
                        kernels.rms_norm_f32(norm_shape, input, attention_norm, output)
                    })?;
                }
                this.encode_product(
                    &mut batch,
                    arena,
                    LayerSource::Arena,
                    layer.query,
                    n_rows,
                    normed,
                    attended,
                    (half_slot, true),
                )?;
                if let Some((key_plane, value_plane, _)) = &layer.key_value {
                    // a layer whose values are its keys' projection reads `gate` for both
                    for (plane, output) in std::iter::once((*key_plane, gate))
                        .chain(value_plane.map(|plane| (plane, up)))
                    {
                        this.encode_product(
                            &mut batch,
                            arena,
                            LayerSource::Arena,
                            plane,
                            n_rows,
                            normed,
                            output,
                            (half_slot, false),
                        )?;
                    }
                }
                // Muse Glimmer's attention gate `Ga·x`, held in `activated` (free until the feed-forward) until the
                // attention's rows are gated
                if let Some(attention_gate) = layer.attention_gate {
                    this.encode_product(
                        &mut batch,
                        arena,
                        LayerSource::Arena,
                        attention_gate,
                        n_rows,
                        normed,
                        activated,
                        (half_slot, false),
                    )?;
                }
                // the query's head norm and rotary in one dispatch, and the queries' half copy where a run of the layer
                // walks its prompt rows (the walk reads the copy)
                let query_heads_norm = RmsNormShape::new(n_rows * query_heads, head, epsilon)?;
                let query_norm = &layer.query_norm;
                let pairing = program.pairing;
                let query_rotary = RotaryShape::new(n_rows, query_heads, head, head, pairing)?;
                let walks = plan
                    .iter()
                    .any(|attention| matches!(attention, RunAttention::Piece { .. }));
                if layer.rotates {
                    batch.encode(move |set| {
                        let ([input, table], [output]) = set.slots([attended, angles], [query])?;
                        kernels.gemma4_head_norm_rotary_f32(
                            query_heads_norm,
                            query_rotary,
                            input,
                            query_norm,
                            MetalView::new(table, angles_at, angles_length)?,
                            output,
                            walks.then_some(query_half_at),
                        )
                    })?;
                } else {
                    // a NoPE layer (Muse Glimmer's full attention): the norm alone
                    batch.encode(move |set| {
                        let ([input], [output]) = set.slots([attended], [query])?;
                        kernels.gemma4_head_norm_nope_f32(
                            query_heads_norm,
                            input,
                            query_norm,
                            output,
                            walks.then_some(query_half_at),
                        )
                    })?;
                }
                if let Some((_, value_plane, key_norm)) = &layer.key_value {
                    let kv_heads = layer.kv_heads;
                    // the values' projection: its own, or the keys' before their norm and rotary
                    let value_source = if value_plane.is_some() { up } else { gate };
                    // each run's keys (norm, rotary) and values (norm) written into the layer's place of its seat's
                    // blocks, one dispatch each: an owning layer runs before the skip, so every row of every run
                    let ones = &program.ones;
                    let head_bytes = head_usize * 4;
                    // **The keys' and values' norms share the query norm's wait** (bit for bit: no number moves): the
                    // query norm waits for the three products, and these read only the products' outputs and write
                    // the seat's blocks, which the query norm neither reads nor writes, so they run beside it under
                    // that one barrier (a barrier a layer fewer,
                    // `evidence/TF-P02-104/apple-gemma4-31b-decode-20261206.md`).
                    let mut first_dispatch = false;
                    for (run, info) in infos.iter().enumerate() {
                        let append = Gemma4AttentionShape::new(
                            paging,
                            (query_heads, kv_heads, head),
                            narrow(info.count, "tokens")?,
                            narrow(info.first, "position")?,
                            narrow(layer.place.offset, "place")?,
                            None,
                        )?;
                        let run_rows = narrow(info.count, "tokens")?;
                        let heads_norm = RmsNormShape::new(run_rows * kv_heads, head, epsilon)?;
                        let key_rotary = RotaryShape::new(run_rows, kv_heads, head, head, pairing)?;
                        let (rotates, value_normed) = (layer.rotates, layer.value_normed);
                        let table = tables[run];
                        let kv_row_bytes = kv_heads as usize * head_bytes;
                        let (at, length) = (info.offset * kv_row_bytes, info.count * kv_row_bytes);
                        let (angles_run, angles_run_length) = (
                            angles_at + info.offset * head_bytes,
                            info.count * head_bytes,
                        );
                        let (keys, values) = (2 * layer.slot, 2 * layer.slot + 1);
                        grouped(&mut batch, &mut first_dispatch, move |set| {
                            let ([source, angle_table], [plane]) =
                                set.slots([gate, angles], [keys])?;
                            kernels.gemma4_head_norm_pool(
                                heads_norm,
                                if rotates {
                                    Some((
                                        key_rotary,
                                        MetalView::new(angle_table, angles_run, angles_run_length)?,
                                    ))
                                } else {
                                    None
                                },
                                append,
                                MetalView::new(source, at, length)?,
                                (key_norm, true),
                                table,
                                plane,
                            )
                        })?;
                        grouped(&mut batch, &mut first_dispatch, move |set| {
                            let ([source], [plane]) = set.slots([value_source], [values])?;
                            kernels.gemma4_head_norm_pool(
                                heads_norm,
                                None,
                                append,
                                MetalView::new(source, at, length)?,
                                (MetalView::new(ones, 0, head_bytes)?, value_normed),
                                table,
                                plane,
                            )
                        })?;
                    }
                }
                // the attention over the producer's place: the walks and the partials, then the combines
                let (keys, values) = (2 * layer.slot, 2 * layer.slot + 1);
                // a pass of prompt walks alone writes the half copy the output product reads (not of rows still to be
                // gated: the gate writes it)
                let given = layer.attention_gate.is_none()
                    && plan
                        .iter()
                        .all(|attention| matches!(attention, RunAttention::Piece { .. }))
                    && this.arena_product_reads_half(layer.output, n_rows);
                if let Some(stream) = pass_streams.get(layer.lane).and_then(Option::as_ref) {
                    let (Some(window), Some(store)) = (this.stream_window.as_ref(), store.as_mut())
                    else {
                        return Err(AppleRefusal::NotComputed(
                            "a streamed pass with no stream window or no disk store".to_owned(),
                        ));
                    };
                    crate::kv_stream::encode_gemma4_attention(
                        &mut batch,
                        kernels,
                        paging,
                        &units[index],
                        &tables,
                        crate::kv_stream::Gemma4Slots {
                            keys,
                            values,
                            query,
                            query_half_at,
                            attended,
                            partials: partials_slot,
                            half: given.then_some(half_slot),
                        },
                        crate::kv_stream::Gemma4Streamed {
                            stream,
                            window,
                            store,
                            carry: carry_slot,
                            carries: &carries[index],
                            slot: layer.slot,
                            layer: index,
                        },
                    )?;
                } else {
                    let mut first_dispatch = true;
                    for attention in plan {
                        match *attention {
                            RunAttention::Piece {
                                run,
                                shape,
                                at,
                                length,
                                follows,
                            } => {
                                // a run's pieces each wait for the one before; the runs' first pieces stand side by side
                                let table = tables[run];
                                macro_rules! walk {
                                    ($encode:ident) => {
                                        batch.$encode(move |set| {
                                            let ([query, keys, values], [output, copy]) = set
                                                .slots(
                                                    [query, keys, values],
                                                    [attended, half_slot],
                                                )?;
                                            let copy = if given {
                                                Some(MetalViewMut::new(copy, at / 2, length / 2)?)
                                            } else {
                                                None
                                            };
                                            kernels.gemma4_attention_prompt(
                                                shape,
                                                (
                                                    MetalView::new(
                                                        query,
                                                        query_half_at + at / 2,
                                                        length / 2,
                                                    )?,
                                                    table,
                                                ),
                                                (keys, values),
                                                MetalViewMut::new(output, at, length)?,
                                                copy,
                                            )
                                        })?
                                    };
                                }
                                if follows || std::mem::take(&mut first_dispatch) {
                                    walk!(encode);
                                } else {
                                    walk!(encode_unordered);
                                }
                            }
                            RunAttention::Decode {
                                run,
                                shape,
                                at,
                                length,
                                partials_at,
                            } => {
                                let table = tables[run];
                                let partials_length = shape.partials_bytes();
                                grouped(&mut batch, &mut first_dispatch, move |set| {
                                    let ([query, keys, values], [partials]) =
                                        set.slots([query, keys, values], [partials_slot])?;
                                    kernels.gemma4_attention_partials(
                                        shape,
                                        (MetalView::new(query, at, length)?, table),
                                        (keys, values),
                                        MetalViewMut::new(partials, partials_at, partials_length)?,
                                    )
                                })?;
                            }
                        }
                    }
                    let mut first_dispatch = true;
                    for attention in plan {
                        if let RunAttention::Decode {
                            shape,
                            at,
                            length,
                            partials_at,
                            ..
                        } = *attention
                        {
                            let partials_length = shape.partials_bytes();
                            grouped(&mut batch, &mut first_dispatch, move |set| {
                                let ([partials], [output]) =
                                    set.slots([partials_slot], [attended])?;
                                kernels.gemma4_attention_combine(
                                    shape,
                                    MetalView::new(partials, partials_at, partials_length)?,
                                    MetalViewMut::new(output, at, length)?,
                                )
                            })?;
                        }
                    }
                }
                if given {
                    this.half_given.set(true);
                }
                // **the attention's rows gated**: `a ⊙ σ(Ga·x)` in place, and its half copy where the output product
                // reads one
                if layer.attention_gate.is_some() {
                    let queries = narrow(query_heads as usize * head_usize, "queries")?;
                    let gated = crate::shape::GateShape::new(n_rows, queries, queries)?;
                    if this.arena_product_reads_half(layer.output, n_rows) {
                        batch.encode(move |set| {
                            let ([gate], [values, copy]) =
                                set.slots([activated], [attended, half_slot])?;
                            kernels.sigmoid_gate_f16(gated, gate, values, copy)
                        })?;
                        this.half_given.set(true);
                    } else {
                        batch.encode(move |set| {
                            let ([gate], [values]) = set.slots([activated], [attended])?;
                            kernels.sigmoid_gate_f32(gated, gate, values)
                        })?;
                    }
                }
                this.encode_product(
                    &mut batch,
                    arena,
                    LayerSource::Arena,
                    layer.output,
                    n_rows,
                    attended,
                    projected,
                    (half_slot, true),
                )?;
                // `h += rms(·)·w` after each of the attention, the feed-forward and the per-layer input, in one
                // dispatch with what follows it (`gemma4_post_norm_f32`): the layer's scale, and the norm the next
                // product reads where the same rows go on
                // where the product after it reads a half copy (`reader`), the dispatch writes that copy too
                // the post norm takes its own epsilon, the next norm the model's
                let post_shape =
                    RmsNormShape::new(n_rows, narrow(hidden, "width")?, program.post_epsilon)?;
                macro_rules! post_norm {
                    ($weight:expr, $scale:expr, $next:expr, $reader:expr) => {{
                        let weight: &MetalBuffer = $weight;
                        let scale: Option<f32> = $scale;
                        let next: Option<&MetalBuffer> = $next;
                        let given = $reader
                            .is_some_and(|plane| this.arena_product_reads_half(plane, n_rows));
                        let (sum_from, sum_to) = (hidden_slot, spare_slot);
                        batch.encode(move |set| {
                            let ([input, stream], [sum, output, copy]) =
                                set.slots([projected, sum_from], [sum_to, normed, half_slot])?;
                            kernels.gemma4_post_norm_f32(
                                post_shape,
                                input,
                                weight,
                                stream,
                                sum,
                                scale,
                                next.map(|next| (next, output, epsilon)),
                                given.then_some(copy),
                            )
                        })?;
                        if given {
                            this.half_given.set(true);
                        }
                        std::mem::swap(&mut hidden_slot, &mut spare_slot);
                    }};
                }
                // **a layer the DFlash drafter reads**: its residual rows, layer after layer, `stride` rows each (the
                // pass's own rows, or the stash's from its row)
                macro_rules! tap {
                    () => {{
                        if let Some(captured) =
                            capture_layers.iter().position(|wanted| *wanted == index)
                        {
                            let source_slot = hidden_slot;
                            let row_bytes = count * hidden * 4;
                            let (stride, first_row) = stash_rows
                                .map_or((count, 0), |at| (crate::hybrid::DFLASH_STASH_ROWS, at));
                            let at_bytes = (captured * stride + first_row) * hidden * 4;
                            let words = narrow(count * hidden, "capture")?;
                            batch.encode(move |set| {
                                let ([source], [target]) =
                                    set.slots([source_slot], [capture_slot])?;
                                kernels.copy_f32(
                                    words,
                                    MetalView::new(source, 0, row_bytes)?,
                                    MetalViewMut::new(target, at_bytes, row_bytes)?,
                                )
                            })?;
                        }
                    }};
                }
                // `--diagnostics gemma4-layers`: each answered run's row of the stream after the stage `$stage`
                macro_rules! capture {
                    ($stage:expr, $from:expr) => {{
                        if let Some(target) = layers_slot {
                            let words = narrow(hidden, "row")?;
                            let from = $from;
                            for (run, info) in infos.iter().enumerate() {
                                let row = if skip_at.is_some_and(|skip| index >= skip) {
                                    run
                                } else {
                                    info.offset + info.count - 1
                                };
                                let at = ((index
                                    * tenta_execution_artifact::gemma4_layers::STAGES
                                    + $stage)
                                    * answered
                                    + run)
                                    * hidden
                                    * 4;
                                batch.encode(move |set| {
                                    let ([source], [target]) = set.slots([from], [target])?;
                                    kernels.copy_f32(
                                        words,
                                        MetalView::new(source, row * hidden * 4, hidden * 4)?,
                                        MetalViewMut::new(target, at, hidden * 4)?,
                                    )
                                })?;
                            }
                        }
                    }};
                }
                post_norm!(
                    &layer.post_attention_norm,
                    None,
                    Some(&layer.feed_forward_norm),
                    Some(layer.gate)
                );
                capture!(0, hidden_slot);
                for (plane, output, convert) in [(layer.gate, gate, true), (layer.up, up, false)] {
                    this.encode_product(
                        &mut batch,
                        arena,
                        LayerSource::Arena,
                        plane,
                        n_rows,
                        normed,
                        output,
                        (half_slot, convert),
                    )?;
                }
                let gated = ElementwiseShape::new(narrow(layer.feed_forward * n, "gated")?)?;
                let activation = program.activation;
                let given = this.arena_product_reads_half(layer.down, n_rows);
                // where the down product reads a half copy, the gate writes only that: its floats have no reader
                batch.encode(move |set| {
                    let ([gate, up], [output, copy]) =
                        set.slots([gate, up], [activated, half_slot])?;
                    let written = if given {
                        GateOutput::Half(copy)
                    } else {
                        GateOutput::Float(output)
                    };
                    kernels.gemma4_gate_f32(activation, gated, None, gate, up, written)
                })?;
                if given {
                    this.half_given.set(true);
                    this.floats_absent.set(true);
                }
                this.encode_product(
                    &mut batch,
                    arena,
                    LayerSource::Arena,
                    layer.down,
                    n_rows,
                    activated,
                    projected,
                    (half_slot, true),
                )?;
                capture!(1, projected);
                // the next layer's attention norm, where the next layer runs over these rows (not at the skip, which
                // compacts them first)
                let next_norm = program
                    .layers
                    .get(index + 1)
                    .filter(|_| skip_at != Some(index + 1))
                    .map(|next| &next.attention_norm);
                let next_query = program
                    .layers
                    .get(index + 1)
                    .filter(|_| next_norm.is_some())
                    .map(|next| next.query);
                let Some((input_gate, projection, post_norm)) = &layer.per_layer_input else {
                    // no per-layer input: the feed-forward's sum takes the layer's scale and the next norm
                    post_norm!(
                        &layer.post_feed_forward_norm,
                        layer.output_scale,
                        next_norm,
                        next_query
                    );
                    capture!(2, hidden_slot);
                    tap!();
                    attention_normed = next_norm.is_some();
                    continue;
                };
                post_norm!(&layer.post_feed_forward_norm, None, None, Some(*input_gate));
                // the per-layer input: gelu(Gi·h) ⊙ P[l], projected, normed and added, then the layer's scale
                this.encode_product(
                    &mut batch,
                    arena,
                    LayerSource::Arena,
                    *input_gate,
                    n_rows,
                    hidden_slot,
                    gate,
                    (half_slot, true),
                )?;
                let per_layer_gated = ElementwiseShape::new(narrow(per_layer * n, "per-layer")?)?;
                let (layer_at, layer_length) =
                    (index * per_layer * 4, (n * wide - index * per_layer) * 4);
                let strides = (
                    narrow(per_layer, "per-layer")?,
                    narrow(wide, "per-layer rows")?,
                );
                let given = this.arena_product_reads_half(*projection, n_rows);
                batch.encode(move |set| {
                    let ([gate, inputs], [output, copy]) =
                        set.slots([gate, held_inputs], [activated, half_slot])?;
                    let written = if given {
                        GateOutput::Half(copy)
                    } else {
                        GateOutput::Float(output)
                    };
                    kernels.gemma4_gate_f32(
                        GateActivation::GeluTanh,
                        per_layer_gated,
                        Some(strides),
                        gate,
                        MetalView::new(inputs, layer_at, layer_length)?,
                        written,
                    )
                })?;
                if given {
                    this.half_given.set(true);
                    this.floats_absent.set(true);
                }
                this.encode_product(
                    &mut batch,
                    arena,
                    LayerSource::Arena,
                    *projection,
                    n_rows,
                    activated,
                    projected,
                    (half_slot, true),
                )?;
                post_norm!(post_norm, layer.output_scale, next_norm, next_query);
                capture!(2, hidden_slot);
                tap!();
                attention_normed = next_norm.is_some();
            }
            segment_normed = attention_normed;
            // (a cut segment answers nothing: the head is its last segment's)
            if !stopped && !headless && !cutting {
                // the last row of each run: compacted by the skip to row `run`, else where its run ends
                let compacted = skip_at.is_some();
                let last_norm = RmsNormShape::new(1, narrow(hidden, "width")?, epsilon)?;
                let output_norm = &this.output_norm;
                let mut first_dispatch = true;
                // the rows answered, each with its place among the answers: every row of a verify, else each run's last
                let answer_rows: Vec<(usize, usize)> = if verify {
                    (0..count).map(|row| (row, row)).collect()
                } else {
                    infos
                        .iter()
                        .enumerate()
                        .map(|(run, info)| {
                            let last = if compacted {
                                run
                            } else {
                                info.offset + info.count - 1
                            };
                            (run, last)
                        })
                        .collect()
                };
                for (run, last) in answer_rows {
                    grouped(&mut batch, &mut first_dispatch, move |set| {
                        let ([input], [output]) = set.slots([hidden_slot], [last_normed])?;
                        kernels.rms_norm_f32(
                            last_norm,
                            MetalView::new(input, last * hidden * 4, hidden * 4)?,
                            output_norm,
                            MetalViewMut::new(output, run * hidden * 4, hidden * 4)?,
                        )
                    })?;
                }
                this.encode_product(
                    &mut batch,
                    arena,
                    LayerSource::Arena,
                    program.head,
                    narrow(answered, "answered rows")?,
                    last_normed,
                    logits,
                    (half_slot, true),
                )?;
                // Muse Glimmer's head writes `m · (W h)` (the cap stays the pick definition's)
                if let Some(logit_scale) = program.logit_scale {
                    let values = narrow(answered * vocabulary, "logits")?;
                    batch.encode(move |set| {
                        let ([], [output]) = set.slots([], [logits])?;
                        kernels.scale_in_place(values, logit_scale, output)
                    })?;
                }
                encode_picks(
                    &mut batch,
                    kernels,
                    &pick_list,
                    vocabulary,
                    pick_params,
                    (logits, pick_indices, pick_records),
                    (answered, this.suppressed.as_ref()),
                )?;
            }
            if chain.is_some() {
                // SAFETY: every buffer of the set goes back to the engine below and stays allocated until the round is
                // completed (`ChainLanes`, and the scratch, which holds what it would drop while a round is in flight,
                // `PassScratch::hold_dropped`); the host writes nothing the round reads before then: a word that could
                // completes the engine's rounds first (`executor::chained_words`), and the next round writes its own
                // lane.
                #[allow(unsafe_code)]
                let flight = unsafe { batch.detach() };
                return Ok((PassOutcome::Chained(flight), 0.0));
            }
            let gpu_seconds = batch.finish()?.gpu_seconds;
            if let Some(slot) = layers_slot {
                layer_values = Some(
                    set[slot]
                        .as_bytes()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| f32::from_le_bytes(*word))
                        .collect(),
                );
            }
            if headless {
                return Ok((
                    PassOutcome::Answered(PassAnswers {
                        vocabulary,
                        ..PassAnswers::default()
                    }),
                    gpu_seconds,
                ));
            }
            Ok((
                PassOutcome::Answered(read_answers(
                    &set[logits],
                    &set[pick_records],
                    vocabulary,
                    answered,
                    picked,
                )?),
                gpu_seconds,
            ))
        })();
        // the instrument's buffer is the set's last: it goes first, and its rows are written
        if let Some(slot) = layers_slot.filter(|slot| *slot < set.len()) {
            set.remove(slot);
        }
        // the streamed pass's carry and store go back first (the carry is the set's last)
        if streamed && set.len() > carry_slot {
            let buffer = set.remove(carry_slot);
            if let Some(window) = self.stream_window.as_mut() {
                window.keep_carry(buffer);
            }
        }
        if let Some(store) = store.take() {
            self.pool.jobs_mut().set_store(store);
        }
        // a pass refused before its set held the carry keeps it all the same
        if let (Some(buffer), Some(window)) = (carry.take(), self.stream_window.as_mut()) {
            window.keep_carry(buffer);
        }
        // the capture: a stash goes back to the drafter (its rows planned after the pass), a capture the drafter follows
        // is kept for it, every other back to the scratch with the roles
        self.capture = None;
        // (ABI 80) the taps a cut segment captured, held with the cut
        let mut cut_taps: Option<MetalBuffer> = None;
        if set.len() > capture_slot {
            if stash_rows.is_some() {
                let buffer = set.remove(capture_slot);
                self.dflash_return_stash(buffer);
                if outcome.is_ok() {
                    self.capture_stash = stash_rows;
                }
            } else if cuts_capture {
                let buffer = set.remove(capture_slot);
                if cutting && outcome.is_ok() {
                    cut_taps = Some(buffer);
                } else if outcome.is_ok() {
                    // **the two captures swap**: the cut one, holding every segment's taps, is the one the drafter's
                    // follow reads and gives back to the scratch; the scratch's own, untouched by the cut pass, is the
                    // next cut pass's. Nothing is allocated or dropped: the attach's two buffers stay the only two (a
                    // scratch's own not as wide is not taken, and the next cut pass then runs whole)
                    let role = super::dflash::GEMMA4_CAPTURE_ROLE;
                    self.cuts.capture = self
                        .scratch
                        .role_bytes(role)
                        .is_some_and(|bytes| bytes >= buffer.byte_len())
                        .then(|| self.scratch.take_kept(role))
                        .flatten();
                    self.capture = Some(buffer);
                } else {
                    self.cuts.capture = Some(buffer);
                }
            } else if !capture_layers.is_empty() && outcome.is_ok() {
                self.capture = Some(set.remove(capture_slot));
            }
        }
        // (ABI 80) a segment cut before the last layer keeps its residual rows, their next attention norm and the
        // per-layer inputs, each under the role it goes back into, the spares taking their places in the scratch
        let hidden_role = hidden_slot - base;
        let kept_roles: Vec<(usize, usize)> = if cutting && outcome.is_ok() {
            std::iter::once((hidden_role, 0))
                .chain(segment_normed.then_some((2, 2)))
                .chain((per_layer > 0).then_some((16, 16)))
                .collect()
        } else {
            Vec::new()
        };
        let mut cut_kept: Vec<(usize, MetalBuffer)> = Vec::with_capacity(kept_roles.len());
        let capture_taken = set.len() == capture_slot;
        for (role, buffer) in set.drain(base..).enumerate() {
            let role = if capture_taken && role >= super::dflash::GEMMA4_CAPTURE_ROLE {
                role + 1
            } else {
                role
            };
            if let Some(&(_, back_into)) = kept_roles.iter().find(|(from, _)| *from == role)
                && let Some(spare) = self.cuts.take_spare(buffer.byte_len())
            {
                cut_kept.push((back_into, buffer));
                self.scratch.keep(role, spare);
                continue;
            }
            match chain {
                Some(round) if super::chained::LANE_ROLES.contains(&role) => {
                    self.lanes_of(round).keep(round.lane, role, buffer);
                }
                _ => self.scratch.keep_within(
                    role,
                    buffer,
                    kept_bound(
                        role,
                        self.partials_kept,
                        self.capture_kept,
                        self.token_int8.is_some(),
                    ),
                ),
            }
        }
        let picks = PickBuffers::take_back(&mut set, pick_capacity);
        match chain {
            Some(round) => self.lanes_of(round).lane(round.lane)?.picks = picks,
            None => self.picks = picks,
        }
        self.caches = set;
        // the instrument's rows are written once every buffer of the engine is back
        if let Some(values) = layer_values {
            tenta_execution_artifact::gemma4_layers::record(
                "apple-gpu",
                (layer_count, answered, hidden),
                &values,
            );
        }
        self.rows_mode = false;
        self.one_row_pass = false;
        let (answer, gpu_seconds) = match outcome {
            Ok(done) => done,
            Err(refusal) => {
                self.capture = None;
                self.capture_stash = None;
                // (ABI 80) a resumed cut refused while its rows were entering the set may have handed some of them to
                // the scratch, where another seat's pass would write them: it is given up, never resumed from there
                if goes_on {
                    self.cuts.drop_held();
                }
                return Err(refusal);
            }
        };
        // **a cut segment committed nothing** (ABI 80): the call goes on from the layer it reached, its time a layer
        // sizing the next segment; the seat stands where it stood, its blocks mapped for the call that goes on with it,
        // and its rings' marks wait for the last segment
        if let Some(segment) = segment {
            #[cfg(test)]
            {
                self.cuts.segments_run += 1;
            }
            if cutting {
                if cut_kept.len() != kept_roles.len() {
                    self.cuts
                        .spares
                        .extend(cut_kept.into_iter().map(|(_, buffer)| buffer));
                    return Err(AppleRefusal::NotComputed(
                        "a cut prompt pass with fewer spares than the rows it keeps".to_owned(),
                    ));
                }
                let ran = u32::try_from(segment.to - segment.from).unwrap_or(1).max(1);
                self.cuts.layer_time = Some((segment_began.elapsed() / ran, count));
                let info = infos[0];
                self.cuts.held = Some(Gemma4Cut {
                    seat: info.seat,
                    first: info.first,
                    tokens,
                    pick: picked.first().copied().unwrap_or_default(),
                    rows: self.seat_rows(info.seat).unwrap_or_default(),
                    next: segment.to,
                    kept: cut_kept,
                    capture: cut_taps,
                });
                return Err(AppleRefusal::PromptPassCut);
            }
        }
        // a call that committed starts its give-ups again
        self.cuts
            .given_up
            .retain(|(seat, ..)| infos.iter().all(|info| info.seat != *seat));
        self.commit_pass(&infos, gpu_seconds);
        // **the rings' marks** (ADR-0069 amendment of 2026-12-05, decision 3): a pass that ran drops each ring's head to
        // where the pass after it reads; a chained round's wait on the device until its chain drains
        let marks = self.pool.take_marks(infos.iter().map(|info| {
            (
                info.seat,
                tenta_pool_runtime::next_pass_first(info.first, info.count, verify),
            )
        }));
        if chain.is_some_and(|round| round.prompt) || self.pool.defers_marks() {
            // (a pipelined prompt's pass: committed as it completes, `prefill_pipelined`)
            self.pool.prompt_submitted(marks);
        } else if chain.is_some() {
            self.pool
                .chain_submitted(marks, infos.iter().map(|info| info.seat));
        } else {
            self.pool.commit_marks(marks);
        }
        if forget_contexts {
            self.forget_drafter_context(infos.iter().map(|info| info.seat));
        }
        if self.dflash.is_some() {
            let seats = infos.iter().map(|info| info.seat);
            self.draft_gate
                .stepped(seats, chain.is_some_and(|round| !round.prompt));
            if let PassOutcome::Answered(answers) = &answer {
                let chosen: Vec<(usize, usize, usize)> = infos
                    .iter()
                    .map(|info| (info.seat, info.first, info.count))
                    .collect();
                self.note_selected(&chosen, answers);
            }
            let counted: Vec<(usize, usize, usize, usize)> = infos
                .iter()
                .map(|info| (info.seat, info.first, info.count, info.offset))
                .collect();
            self.follow_drafter(device, &counted, chain.is_some_and(|round| !round.prompt));
        }
        Ok(answer)
    }
}

#[cfg(test)]
mod cut_tests {
    use super::{Gemma4Cut, Pick, PromptCuts};

    fn held(seat: usize, first: usize) -> Gemma4Cut {
        Gemma4Cut {
            seat,
            first,
            tokens: Vec::new(),
            pick: Pick::Nothing,
            rows: Vec::new(),
            next: 0,
            kept: Vec::new(),
            capture: None,
        }
    }

    /// **A give-up counts against its call; a drafter's attach lets the cut go uncounted** (ABI 80): `drop_held` counts
    /// one give-up of the held call each time, `release_held` (the attach's and the detach's) lets the cut go and counts
    /// nothing, so an attach between two segments never pushes a call toward its whole pass.
    #[test]
    fn a_drafters_attach_lets_a_cut_go_uncounted() {
        let mut cuts = PromptCuts {
            held: Some(held(3, 512)),
            ..PromptCuts::default()
        };
        cuts.drop_held();
        assert!(cuts.held.is_none());
        assert_eq!(cuts.given_up, [(3, 512, 1)]);
        cuts.held = Some(held(3, 512));
        assert_eq!(cuts.release_held(), Some((3, 512)));
        assert!(cuts.held.is_none());
        assert_eq!(cuts.given_up, [(3, 512, 1)], "a release counts nothing");
        assert_eq!(cuts.release_held(), None);
        cuts.held = Some(held(3, 512));
        cuts.drop_held();
        assert_eq!(cuts.given_up, [(3, 512, 2)]);
    }
}
