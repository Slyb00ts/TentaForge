// =============================================================================
// File: encoder.rs
// Description: The whole-input encoder on NVIDIA (ADR-0043): a Qwen3-, Llama- or Gemma-style transformer that reads one
//              input of up to `max_rows` tokens in one pass (a longer causal one in passes over a key/value region of
//              the model's pool), holds no state between inputs, and answers the last position's normalised hidden
//              state, the mean of every position's, or the logits at named ids. Q8_0
//              products on the integer matrix unit (Q8 activation blocks) or the half-precision one, the attention on the half-precision
//              matrix unit (the f32 kernels are the opt-out), f32 everywhere else.
// Example: let mut engine = NvidiaEncoderEngine::from_source(&card, &shape, &mut weights, Activation::Q8Blocks, EncoderAttention::Half)?; let hidden = engine.last_hidden(&tokens)?;
// =============================================================================

//! **One input, one pass.** `forward` runs the embedding gather, then per layer RMSNorm, the Q/K/V products, the
//! per-head norms and rotary, [`encoder_attention_f32`] over the input's own keys and values, the output product, the
//! residual, RMSNorm, gate and up, the gated activation, the down product and the residual; the output norm closes it.
//! A Gemma layer adds the post-attention and post-feed-forward norms, the unweighted value norm, GeGLU, and the
//! per-layer input block (`h += rms(W_proj (gelu(W_gate h) * P[l])) * norm`, then `h *= scalar`), whose `P` is one
//! projection of the scaled embedding computed before the layers. Every input is its own pass, so an input's answer
//! depends on its tokens alone, whatever else a call carries (packed-input invariance).
//!
//! **A long input in passes.** A causal model whose every layer runs the flash attention (Qwen3: the rerankers and
//! embeddings) takes an input past one pass, up to `max_positions`, as passes of `max_rows` rows in order: each pass
//! writes its keys and values, in half precision, at its positions of the key/value region (a reservation a layer, its
//! granules mapped from the model's pool as an input reaches them: records of the one budget), and attends over every
//! position before its end ([`encoder_flash`]'s `first`). `max_rows` is a multiple of the attention's 64-row block, so
//! a row's block, tiles and masks are those of one pass of the whole input: the rows answer one pass's bits
//! (`tests/encoder_long_input.rs`). Only the last row is answered; a mean needs every row in one pass.

use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, Function, LoadedModule};
use crate::emitter::kernels::{
    elementwise, embedding_gather, encoder_attention, encoder_elementwise, encoder_flash, q8_gemm,
    q8_gemm_f16, rms_norm, rotary,
};
use crate::encoder_kquant::{self, EncoderKQuant};
use crate::engine::{EngineError, WeightKind, WeightSource, e, f, fail, load_kernel};
use crate::kernel::Target;
use crate::weight_fill::{EngineCut, Pull, WeightFill, WeightForm};

type R<T> = Result<T, EngineError>;

/// **The format the products' activations enter the matrix unit in** (ABI 22 `prompt-activation` and `decode-activation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// Rounded to half precision once per input; the weights' block dots run on the half-precision unit
    /// ([`q8_gemm_f16`]). The only format an affine or K-quant matrix is multiplied in.
    Half,
    /// Quantised per 32 elements to `s8` codes under an `f32` scale and multiplied on the integer unit
    /// ([`q8_gemm::q8_gemm_s8_encoder`], [`q8_gemm::q8_gemm_s8_small`]): Q8_0 matrices only.
    Q8Blocks,
}

/// **The precision the attention computes in** (ABI 22 `attention-qk` and `attention-pv`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderAttention {
    /// Half-precision query, key and value and `f32` accumulation and softmax, the probabilities rounded to half as they
    /// enter the value product, on the matrix unit ([`encoder_flash`]); a head width the flash kernel is not cut for
    /// (anything but 64, 80, 128, 256 and 512) keeps the `f32` kernels.
    Half,
    /// The `f32` kernels ([`encoder_attention`]) of every layer: the opt-out of the half-precision default.
    F32,
}

/// The attention geometry of one layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerGeometry {
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    /// The keys either side a query sees, or [`encoder_attention::NO_RADIUS`].
    pub radius: u32,
    /// Which of the shape's rotary tables the layer turns by.
    pub rope: usize,
    /// The scale of the scores.
    pub scale: f32,
}

/// A rotary table: frequencies `base^(-2i/dim)` over the heads' first `dim` elements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeKind {
    pub base: f32,
}

/// What a Gemma embedding layer adds to the plain transformer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemmaSpec {
    /// The embedding is multiplied by this after the gather (`sqrt(hidden)`).
    pub embedding_scale: f32,
    /// The width of one layer's slice of the per-layer input.
    pub per_layer_input: u32,
}

/// The shape of an encoder, from the model's metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderShape {
    pub layers: usize,
    pub hidden: u32,
    pub feed_forward: u32,
    pub eps: f32,
    pub vocabulary: u32,
    /// The rows of one pass: the longest input that runs in one pass, and the most rows packed inputs share.
    pub max_rows: u32,
    /// **The longest input**: `max_rows`, or past it for a shape that runs long inputs in passes
    /// ([`Self::passes_long_inputs`]); the rotary tables cover it.
    pub max_positions: u32,
    /// Whether every query sees every key (Nemotron, Gemma) or only the keys before it (Qwen3).
    pub bidirectional: bool,
    /// Whether each query and key head is normalised before the rotary (Qwen3, Gemma).
    pub head_norms: bool,
    /// Whether the rotary rotates adjacent pairs (Llama) or the two halves (Qwen3, Gemma).
    pub adjacent_rotary: bool,
    /// Whether the model carries `rope_freqs.weight`, the Llama-3 divisors of the rotary's frequencies.
    pub rope_divisors: bool,
    /// Whether the head is the embedding table, kept on the host for the logits at named ids.
    pub tied_head: bool,
    /// Every layer's attention.
    pub geometry: Vec<LayerGeometry>,
    /// The rotary tables the layers name.
    pub ropes: Vec<RopeKind>,
    /// A Gemma embedding model's additions.
    pub gemma: Option<GemmaSpec>,
}

impl EncoderShape {
    /// Refuses a shape the encoder cannot run.
    fn check(&self) -> R<()> {
        let fits = |n: u32| n.is_multiple_of(32);
        let ok = self.layers > 0
            && self.geometry.len() == self.layers
            && fits(self.hidden)
            && fits(self.feed_forward)
            && self.max_rows > 0
            && self.max_rows <= encoder_attention::ENCODER_MAX_KEYS
            && self.max_positions >= self.max_rows
            && (self.max_positions == self.max_rows
                || (self.passes_long_inputs()
                    && self
                        .max_rows
                        .is_multiple_of(encoder_flash::FLASH_BLOCK_ROWS)))
            && !self.ropes.is_empty()
            && self.geometry.iter().all(|g| {
                g.q_heads > 0
                    && g.kv_heads > 0
                    && g.q_heads.is_multiple_of(g.kv_heads)
                    && g.head_dim > 0
                    && g.head_dim.is_multiple_of(2)
                    && fits(g.q_heads * g.head_dim)
                    && fits(g.kv_heads * g.head_dim)
                    && g.rope < self.ropes.len()
            })
            && self
                .gemma
                .is_none_or(|g| fits(g.per_layer_input) && g.per_layer_input == self.hidden);
        if ok {
            Ok(())
        } else {
            Err(EngineError(format!(
                "{self:?} is not a shape the encoder runs"
            )))
        }
    }

    /// **Whether an input past one pass runs in passes**: every query sees only the keys before it (no Gemma, no
    /// sliding radius) and every layer's head width has the flash attention, so a pass reads the earlier passes' keys and
    /// values from the region and answers the bits of one pass.
    #[must_use]
    pub fn passes_long_inputs(&self) -> bool {
        !self.bidirectional
            && self.gemma.is_none()
            && self.geometry.iter().all(|g| {
                g.radius == encoder_attention::NO_RADIUS
                    && encoder_flash::flash_supports(g.head_dim)
            })
    }

    fn widest_query(&self) -> u32 {
        self.geometry
            .iter()
            .map(|g| g.q_heads * g.head_dim)
            .max()
            .unwrap_or(0)
    }

    fn widest_key(&self) -> u32 {
        self.geometry
            .iter()
            .map(|g| g.kv_heads * g.head_dim)
            .max()
            .unwrap_or(0)
    }

    fn widest_head(&self) -> u32 {
        self.geometry.iter().map(|g| g.head_dim).max().unwrap_or(0)
    }

    /// **The bytes of every step buffer the encoder's build allocates** under `activation`, as it asks them
    /// (`engine::held` prices them as the build lays them out): its rotary tables over the longest input (the key/value
    /// region of a long input is the pool's, not a step buffer), the step's
    /// ids and positions, its `f32` rows (residual, attention, feed-forward and the packed inputs' last rows), the
    /// half-precision attention rows, the half-precision activations, a Gemma model's per-layer inputs, and the integer
    /// product's codes and scales where it reads them.
    #[must_use]
    pub fn step_buffer_sizes(&self, activation: Activation) -> Vec<u64> {
        let rows = self.max_rows as u64;
        let (hidden, feed_forward) = (u64::from(self.hidden), u64::from(self.feed_forward));
        let (widest_q, widest_k) = (u64::from(self.widest_query()), u64::from(self.widest_key()));
        let floats = |values: u64| values * 4;
        let mut sizes = Vec::new();
        for (index, _) in self.ropes.iter().enumerate() {
            let dim = self
                .geometry
                .iter()
                .find(|g| g.rope == index)
                .map_or(0, |g| g.head_dim) as u64;
            let positions = u64::from(self.max_positions);
            sizes.extend([floats(positions * (dim / 2)), floats(positions * (dim / 2))]);
        }
        let widest = widest_q.max(hidden).max(feed_forward);
        let half = activation == Activation::Half;
        let per_layer = self.gemma.map_or(0, |spec| {
            self.layers as u64 * u64::from(spec.per_layer_input)
        });
        sizes.extend([
            rows * 4,
            rows * 4,
            rows * 4,
            floats(rows * hidden),
            floats(rows * hidden),
            floats(rows * widest_q),
            floats(rows * widest_k),
            floats(rows * widest_k),
            floats(rows * widest_q.max(hidden)),
            floats(rows * hidden),
            floats(rows * feed_forward),
            floats(rows * feed_forward),
            floats(rows * feed_forward),
            floats(hidden * PACKED_INPUTS as u64),
            floats(hidden * PACKED_INPUTS as u64),
            rows * widest_q * 2,
            rows * widest_k * 2,
            floats(rows * widest_k),
            rows * widest_k * 2,
            if half { rows * widest * 2 } else { 16 },
            if half { rows * widest / 8 } else { 16 },
            floats(u64::from(self.widest_head())),
            floats(
                rows * widest_q
                    .max(widest_k)
                    .max(hidden)
                    .max(feed_forward)
                    .max(per_layer),
            ),
        ]);
        if self.gemma.is_some() {
            sizes.push(floats(rows * per_layer));
        }
        if activation == Activation::Q8Blocks {
            sizes.extend([rows * widest, rows * widest / 8]);
        }
        sizes
    }
}

/// A Q8_0 or MLX affine matrix on the device: tile-major codes (`s8`, or unsigned for affine) and `f32` block scales.
struct Matrix {
    data: DeviceBuffer,
    scale: DeviceBuffer,
    /// An MLX affine matrix's block biases (its `data` is unsigned codes): the product adds `bias * sum(x)` a block.
    bias: Option<DeviceBuffer>,
    k: u32,
    n: u32,
    /// A Q6_K matrix is two affine matrices whose outputs add (see `encoder_kquant`): the odd sub-blocks' half.
    second: Option<Box<Matrix>>,
}

impl Matrix {
    /// Whether the integer product reads this matrix: plain Q8_0 codes (no affine bias, no second half) in whole stages.
    fn integer_product(&self) -> bool {
        self.bias.is_none() && self.second.is_none() && self.k.is_multiple_of(64)
    }
}

/// A Gemma layer's additions.
struct GemmaLayer {
    post_attention_norm: DeviceBuffer,
    post_feed_norm: DeviceBuffer,
    input_gate: Matrix,
    projection: Matrix,
    post_input_norm: DeviceBuffer,
    scalar: f32,
}

struct Layer {
    attn_norm: DeviceBuffer,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    q_norm: Option<DeviceBuffer>,
    k_norm: Option<DeviceBuffer>,
    out: Matrix,
    ffn_norm: DeviceBuffer,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    gemma: Option<GemmaLayer>,
}

/// The integer path of a model computed in [`Activation::Q8Blocks`]: its kernels and the quantised input.
struct Integer {
    quantize: Function,
    product_small: Function,
    /// The large block on each token tile of [`q8_gemm::S8_ENCODER_TILES`], in that order.
    products: Vec<Function>,
    multiprocessors: u32,
    /// The `s8` codes of a product's input (`k` bytes a row) and its `f32` block scales (`k / 8` bytes a row).
    codes: DeviceBuffer,
    scales: DeviceBuffer,
}

struct Kernels {
    gather: Function,
    rms: Function,
    product: Function,
    rotary: Function,
    attention: Function,
    attention_tiled: Function,
    k_blocks: Function,
    to_half: Function,
    /// The tiled attention for the head widths it is built for.
    flash: Vec<(u32, Function)>,
    silu: Function,
    gelu_mul: Function,
    gelu_mul_strided: Function,
    scale: Function,
    /// The MLX affine product, the block sums of its activations and the affine embedding gather.
    affine_product: Function,
    /// The Q8 and affine products for few tokens ([`q8_gemm_f16::f16_small_launch_config`]): the same bits on smaller blocks.
    product_small: Function,
    affine_product_small: Function,
    block_sums: Function,
    gather_affine: Function,
    add: Function,
    last: Function,
    mean: Function,
    _modules: Vec<Arc<LoadedModule>>,
}

/// **What a tied head keeps of the embedding**, decided at the cut and taken once the weights are in.
enum TiedRows {
    KQuant { quant: EncoderKQuant, k: usize },
    Q8 { k: usize },
}

/// The head of a model that ties it to the embedding, kept on the host for the logits at named ids.
enum HeadRows {
    /// A Q8_0 embedding: the codes and the block scales.
    Q8 {
        codes: Vec<u8>,
        scales: Vec<f32>,
        k: usize,
    },
    /// A K-quant embedding: ggml's rows as stored, decoded a row at a time for the ids asked.
    KQuant {
        raw: Vec<u8>,
        quant: EncoderKQuant,
        k: usize,
    },
}

/// The Gemma model's per-layer input projection and its norm.
struct PerLayerInput {
    projection: Matrix,
    norm: DeviceBuffer,
    width: u32,
}

/// The most inputs one pass carries.
pub const PACKED_INPUTS: usize = 32;

/// **The most rows one launch of a weight product reads, a table keyed by target** (`None`: every row of the pass in one
/// launch). A product's grid walks the weight rows for every tile of tokens, so each block of weight rows reads the
/// whole pass's input again: past the card's cache that input is fetched from memory once a block of weight rows. Cut
/// into slabs of rows, each its own launch of the same kernel on the same tile, the input a slab reads stays cached.
/// A row's product reads its own row alone, so the bits are the launch's whatever the cut
/// (`tests/encoder_batch_invariance` holds an input to the bits it has alone across a slab's edge). On the GB10 the
/// Q8 product of Qwen3-Reranker 4B cost 1.82 times as much a row in a pass of 8103 rows as in one of 2518; cut at 2560
/// rows a request of 100 documents took 4.32 s where it took 6.30 (`evidence/TF-P02-104/gb10-reranker-slope-20261130.md`).
/// The other targets keep the one launch until they measure it.
const fn product_slab_rows(target: Target) -> Option<u32> {
    match target {
        Target::Sm121a => Some(2560),
        _ => None,
    }
}

/// The `(first row, rows)` of each launch of a product over `rows` rows on a tile of `tile` tokens: one launch where
/// `limit` is `None` or holds them all, else the least number of slabs within `limit`, of equal length rounded up to
/// whole tiles (the last takes what is left; a slab may pass `limit` by less than a tile).
fn product_slabs(rows: u32, tile: u32, limit: Option<u32>) -> impl Iterator<Item = (u32, u32)> {
    let per = match limit {
        Some(limit) if limit > 0 && rows > limit => rows
            .div_ceil(rows.div_ceil(limit))
            .next_multiple_of(tile.max(1)),
        _ => rows.max(1),
    };
    (0..rows.div_ceil(per)).map(move |index| (index * per, (rows - index * per).min(per)))
}

/// The device buffers of one pass, cut for `max_rows`.
struct Scratch {
    ids: DeviceBuffer,
    positions: DeviceBuffer,
    /// The position of every row of a pass over several inputs.
    positions_packed: DeviceBuffer,
    x: DeviceBuffer,
    h: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    attended: DeviceBuffer,
    proj: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    act: DeviceBuffer,
    last: DeviceBuffer,
    normed_last: DeviceBuffer,
    /// The half-precision copies of a layer's queries, keys and values for the tiled attention.
    q_half: DeviceBuffer,
    k_half: DeviceBuffer,
    /// The keys regrouped by four head elements for the tiled attention's coalesced reads.
    k_blocks: DeviceBuffer,
    v_half: DeviceBuffer,
    /// The half-precision copy of a product's input and, for an affine product, its sums over 32-element blocks.
    input_half: DeviceBuffer,
    input_sums: DeviceBuffer,
    /// A Gemma model's per-layer inputs, `[row][layer][width]`.
    ple: Option<DeviceBuffer>,
    /// Ones the width of the widest head: the weight of the unweighted value norm.
    ones: DeviceBuffer,
    /// The second half of a Q6_K product, before it is added to the first.
    pair: DeviceBuffer,
}

/// **The most positions, up to `most`, whose key/value maps `pool_bytes` pay for**: a key and a value reservation a layer
/// of `row_bytes` a position each, every map charged in whole `granule`s as the budget grants it.
fn region_positions_paid(row_bytes: &[usize], granule: u64, pool_bytes: u64, most: u32) -> u32 {
    let charged = |positions: u64| -> u64 {
        row_bytes
            .iter()
            .map(|row| 2 * (positions * *row as u64).div_ceil(granule) * granule)
            .sum()
    };
    let (mut held, mut past) = (0_u64, u64::from(most) + 1);
    while held + 1 < past {
        let middle = held + (past - held) / 2;
        if charged(middle) <= pool_bytes {
            held = middle;
        } else {
            past = middle;
        }
    }
    u32::try_from(held).unwrap_or(most)
}

/// **The key/value region of an input run in passes**: a reservation a layer for its keys and one for its values, each
/// `max_positions` rows of `kv_heads * head_dim` half values, position-major, so a pass reads its layer's keys `0..n` as
/// one input's. Granules are mapped (zeroed, and charged to the model's account of the card's ledger once it has one) as an
/// input reaches them, and stay mapped: the region is records of the model's pool.
struct KvRegion {
    keys: Vec<crate::driver::GrowableBuffer>,
    values: Vec<crate::driver::GrowableBuffer>,
    /// The kernels' views of each reservation, keys then values a layer.
    views: Vec<(DeviceBuffer, DeviceBuffer)>,
    /// The bytes of one position's keys (or values) a layer.
    row_bytes: Vec<usize>,
    /// The positions every reservation holds mapped.
    mapped: u32,
}

impl KvRegion {
    /// **Reserves the region of `shape`'s layers** for `positions`, nothing mapped.
    fn reserve(card: &Arc<Card>, shape: &EncoderShape, positions: u32) -> R<Self> {
        let block_positions = crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize;
        let (mut keys, mut values, mut views, mut row_bytes) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for g in &shape.geometry {
            let row = (g.kv_heads * g.head_dim) as usize * 2;
            let bytes = positions as usize * row;
            let k = crate::engine::reserve_pool(card, bytes, block_positions * row)?;
            let v = crate::engine::reserve_pool(card, bytes, block_positions * row)?;
            views.push((k.buffer(), v.buffer()));
            keys.push(k);
            values.push(v);
            row_bytes.push(row);
        }
        Ok(Self {
            keys,
            values,
            views,
            row_bytes,
            mapped: 0,
        })
    }

    /// **Maps every layer's keys and values for positions `0..positions`**, all or none: a granule the card or the
    /// model's budget cannot supply leaves the region as it was and refuses as the pool being dry
    /// ([`crate::engine::POOL_FULL`]).
    fn map_to(&mut self, card: &Card, positions: u32) -> R<()> {
        if positions <= self.mapped {
            return Ok(());
        }
        let free = card.free_memory().map_err(fail)?;
        let mut done: Vec<&mut crate::driver::GrowableBuffer> = Vec::new();
        for (index, buffer) in self
            .keys
            .iter_mut()
            .zip(self.values.iter_mut())
            .flat_map(|(k, v)| [k, v])
            .enumerate()
        {
            let row = self.row_bytes[index / 2];
            let len = positions as usize * row;
            // a refused map leaves its own reservation as it was; the earlier ones of this call are undone
            if let Err(error) = buffer.map_beside(0, len, free) {
                for earlier in &mut done {
                    if let Err(refused) = earlier.undo_last_map() {
                        eprintln!(
                            "tenta-backend-nvidia encoder_region_rollback=refused kept=mapped-and-charged refusal={refused:?}"
                        );
                    }
                }
                return Err(EngineError(format!(
                    "{}: the key/value region of {positions} positions: {error:?}",
                    crate::engine::POOL_FULL
                )));
            }
            done.push(buffer);
        }
        self.mapped = positions;
        Ok(())
    }

    /// The bytes every reservation holds mapped.
    fn mapped_bytes(&self) -> u64 {
        self.keys
            .iter()
            .chain(&self.values)
            .map(|buffer| buffer.mapped_bytes() as u64)
            .sum()
    }
}

/// The whole-input encoder of one model on one card.
pub struct NvidiaEncoderEngine {
    card: Arc<Card>,
    shape: EncoderShape,
    /// **The bytes the weights hold on the card** (`engine::held`).
    weights_held: u64,
    /// The reservations the weights and step buffers smaller than a granule lie in, kept while the engine lives.
    _small_weights: Option<crate::driver::GrowableBuffer>,
    _small_steps: Option<crate::driver::GrowableBuffer>,
    kernels: Kernels,
    /// The most rows one launch of a weight product reads on this card ([`product_slab_rows`]).
    slab_rows: Option<u32>,
    layers: Vec<Layer>,
    embedding_codes: DeviceBuffer,
    embedding_scales: DeviceBuffer,
    /// An affine embedding's block biases.
    embedding_biases: Option<DeviceBuffer>,
    /// A Q6_K embedding's second half: codes, scales and biases (see `encoder_kquant`).
    embedding_second: Option<(DeviceBuffer, DeviceBuffer, DeviceBuffer)>,
    output_norm: DeviceBuffer,
    head: Option<HeadRows>,
    per_layer: Option<PerLayerInput>,
    /// The cosine and sine of each rotary table.
    ropes: Vec<(DeviceBuffer, DeviceBuffer)>,
    scratch: Scratch,
    /// The key/value region of an input past one pass, where the shape runs long inputs in passes.
    region: Option<KvRegion>,
    /// **The longest input**: the shape's `max_positions`, cut to what the model's pool holds once it joins the one
    /// budget ([`Self::bound_by_pool`]).
    longest: u32,
    /// The integer path, or `None` for a model computed in half precision.
    integer: Option<Integer>,
    /// The weights and the step buffers as accounts of the card's ledger (ADR-0069 step 2a), given back with the engine
    /// once every buffer above is freed (fields drop in order).
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
}

/// **An affine destination cut**: codes, block scales and block biases of `n` rows of `k` allocated unwritten and
/// named in `fill` in `form`.
fn affine_cut(
    card: &Arc<Card>,
    fill: &mut WeightFill,
    name: &str,
    (n, k): (u32, u32),
    (form, pull): (WeightForm, Pull),
) -> R<(DeviceBuffer, DeviceBuffer, DeviceBuffer)> {
    let (codes, blocks) = (n as usize * k as usize, n as usize * k as usize / 32 * 4);
    let data = crate::engine::held::weight_of(card, codes)?;
    let scale = crate::engine::held::weight_of(card, blocks)?;
    let bias = crate::engine::held::weight_of(card, blocks)?;
    fill.name_affine(
        name,
        (&data, &scale, &bias),
        (codes, blocks, blocks),
        (form, pull),
    )?;
    Ok((data, scale, bias))
}

/// **A matrix cut**: planned from the source's kind and shape (nothing of it read), allocated unwritten and named in
/// `fill` in the form the encoder's product reads.
fn matrix(
    card: &Arc<Card>,
    source: &mut dyn WeightSource,
    fill: &mut WeightFill,
    name: &str,
) -> R<Matrix> {
    if source.is_affine(name)? {
        let (k, n, group) = source.affine_shape(name)?;
        if !k.is_multiple_of(64) || !n.is_multiple_of(16) || !group.is_multiple_of(32) {
            return Err(EngineError(format!(
                "{name}: an affine matrix of {n} by {k} in groups of {group}"
            )));
        }
        let (data, scale, bias) = affine_cut(
            card,
            fill,
            name,
            (n, k),
            (WeightForm::Affine { k, tiles: true }, Pull::Affine),
        )?;
        return Ok(Matrix {
            data,
            scale,
            bias: Some(bias),
            k,
            n,
            second: None,
        });
    }
    let kind = source.kind(name)?;
    if matches!(kind, WeightKind::Q4K | WeightKind::Q5K | WeightKind::Q6K) {
        return kquant_matrix(card, source, fill, name, kind);
    }
    if kind != WeightKind::Q8 {
        return Err(EngineError(format!(
            "{name}: the encoder reads Q8_0, K-quant and MLX affine matrices"
        )));
    }
    let (k, n) = source.dims(name)?;
    if !k.is_multiple_of(32) || !n.is_multiple_of(16) {
        return Err(EngineError(format!("{name}: a Q8_0 matrix of {n} by {k}")));
    }
    let (codes, scales) = (n as usize * k as usize, n as usize * k as usize / 32 * 4);
    let data = crate::engine::held::weight_of(card, codes)?;
    let scale = crate::engine::held::weight_of(card, scales)?;
    fill.name_split(
        name,
        (&data, &scale),
        (codes, scales),
        (WeightForm::Q8Tiles { k }, Pull::Q8),
    )?;
    Ok(Matrix {
        data,
        scale,
        bias: None,
        k,
        n,
        second: None,
    })
}

/// **A Q4_K, Q5_K or Q6_K matrix cut**, to be unpacked on the host (`encoder_kquant`) into the affine form of the
/// encoder's own product; a Q6_K matrix is two such halves of one tensor.
fn kquant_matrix(
    card: &Arc<Card>,
    source: &mut dyn WeightSource,
    fill: &mut WeightFill,
    name: &str,
    kind: WeightKind,
) -> R<Matrix> {
    let (k, n) = source.dims(name)?;
    if !k.is_multiple_of(256) || !n.is_multiple_of(16) {
        return Err(EngineError(format!(
            "{name}: a K-quant matrix of {n} by {k}"
        )));
    }
    let bits = match kind {
        WeightKind::Q4K => 4,
        WeightKind::Q5K => 5,
        _ => 6,
    };
    let mut half = |second: bool| -> R<Matrix> {
        let form = WeightForm::EncoderKquant {
            k,
            bits,
            second,
            tiles: true,
        };
        let (data, scale, bias) = affine_cut(card, fill, name, (n, k), (form, Pull::KQuantRows))?;
        Ok(Matrix {
            data,
            scale,
            bias: Some(bias),
            k,
            n,
            second: None,
        })
    };
    let mut matrix = half(false)?;
    if bits == 6 {
        matrix.second = Some(Box::new(half(true)?));
    }
    Ok(matrix)
}

fn sized_matrix(
    card: &Arc<Card>,
    source: &mut dyn WeightSource,
    fill: &mut WeightFill,
    name: &str,
    k: u32,
    n: u32,
) -> R<Matrix> {
    let w = matrix(card, source, fill, name)?;
    if w.k != k || w.n != n {
        return Err(EngineError(format!(
            "{name}: {} by {}, not {n} by {k}",
            w.n, w.k
        )));
    }
    Ok(w)
}

/// **A gain cut**: `values` `f32` values allocated unwritten and named in `fill` (its length is the fill's to hold).
fn gain(card: &Arc<Card>, fill: &mut WeightFill, name: &str, values: u32) -> R<DeviceBuffer> {
    let bytes = values as usize * 4;
    let buffer = crate::engine::held::weight_of(card, bytes)?;
    fill.name(name, &buffer, (0, bytes), (WeightForm::Copy, Pull::F32s))?;
    Ok(buffer)
}

/// The record of a rotary's per-pair divisors.
const ROPE_DIVISORS: &str = "rope_freqs.weight";

/// **The rotary tables of every rope kind**, over the divisors of [`ROPE_DIVISORS`] where the shape names them.
fn rope_tables(
    card: &Arc<Card>,
    shape: &EncoderShape,
    divisors: Option<&[f32]>,
) -> R<Vec<(DeviceBuffer, DeviceBuffer)>> {
    let floats = |x: &[f32]| -> R<DeviceBuffer> {
        crate::engine::held::step_upload(
            card,
            &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
    };
    let mut ropes = Vec::new();
    for (index, kind) in shape.ropes.iter().enumerate() {
        // a table's rotary width is the head width of the layers that name it
        let dim = shape
            .geometry
            .iter()
            .find(|g| g.rope == index)
            .map_or(0, |g| g.head_dim) as usize;
        let (cos, sin) = match divisors {
            Some(divisors) => {
                if divisors.len() != dim / 2 {
                    return Err(EngineError(format!(
                        "{ROPE_DIVISORS} holds {} divisors, the rotary has {} pairs",
                        divisors.len(),
                        dim / 2
                    )));
                }
                rotary_table_divided(kind.base, dim, shape.max_positions as usize, divisors)
            }
            None => rotary::rotary_table(kind.base, dim, shape.max_positions as usize),
        };
        ropes.push((floats(&cos)?, floats(&sin)?));
    }
    Ok(ropes)
}

/// The `f32` values of a host destination's bytes.
fn floats_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

impl NvidiaEncoderEngine {
    /// Loads the model of `source` onto `card`, its products computed in `activation`.
    ///
    /// # Errors
    /// [`Activation::Q8Blocks`] for a model with a matrix the integer product does not read (an affine or K-quant one, or a
    /// width that is not a whole number of 64), a shape the encoder does not run, a tensor missing or of another type, or a driver refusal.
    #[allow(clippy::chunks_exact_to_as_chunks)] // as_chunks is newer than the workspace's rustc
    #[allow(clippy::too_many_lines)]
    pub fn from_source(
        card: &Arc<Card>,
        shape: &EncoderShape,
        source: &mut dyn WeightSource,
        activation: Activation,
        attention: EncoderAttention,
    ) -> R<Self> {
        Self::cut(card, shape, source, activation, attention)?.filled_from(source)
    }

    /// **The encoder cut, for its weights to be placed as they arrive** ([`EngineCut`]): what [`Self::from_source`] builds
    /// before a weight is read, `source` asked only each tensor's kind and shape; the finish takes what arrives with the
    /// weights (a tied head's rows, the layers' output scales, the rotary's divisors).
    ///
    /// # Errors
    /// As [`Self::from_source`], but for what the weights' bytes refuse.
    pub(crate) fn cut(
        card: &Arc<Card>,
        shape: &EncoderShape,
        source: &mut dyn WeightSource,
        activation: Activation,
        attention: EncoderAttention,
    ) -> R<EngineCut<Self>> {
        shape.check()?;
        if shape.max_positions > shape.max_rows && attention != EncoderAttention::Half {
            return Err(EngineError(format!(
                "an input of {} positions runs in passes of the half-precision attention; the f32 one takes {} rows",
                shape.max_positions, shape.max_rows
            )));
        }
        let t: Target = crate::engine::target_of(card)?;
        // every weight and step buffer the build uploads is counted at what its allocation takes (the memory contract's C6)
        let weights_held =
            crate::engine::held::Held::open(card, crate::engine::held::HeldKind::Weights);
        let steps_held =
            crate::engine::held::Held::open(card, crate::engine::held::HeldKind::Steps);
        let mut keep = Vec::new();
        let mut flash = Vec::new();
        for g in &shape.geometry {
            if attention == EncoderAttention::Half
                && encoder_flash::flash_supports(g.head_dim)
                && !flash.iter().any(|(d, _)| *d == g.head_dim)
            {
                flash.push((
                    g.head_dim,
                    load_kernel(
                        card,
                        e(encoder_flash::encoder_flash_attention_f16(t, g.head_dim))?,
                        &mut keep,
                    )?,
                ));
            }
        }
        let mut kernels = Kernels {
            gather: load_kernel(card, e(q8_gemm::embedding_gather_q8_f32(t))?, &mut keep)?,
            gather_affine: load_kernel(
                card,
                e(q8_gemm::embedding_gather_affine_f32(t))?,
                &mut keep,
            )?,
            affine_product: load_kernel(
                card,
                e(q8_gemm_f16::affine_gemm_f16_tiled(t))?,
                &mut keep,
            )?,
            product_small: load_kernel(card, e(q8_gemm_f16::q8_gemm_f16_small(t))?, &mut keep)?,
            affine_product_small: load_kernel(
                card,
                e(q8_gemm_f16::affine_gemm_f16_small(t))?,
                &mut keep,
            )?,
            block_sums: load_kernel(card, e(q8_gemm_f16::block_sums_f16(t))?, &mut keep)?,
            rms: load_kernel(card, e(rms_norm::rms_norm_f32(t))?, &mut keep)?,
            product: load_kernel(card, e(q8_gemm_f16::q8_gemm_f16_tiled(t))?, &mut keep)?,
            rotary: load_kernel(
                card,
                e(if shape.adjacent_rotary {
                    rotary::rotary_interleaved_f32(t)
                } else {
                    rotary::rotary_f32(t)
                })?,
                &mut keep,
            )?,
            attention: load_kernel(
                card,
                e(encoder_attention::encoder_attention_f32(t))?,
                &mut keep,
            )?,
            attention_tiled: load_kernel(
                card,
                e(encoder_attention::encoder_attention_tiled_f32(t))?,
                &mut keep,
            )?,
            k_blocks: load_kernel(
                card,
                e(encoder_attention::encoder_k_blocks_f32(t))?,
                &mut keep,
            )?,
            to_half: load_kernel(card, e(encoder_flash::f32_to_f16_rows(t))?, &mut keep)?,
            flash,
            silu: load_kernel(card, e(elementwise::silu_gate_f32(t))?, &mut keep)?,
            gelu_mul: load_kernel(
                card,
                e(encoder_elementwise::gelu_tanh_mul_f32(t))?,
                &mut keep,
            )?,
            gelu_mul_strided: load_kernel(
                card,
                e(encoder_elementwise::gelu_tanh_mul_strided_f32(t))?,
                &mut keep,
            )?,
            scale: load_kernel(card, e(encoder_elementwise::scale_f32(t))?, &mut keep)?,
            add: load_kernel(card, e(elementwise::residual_add_f32(t))?, &mut keep)?,
            last: load_kernel(card, e(elementwise::gather_last_rows_f32(t))?, &mut keep)?,
            mean: load_kernel(card, e(encoder_attention::mean_rows_f32(t))?, &mut keep)?,
            _modules: keep,
        };
        let mut fill = WeightFill::default();
        let mut layers = Vec::with_capacity(shape.layers);
        for (i, g) in shape.geometry.iter().enumerate() {
            let (qd, kvd) = (g.q_heads * g.head_dim, g.kv_heads * g.head_dim);
            let n = |part: &str| format!("blk.{i}.{part}.weight");
            let (q, k, v) = (
                sized_matrix(card, source, &mut fill, &n("attn_q"), shape.hidden, qd)?,
                sized_matrix(card, source, &mut fill, &n("attn_k"), shape.hidden, kvd)?,
                sized_matrix(card, source, &mut fill, &n("attn_v"), shape.hidden, kvd)?,
            );
            let out = sized_matrix(card, source, &mut fill, &n("attn_output"), qd, shape.hidden)?;
            let (gate, up) = (
                sized_matrix(
                    card,
                    source,
                    &mut fill,
                    &n("ffn_gate"),
                    shape.hidden,
                    shape.feed_forward,
                )?,
                sized_matrix(
                    card,
                    source,
                    &mut fill,
                    &n("ffn_up"),
                    shape.hidden,
                    shape.feed_forward,
                )?,
            );
            let down = sized_matrix(
                card,
                source,
                &mut fill,
                &n("ffn_down"),
                shape.feed_forward,
                shape.hidden,
            )?;
            let (q_norm, k_norm) = if shape.head_norms {
                (
                    Some(gain(card, &mut fill, &n("attn_q_norm"), g.head_dim)?),
                    Some(gain(card, &mut fill, &n("attn_k_norm"), g.head_dim)?),
                )
            } else {
                (None, None)
            };
            let gemma = if let Some(spec) = shape.gemma {
                Some(GemmaLayer {
                    post_attention_norm: gain(
                        card,
                        &mut fill,
                        &n("post_attention_norm"),
                        shape.hidden,
                    )?,
                    post_feed_norm: gain(card, &mut fill, &n("post_ffw_norm"), shape.hidden)?,
                    input_gate: sized_matrix(
                        card,
                        source,
                        &mut fill,
                        &n("inp_gate"),
                        shape.hidden,
                        spec.per_layer_input,
                    )?,
                    projection: sized_matrix(
                        card,
                        source,
                        &mut fill,
                        &n("proj"),
                        spec.per_layer_input,
                        shape.hidden,
                    )?,
                    post_input_norm: gain(card, &mut fill, &n("post_norm"), shape.hidden)?,
                    // the layer's output scale arrives with the weights: taken once they are whole
                    scalar: {
                        fill.name_host(
                            &n("layer_output_scale"),
                            4,
                            (WeightForm::Copy, Pull::F32s),
                        )?;
                        f32::NAN
                    },
                })
            } else {
                None
            };
            layers.push(Layer {
                attn_norm: gain(card, &mut fill, &n("attn_norm"), shape.hidden)?,
                q,
                k,
                v,
                q_norm,
                k_norm,
                out,
                ffn_norm: gain(card, &mut fill, &n("ffn_norm"), shape.hidden)?,
                gate,
                up,
                down,
                gemma,
            });
        }
        let mut embedding_second = None;
        // a tied head keeps the embedding's rows on the host: a K-quant's raw rows by the fill's host destination, a
        // Q8_0's codes and scales read back from the table once filled
        let mut tied_rows: Option<TiedRows> = None;
        let embedding_kind = source.kind("token_embd.weight")?;
        let embedding = "token_embd.weight";
        let (embedding_codes, embedding_scales, embedding_biases) = if matches!(
            embedding_kind,
            WeightKind::Q4K | WeightKind::Q5K | WeightKind::Q6K
        ) {
            let (k, n) = source.dims(embedding)?;
            if k != shape.hidden || n != shape.vocabulary || !k.is_multiple_of(256) {
                return Err(EngineError(format!(
                    "the embedding is {n} by {k}, not {} by {}",
                    shape.vocabulary, shape.hidden
                )));
            }
            let (quant, bits, block) = match embedding_kind {
                WeightKind::Q6K => (EncoderKQuant::Q6, 6, 210),
                WeightKind::Q5K => (EncoderKQuant::Q5, 5, 176),
                _ => (EncoderKQuant::Q4, 4, 144),
            };
            let half = |second: bool| {
                (
                    WeightForm::EncoderKquant {
                        k,
                        bits,
                        second,
                        tiles: false,
                    },
                    Pull::KQuantRows,
                )
            };
            let first = affine_cut(card, &mut fill, embedding, (n, k), half(false))?;
            if bits == 6 {
                embedding_second =
                    Some(affine_cut(card, &mut fill, embedding, (n, k), half(true))?);
            }
            if shape.tied_head {
                let raw = n as usize * k as usize / 256 * block;
                fill.name_host(
                    embedding,
                    raw,
                    (
                        WeightForm::Plain {
                            step: block as u32,
                            k,
                        },
                        Pull::KQuantRows,
                    ),
                )?;
                tied_rows = Some(TiedRows::KQuant {
                    quant,
                    k: k as usize,
                });
            }
            (first.0, first.1, Some(first.2))
        } else if source.is_affine(embedding)? {
            let (k, n, group) = source.affine_shape(embedding)?;
            if k != shape.hidden || n != shape.vocabulary {
                return Err(EngineError(format!(
                    "the embedding is {n} by {k}, not {} by {}",
                    shape.vocabulary, shape.hidden
                )));
            }
            // an affine table keeps no host rows, so a tied head (a reranker's selected logits) is not served from it
            if !group.is_multiple_of(32) {
                return Err(EngineError(
                    "an affine embedding needs groups of whole 32-blocks".into(),
                ));
            }
            let (data, scale, bias) = affine_cut(
                card,
                &mut fill,
                embedding,
                (n, k),
                (WeightForm::Affine { k, tiles: false }, Pull::Affine),
            )?;
            (data, scale, Some(bias))
        } else {
            let (k, n) = source.dims(embedding)?;
            if k != shape.hidden || n != shape.vocabulary || !k.is_multiple_of(32) {
                return Err(EngineError(format!(
                    "the embedding is {n} by {k}, not {} by {}",
                    shape.vocabulary, shape.hidden
                )));
            }
            let (codes, scales) = (n as usize * k as usize, n as usize * k as usize / 32 * 4);
            let data = crate::engine::held::weight_of(card, codes)?;
            let scale = crate::engine::held::weight_of(card, scales)?;
            fill.name_split(
                embedding,
                (&data, &scale),
                (codes, scales),
                (WeightForm::Q8Rows { k }, Pull::Q8),
            )?;
            if shape.tied_head {
                tied_rows = Some(TiedRows::Q8 { k: k as usize });
            }
            (data, scale, None)
        };
        let output_norm = gain(card, &mut fill, "output_norm.weight", shape.hidden)?;
        let per_layer = if let Some(spec) = shape.gemma {
            let width = spec.per_layer_input;
            Some(PerLayerInput {
                projection: sized_matrix(
                    card,
                    source,
                    &mut fill,
                    "per_layer_model_proj.weight",
                    shape.hidden,
                    width * u32::try_from(shape.layers).map_err(fail)?,
                )?,
                norm: gain(card, &mut fill, "per_layer_proj_norm.weight", width)?,
                width,
            })
        } else {
            None
        };
        // the rotary's divisors arrive with the weights: its tables are made once they are whole
        let ropes = if shape.rope_divisors {
            let (pairs, _) = source.dims(ROPE_DIVISORS)?;
            fill.name_host(
                ROPE_DIVISORS,
                pairs as usize * 4,
                (WeightForm::Copy, Pull::F32s),
            )?;
            Vec::new()
        } else {
            rope_tables(card, shape, None)?
        };
        let floats = |x: &[f32]| -> R<DeviceBuffer> {
            crate::engine::held::step_upload(
                card,
                &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            )
        };
        let rows = shape.max_rows as usize;
        let zero = |floats: usize| crate::engine::held::step_zeros(card, floats * 4);
        let (widest_q, widest_k) = (shape.widest_query() as usize, shape.widest_key() as usize);
        let scratch = Scratch {
            ids: crate::engine::held::step_zeros(card, rows * 4)?,
            positions: crate::engine::held::step_upload(
                card,
                &(0..rows as u32)
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )?,
            positions_packed: crate::engine::held::step_zeros(card, rows * 4)?,
            x: zero(rows * shape.hidden as usize)?,
            h: zero(rows * shape.hidden as usize)?,
            q: zero(rows * widest_q)?,
            k: zero(rows * widest_k)?,
            v: zero(rows * widest_k)?,
            attended: zero(rows * widest_q.max(shape.hidden as usize))?,
            proj: zero(rows * shape.hidden as usize)?,
            gate: zero(rows * shape.feed_forward as usize)?,
            up: zero(rows * shape.feed_forward as usize)?,
            act: zero(rows * shape.feed_forward as usize)?,
            last: zero(shape.hidden as usize * PACKED_INPUTS)?,
            normed_last: zero(shape.hidden as usize * PACKED_INPUTS)?,
            q_half: crate::engine::held::step_zeros(card, rows * widest_q * 2)?,
            k_half: crate::engine::held::step_zeros(card, rows * widest_k * 2)?,
            k_blocks: zero(rows * widest_k)?,
            v_half: crate::engine::held::step_zeros(card, rows * widest_k * 2)?,
            input_half: crate::engine::held::step_zeros(
                card,
                if activation == Activation::Half {
                    rows * widest_q
                        .max(shape.hidden as usize)
                        .max(shape.feed_forward as usize)
                        * 2
                } else {
                    16
                },
            )?,
            input_sums: crate::engine::held::step_zeros(
                card,
                if activation == Activation::Half {
                    rows * widest_q
                        .max(shape.hidden as usize)
                        .max(shape.feed_forward as usize)
                        / 8
                } else {
                    16
                },
            )?,
            ple: shape
                .gemma
                .map(|spec| zero(rows * shape.layers * spec.per_layer_input as usize))
                .transpose()?,
            ones: floats(&vec![1.0f32; shape.widest_head() as usize])?,
            pair: zero(
                rows * widest_q
                    .max(widest_k)
                    .max(shape.hidden as usize)
                    .max(shape.feed_forward as usize)
                    .max(
                        shape
                            .gemma
                            .map_or(0, |spec| shape.layers * spec.per_layer_input as usize),
                    ),
            )?,
        };
        let integer = if activation == Activation::Q8Blocks {
            let every_matrix_is_integer = layers.iter().all(|layer| {
                [
                    &layer.q,
                    &layer.k,
                    &layer.v,
                    &layer.out,
                    &layer.gate,
                    &layer.up,
                    &layer.down,
                ]
                .into_iter()
                .chain(
                    layer
                        .gemma
                        .iter()
                        .flat_map(|gemma| [&gemma.input_gate, &gemma.projection]),
                )
                .all(Matrix::integer_product)
            }) && per_layer
                .as_ref()
                .is_none_or(|per_layer| per_layer.projection.integer_product());
            if !every_matrix_is_integer {
                return Err(EngineError(
                    "the integer product reads Q8_0 matrices of whole stages only; this model has an affine, a K-quant or a ragged one"
                        .into(),
                ));
            }
            let widest = rows
                * widest_q
                    .max(shape.hidden as usize)
                    .max(shape.feed_forward as usize);
            let integer = Integer {
                quantize: load_kernel(
                    card,
                    e(q8_gemm::q8_quantize_f32(t))?,
                    &mut kernels._modules,
                )?,
                product_small: load_kernel(
                    card,
                    e(q8_gemm::q8_gemm_s8_small(t))?,
                    &mut kernels._modules,
                )?,
                products: q8_gemm::S8_ENCODER_TILES
                    .iter()
                    .map(|tokens| {
                        load_kernel(
                            card,
                            e(q8_gemm::q8_gemm_s8_encoder(t, *tokens))?,
                            &mut kernels._modules,
                        )
                    })
                    .collect::<R<Vec<_>>>()?,
                multiprocessors: card.info().multiprocessors,
                codes: crate::engine::held::step_zeros(card, widest)?,
                scales: crate::engine::held::step_zeros(card, widest / 8)?,
            };
            Some(integer)
        } else {
            None
        };
        let (weights_held, small_weights) = weights_held.close();
        let (steps_held, small_steps) = steps_held.close();
        let class_accounts = crate::engine::held::class_accounts(card, weights_held, steps_held);
        // reserved after the step buffers' count closes: the region is the pool's, mapped as inputs reach it, as many
        // positions as one encode request reserves on every device (a causal encoder: its whole window, in blocks)
        let region = if shape.max_positions > shape.max_rows {
            let positions = tenta_cache::kv_extents::encode_request_positions(
                crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
                shape.bidirectional,
                false,
                shape.max_rows as usize,
                shape.max_positions as usize,
            )
            .and_then(|positions| u32::try_from(positions).ok())
            .ok_or("an encode request's positions")?;
            Some(KvRegion::reserve(card, shape, positions)?)
        } else {
            None
        };
        let engine = Self {
            card: card.clone(),
            shape: shape.clone(),
            weights_held,
            _small_weights: small_weights,
            _small_steps: small_steps,
            _class_accounts: class_accounts,
            kernels,
            slab_rows: product_slab_rows(crate::engine::target_of(card)?),
            layers,
            embedding_codes,
            embedding_scales,
            embedding_biases,
            embedding_second,
            output_norm,
            per_layer,
            ropes,
            scratch,
            region,
            longest: shape.max_positions,
            integer,
            head: None,
        };
        let shape = shape.clone();
        Ok(EngineCut::new(fill, move |fill| {
            engine.finished(fill, &shape, tied_rows)
        }))
    }

    /// **The encoder once its weights are whole**: the layers' output scales and the rotary's tables from the values that
    /// arrived with them, and a tied head's rows.
    fn finished(
        self,
        fill: &mut WeightFill,
        shape: &EncoderShape,
        tied_rows: Option<TiedRows>,
    ) -> R<Self> {
        let mut engine = self;
        let value = |fill: &mut WeightFill, name: &str| -> R<Vec<f32>> {
            fill.take_host(name)
                .map(|bytes| floats_of(&bytes))
                .ok_or_else(|| EngineError(format!("{name} has no destination")))
        };
        for (index, layer) in engine.layers.iter_mut().enumerate() {
            if let Some(gemma) = layer.gemma.as_mut() {
                let name = format!("blk.{index}.layer_output_scale.weight");
                gemma.scalar = match value(fill, &name)?.as_slice() {
                    [one] => *one,
                    other => {
                        return Err(EngineError(format!(
                            "{name}: {} values, not one",
                            other.len()
                        )));
                    }
                };
            }
        }
        if shape.rope_divisors {
            let divisors = value(fill, ROPE_DIVISORS)?;
            engine.ropes = rope_tables(&engine.card, shape, Some(&divisors))?;
        }
        let embedding = "token_embd.weight";
        engine.head = match tied_rows {
            Some(TiedRows::KQuant { quant, k }) => Some(HeadRows::KQuant {
                raw: fill
                    .take_host(embedding)
                    .ok_or("the tied head's rows have no destination")?,
                quant,
                k,
            }),
            Some(TiedRows::Q8 { k }) => {
                // the table's planned rows, never a buffer's rounding past them
                let mut codes = vec![0_u8; shape.vocabulary as usize * k];
                engine
                    .embedding_codes
                    .read(&mut codes)
                    .map_err(|error| EngineError(format!("the tied head's codes: {error}")))?;
                let mut scales = vec![0_u8; shape.vocabulary as usize * k / 32 * 4];
                engine
                    .embedding_scales
                    .read(&mut scales)
                    .map_err(|error| EngineError(format!("the tied head's scales: {error}")))?;
                Some(HeadRows::Q8 {
                    codes,
                    scales: scales
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect(),
                    k,
                })
            }
            None => None,
        };
        Ok(engine)
    }

    /// The card the encoder runs on.
    #[must_use]
    pub const fn card(&self) -> &Arc<Card> {
        &self.card
    }

    /// **The bytes the encoder's weights hold on the card**, as its build counted them (`engine::held`).
    #[must_use]
    pub const fn weights_on_card_bytes(&self) -> u64 {
        self.weights_held
    }

    /// **The longest input**, in tokens: one pass, or the region's positions where long inputs run in passes.
    #[must_use]
    pub const fn window(&self) -> u32 {
        self.longest
    }

    /// **Cuts the longest input to the positions `pool_bytes` of key/value region hold** (the model's `P` under its cap),
    /// each reservation's map counted in whole granules as the budget charges it, never below one pass. A longer input is
    /// refused before anything runs; one inside the bound that still finds no room (another model on the card holds part
    /// of `P`) is refused as memory ([`crate::engine::POOL_FULL`]), never part way.
    pub fn bound_by_pool(&mut self, pool_bytes: u64) {
        let Some(region) = &self.region else {
            return;
        };
        let granule = region
            .keys
            .first()
            .map_or(1, |buffer| buffer.granule().max(1)) as u64;
        self.longest = region_positions_paid(
            &region.row_bytes,
            granule,
            pool_bytes,
            self.shape.max_positions,
        )
        .max(self.shape.max_rows);
    }

    /// **The rows of one pass**: the longest input that runs in one pass and the most rows packed inputs share.
    #[must_use]
    pub const fn pass_rows(&self) -> u32 {
        self.shape.max_rows
    }

    /// **The bytes of one map granule of the key/value region**, zero for an engine without one.
    #[must_use]
    pub fn region_granule_bytes(&self) -> u64 {
        self.region
            .as_ref()
            .and_then(|region| region.keys.first())
            .map_or(0, |buffer| buffer.granule() as u64)
    }

    /// **The bytes the key/value region holds mapped**: records of the model's pool.
    #[must_use]
    pub fn region_mapped_bytes(&self) -> u64 {
        self.region.as_ref().map_or(0, KvRegion::mapped_bytes)
    }

    /// **Charges every map of the key/value region to `account`** (the model's account of the card's ledger): the bytes
    /// mapped now are registered and every later map is a grant of the device's one byte budget.
    ///
    /// # Errors
    /// The budget has no room for the bytes the region holds mapped already.
    pub fn attach_ledger(&mut self, account: &Arc<tenta_cache::device_ledger::Account>) -> R<()> {
        if let Some(region) = &mut self.region {
            for buffer in region.keys.iter_mut().chain(region.values.iter_mut()) {
                buffer.attach_account(Arc::clone(account)).map_err(fail)?;
            }
        }
        Ok(())
    }

    /// The precision every layer's attention computes in: [`EncoderAttention::Half`] only if the flash kernel serves the head
    /// width of each layer.
    #[must_use]
    pub fn attention(&self) -> EncoderAttention {
        if self.shape.geometry.iter().all(|g| {
            self.kernels
                .flash
                .iter()
                .any(|(width, _)| *width == g.head_dim)
        }) {
            EncoderAttention::Half
        } else {
            EncoderAttention::F32
        }
    }

    /// The format the products' activations are computed in.
    #[must_use]
    pub const fn activation(&self) -> Activation {
        if self.integer.is_some() {
            Activation::Q8Blocks
        } else {
            Activation::Half
        }
    }

    /// The hidden width.
    #[must_use]
    pub const fn hidden(&self) -> u32 {
        self.shape.hidden
    }

    fn rms(
        &self,
        input: &DeviceBuffer,
        gain: &DeviceBuffer,
        out: &DeviceBuffer,
        w: u32,
        rows: u32,
    ) -> R<()> {
        self.kernels.rms.launch(
            [rows, 1, 1],
            [256, 1, 1],
            0,
            &[
                Arg::Ptr(input),
                Arg::Ptr(gain),
                Arg::Ptr(out),
                Arg::U32(w),
                f(self.shape.eps),
            ],
            None,
        )?;
        Ok(())
    }

    /// The product of `rows` rows of `input` with `w` into `out`: the activations rounded to half as they enter the
    /// matrix unit, the weights' block dots in `f32` ([`q8_gemm_f16`]), or quantised to Q8 blocks and multiplied on the
    /// integer unit ([`q8_gemm`]), by the model's [`Activation`].
    fn product(&self, input: &DeviceBuffer, w: &Matrix, out: &DeviceBuffer, rows: u32) -> R<()> {
        self.products(input, &[(w, out)], rows)
    }

    /// The products of several matrices of one input (the queries', keys' and values', the gate's and the up's): the input
    /// is rounded to half (and its block sums taken), or quantised to Q8 blocks, once for all of them.
    fn products(
        &self,
        input: &DeviceBuffer,
        matrices: &[(&Matrix, &DeviceBuffer)],
        rows: u32,
    ) -> R<()> {
        let first = matrices[0].0;
        let sums = matrices
            .iter()
            .any(|(w, _)| w.bias.is_some() || w.second.as_ref().is_some_and(|s| s.bias.is_some()));
        if matrices.iter().any(|(w, _)| w.k != first.k) {
            return Err(EngineError("matrices of one input differ in width".into()));
        }
        if let Some(integer) = &self.integer {
            self.quantize_input(integer, input, first.k, rows)?;
            for (w, out) in matrices {
                self.product_integer(integer, w, out, rows)?;
            }
            return Ok(());
        }
        self.convert_input(input, first.k, rows, sums)?;
        for (w, out) in matrices {
            self.product_half(w, out, rows)?;
            if let Some(second) = &w.second {
                self.product_half(second, &self.scratch.pair, rows)?;
                self.add(out, &self.scratch.pair, rows * w.n)?;
            }
        }
        Ok(())
    }

    /// `rows` rows of `input` (`k` wide) quantised per 32 elements into the integer path's codes and scales.
    fn quantize_input(&self, integer: &Integer, input: &DeviceBuffer, k: u32, rows: u32) -> R<()> {
        let c = q8_gemm::quantize_launch_config(k, rows).ok_or("quantize launch")?;
        integer.quantize.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(input),
                Arg::Ptr(&integer.codes),
                Arg::Ptr(&integer.scales),
                Arg::U32(k),
                Arg::U32(rows),
            ],
            None,
        )?;
        Ok(())
    }

    /// One Q8_0 matrix's product over the quantised input: the small-token blocks up to [`q8_gemm::S8_SMALL_LIMIT`]
    /// tokens and [`q8_gemm::S8_SMALL_OUTPUTS`] outputs, the large block above on the token tile
    /// [`q8_gemm::encoder_token_tile`] picks (the same bits).
    fn product_integer(
        &self,
        integer: &Integer,
        w: &Matrix,
        out: &DeviceBuffer,
        rows: u32,
    ) -> R<()> {
        let (g, product, tile) = match q8_gemm::small_launch_config(w.k, w.n, rows) {
            Some(g) => (g, &integer.product_small, q8_gemm::S8_SMALL_TOKENS),
            None => {
                let tokens = q8_gemm::encoder_token_tile(w.n, rows, integer.multiprocessors);
                let at = q8_gemm::S8_ENCODER_TILES
                    .iter()
                    .position(|t| *t == tokens)
                    .ok_or("s8 product tile")?;
                let g = q8_gemm::tiled_tokens_launch_config(w.k, w.n, rows, tokens)
                    .ok_or("s8 product launch")?;
                (g, &integer.products[at], tokens)
            }
        };
        // the kernel and its tile are the pass's; the launch is cut into slabs of rows ([`product_slab_rows`])
        let (k, n) = (w.k as usize, w.n as usize);
        for (first, slab) in product_slabs(rows, tile, self.slab_rows) {
            let (at, len) = (first as usize, slab as usize);
            let codes = integer.codes.view(at * k, len * k).map_err(fail)?;
            let scales = integer
                .scales
                .view(at * (k / 8), len * (k / 8))
                .map_err(fail)?;
            let out = out.view(at * n * 4, len * n * 4).map_err(fail)?;
            let mut grid = g.grid;
            grid[0] = slab.div_ceil(tile);
            product.launch(
                grid,
                g.block,
                g.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&w.data),
                    Arg::Ptr(&w.scale),
                    Arg::View(&codes),
                    Arg::View(&scales),
                    Arg::View(&out),
                    Arg::U32(w.k),
                    Arg::U32(w.n),
                    Arg::U32(slab),
                ],
                None,
            )?;
        }
        Ok(())
    }

    /// `rows` rows of `input` (`k` wide) rounded to half into the scratch, with their blocks' sums when the products need them.
    fn convert_input(&self, input: &DeviceBuffer, k: u32, rows: u32, sums: bool) -> R<()> {
        let count = rows * k;
        let c = encoder_flash::convert_launch_config(count).ok_or("convert launch")?;
        self.kernels.to_half.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(input),
                Arg::Ptr(&self.scratch.input_half),
                Arg::U32(count),
            ],
            None,
        )?;
        if sums {
            let blocks = rows * k / 32;
            let c = q8_gemm_f16::block_sums_launch_config(blocks).ok_or("block sums launch")?;
            self.kernels.block_sums.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&self.scratch.input_half),
                    Arg::Ptr(&self.scratch.input_sums),
                    Arg::U32(blocks),
                ],
                None,
            )?;
        }
        Ok(())
    }

    /// One affine or Q8_0 matrix's product (the half of a Q6_K pair is one) over the converted input.
    fn product_half(&self, w: &Matrix, out: &DeviceBuffer, rows: u32) -> R<()> {
        let small_launch = q8_gemm_f16::f16_small_launch_config(w.k, w.n, rows);
        let small = small_launch.is_some();
        let g = small_launch
            .or_else(|| q8_gemm_f16::f16_launch_config(w.k, w.n, rows))
            .ok_or("q8 half product launch")?;
        // the kernel is the pass's; the launch is cut into slabs of rows ([`product_slab_rows`]). The small kernels run
        // at most `F16_SMALL_LIMIT` rows, one launch
        let limit = if small { None } else { self.slab_rows };
        let (k, n) = (w.k as usize, w.n as usize);
        for (first, slab) in product_slabs(rows, q8_gemm_f16::F16_TILE_TOKENS, limit) {
            let (at, len) = (first as usize, slab as usize);
            let input = self
                .scratch
                .input_half
                .view(at * k * 2, len * k * 2)
                .map_err(fail)?;
            let out = out.view(at * n * 4, len * n * 4).map_err(fail)?;
            let mut grid = g.grid;
            if limit.is_some() {
                grid[0] = slab.div_ceil(q8_gemm_f16::F16_TILE_TOKENS);
            }
            if let Some(bias) = &w.bias {
                let affine = if small {
                    &self.kernels.affine_product_small
                } else {
                    &self.kernels.affine_product
                };
                let sums = self
                    .scratch
                    .input_sums
                    .view(at * (k / 8), len * (k / 8))
                    .map_err(fail)?;
                affine.launch(
                    grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(&w.data),
                        Arg::Ptr(&w.scale),
                        Arg::Ptr(bias),
                        Arg::View(&input),
                        Arg::View(&sums),
                        Arg::View(&out),
                        Arg::U32(w.k),
                        Arg::U32(w.n),
                        Arg::U32(slab),
                    ],
                    None,
                )?;
                continue;
            }
            let product = if small {
                &self.kernels.product_small
            } else {
                &self.kernels.product
            };
            product.launch(
                grid,
                g.block,
                0,
                &[
                    Arg::Ptr(&w.data),
                    Arg::Ptr(&w.scale),
                    Arg::View(&input),
                    Arg::View(&out),
                    Arg::U32(w.k),
                    Arg::U32(w.n),
                    Arg::U32(slab),
                ],
                None,
            )?;
        }
        Ok(())
    }

    fn add(&self, a: &DeviceBuffer, b: &DeviceBuffer, n: u32) -> R<()> {
        let g = elementwise::launch_config(n).ok_or("add launch")?;
        self.kernels.add.launch(
            g.grid,
            g.block,
            0,
            &[Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(a), Arg::U32(n)],
            None,
        )?;
        Ok(())
    }

    fn scale(&self, x: &DeviceBuffer, n: u32, factor: f32) -> R<()> {
        let g = encoder_elementwise::launch_config(n).ok_or("scale launch")?;
        self.kernels.scale.launch(
            g.grid,
            g.block,
            0,
            &[Arg::Ptr(x), Arg::U32(n), f(factor)],
            None,
        )?;
        Ok(())
    }

    /// **The pass**: the embedding of `tokens` through every layer; `mean` the output norm of every row and their
    /// mean, else the output norm of the last row, into `normed_last`.
    fn forward(&mut self, tokens: &[u32], mean: bool) -> R<()> {
        if tokens.len() > self.shape.max_rows as usize {
            return self.forward_passes(tokens, mean);
        }
        self.forward_batch(&[tokens], mean, None)
    }

    /// **An input past one pass, in passes of `max_rows` rows** over the key/value region (the module's "A long input in
    /// passes"): the region is mapped for the whole input first, so a pass never fails half way for room; the last pass
    /// leaves the input's last row, normalised, where one pass leaves it.
    fn forward_passes(&mut self, tokens: &[u32], mean: bool) -> R<()> {
        let length =
            u32::try_from(tokens.len()).map_err(|_| EngineError("too many tokens".into()))?;
        if mean {
            return Err(EngineError(format!(
                "the mean of an input of {length} tokens needs every row in one pass of at most {}",
                self.shape.max_rows
            )));
        }
        if length > self.longest {
            return Err(EngineError(format!(
                "an input of {length} tokens against a window of {}",
                self.longest
            )));
        }
        let card = Arc::clone(&self.card);
        self.region
            .as_mut()
            .ok_or("no key/value region")?
            .map_to(&card, length)?;
        let pass = self.shape.max_rows;
        let mut first = 0;
        while first < length {
            let rows = pass.min(length - first);
            let end = first + rows;
            self.forward_batch(
                &[&tokens[first as usize..end as usize]],
                false,
                Some((first, end == length)),
            )?;
            first = end;
        }
        Ok(())
    }

    /// One pass over every input of `inputs` laid end to end: the row-wise stages run over all their rows at once,
    /// the attention and the pooling per input over its own rows, so each input's answer is the bits it has alone.
    /// `at` is `Some((first, last))` for one pass of a longer input: its one input is that input's positions from
    /// `first`, its keys and values are written to the region and its attention reads every position before its end, and
    /// only the `last` pass leaves an answer.
    #[allow(clippy::too_many_lines)]
    fn forward_batch(&mut self, inputs: &[&[u32]], mean: bool, at: Option<(u32, bool)>) -> R<()> {
        let timing = crate::diagnostics::encoder_timing_on();
        let started = std::time::Instant::now();
        let batch = inputs.len();
        if batch == 0 || batch > PACKED_INPUTS {
            return Err(EngineError(format!("{batch} inputs in one pass")));
        }
        let mut spans = Vec::with_capacity(batch);
        let mut total = 0usize;
        for tokens in inputs {
            let length =
                u32::try_from(tokens.len()).map_err(|_| EngineError("too many tokens".into()))?;
            if length == 0 || length > self.shape.max_rows {
                return Err(EngineError(format!(
                    "an input of {length} tokens against a window of {}",
                    self.shape.max_rows
                )));
            }
            spans.push((u32::try_from(total).map_err(fail)?, length));
            total += tokens.len();
        }
        if total > self.shape.max_rows as usize {
            return Err(EngineError(format!(
                "{total} tokens in one pass against a window of {}",
                self.shape.max_rows
            )));
        }
        let rows = u32::try_from(total).map_err(fail)?;
        let hidden = self.shape.hidden;
        let tokens: Vec<u32> = inputs
            .iter()
            .flat_map(|input| input.iter().copied())
            .collect();
        if let Some(bad) = tokens.iter().find(|t| **t >= self.shape.vocabulary) {
            return Err(EngineError(format!("token {bad} is past the vocabulary")));
        }
        if at.is_some() && (batch != 1 || mean || self.region.is_none()) {
            return Err(EngineError(
                "a pass of a long input carries that input alone, into the region".into(),
            ));
        }
        let s = &self.scratch;
        let positions = if let Some((first, _)) = at {
            s.positions_packed
                .write(
                    &(first..first + spans[0].1)
                        .flat_map(u32::to_le_bytes)
                        .collect::<Vec<_>>(),
                )
                .map_err(fail)?;
            &s.positions_packed
        } else if batch == 1 {
            &s.positions
        } else {
            s.positions_packed
                .write(
                    &spans
                        .iter()
                        .flat_map(|&(_, length)| 0..length)
                        .flat_map(u32::to_le_bytes)
                        .collect::<Vec<_>>(),
                )
                .map_err(fail)?;
            &s.positions_packed
        };
        s.ids
            .write(
                &tokens
                    .iter()
                    .flat_map(|t| t.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .map_err(fail)?;
        let prepared = started.elapsed();
        let g = embedding_gather::launch_config(rows, hidden).ok_or("gather launch")?;
        if let Some(biases) = &self.embedding_biases {
            self.kernels.gather_affine.launch(
                g.grid,
                g.block,
                0,
                &[
                    Arg::Ptr(&self.embedding_codes),
                    Arg::Ptr(&self.embedding_scales),
                    Arg::Ptr(biases),
                    Arg::Ptr(&s.ids),
                    Arg::Ptr(&s.x),
                    Arg::U32(hidden),
                    Arg::U32(self.shape.vocabulary),
                ],
                None,
            )?;
        } else {
            self.kernels.gather.launch(
                g.grid,
                g.block,
                0,
                &[
                    Arg::Ptr(&self.embedding_codes),
                    Arg::Ptr(&self.embedding_scales),
                    Arg::Ptr(&s.ids),
                    Arg::Ptr(&s.x),
                    Arg::U32(hidden),
                    Arg::U32(self.shape.vocabulary),
                ],
                None,
            )?;
        }
        if let (Some(biases), Some((codes, scales, second_biases))) =
            (&self.embedding_biases, &self.embedding_second)
        {
            let _ = biases;
            self.kernels.gather_affine.launch(
                g.grid,
                g.block,
                0,
                &[
                    Arg::Ptr(codes),
                    Arg::Ptr(scales),
                    Arg::Ptr(second_biases),
                    Arg::Ptr(&s.ids),
                    Arg::Ptr(&s.h),
                    Arg::U32(hidden),
                    Arg::U32(self.shape.vocabulary),
                ],
                None,
            )?;
            self.add(&s.x, &s.h, rows * hidden)?;
        }
        if let Some(spec) = self.shape.gemma {
            self.scale(&s.x, rows * hidden, spec.embedding_scale)?;
        }
        // a Gemma model's per-layer inputs: one projection of the scaled embedding, `rms` of each layer's slice
        if let (Some(per_layer), Some(ple)) = (&self.per_layer, &s.ple) {
            self.product(&s.x, &per_layer.projection, ple, rows)?;
            let total = rows * per_layer.projection.n;
            self.scale(ple, total, 1.0 / (hidden as f32).sqrt())?;
            self.rms(
                ple,
                &per_layer.norm,
                ple,
                per_layer.width,
                total / per_layer.width,
            )?;
        }
        for (index, layer) in self.layers.iter().enumerate() {
            let geometry = self.shape.geometry[index];
            let (q_heads, kv_heads, head_dim) =
                (geometry.q_heads, geometry.kv_heads, geometry.head_dim);
            let (cos, sin) = &self.ropes[geometry.rope];
            self.rms(&s.x, &layer.attn_norm, &s.h, hidden, rows)?;
            self.products(
                &s.h,
                &[(&layer.q, &s.q), (&layer.k, &s.k), (&layer.v, &s.v)],
                rows,
            )?;
            if let (Some(q_norm), Some(k_norm)) = (&layer.q_norm, &layer.k_norm) {
                self.rms(&s.q, q_norm, &s.q, head_dim, rows * q_heads)?;
                self.rms(&s.k, k_norm, &s.k, head_dim, rows * kv_heads)?;
            }
            if layer.gemma.is_some() {
                // the value heads are normalised without a weight
                self.rms(&s.v, &s.ones, &s.v, head_dim, rows * kv_heads)?;
            }
            let half = head_dim / 2;
            for (buffer, heads) in [(&s.q, q_heads), (&s.k, kv_heads)] {
                let r = rotary::launch_config(rows, heads, half).ok_or("rotary launch")?;
                self.kernels.rotary.launch(
                    r.grid,
                    r.block,
                    0,
                    &[
                        Arg::Ptr(buffer),
                        Arg::Ptr(cos),
                        Arg::Ptr(sin),
                        Arg::Ptr(positions),
                        Arg::U32(heads),
                        Arg::U32(head_dim),
                        Arg::U32(half),
                        Arg::U32(rows),
                    ],
                    None,
                )?;
            }
            let flash = self
                .kernels
                .flash
                .iter()
                .find(|(width, _)| *width == head_dim)
                .map(|(_, flash)| flash);
            if let (Some(flash), Some((first, _)), Some(region)) = (flash, at, &self.region) {
                // one pass of a long input: its keys and values into the region at its positions, its queries over
                // every position before its end
                let (keys, values) = &region.views[index];
                let row = region.row_bytes[index];
                let length = spans[0].1;
                let (written, read) = (
                    (first as usize * row, length as usize * row),
                    (first + length) as usize * row,
                );
                let queries = rows * q_heads * head_dim;
                let c = encoder_flash::convert_launch_config(queries).ok_or("convert launch")?;
                self.kernels.to_half.launch(
                    c.grid,
                    c.block,
                    0,
                    &[Arg::Ptr(&s.q), Arg::Ptr(&s.q_half), Arg::U32(queries)],
                    None,
                )?;
                let count = rows * kv_heads * head_dim;
                for (source, region) in [(&s.k, keys), (&s.v, values)] {
                    let into = region.view(written.0, written.1).map_err(fail)?;
                    let c = encoder_flash::convert_launch_config(count).ok_or("convert launch")?;
                    self.kernels.to_half.launch(
                        c.grid,
                        c.block,
                        0,
                        &[Arg::Ptr(source), Arg::View(&into), Arg::U32(count)],
                        None,
                    )?;
                }
                let (k_seen, v_seen) = (
                    keys.view(0, read).map_err(fail)?,
                    values.view(0, read).map_err(fail)?,
                );
                let mut a =
                    encoder_flash::flash_launch_config(length, q_heads).ok_or("flash launch")?;
                a.grid[2] = encoder_flash::flash_slices(head_dim);
                flash.launch(
                    a.grid,
                    a.block,
                    0,
                    &[
                        Arg::Ptr(&s.q_half),
                        Arg::View(&k_seen),
                        Arg::View(&v_seen),
                        Arg::Ptr(&s.attended),
                        Arg::U32(first + length),
                        Arg::U32(q_heads),
                        Arg::U32(kv_heads),
                        Arg::U32(1),
                        Arg::U32(geometry.radius),
                        f(geometry.scale),
                        Arg::U32(first),
                    ],
                    None,
                )?;
            } else if let Some(flash) = flash {
                for (source, half, count) in [
                    (&s.q, &s.q_half, rows * q_heads * head_dim),
                    (&s.k, &s.k_half, rows * kv_heads * head_dim),
                    (&s.v, &s.v_half, rows * kv_heads * head_dim),
                ] {
                    let c = encoder_flash::convert_launch_config(count).ok_or("convert launch")?;
                    self.kernels.to_half.launch(
                        c.grid,
                        c.block,
                        0,
                        &[Arg::Ptr(source), Arg::Ptr(half), Arg::U32(count)],
                        None,
                    )?;
                }
                for &(first, length) in &spans {
                    let (q_at, kv_at) = (
                        first as usize * (q_heads * head_dim) as usize,
                        first as usize * (kv_heads * head_dim) as usize,
                    );
                    let (q_bytes, kv_bytes) = (
                        length as usize * (q_heads * head_dim) as usize,
                        length as usize * (kv_heads * head_dim) as usize,
                    );
                    let (q_half, k_half, v_half, attended) = (
                        s.q_half.view(q_at * 2, q_bytes * 2).map_err(fail)?,
                        s.k_half.view(kv_at * 2, kv_bytes * 2).map_err(fail)?,
                        s.v_half.view(kv_at * 2, kv_bytes * 2).map_err(fail)?,
                        s.attended.view(q_at * 4, q_bytes * 4).map_err(fail)?,
                    );
                    let mut a = encoder_flash::flash_launch_config(length, q_heads)
                        .ok_or("flash launch")?;
                    a.grid[2] = encoder_flash::flash_slices(head_dim);
                    flash.launch(
                        a.grid,
                        a.block,
                        0,
                        &[
                            Arg::View(&q_half),
                            Arg::View(&k_half),
                            Arg::View(&v_half),
                            Arg::View(&attended),
                            Arg::U32(length),
                            Arg::U32(q_heads),
                            Arg::U32(kv_heads),
                            Arg::U32(u32::from(!self.shape.bidirectional)),
                            Arg::U32(geometry.radius),
                            f(geometry.scale),
                            Arg::U32(0),
                        ],
                        None,
                    )?;
                }
            } else {
                for &(first, length) in &spans {
                    let (q_at, kv_at) = (
                        first as usize * (q_heads * head_dim) as usize * 4,
                        first as usize * (kv_heads * head_dim) as usize * 4,
                    );
                    let (q_bytes, kv_bytes) = (
                        length as usize * (q_heads * head_dim) as usize * 4,
                        length as usize * (kv_heads * head_dim) as usize * 4,
                    );
                    let (q_view, k_view, v_view, attended, k_blocks) = (
                        s.q.view(q_at, q_bytes).map_err(fail)?,
                        s.k.view(kv_at, kv_bytes).map_err(fail)?,
                        s.v.view(kv_at, kv_bytes).map_err(fail)?,
                        s.attended.view(q_at, q_bytes).map_err(fail)?,
                        s.k_blocks.view(kv_at, kv_bytes).map_err(fail)?,
                    );
                    let (a, attention, tiled) =
                        match encoder_attention::tiled_launch_config(length, q_heads) {
                            Some(tiled) => {
                                let regrouped = encoder_attention::k_blocks_launch_config(
                                    length, kv_heads, head_dim,
                                );
                                if regrouped.is_none() && head_dim.is_multiple_of(4) {
                                    return Err("key regrouping launch".into());
                                }
                                if let Some(c) = regrouped {
                                    self.kernels.k_blocks.launch(
                                        c.grid,
                                        c.block,
                                        0,
                                        &[
                                            Arg::View(&k_view),
                                            Arg::View(&k_blocks),
                                            Arg::U32(length),
                                            Arg::U32(kv_heads),
                                            Arg::U32(head_dim),
                                        ],
                                        None,
                                    )?;
                                }
                                (tiled, &self.kernels.attention_tiled, true)
                            }
                            None => (
                                encoder_attention::launch_config(length, q_heads)
                                    .ok_or("attention launch")?,
                                &self.kernels.attention,
                                false,
                            ),
                        };
                    let mut arguments = vec![
                        Arg::View(&q_view),
                        Arg::View(&k_view),
                        Arg::View(&v_view),
                        Arg::View(&attended),
                    ];
                    if tiled {
                        arguments.push(Arg::View(&k_blocks));
                    }
                    arguments.extend([
                        Arg::U32(length),
                        Arg::U32(q_heads),
                        Arg::U32(kv_heads),
                        Arg::U32(head_dim),
                        Arg::U32(u32::from(!self.shape.bidirectional)),
                        Arg::U32(geometry.radius),
                        f(geometry.scale),
                    ]);
                    attention.launch(a.grid, a.block, 0, &arguments, None)?;
                }
            }
            self.product(&s.attended, &layer.out, &s.proj, rows)?;
            if let Some(gemma) = &layer.gemma {
                self.rms(&s.proj, &gemma.post_attention_norm, &s.proj, hidden, rows)?;
            }
            self.add(&s.x, &s.proj, rows * hidden)?;
            self.rms(&s.x, &layer.ffn_norm, &s.h, hidden, rows)?;
            self.products(&s.h, &[(&layer.gate, &s.gate), (&layer.up, &s.up)], rows)?;
            let n = rows * self.shape.feed_forward;
            let l = elementwise::launch_config(n).ok_or("gate launch")?;
            let gated = if layer.gemma.is_some() {
                &self.kernels.gelu_mul
            } else {
                &self.kernels.silu
            };
            gated.launch(
                l.grid,
                l.block,
                0,
                &[
                    Arg::Ptr(&s.gate),
                    Arg::Ptr(&s.up),
                    Arg::Ptr(&s.act),
                    Arg::U32(n),
                ],
                None,
            )?;
            self.product(&s.act, &layer.down, &s.proj, rows)?;
            if let Some(gemma) = &layer.gemma {
                self.rms(&s.proj, &gemma.post_feed_norm, &s.proj, hidden, rows)?;
            }
            self.add(&s.x, &s.proj, rows * hidden)?;
            if let (Some(gemma), Some(spec), Some(ple)) = (&layer.gemma, self.shape.gemma, &s.ple) {
                // the per-layer input block, on the un-normed stream
                let width = spec.per_layer_input;
                self.product(&s.x, &gemma.input_gate, &s.h, rows)?;
                let n = rows * width;
                let l = encoder_elementwise::launch_config(n).ok_or("per-layer launch")?;
                self.kernels.gelu_mul_strided.launch(
                    l.grid,
                    l.block,
                    0,
                    &[
                        Arg::Ptr(&s.h),
                        Arg::Ptr(ple),
                        Arg::Ptr(&s.proj),
                        Arg::U32(n),
                        Arg::U32(width),
                        Arg::U32(width * u32::try_from(self.layers.len()).map_err(fail)?),
                        Arg::U32(width * u32::try_from(index).map_err(fail)?),
                    ],
                    None,
                )?;
                self.product(&s.proj, &gemma.projection, &s.attended, rows)?;
                self.rms(
                    &s.attended,
                    &gemma.post_input_norm,
                    &s.attended,
                    hidden,
                    rows,
                )?;
                self.add(&s.x, &s.attended, rows * hidden)?;
                self.scale(&s.x, rows * hidden, gemma.scalar)?;
            }
        }
        // a pass before a long input's last leaves no answer; it is waited for, since the next pass writes its ids and
        // positions over this one's
        if matches!(at, Some((_, false))) {
            return self.card.synchronize().map_err(fail);
        }
        let row_bytes = hidden as usize * 4;
        if mean {
            // every row normalised, then each input's mean
            self.rms(&s.x, &self.output_norm, &s.h, hidden, rows)?;
            let m = encoder_attention::mean_launch_config(hidden).ok_or("mean launch")?;
            for (at, &(first, length)) in spans.iter().enumerate() {
                let source =
                    s.h.view(first as usize * row_bytes, length as usize * row_bytes)
                        .map_err(fail)?;
                let destination = s
                    .normed_last
                    .view(at * row_bytes, row_bytes)
                    .map_err(fail)?;
                self.kernels.mean.launch(
                    m.grid,
                    m.block,
                    0,
                    &[
                        Arg::View(&source),
                        Arg::View(&destination),
                        Arg::U32(length),
                        Arg::U32(hidden),
                    ],
                    None,
                )?;
            }
            return self.card.synchronize().map_err(fail);
        }
        // each input's last row, normalised
        let l = elementwise::launch_config(hidden).ok_or("last launch")?;
        for (at, &(first, length)) in spans.iter().enumerate() {
            let source =
                s.x.view(first as usize * row_bytes, length as usize * row_bytes)
                    .map_err(fail)?;
            let destination = s.last.view(at * row_bytes, row_bytes).map_err(fail)?;
            self.kernels.last.launch(
                l.grid,
                l.block,
                0,
                &[
                    Arg::View(&source),
                    Arg::View(&destination),
                    Arg::U32(length),
                    Arg::U32(hidden),
                    Arg::U32(hidden),
                ],
                None,
            )?;
        }
        self.rms(
            &s.last,
            &self.output_norm,
            &s.normed_last,
            hidden,
            batch as u32,
        )?;
        let enqueued = started.elapsed();
        let synchronized = self.card.synchronize().map_err(fail);
        if timing {
            // developer diagnostic (off by default): host work before the launches, the time the host spent enqueueing, and the wait for the card
            eprintln!(
                "encoder timing: inputs {batch} rows {rows} prepare {:.2} ms enqueue {:.2} ms wait {:.2} ms",
                prepared.as_secs_f64() * 1e3,
                (enqueued - prepared).as_secs_f64() * 1e3,
                (started.elapsed() - enqueued).as_secs_f64() * 1e3
            );
        }
        // `--diagnostics nvidia-kernel-profile`: the time of each kernel of this pass, by name (diagnostic, to stderr)
        if crate::diagnostics::kernel_profile_on() {
            if let Ok(report) = crate::driver::profile::report() {
                for (name, launches, ms) in report.iter().take(16) {
                    eprintln!(
                        "encoder profile inputs {batch} rows {rows} {name}: {launches} launches, {ms:.3} ms"
                    );
                }
            }
            crate::driver::profile::reset();
        }
        synchronized
    }

    #[allow(clippy::chunks_exact_to_as_chunks)] // as_chunks is newer than the workspace's rustc
    fn read_last(&self, count: usize) -> R<Vec<Vec<f32>>> {
        let width = self.shape.hidden as usize;
        let mut bytes = vec![0u8; width * count * 4];
        self.scratch
            .normed_last
            .view(0, bytes.len())
            .and_then(|view| view.read(&mut bytes))
            .map_err(fail)?;
        Ok(bytes
            .chunks_exact(width * 4)
            .map(|row| {
                row.chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect()
            })
            .collect())
    }

    fn read_one(&self) -> R<Vec<f32>> {
        Ok(self.read_last(1)?.swap_remove(0))
    }

    /// **The last position's hidden state after the output norm of each input**, one pass over as many inputs as the
    /// window holds, `hidden` values each; each answer is the bits the input has alone.
    ///
    /// # Errors
    /// As [`Self::last_hidden`].
    pub fn last_hidden_many(&mut self, inputs: &[&[u32]]) -> R<Vec<Vec<f32>>> {
        self.forward_batch(inputs, false, None)?;
        self.read_last(inputs.len())
    }

    /// **Each input's last position after the output norm** (`select` empty) **or the logits of it at `select`**, one
    /// pass over all the inputs.
    ///
    /// # Errors
    /// As [`Self::last_hidden`] and [`Self::selected_logits`].
    pub fn last_states_many(&mut self, inputs: &[(&[u32], &[u32])]) -> R<Vec<Vec<f32>>> {
        for &(_, select) in inputs {
            if !select.is_empty() {
                self.check_selection(select)?;
            }
        }
        let tokens: Vec<&[u32]> = inputs.iter().map(|input| input.0).collect();
        self.forward_batch(&tokens, false, None)?;
        let hidden = self.read_last(inputs.len())?;
        inputs
            .iter()
            .zip(hidden)
            .map(|(&(_, select), hidden)| {
                if select.is_empty() {
                    Ok(hidden)
                } else {
                    self.logits_at(&hidden, select)
                }
            })
            .collect()
    }

    /// **The mean over every position of the hidden state after the output norm of each input**, as
    /// [`Self::last_hidden_many`].
    ///
    /// # Errors
    /// As [`Self::last_hidden`].
    pub fn mean_hidden_many(&mut self, inputs: &[&[u32]]) -> R<Vec<Vec<f32>>> {
        self.forward_batch(inputs, true, None)?;
        self.read_last(inputs.len())
    }

    /// **The last position's hidden state after the output norm**, `hidden` values.
    ///
    /// # Errors
    /// An empty or too long input, a token past the vocabulary, or a driver refusal.
    pub fn last_hidden(&mut self, tokens: &[u32]) -> R<Vec<f32>> {
        self.forward(tokens, false)?;
        self.read_one()
    }

    /// **The mean over every position of the hidden state after the output norm**, `hidden` values.
    ///
    /// # Errors
    /// As [`Self::last_hidden`].
    pub fn mean_hidden(&mut self, tokens: &[u32]) -> R<Vec<f32>> {
        self.forward(tokens, true)?;
        self.read_one()
    }

    /// **The logits at `select`** of the last position: the hidden state against the embedding row of each id (the
    /// head is tied to the embedding), the block scales applied per 32 codes.
    ///
    /// # Errors
    /// As [`Self::last_hidden`], an id past the vocabulary, or a model whose head is not tied to the embedding.
    pub fn selected_logits(&mut self, tokens: &[u32], select: &[u32]) -> R<Vec<f32>> {
        self.check_selection(select)?;
        self.forward(tokens, false)?;
        let hidden = self.read_one()?;
        self.logits_at(&hidden, select)
    }

    fn check_selection(&self, select: &[u32]) -> R<()> {
        if self.head.is_none() {
            return Err(EngineError(
                "this encoder keeps no head for logits at named ids".into(),
            ));
        }
        if let Some(bad) = select.iter().find(|id| **id >= self.shape.vocabulary) {
            return Err(EngineError(format!(
                "selected id {bad} is past the vocabulary"
            )));
        }
        Ok(())
    }

    /// The logits at `select` of a last-position hidden state, as [`Self::selected_logits`] answers them.
    ///
    /// # Errors
    /// A model with no head.
    fn logits_at(&self, hidden: &[f32], select: &[u32]) -> R<Vec<f32>> {
        let head = self.head.as_ref().ok_or("no head")?;
        Ok(match head {
            HeadRows::Q8 { codes, scales, k } => {
                let k = *k;
                select
                    .iter()
                    .map(|&id| {
                        let row = id as usize * k;
                        let blocks = k / 32;
                        let mut total = 0f32;
                        for b in 0..blocks {
                            let mut dot = 0f32;
                            for i in 0..32 {
                                let code = f32::from(codes[row + b * 32 + i] as i8);
                                dot += code * hidden[b * 32 + i];
                            }
                            total += dot * scales[id as usize * blocks + b];
                        }
                        total
                    })
                    .collect()
            }
            HeadRows::KQuant { raw, quant, k } => select
                .iter()
                .map(|&id| {
                    let row = encoder_kquant::dequantize_row(raw, *k, id as usize, *quant);
                    row.iter().zip(hidden).map(|(w, h)| w * h).sum()
                })
                .collect(),
        })
    }
}

/// The rotary's cosine and sine for positions `0..positions` when each pair's frequency is divided by `divisors[i]`
/// (Llama 3's `rope_freqs.weight`): `position * base^(-2i/rotary_dim) / divisors[i]`, in `f64`, rounded to `f32`.
fn rotary_table_divided(
    base: f32,
    rotary_dim: usize,
    positions: usize,
    divisors: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let half = rotary_dim / 2;
    let mut cos = Vec::with_capacity(positions * half);
    let mut sin = Vec::with_capacity(positions * half);
    for p in 0..positions {
        for (i, divisor) in divisors.iter().enumerate().take(half) {
            let frequency =
                f64::from(base).powf(-2.0 * i as f64 / rotary_dim as f64) / f64::from(*divisor);
            let (s, c) = (p as f64 * frequency).sin_cos();
            cos.push(c as f32);
            sin.push(s as f32);
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::{Target, product_slab_rows, product_slabs, region_positions_paid};

    /// **The region's bound counts every map in whole granules**: the positions it names are paid for by the bytes, one
    /// more is not, and it never passes `most`.
    ///
    /// **Mutations.** Divide the bytes by a position's raw size (the Qwen3-Reranker 4B's 36 layers at 3 GB name 20,345
    /// positions whose maps charge about 171 MB past them); drop the cap at `most`.
    #[test]
    fn the_regions_bound_is_what_its_granules_cost() {
        const MIB: u64 = 1 << 20;
        let charged = |rows: &[usize], positions: u64| -> u64 {
            rows.iter()
                .map(|row| 2 * (positions * *row as u64).div_ceil(2 * MIB) * 2 * MIB)
                .sum()
        };
        // the 4B's 36 layers of 8 key/value heads of 128 half values, and an uneven pair
        for rows in [vec![2048usize; 36], vec![1024, 3072]] {
            for bytes in [3_000_000_000u64, 7_280_000_000, 64 * MIB, 1] {
                let held = region_positions_paid(&rows, 2 * MIB, bytes, 40_960);
                assert!(held <= 40_960);
                assert!(
                    charged(&rows, u64::from(held)) <= bytes,
                    "{held} positions are paid for"
                );
                assert!(
                    held == 40_960 || charged(&rows, u64::from(held) + 1) > bytes,
                    "{} positions are not",
                    held + 1
                );
            }
        }
        let held = region_positions_paid(&[2048; 36], 2 * MIB, 3_000_000_000, 40_960);
        assert!(held < 20_345, "granules cost more than raw rows: {held}");
    }

    /// **A product's slabs cover every row once, in order, each a whole number of tiles but the last, none past the
    /// limit rounded up to a tile, and as few as the limit allows**; with no limit, or rows within it, one launch of
    /// all the rows.
    ///
    /// **Mutations.** Start a slab at `index * limit` (rows between two slabs are skipped or read twice); drop the
    /// rounding to whole tiles (a slab of the 8103-row pass starts inside a tile). On the card, a slab's output written
    /// one row early fails `tests/encoder_batch_invariance` (an input's last state in a call of two).
    #[test]
    fn a_products_slabs_cover_its_rows_once_on_whole_tiles() {
        for tile in [16u32, 40, 48, 56, 64] {
            for limit in [None, Some(64), Some(1000), Some(2560)] {
                for rows in [
                    1u32, 15, 64, 999, 1000, 1001, 2518, 2560, 2561, 5120, 7816, 8103, 8192,
                ] {
                    let slabs: Vec<(u32, u32)> = product_slabs(rows, tile, limit).collect();
                    let mut next = 0;
                    for (index, &(first, length)) in slabs.iter().enumerate() {
                        assert_eq!(first, next, "rows {rows} tile {tile} {limit:?}");
                        assert!(length > 0);
                        if index + 1 < slabs.len() {
                            assert_eq!(length % tile, 0, "rows {rows} tile {tile} {limit:?}");
                        }
                        if let Some(limit) = limit {
                            assert!(
                                slabs.len() == 1 && rows <= limit
                                    || length <= limit.next_multiple_of(tile),
                                "rows {rows} tile {tile} {limit:?}: a slab of {length}"
                            );
                        }
                        next = first + length;
                    }
                    assert_eq!(next, rows, "rows {rows} tile {tile} {limit:?}");
                    match limit {
                        Some(limit) if rows > limit => {
                            assert!(slabs.len() as u32 <= rows.div_ceil(limit));
                            assert!(slabs.len() > 1);
                        }
                        _ => assert_eq!(slabs, vec![(0, rows)]),
                    }
                }
            }
        }
        // the passes of the note: 10 documents in one launch, 32 documents in four
        assert_eq!(product_slabs(2518, 64, Some(2560)).count(), 1);
        assert_eq!(
            product_slabs(8103, 64, Some(2560)).collect::<Vec<_>>(),
            vec![(0, 2048), (2048, 2048), (4096, 2048), (6144, 1959)]
        );
    }

    /// The cut is the GB10's alone until another target measures it.
    #[test]
    fn only_the_gb10_cuts_a_product() {
        assert_eq!(product_slab_rows(Target::Sm121a), Some(2560));
        assert_eq!(product_slab_rows(Target::Sm86), None);
        assert_eq!(product_slab_rows(Target::Sm89), None);
    }
}
