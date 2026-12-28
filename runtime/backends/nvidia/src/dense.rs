// =============================================================================
// File: dense.rs
// Description: The dense llama forward pass (Bielik: GGUF `llama`, Q4_K and Q6_K weights) on one sm_86 card
//              through this backend's K-quant kernels: resident repacked weights, one shared paged FP16 KV pool
//              addressed by the block-table rows the caller writes, and a step over any number of rows (decode
//              rows of many seats, or prefill chunks of consecutive tokens of each seat). Every row's logits are
//              bit-identical to its single-token step whatever else is in the call (`examples/dense_batch.rs`,
//              `tests/sm86_dense_step.rs`). A decode step replays the CUDA graph recorded on the first step of
//              its row count (under the kernel profile every kernel launches directly).
// Example: let mut engine = DenseEngine::from_source(&card, &shape, &mut GgufSource(&mut file), EngineLimits { seats: 4, pool_blocks: 64, max_blocks: 16, max_rows: 32, verify_lanes: 0 }, None)?;
// =============================================================================

//! **The step** (`tenta_reference::bielik::whole_model_logits` is the CPU definition): the Q4_K embedding gather;
//! per layer `RMSNorm`, the q/k/v products over one quantisation of the normed rows, interleaved rotary on q and k,
//! the rows' keys and values appended to the pool at their positions, causal grouped-query attention of each row
//! over its own seat's positions `0..=position` (scale `1 / sqrt(head_dim)`), the output product, the residual,
//! `RMSNorm`, gate and up over one quantisation, `silu(gate) * up`, the down product, the residual; the output norm
//! and the untied head. Every product quantises its input rows to int8 (`kquant_gemm`), so the logits differ from
//! the f32 reference by that quantisation alone.
//!
//! **Row invariance.** Every kernel computes a row from that row alone (the products are bit-identical in any
//! tiling and any batch, the attention reads the row's own table row and length), so a row's logits do not depend
//! on the other rows of the step, on their order, or on how a prompt is cut into chunks. A prompt pass runs the
//! head on each seat's last row only.
//!
//! **Launches.** q, k and v (and gate and up) are one split product where their K-quant types agree; the residual
//! add, the norm and the quantisation are one launch, as are `silu(gate) * up` and its quantisation, and a pass's
//! decode combine and the quantisation of its output; a prompt pass takes the tiled prompt attention and a step of one
//! or two rows the wide decode attention. Each is the bits of the launches it replaces. The rotary of q and k runs once
//! a pass and the append of k and v once a round of runs, the hybrid's road ([`crate::engine::pass_attention`]).

use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, Function, LoadedModule, Stream};
use crate::emitter::kernels::attention;
use crate::emitter::kernels::{
    elementwise, greedy_pick, kquant_gemm, kv_e4m3, paged_flash, paged_flash_decode,
    paged_flash_split, rms_norm, rotary, sampled_pick,
};
use crate::engine::kv_stream::{KvStreamSide, StreamAttention};
use crate::engine::pass_attention::{
    KeyAppend, KeyRows, PassAttention, QuantisedRows, layer_rounds, write_runs,
};
use crate::engine::{
    CUDA_POOL_BLOCK_POSITIONS, EngineError, EngineLimits, FlashDecode, GgufSource, StepRow,
    WeightKind, WeightSource, e, f, fail, flash_decode_allocation, flash_decode_bytes,
    flash_decode_plan, held, kv_e4m3_width_served, load_kernel, target_of, unserved_attention,
    zeros as plain_zeros,
};
use crate::kernel::Target;
use crate::loader::{GgufFile, f32_values};
use crate::row_staging::TableRuns;
use crate::sampled_picker::JudgedRow;
use crate::weight_fill::{EngineCut, Pull, WeightFill, WeightForm};
use tenta_schedule::shared_kv::RowsRead;

#[path = "dense_layered.rs"]
mod layered;
use layered::LayeredProgram;
pub(crate) use layered::{LAYERED_BLOCK_OFFSET, PROMPT_PASS_CUT};

#[path = "dense_gemma4.rs"]
mod gemma4;
use gemma4::Gemma4Part;
pub use gemma4::Gemma4Source;
pub(crate) use gemma4::{
    GEMMA4_STAGED_PASS_REFUSED, gemma4_angle_table_pieces, gemma4_step_buffer_sizes,
    gemma4_weight_sizes,
};

#[path = "dense_dflash.rs"]
mod dflash;
pub(crate) use dflash::drafter_table_registration_bytes;
#[cfg(test)]
pub(crate) use dflash::test_drafter;
pub use dflash::{
    DrafterProducts, drafter_buffer_sizes, drafter_device_bytes, drafter_table_bytes,
    layered_seat_ring_record_bytes,
};
pub(crate) use dflash::{
    LayeredDrafter, drafter_allocations, replace_whole, replacement_fits, replacement_room,
};

#[path = "dense_muse_glimmer.rs"]
pub(crate) mod muse_glimmer;
use muse_glimmer::MuseGlimmerPart;

type R<T> = Result<T, EngineError>;

/// The decode graphs a dense engine holds: a step of a row count with no graph records one, and the least recently
/// replayed is dropped past this many. Not part of the working set's charge.
const DENSE_GRAPH_COUNTS: usize = 16;

/// **A dense engine's decode graph set**: nothing pins a count and nothing prices it, so a count records only after
/// [`crate::engine::GRAPH_RECORD_AFTER_STEPS`] eager steps (the hybrid engine's priced set records at first use while a
/// spare count is free).
fn dense_graph_set() -> crate::engine::graphs::DecodeGraphSet {
    crate::engine::graphs::DecodeGraphSet::new(DENSE_GRAPH_COUNTS)
}

/// The product tilings `(row_tiles, groups)` the engine loads: every one [`kquant_gemm::product_tiling`] answers
/// and the one-warp tiling of the narrow decode products.
const DENSE_TILINGS: [(u32, usize); 4] = [(1, 1), (2, 1), (4, 2), (4, 4)];

/// The Q4_K prompt tiling the GB10 takes above [`GB10_PROMPT_ROWS`] tokens: eight row tiles and eight token groups a block, three stages
/// (the same arithmetic as the default tiling's; 12 % faster on the product, `evidence/TF-P02-105/spark-baselines.md`).
const GB10_Q4_PROMPT_TILING: (u32, usize) = (8, 8);

/// The prompt product's token count above which a card that loaded [`GB10_Q4_PROMPT_TILING`] uses it.
const GB10_PROMPT_ROWS: u32 = 128;

/// The `Q4_0` prompt tiling (Gemma 4's products, [`kquant_gemm::q40_gemm`]) above [`Q40_PROMPT_ROWS`] tokens: four row
/// tiles and eight token groups a block. At 1,024 tokens on an RTX 3090 it runs E2B's six product shapes at 71.7 to 80.5
/// TOPS against 63.3 to 71.0 for the default tiling (`evidence/TF-P02-104/nvidia-gemma4-q40-tiles-20261203.md`); at
/// 512 the two are even. Every tiling answers the same bits (`tests/q4_0_product.rs`).
const Q40_PROMPT_TILING: (u32, usize) = (4, 8);

/// The `Q4_0` product's token count above which it takes [`Q40_PROMPT_TILING`].
const Q40_PROMPT_ROWS: u32 = 512;

/// Every tiling [`q40_tiling`] and [`q40_decode_tiling`] answer on every target and code width, the tiles Gemma 4's program
/// loads: the rules', [`GB10_Q40_DECODE_TILINGS`] and [`Q40_PROMPT_TILING`] ([`q40_tilings`] adds the GB10's own).
pub(crate) const Q40_TILINGS: [(u32, usize); 6] =
    [(1, 1), (2, 1), (2, 2), (4, 2), (4, 4), Q40_PROMPT_TILING];

/// **The GB10's `Q4_0` decode tilings past eight tokens**: one warp a block up to sixteen tokens, two warps of two token
/// groups up to 32, each over the deep ring the GB10's `Q4_0` decode tile takes (`kquant_gemm::stage_layout`). On Gemma 4
/// 31B's planes (diagnostic, `examples/q4_0_product_timing.rs`, us): gate and up `21504x5376` at 16 tokens 368.0 -> 283.5,
/// at 32 368.7 -> 319.3; down `5376x21504` at 32 383.9 -> 343.8; query `8192x5376` at 16 134.7 -> 111.5
/// (`evidence/TF-P02-104/nvidia-gemma4-q4_0-decode-tiles-gb10-20261208.md`). Every tiling answers the same bits
/// (`tests/q4_0_product.rs`).
const GB10_Q40_DECODE_TILINGS: [(u32, (u32, usize)); 2] = [(16, (1, 1)), (32, (2, 2))];

/// **The GB10's `Q4_0` prompt tiling**: eight row tiles and eight token groups a block, for a matrix of at least
/// [`GB10_Q40_PROMPT_WIDTH`] rows at more than [`GB10_Q40_PROMPT_ROWS`] tokens
/// (`evidence/TF-P02-104/nvidia-k-quant-three-operations-20261225.md`). Above [`Q40_PROMPT_ROWS`] tokens [`Q40_PROMPT_TILING`]
/// is as fast. Every tiling answers the same bits (`tests/q4_0_product.rs`). An affine matrix keeps [`dense_tiling`]'s and
/// [`Q40_PROMPT_TILING`]: an 8-bit one's stages do not fit the shared memory at this size.
const GB10_Q40_PROMPT_TILING: (u32, usize) = (8, 8);

/// The matrix rows from which the GB10 takes [`GB10_Q40_PROMPT_TILING`].
const GB10_Q40_PROMPT_WIDTH: u32 = 1536;

/// The tokens above which the GB10 takes [`GB10_Q40_PROMPT_TILING`]: its block holds 128, and one of four token groups 64.
const GB10_Q40_PROMPT_ROWS: u32 = 192;

/// **The tilings Gemma 4's program loads on `target` for matrices of `bits`-bit codes** (zero `Q4_0`): [`Q40_TILINGS`], and on the
/// GB10 [`GB10_Q40_PROMPT_TILING`] for `Q4_0`.
pub(crate) fn q40_tilings(target: Target, bits: u32) -> impl Iterator<Item = (u32, usize)> {
    let wide = matches!(target, Target::Sm121a) && bits == 0;
    Q40_TILINGS
        .into_iter()
        .chain(wide.then_some(GB10_Q40_PROMPT_TILING))
}

/// **From how many tokens a `Q4_0` product of eight tokens or fewer takes the tile product on a card** instead of the
/// matrix-vector build ([`q40_decode_tiling`]): `short`, a product of at most `narrow_rows` rows or whose contraction is
/// at most five quarters of its rows; `long`, one whose contraction is at most twice its rows. A wider product of a
/// longer contraction keeps the matrix-vector build.
#[derive(Clone, Copy)]
struct Q40DecodeTiles {
    narrow_rows: u32,
    short: u32,
    long: u32,
}

/// [`Q40DecodeTiles`] of each target: sm_86 alone was measured.
const fn q40_decode_tiles(target: Target) -> Option<Q40DecodeTiles> {
    match target {
        Target::Sm86 => Some(Q40DecodeTiles {
            narrow_rows: 1024,
            short: 2,
            long: 3,
        }),
        _ => None,
    }
}

/// **The tiling a `Q4_0` product of `k` columns by `n` rows for `m` tokens (eight or fewer) takes on `target`**: the
/// two-warp tiling `(2, 1)` from [`q40_decode_tiles`]'s token count, `None` for the matrix-vector build. The two answer
/// the same bits. On an RTX 3090 (diagnostic, `examples/q4_0_product_timing.rs`, the matrix-vector product against
/// `(2, 1)` in us): 2560 -> 10240 at two tokens 28.3 -> 21.9, eight 35.5 -> 23.7; 2560 -> 2048 at two 8.3 -> 6.9;
/// 2560 -> 1024 at eight 9.5 -> 6.0, two 8.1 -> 5.9; 2560 -> 256 at two 7.8 -> 5.5; a longer contraction from three
/// tokens, 2048 -> 1536 at two 5.5 both, three
/// 6.0 -> 5.5, 4096 -> 2560 at two 10.0 -> 10.6, three 11.7 -> 10.9; not 10240 -> 2560, eight 26.9 -> 27.4; not one
/// token, 2560 -> 10240 20.1 -> 21.8
/// (`evidence/TF-P02-104/nvidia-decode-products-20261206.md`).
#[must_use]
pub const fn q40_decode_tiling(target: Target, k: u32, n: u32, m: u32) -> Option<(u32, usize)> {
    let Some(cut) = q40_decode_tiles(target) else {
        return None;
    };
    let from = if n <= cut.narrow_rows || 4 * k <= 5 * n {
        cut.short
    } else if k <= 2 * n {
        cut.long
    } else {
        return None;
    };
    if m >= from { Some((2, 1)) } else { None }
}

/// **The tiling a tile product of `n` rows of `bits`-bit codes (zero `Q4_0`) for `m` tokens (more than eight) takes on
/// `target`**: on the GB10 [`GB10_Q40_DECODE_TILINGS`] up to 32 tokens and [`GB10_Q40_PROMPT_TILING`] for a wide `Q4_0` matrix up to
/// [`Q40_PROMPT_ROWS`]; [`dense_tiling`]'s, and [`Q40_PROMPT_TILING`] above [`Q40_PROMPT_ROWS`] tokens. Gemma 4's program launches it, and the
/// timing example marks it.
#[must_use]
pub const fn q40_tiling(target: Target, bits: u32, n: u32, m: u32) -> (u32, usize) {
    if matches!(target, Target::Sm121a) {
        let mut at = 0;
        while at < GB10_Q40_DECODE_TILINGS.len() {
            if m <= GB10_Q40_DECODE_TILINGS[at].0 {
                return GB10_Q40_DECODE_TILINGS[at].1;
            }
            at += 1;
        }
        let wide = bits == 0 && n >= GB10_Q40_PROMPT_WIDTH;
        if wide && m > GB10_Q40_PROMPT_ROWS && m <= Q40_PROMPT_ROWS {
            return GB10_Q40_PROMPT_TILING;
        }
    }
    if m > Q40_PROMPT_ROWS {
        Q40_PROMPT_TILING
    } else {
        dense_tiling(target, n, m, DENSE_MIN_BLOCKS)
    }
}

/// Blocks of two warps a decode product's grid should have at least before it takes one warp a block (4096 rows
/// take two: Q4_K 4096 -> 4096 one row 15.9 -> 14.8 us, 8 rows 18.4 -> 15.8 us on an RTX 3090).
const DENSE_MIN_BLOCKS: u32 = 128;

/// [`DENSE_MIN_BLOCKS`] on an Ada card (compute capability 8.9, 128 multiprocessors on an RTX 4090): the one-warp
/// tiling also takes the products of up to 800 two-warp blocks (the FFN's, 448), 6.14 -> 5.96 ms for a Bielik 7B
/// decode step of one row on an RTX 4090 (`evidence/TF-P02-104/README.md`; sm_89 via the sm_86 PTX profile).
const DENSE_MIN_BLOCKS_ADA: u32 = 800;

/// The [`DENSE_MIN_BLOCKS`] of a card of compute capability `cc`.
const fn dense_min_blocks(cc: (u32, u32)) -> u32 {
    if cc.0 == 8 && cc.1 == 9 {
        DENSE_MIN_BLOCKS_ADA
    } else {
        DENSE_MIN_BLOCKS
    }
}

/// Decode products narrower than this many 16-row tiles: one of up to sixteen tokens (not split into parts) takes
/// the chained kernel, a block of [`DENSE_CHAIN_WARPS`] warps sharing a tile's stages for every eight tokens, since
/// one warp a tile leaves most of the card idle; one of up to 32 tokens otherwise takes two one-group warps a block
/// (every kernel gives the same bits; Q6_K 4096 -> 1024 on an RTX 3090: one row 12.3 -> 6.4 us, 16 rows 17.9 ->
/// 10.4 us, 32 rows 23.1 -> 12.8 us; at 256 tiles neither is faster).
const DENSE_CHAIN_TILES: u32 = 128;

/// The warps a block of a chained product.
const DENSE_CHAIN_WARPS: u32 = 4;

/// The model's shape: read from the GGUF metadata (`llama.*`) by [`Self::of`], or written from a sealed manifest's
/// fields. The rotary covers whole heads (`rotary_dim == head_dim`, interleaved pairs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseShape {
    pub layers: usize,
    pub hidden: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rope_base: f32,
    pub eps: f32,
    pub feed_forward: u32,
    pub vocabulary: u32,
}

impl DenseShape {
    /// The shape of the llama model in `file`.
    ///
    /// # Errors
    /// A missing or malformed metadata key, another architecture, or a rotary over part of the head (the engine
    /// rotates whole heads).
    pub fn of(file: &GgufFile) -> R<Self> {
        match file.metadata.get("general.architecture") {
            Some(crate::loader::MetaValue::Text(a)) if a == "llama" => {}
            other => {
                return Err(EngineError(format!(
                    "the dense engine runs llama models, not {other:?}"
                )));
            }
        }
        let u =
            |k: &str| -> R<u32> { u32::try_from(file.unsigned(k).map_err(fail)?).map_err(fail) };
        let (hidden, q_heads) = (
            u("llama.embedding_length")?,
            u("llama.attention.head_count")?,
        );
        let head_dim = match u("llama.attention.key_length") {
            Ok(width) => width,
            Err(_) if q_heads > 0 => hidden / q_heads,
            Err(error) => return Err(error),
        };
        let shape = Self {
            layers: u("llama.block_count")? as usize,
            hidden,
            q_heads,
            kv_heads: u("llama.attention.head_count_kv")?,
            head_dim,
            rope_base: file.float("llama.rope.freq_base").map_err(fail)?,
            eps: file
                .float("llama.attention.layer_norm_rms_epsilon")
                .map_err(fail)?,
            feed_forward: u("llama.feed_forward_length")?,
            vocabulary: u32::try_from(
                file.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .ok_or_else(|| EngineError("no embedding matrix".into()))?,
            )
            .map_err(fail)?,
        };
        let rotary = u("llama.rope.dimension_count").unwrap_or(head_dim);
        if rotary != head_dim {
            return Err(EngineError(format!(
                "a rotary of {rotary} over heads of {head_dim} is not a shape the dense engine runs"
            )));
        }
        shape.check()?;
        Ok(shape)
    }

    /// Refuses a shape the engine cannot run: no layers, a zero width, or query heads that are not a multiple of
    /// the key heads.
    fn check(&self) -> R<()> {
        if self.layers == 0
            || self.hidden == 0
            || self.head_dim == 0
            || self.feed_forward == 0
            || self.vocabulary == 0
            || self.q_heads == 0
            || self.kv_heads == 0
            || !self.q_heads.is_multiple_of(self.kv_heads)
        {
            return Err(EngineError(format!(
                "{self:?} is not a shape the dense engine runs: every width is nonzero and the {} query heads are a \
                 multiple of the {} key heads",
                self.q_heads, self.kv_heads
            )));
        }
        Ok(())
    }

    /// Bytes one pool block of one layer costs, keys and values together (f16).
    #[must_use]
    pub const fn kv_block_bytes_per_layer(&self) -> u64 {
        2 * (self.kv_heads * CUDA_POOL_BLOCK_POSITIONS * self.head_dim) as u64 * 2
    }

    /// Bytes one pool block costs over every layer.
    #[must_use]
    pub const fn kv_block_bytes(&self) -> u64 {
        self.kv_block_bytes_per_layer() * self.layers as u64
    }

    /// Bytes of the step buffers one row of a step needs (activations, quantised copies, logits).
    #[must_use]
    pub const fn row_bytes(&self) -> u64 {
        let hidden = self.hidden as u64;
        let attention = (self.q_heads * self.head_dim) as u64;
        let kv = (self.kv_heads * self.head_dim) as u64;
        let big = self.feed_forward as u64;
        let floats = 3 * hidden + 2 * attention + 2 * kv + 2 * big + self.vocabulary as u64;
        let widest = dense_widest_k(self) as u64;
        // codes, then the f32 scale and the s32 sum of each 32 codes; the row's five u32 (id, position, length,
        // pick) and its table row are counted by `working_bytes`
        floats * 4 + widest + widest / 32 * 8 + 16
    }

    /// Bytes the engine allocates outside the weights and the KV pool for `limits` on any card: its step buffers
    /// ([`Self::step_buffer_sizes`] at the widest target's attention workspace), summed.
    #[must_use]
    pub fn working_bytes(&self, limits: &EngineLimits) -> u64 {
        self.step_buffer_sizes(limits, None).iter().sum()
    }

    /// **The step buffers the build allocates for `limits` on a card of `target`**, each a buffer's bytes in the build's
    /// order (`DenseEngine::from_source`'s step buffers and rotary tables): the rows' activations, the one-row
    /// attention's workspace as that card allocates it (`None`: the widest target's, an upper bound), the products'
    /// codes and scales, the logits, the picks and the rows' words, their block-table rows and the rotary tables. The
    /// seats' block tables are host memory and are not here.
    #[must_use]
    pub fn step_buffer_sizes(&self, limits: &EngineLimits, target: Option<Target>) -> Vec<u64> {
        let rows = limits.max_rows as u64;
        let floats = |n: u32| u64::from(n) * 4 * rows;
        let (attention, kv) = (self.q_heads * self.head_dim, self.kv_heads * self.head_dim);
        let widest = u64::from(dense_widest_k(self));
        let flash = target.map_or_else(
            || flash_decode_bytes(self.head_dim, self.q_heads, self.kv_heads, limits),
            |target| {
                flash_decode_allocation(target, self.head_dim, self.q_heads, self.kv_heads, limits)
            },
        );
        let rotary = limits.max_blocks as u64
            * u64::from(CUDA_POOL_BLOCK_POSITIONS)
            * (u64::from(self.head_dim) / 2)
            * 4;
        vec![
            floats(self.hidden),
            floats(self.hidden),
            floats(attention),
            floats(kv),
            floats(kv),
            floats(attention),
            flash.max(16),
            floats(self.hidden),
            floats(self.feed_forward),
            floats(self.feed_forward),
            widest * rows,
            widest / 32 * 4 * rows,
            widest / 32 * 4 * rows,
        ]
        .into_iter()
        // the engine's own step buffers, as [`DenseBuffers::new`] allocates them (the run words among them)
        .chain(DenseBuffers::sizes(
            limits,
            self.vocabulary,
            limits.max_blocks,
        ))
        .chain([rotary, rotary])
        .collect()
    }
}

/// The widest contraction of any product: the feed-forward (or the attention or hidden width if wider).
const fn dense_widest_k(shape: &DenseShape) -> u32 {
    let attention = shape.q_heads * shape.head_dim;
    let mut widest = shape.feed_forward;
    if shape.hidden > widest {
        widest = shape.hidden;
    }
    if attention > widest {
        widest = attention;
    }
    widest
}

/// The refusal of an engine whose allocations did not fit the card, naming what the limits declare.
fn dense_out_of_memory(shape: &DenseShape, limits: &EngineLimits, total: u64) -> String {
    let pool = limits.pool_blocks as u64 * shape.kv_block_bytes();
    format!(
        "the card ran out of memory: these limits declare {} bytes beside the weights ({} step buffers for {} rows, \
         the rest the rotary and block tables) and {pool} bytes of KV pool for {} blocks; the card holds {total} bytes \
         in all, and the weights take most of it",
        shape.working_bytes(limits),
        limits.max_rows as u64 * shape.row_bytes(),
        limits.max_rows,
        limits.pool_blocks
    )
}

/// A K-quant matrix resident on the card in the tile-major layout of its product.
struct KMatrix {
    data: DeviceBuffer,
    q6: bool,
    k: u32,
    n: u32,
}

/// **A K-quant matrix's plan**: whether it is Q6_K, its `k` and `n`, as `source` states them without reading the
/// matrix; refused unless it is a K-quant of the dense engine's products whose rows are whole 256-element blocks.
fn kquant_plan(source: &mut dyn WeightSource, name: &str) -> R<(bool, u32, u32)> {
    let q6 = match source.kind(name)? {
        WeightKind::Q4K => false,
        WeightKind::Q6K => true,
        other => {
            return Err(EngineError(format!(
                "{name} is {other:?}; the dense engine has products for Q4_K and Q6_K"
            )));
        }
    };
    let (k, n) = source.dims(name)?;
    if k == 0 || !k.is_multiple_of(256) {
        return Err(EngineError(format!(
            "{name} ({k} x {n}) is not whole blocks of 256 elements a row"
        )));
    }
    Ok((q6, k, n))
}

/// The bytes of `n` K-quant rows of `k` elements: 144 (Q4_K) or 210 (Q6_K) a block of 256.
fn kquant_bytes(q6: bool, k: u32, n: u32) -> usize {
    n as usize * (k as usize / 256) * if q6 { 210 } else { 144 }
}

/// The product a K-quant matrix's rows are repacked for.
const fn tiles_of(q6: bool, k: u32) -> WeightForm {
    if q6 {
        WeightForm::Q6kTiles { k }
    } else {
        WeightForm::Q4kTiles { k }
    }
}

/// **The K-quant matrix `name`, cut**: its buffer allocated and named in `fill` as the tile-major repack of its rows
/// (`kquant_gemm::repack_q4k` or `repack_q6k`), written as they arrive.
fn kmatrix(
    card: &Arc<Card>,
    source: &mut dyn WeightSource,
    fill: &mut WeightFill,
    name: &str,
) -> R<KMatrix> {
    let (q6, k, n) = kquant_plan(source, name)?;
    kquant_gemm::product_launch_config(k, n, 1, 2, 1)
        .map_err(|r| EngineError(format!("{name} ({k} x {n}): {r:?}")))?;
    let bytes = kquant_bytes(q6, k, n);
    let data = held::weight_of(card, bytes)?;
    fill.name(name, &data, (0, bytes), (tiles_of(q6, k), Pull::KQuantRows))?;
    Ok(KMatrix { data, q6, k, n })
}

/// Matrices over one input whose rows are one product: one [`KMatrix`] of their rows one after another (the
/// repacked layout is tile-major, so the concatenated bytes are the concatenated matrix) and the parts' widths.
struct Joined {
    matrix: KMatrix,
    parts: Vec<u32>,
}

/// One planned part of a joined product: its name, whether Q6_K, its `k` and `n`.
type PlannedPart = (String, bool, u32, u32);

/// `parts` (of one `k`) joined in order, each run of one K-quant type into one matrix (at most three parts, the
/// outputs of a split product), each part named in `fill` at its place in its run's buffer.
fn joined(card: &Arc<Card>, fill: &mut WeightFill, parts: Vec<PlannedPart>) -> R<Vec<Joined>> {
    let mut runs: Vec<(bool, u32, Vec<PlannedPart>)> = Vec::new();
    for part in parts {
        match runs.last_mut() {
            Some(last) if last.0 == part.1 && last.2.len() < 3 => last.2.push(part),
            _ => runs.push((part.1, part.2, vec![part])),
        }
    }
    runs.into_iter()
        .map(|(q6, k, parts)| {
            let total = parts
                .iter()
                .map(|(_, _, k, n)| kquant_bytes(q6, *k, *n))
                .sum();
            let data = held::weight_of(card, total)?;
            let mut at = 0;
            for (name, _, k, n) in &parts {
                let bytes = kquant_bytes(q6, *k, *n);
                fill.name(
                    name,
                    &data,
                    (at, bytes),
                    (tiles_of(q6, *k), Pull::KQuantRows),
                )?;
                at += bytes;
            }
            Ok(Joined {
                matrix: KMatrix {
                    data,
                    q6,
                    k,
                    n: parts.iter().map(|(_, _, _, n)| n).sum(),
                },
                parts: parts.iter().map(|(_, _, _, n)| *n).collect(),
            })
        })
        .collect()
}

/// The norm `name` of `width` `f32` values, its buffer allocated and named in `fill`.
fn norm(card: &Arc<Card>, fill: &mut WeightFill, name: &str, width: u32) -> R<DeviceBuffer> {
    let bytes = width as usize * 4;
    let buffer = held::weight_of(card, bytes)?;
    fill.name(name, &buffer, (0, bytes), (WeightForm::Copy, Pull::F32s))?;
    Ok(buffer)
}

struct DenseLayer {
    attn_norm: DeviceBuffer,
    ffn_norm: DeviceBuffer,
    /// q, k and v, and gate and up: each product over one quantisation, as few matrices as their types allow.
    qkv: Vec<Joined>,
    out: KMatrix,
    gate_up: Vec<Joined>,
    down: KMatrix,
    /// The key/value row of the engine's pools ([`DenseEngine::pools`]) this layer writes and reads its keys and values
    /// in: its own row, one a layer.
    row: usize,
    /// The layer's static cache scales (`crate::engine::layer_cache_scales`), read by an E4M3 pool's writer and readers.
    cache_scales: (f32, f32),
}

struct DenseKernels {
    _modules: Vec<Arc<LoadedModule>>,
    /// `rms_norm_f32` and the quantisation in one launch, without and with the residual added first.
    rms_quant: Function,
    add_rms_quant: Function,
    quant: Function,
    /// The products by `(row_tiles, groups)`, Q4_K then Q6_K.
    q4: Vec<((u32, usize), Function)>,
    q6: Vec<((u32, usize), Function)>,
    /// The products into parts of several outputs, as `q4` and `q6`.
    q4_split: Vec<((u32, usize), Function)>,
    q6_split: Vec<((u32, usize), Function)>,
    /// **The products over a window of a wider matrix's columns** ([`kquant_gemm::kquant_gemm_window`]), Q4_K then Q6_K,
    /// by `(row_tiles, groups)`: a pair's rank's own columns of the whole output projection, for its decode rows; empty
    /// elsewhere.
    q4_window: Vec<((u32, usize), Function)>,
    q6_window: Vec<((u32, usize), Function)>,
    /// The chained products of [`DENSE_CHAIN_WARPS`] warps, Q4_K then Q6_K.
    q4_chain: Function,
    q6_chain: Function,
    gather: Function,
    gather_last: Function,
    /// `chain_ids_u32`: a chained step's tokens from the previous ticket's picks.
    chain_ids: Function,
    greedy_pick: Function,
    /// `silu_gate_f32` and the quantisation in one launch.
    silu_quant: Function,
    add: Function,
    /// The rotary of the queries and (an f16 pool's) the keys, once a pass.
    rotary: Function,
    /// The append of the rotated keys and the values to an f16 pool, a round's runs of rows.
    append: Function,
    /// The tensor-core one-row decode attention over an f16 pool ([`crate::engine::FlashDecode`]).
    flash_decode: Option<FlashDecode>,
    /// The tensor-core prompt attention with half probabilities, for heads it is built for (an opt-in precision).
    prompt_flash: Option<Function>,
}

/// The kernels of an E4M3 key/value cache ([`DenseEngine::set_kv_e4m3`]): the keys' rotary with the quantising append
/// (the same rotation bits as the f16 pool's rotary of the keys), and the attention over its rows.
struct KvE4m3Kernels {
    _modules: Vec<Arc<LoadedModule>>,
    append: Function,
    /// The tensor-core prompt attention over E4M3 codes (`paged_flash_prompt_e4m3`, which converts with
    /// `cvt.rn.f16x2.e4m3x2`: the sm_121a profile only), for the half-probability prompt attention.
    prompt_flash: Option<Function>,
    /// The tensor-core one-row decode attention over E4M3 codes.
    flash_decode: Option<FlashDecode>,
}

impl KvE4m3Kernels {
    /// The kernels for heads of `head_dim`, `q_heads` query heads over `kv_heads` key heads.
    fn load(
        card: &Arc<Card>,
        (q_heads, kv_heads, head_dim): (u32, u32, u32),
        limits: &EngineLimits,
    ) -> R<Self> {
        let t = target_of(card)?;
        let mut keep = Vec::new();
        if head_dim == paged_flash::PAGED_FLASH_WIDE_HEAD
            || flash_decode_plan(t, head_dim, q_heads, kv_heads, limits).is_none()
        {
            return Err(unserved_attention(head_dim, q_heads, kv_heads));
        }
        Ok(Self {
            append: load_kernel(card, e(kv_e4m3::kv_append_e4m3(t))?, &mut keep)?,
            prompt_flash: if paged_flash::paged_flash_supports(head_dim) {
                Some(load_kernel(
                    card,
                    e(paged_flash::paged_flash_prompt_e4m3(t, head_dim))?,
                    &mut keep,
                )?)
            } else {
                None
            },
            flash_decode: {
                flash_decode_plan(t, head_dim, q_heads, kv_heads, limits)
                    .map(|plan| {
                        Ok::<_, EngineError>(FlashDecode {
                            decode: load_kernel(
                                card,
                                e(paged_flash_decode::paged_flash_decode_split_e4m3(
                                    t,
                                    head_dim,
                                    plan.accumulate,
                                ))?,
                                &mut keep,
                            )?,
                            combine: load_kernel(
                                card,
                                e(paged_flash_split::paged_flash_combine_f32(
                                    t,
                                    head_dim,
                                    plan.accumulate,
                                ))?,
                                &mut keep,
                            )?,
                            combine_gated: None,
                            combine_quantized: head_dim
                                .is_multiple_of(32)
                                .then(|| {
                                    load_kernel(
                                        card,
                                        e(paged_flash_split::paged_flash_combine_quantize_f32(
                                            t,
                                            head_dim,
                                            plan.accumulate,
                                        ))?,
                                        &mut keep,
                                    )
                                })
                                .transpose()?,
                            prompt_tiles: Some(load_kernel(
                                card,
                                e(paged_flash_split::paged_flash_prompt_split_e4m3(
                                    t,
                                    head_dim,
                                    plan.accumulate,
                                    paged_flash_split::CodePowers::Scales,
                                ))?,
                                &mut keep,
                            )?),
                            prompt_tiles_powers_in_halves:
                                crate::engine::pass_attention::code_tiles_powers_in_halves(
                                    card,
                                    (head_dim, plan),
                                    &mut keep,
                                )?,
                            stacked: None,
                            multiprocessors: card.info().multiprocessors,
                            plan,
                        })
                    })
                    .transpose()?
            },
            _modules: keep,
        })
    }
}

/// The step buffers only the Llama-family forward pass reads: the rows' activations, the one-row attention's records and
/// the products' quantised rows.
struct LlamaBuffers {
    x: DeviceBuffer,
    h_last: DeviceBuffer,
    q: DeviceBuffer,
    kproj: DeviceBuffer,
    vproj: DeviceBuffer,
    attn_out: DeviceBuffer,
    /// The records of the one-row tensor-core decode attention.
    flash_work: DeviceBuffer,
    proj: DeviceBuffer,
    gate_b: DeviceBuffer,
    up_b: DeviceBuffer,
    xq: DeviceBuffer,
    xd: DeviceBuffer,
    xa: DeviceBuffer,
}

/// The step buffers every program's step reads: the logits, the picks and the rows' words and table rows.
/// **Each row's word of [`DenseBuffers::runs`]**: its offset in its run (the rows before it of the same seat at the
/// positions just before its own) in the low 16 bits and the rows left in the run from it, itself included, in the high
/// 16 (a run past 65,535 rows is cut there).
fn run_words(rows: &[StepRow]) -> Vec<u32> {
    let follows = |at: usize| {
        at > 0
            && rows[at - 1].slot == rows[at].slot
            && rows[at - 1].position.checked_add(1) == Some(rows[at].position)
    };
    let mut offsets = vec![0u32; rows.len()];
    for at in 1..rows.len() {
        if follows(at) && offsets[at - 1] < u32::from(u16::MAX) - 1 {
            offsets[at] = offsets[at - 1] + 1;
        }
    }
    let mut left = vec![1u32; rows.len()];
    for at in (0..rows.len().saturating_sub(1)).rev() {
        if offsets[at + 1] == offsets[at] + 1 && offsets[at + 1] != 0 {
            left[at] = left[at + 1] + 1;
        }
    }
    offsets
        .iter()
        .zip(&left)
        .map(|(offset, left)| offset | left << 16)
        .collect()
}

struct DenseBuffers {
    logits: DeviceBuffer,
    /// The pick records of the pick kernels, two slots: a chained ticket alternates them, every other step uses the
    /// slot [`DenseEngine::pick_slot`] names.
    picked: [DeviceBuffer; 2],
    ids: DeviceBuffer,
    /// The row of the previous ticket's picks each row of a chained step reads its token from.
    chain_src: DeviceBuffer,
    pos: DeviceBuffer,
    lens: DeviceBuffer,
    /// **Each row's place in its seat's run** (a verify run's consecutive rows of one seat): its offset in the low 16 bits,
    /// the rows left in the run from it in the high 16, what the stacked decode attention reads
    /// (`paged_flash_decode_split_stacked_f16`); a decode step's rows are runs of one.
    runs: DeviceBuffer,
    table: DeviceBuffer,
    /// The sampled pick kernel and its parameter and record buffers (ABI 45 group 42, the soft-cap of ABI 71).
    sampler: crate::sampled_picker::SampledPicker,
}

impl DenseBuffers {
    /// **The bytes of the buffers of a step of `limits`' rows over a vocabulary of `vocabulary` logits** (the logits of
    /// [`EngineLimits::logit_rows`] rows: a pass reads no more), in the fields'
    /// order (the two pick records apart, the sampled picker's parameters and records last), the table rows
    /// `table_blocks` entries each (`max_blocks`, or the stride of Gemma 4's lane 0): what [`Self::new`] allocates and a
    /// program's working set prices.
    fn sizes(limits: &EngineLimits, vocabulary: u32, table_blocks: usize) -> [u64; 11] {
        let rows = limits.max_rows as u64;
        [
            u64::from(vocabulary) * 4 * limits.logit_rows() as u64,
            16 * rows,
            16 * rows,
            4 * rows,
            4 * rows,
            4 * rows,
            4 * rows,
            4 * rows,
            4 * rows * table_blocks as u64,
            sampled_pick::PARAMS_BYTES as u64 * rows,
            sampled_pick::SAMPLED_RECORD_BYTES as u64 * rows,
        ]
    }

    /// The buffers of a step of `limits`' rows over a vocabulary of `vocabulary` logits, table rows of `table_blocks`
    /// entries, each with its tail past `tails`' floor where it grows ([`held::StepTails::zeros`]).
    fn new(
        card: &Arc<Card>,
        limits: &EngineLimits,
        vocabulary: u32,
        table_blocks: usize,
        tails: &mut held::StepTails,
    ) -> R<Self> {
        let floor = EngineLimits {
            max_rows: tails.floor_rows().min(limits.max_rows),
            ..*limits
        };
        let low = Self::sizes(&floor, vocabulary, table_blocks);
        let [
            logits,
            first,
            second,
            ids,
            chain_src,
            pos,
            lens,
            runs,
            table,
            _,
            _,
        ] = Self::sizes(limits, vocabulary, table_blocks);
        Ok(Self {
            logits: tails.zeros(card, low[0], logits)?,
            picked: [
                tails.zeros(card, low[1], first)?,
                tails.zeros(card, low[2], second)?,
            ],
            ids: tails.zeros(card, low[3], ids)?,
            chain_src: tails.zeros(card, low[4], chain_src)?,
            pos: tails.zeros(card, low[5], pos)?,
            lens: tails.zeros(card, low[6], lens)?,
            runs: tails.zeros(card, low[7], runs)?,
            table: tails.zeros(card, low[8], table)?,
            sampler: crate::sampled_picker::SampledPicker::new(
                card,
                target_of(card)?,
                limits.max_rows,
            )?,
        })
    }
}

/// **What a counted pool's one allocation ([`dense_pools`]) takes past the blocks it holds, priced before its blocks are
/// known** (a tensor group's placement, answered before the host cuts the pool): its rounding to the driver's granule, less
/// than one granule, priced at one.
pub(crate) const POOL_ARENA_ROUNDING: u64 = held::GRANULE;

/// **The key and value pools of `layers` layers, a pair a layer, `bytes` each in blocks of `block_bytes`**: under one
/// budget each its own reservation ([`dense_pool`]); otherwise ranges of one allocation, answered beside them (it owns
/// them), which takes their bytes rounded once to the driver's granule, so the pools hold the blocks they are priced at
/// within a granule (a pool of its own took its bytes rounded each: up to a granule a pool, 80 granules of a 40-layer model).
fn dense_pools(
    card: &Arc<Card>,
    layers: usize,
    (bytes, block_bytes): (usize, usize),
    one_budget: bool,
    maps: &mut Vec<crate::driver::GrowableBuffer>,
) -> R<(Vec<[DeviceBuffer; 2]>, Option<DeviceBuffer>)> {
    if one_budget {
        let pools = (0..layers)
            .map(|_| {
                Ok([
                    dense_pool(card, bytes, block_bytes, true, maps)?,
                    dense_pool(card, bytes, block_bytes, true, maps)?,
                ])
            })
            .collect::<R<Vec<_>>>()?;
        return Ok((pools, None));
    }
    // (a pool of no block keeps the 16 bytes an allocation of its own took)
    let piece = bytes.max(16);
    let arena = plain_zeros(card, 2 * layers * piece)?;
    let pools = (0..layers)
        .map(|layer| {
            Ok([
                arena.alias(2 * layer * piece, piece).map_err(fail)?,
                arena.alias((2 * layer + 1) * piece, piece).map_err(fail)?,
            ])
        })
        .collect::<R<Vec<_>>>()?;
    Ok((pools, Some(arena)))
}

/// **A key or value pool of `bytes`**: allocated whole, or in the one-budget mode reserved whole in address space with
/// nothing mapped; [`DenseEngine::set_table_row`] maps the blocks a row names.
fn dense_pool(
    card: &Arc<Card>,
    bytes: usize,
    block_bytes: usize,
    one_budget: bool,
    maps: &mut Vec<crate::driver::GrowableBuffer>,
) -> R<DeviceBuffer> {
    if !one_budget {
        return plain_zeros(card, bytes);
    }
    let pool = crate::engine::reserve_pool(card, bytes, block_bytes)?;
    let view = pool.buffer();
    maps.push(pool);
    Ok(view)
}

/// **The attention of a dense engine running `program` on `card` at `limits`** a streamed history is read by.
fn dense_attention<'a>(
    card: &'a Arc<Card>,
    program: &DenseProgram,
    limits: &'a EngineLimits,
) -> StreamAttention<'a> {
    StreamAttention {
        card,
        kv_heads: program.kv_heads(),
        q_heads: program.q_heads(),
        head_dim: program.head_dim(),
        limits,
    }
}

/// **The program a dense engine runs over its pools**: the weights, kernels and buffers its own forward pass reads, apart
/// from the seats, the pools, their tables and every road below the card, which are the engine's. The engine's shared
/// roads read a program through the accessors below; only a program's own forward pass reads its fields.
enum DenseProgram {
    /// The Llama-family forward pass (GGUF `llama`: Bielik).
    Llama(Box<LlamaPart>),
    /// Gemma 4's text forward pass (GGUF `gemma4`: E2B), [`gemma4`].
    Gemma4(Box<Gemma4Part>),
    /// Muse Glimmer's text forward pass (GGUF `muse-glimmer`: the 30B), [`muse_glimmer`].
    MuseGlimmer(Box<MuseGlimmerPart>),
}

/// **The words of a road Gemma 4's program does not take** ([`DenseProgram::refuse_for_layered`]), the road named after.
pub(crate) const GEMMA4_ROAD_REFUSED: &str = "Gemma 4's program on this engine takes no";

/// **Whether an engine's sentence refuses a road by name**: a road a layered program does not take
/// ([`DenseProgram::refuse_for_layered`]: Gemma 4's [`GEMMA4_ROAD_REFUSED`], Muse Glimmer's
/// [`muse_glimmer::MUSE_GLIMMER_ROAD_REFUSED`], whose staged pass's sentence begins with the same words), or one that
/// NemoChonk Nano has no part for ([`crate::nano_cards::NANO_ROAD_REFUSED`]). Such a refusal
/// is raised before the call has any effect, so it crosses as a refusal of what the backend does not compute, its whole
/// sentence the group 39 record (`plugin::serving::engine_failed`), never as a lost card.
pub(crate) fn refused_road(sentence: &str) -> bool {
    sentence.starts_with(GEMMA4_ROAD_REFUSED)
        || sentence.starts_with(muse_glimmer::MUSE_GLIMMER_ROAD_REFUSED)
        || sentence.starts_with(crate::nano_cards::NANO_ROAD_REFUSED)
}

impl DenseProgram {
    /// **The layered program this is** (Gemma 4's and Muse Glimmer's: a pool laid out by lanes,
    /// [`layered::LayeredProgram`]); `None` for the Llama-family program, a pool of one lane.
    fn layered(&self) -> Option<&dyn LayeredProgram> {
        match self {
            Self::Llama(_) => None,
            Self::Gemma4(gemma) => Some(gemma.as_ref()),
            Self::MuseGlimmer(muse) => Some(muse.as_ref()),
        }
    }

    /// **Whether the program cuts a lone prompt pass at a layer's end** (ABI 80, `layered`'s `PromptCut`): Gemma 4's.
    fn cuts_by_layers(&self) -> bool {
        matches!(self, Self::Gemma4(_))
    }

    /// The model's shape (a layered program's: the pool's figures, [`layered::LayeredProgram::dense_shape`]).
    fn shape(&self) -> &DenseShape {
        match self {
            Self::Llama(llama) => &llama.shape,
            Self::Gemma4(gemma) => gemma.dense_shape(),
            Self::MuseGlimmer(muse) => muse.dense_shape(),
        }
    }

    /// **The refusal of a road a layered program does not take** (`what`, named), `Ok` for the Llama-family program.
    /// Raised before the call has any effect, so it crosses whole ([`refused_road`]).
    fn refuse_for_layered(&self, what: &str) -> R<()> {
        match self {
            Self::Llama(_) => Ok(()),
            Self::Gemma4(_) => Err(EngineError(format!("{GEMMA4_ROAD_REFUSED} {what}"))),
            Self::MuseGlimmer(_) => Err(EngineError(format!(
                "{} {what} on this engine",
                muse_glimmer::MUSE_GLIMMER_ROAD_REFUSED
            ))),
        }
    }

    /// **Whether Gemma 4's pool holds E4M3 codes** (a byte an element, chosen at its cut); false for every other
    /// program, whose E4M3 cache is [`DenseEngine::set_kv_e4m3`]'s.
    fn gemma4_codes(&self) -> bool {
        match self {
            Self::Llama(_) | Self::MuseGlimmer(_) => false,
            Self::Gemma4(gemma) => gemma.codes(),
        }
    }

    /// **The lanes a seat's table holds a region of each** (a layered program's, `KvRows::lanes`): one for every other
    /// program.
    fn lanes(&self) -> usize {
        self.layered()
            .map_or(1, |program| program.layered_lanes().lanes())
    }

    /// **The lanes a layered program's pool is laid out by** (`KvRows::lanes`); `None` for every other program, a pool
    /// of one lane.
    fn kv_lanes(&self) -> Option<&tenta_pool_runtime::KvLanes> {
        self.layered()
            .map(|program| program.layered_lanes().kv_lanes())
    }

    /// The query heads of an attention layer.
    fn q_heads(&self) -> u32 {
        self.shape().q_heads
    }

    /// The key/value heads of a pool row.
    fn kv_heads(&self) -> u32 {
        self.shape().kv_heads
    }

    /// The width of a key or value head of a pool row.
    fn head_dim(&self) -> u32 {
        self.shape().head_dim
    }

    /// The logits of one row.
    fn vocabulary(&self) -> u32 {
        self.shape().vocabulary
    }

    /// The tensor-core one-row decode attention over an f16 pool.
    fn flash_decode(&self) -> Option<&FlashDecode> {
        match self {
            Self::Llama(llama) => llama.kernels.flash_decode.as_ref(),
            Self::Gemma4(gemma) => Some(gemma.full_attention()),
            Self::MuseGlimmer(muse) => Some(muse.full_attention()),
        }
    }

    /// **The decode grid of a step whose longest row holds `longest` positions**: the splits a key head the one-row
    /// attention launches, the widest any layer's plan needs at its own key/value heads (a layered program's two
    /// attentions each at theirs; a layer launches at most its own plan's splits); 0 without a one-row attention.
    fn decode_grid(&self, longest: u32) -> u32 {
        match self.layered() {
            None => self.flash_decode().map_or(0, |fd| {
                crate::engine::flash_decode_grid(&fd.plan, self.kv_heads(), longest)
            }),
            Some(program) => program.decode_grid(longest),
        }
    }

    /// The tensor-core prompt attention with half probabilities over an f16 pool.
    fn prompt_flash(&self) -> Option<&Function> {
        match self {
            Self::Llama(llama) => llama.kernels.prompt_flash.as_ref(),
            Self::Gemma4(_) | Self::MuseGlimmer(_) => None,
        }
    }

    /// The greedy pick over the logits.
    fn greedy_pick(&self) -> &Function {
        match self {
            Self::Llama(llama) => &llama.kernels.greedy_pick,
            Self::Gemma4(gemma) => gemma.greedy_pick(),
            Self::MuseGlimmer(muse) => muse.greedy_pick(),
        }
    }

    /// The copy of a chained step's tokens from the previous ticket's picks.
    fn chain_ids(&self) -> &Function {
        match self {
            Self::Llama(llama) => &llama.kernels.chain_ids,
            Self::Gemma4(gemma) => gemma.chain_ids(),
            Self::MuseGlimmer(muse) => muse.chain_ids(),
        }
    }

    /// Drops the f16 pool's one-row decode attention (a layered program streams nothing, so it keeps its own).
    #[cfg(test)]
    fn drop_flash_decode(&mut self) {
        match self {
            Self::Llama(llama) => llama.kernels.flash_decode = None,
            Self::Gemma4(_) | Self::MuseGlimmer(_) => {}
        }
    }
}

/// **The Llama-family forward pass's own part of a dense engine** ([`DenseProgram::Llama`]).
struct LlamaPart {
    shape: DenseShape,
    kernels: DenseKernels,
    layers: Vec<DenseLayer>,
    /// The ggml Q4_K embedding table as stored (the gather reads it row by row).
    embedding: DeviceBuffer,
    head: KMatrix,
    output_norm: DeviceBuffer,
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    buffers: LlamaBuffers,
    /// The [`dense_min_blocks`] of the card.
    min_blocks: u32,
}

/// **What makes a dense engine a rank of a tensor group** (`crate::tp`), given to [`DenseEngine::cut_rank`]: its
/// exchange, how its layers' attended rows reach the output projection, and whether it computes the logits.
pub(crate) struct DenseRankPlace {
    pub exchange: Box<dyn crate::engine::Exchange>,
    /// The whole attention width where the residency rule keeps the output projection whole on every rank (a pair):
    /// the rank gathers every rank's attended columns before the projection. `None` past a pair: the projection runs
    /// over the rank's own columns and its partial sum is all-reduced.
    pub whole_attention: Option<u32>,
    /// **The rank's sequence slice** where the group's layers are cut in sequence slices (ADR-0049 amendment of
    /// 2026-12-12, a pair of Gemma 4's 12B or E2B): `None` for a group cut by key heads.
    pub slice: Option<RankSlice>,
    /// **The rank's index in its group**: rank zero's logits are the group's (every rank holds the whole residual stream
    /// and computes the logits, so each makes a chained step's picks on its own card), and a pair's rank `r` attends the
    /// columns `r * attention..` of the whole attended row.
    pub rank: usize,
    /// **Whether the rank caches every key head of the model's widest kind** (Gemma 4's query heads shared over a
    /// replicated key head, E2B's one key head a kind): the group's layout is then `whole`, as its placement answers.
    pub replicated_key_heads: bool,
}

/// **A rank's place in a group cut in sequence slices** (ADR-0049 amendment of 2026-12-12): its slice of `slices` (a
/// power of two, the pair's two), and the query heads whose output columns it projects once every slice's records of them
/// are folded (`own_first..own_first + own_heads`). It attends every query head over its slice on a layer of a kind the
/// shared rule slices; each kind is cut by its own rule, so a kind whose key heads the ranks divide (the 12B's sliding
/// layers) attends its own query heads over its key-head share, read from the pool in tiles of the group's table block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RankSlice {
    pub slice: u32,
    pub slices: u32,
    pub own_first: u32,
    pub own_heads: u32,
    /// Whether the sliding and the full layers (in that order) are cut in sequence slices; a kind that is not is cut by
    /// key heads.
    pub kinds: [bool; 2],
}

impl RankSlice {
    /// Whether a layer of the kind `sliding` names is cut in sequence slices.
    pub(crate) const fn slices_kind(&self, sliding: bool) -> bool {
        self.kinds[if sliding { 0 } else { 1 }]
    }
}

/// **A dense engine's place in a tensor group, built**: the exchange every layer meets at and the gathered rows' arrays.
/// What builds a pair's fused norms over a prelude ([`DenseRank::of`]).
type FusedNorms<'a> =
    &'a dyn Fn(&crate::emitter::KernelPrelude) -> R<Vec<crate::emitter::PtxKernel>>;

struct DenseRank {
    // A pass can mutate the rank before advancing the first exchange epoch.
    pass_started: bool,
    #[cfg(test)]
    fail_before_launch: bool,
    /// Borrowed mutably while a step's launches are queued (they take the engine shared).
    exchange: std::cell::RefCell<Box<dyn crate::engine::Exchange>>,
    /// **The whole attended rows a pair's output projection reads**: their codes, scales and sums, ranges of the gate
    /// buffer, which nothing holds between a layer's attention and its gate product (no step buffer is added for
    /// them). `None` past a pair.
    gathered: Option<[DeviceBuffer; 3]>,
    /// The rank's index in its group ([`DenseRankPlace::rank`]).
    rank: usize,
    replicated_key_heads: bool,
    /// **The page-locked copies of the exchange's stop record behind a step left on the card**, one a pick slot
    /// ([`DenseEngine::submit_picks`], [`DenseEngine::step_submit`]): the record is read there once the step has
    /// completed, since a read of the flag block would wait for the steps queued behind it.
    records: [crate::driver::PinnedBuffer; 2],
    /// **The norms that run their rows' all-reduce themselves** (a pair's, [`crate::engine::Exchange::fused_prelude`]),
    /// in the order the program asked them of [`DenseRank::of`]: the Llama-family program's residual norm, Gemma 4's
    /// three sandwiches; empty past a pair. A step of [`crate::tp::FUSED_ROWS`] rows takes them.
    fused: Vec<Function>,
    _fused_modules: Vec<Arc<LoadedModule>>,
    /// **The exchange's own stream beside the step's** (a pair's Gemma 4 rank, [`ExchangeOverlap`]); `None` where every
    /// exchange runs on the step's stream.
    overlap: Option<ExchangeOverlap>,
}

/// **A pass's exchanges run beside its products** (a pair's Gemma 4 rank; vLLM's dual batch overlap, its two micro-batches
/// on a compute and a communication stream, applied to the dense all-reduce): a pass of
/// [`crate::tp::OVERLAP_FROM_ROWS`] rows or more runs the rows after each layer's attention in
/// [`crate::tp::OVERLAP_SPANS`] spans, and the all-reduce of a span's partial is queued on this stream behind that span's
/// product while the step's stream goes on to the next span's. Every exchange of the rank runs on this stream in the
/// order the step queues them, the same on both ranks, so the epochs of the flag block stay in step; the step's stream
/// waits for a span's sum before its norm reads it. A span is whole rows: every row's products, sums and norms are the
/// bits of the whole pass's.
struct ExchangeOverlap {
    stream: Stream,
    /// One a span: recorded on the step's stream behind the span's partial, waited for by [`Self::stream`].
    partials: Vec<crate::driver::Event>,
    /// One a span: recorded on [`Self::stream`] behind the span's sum, waited for by the step's stream.
    sums: Vec<crate::driver::Event>,
}

impl ExchangeOverlap {
    /// The stream (the card's greatest priority, so a span's exchange starts beside the next span's product rather than
    /// after its last block) and the events of a rank on `card`.
    ///
    /// # Errors
    /// A driver refusal.
    fn on(card: &Arc<Card>) -> R<Self> {
        let events = || {
            (0..crate::tp::OVERLAP_SPANS)
                .map(|_| card.create_event().map_err(fail))
                .collect::<R<Vec<_>>>()
        };
        Ok(Self {
            stream: card
                .create_stream(crate::driver::StreamKind::blocking().urgent())
                .map_err(fail)?,
            partials: events()?,
            sums: events()?,
        })
    }

    /// Queues span `span`'s all-reduce of `elements` values of `partial` on the exchange's stream behind the work queued
    /// on `step` so far.
    ///
    /// # Errors
    /// A span past the events, or what the exchange or the driver refuses.
    fn sum_behind(
        &self,
        exchange: &mut dyn crate::engine::Exchange,
        span: usize,
        (partial, elements): (&DeviceBuffer, u32),
        step: &Stream,
    ) -> R<()> {
        let (Some(partial_done), Some(sum_done)) = (self.partials.get(span), self.sums.get(span))
        else {
            return Err(EngineError(format!(
                "an exchange of span {span} past the overlap's"
            )));
        };
        partial_done.record(Some(step)).map_err(fail)?;
        self.stream.wait_event(partial_done).map_err(fail)?;
        exchange.all_reduce(partial, elements, Some(&self.stream))?;
        sum_done.record(Some(&self.stream)).map_err(fail)
    }

    /// Makes later work on `step` wait for span `span`'s last sum.
    ///
    /// # Errors
    /// A span past the events, or a driver refusal.
    fn wait_sum(&self, span: usize, step: &Stream) -> R<()> {
        let sum_done = self
            .sums
            .get(span)
            .ok_or_else(|| EngineError(format!("a wait on span {span} past the overlap's")))?;
        step.wait_event(sum_done).map_err(fail)
    }
}

/// The resident dense model, the shared KV pool and the step buffers on one card.
pub struct DenseEngine {
    /// The card's transfer jobs (group 44), first so they drop (their stream waited) before any pool they name.
    transfer: crate::engine::transfer::TransferJobs,
    /// The streamed key/value history, the hybrid engine's one member ([`KvStreamSide`]): nothing streamed until the
    /// engine streams the blocks past its pool.
    kv: KvStreamSide,
    /// **The card's account the pools' maps are charged to** ([`Self::attach_ledger`]): the streaming rings are charged to
    /// it too.
    ledger: Option<Arc<tenta_cache::device_ledger::Account>>,
    card: Arc<Card>,
    /// **The tokens no pick of the model's rows answers** (ABI 85): masked out of the head's rows right after the head
    /// (the Llama program's and Gemma 4's, [`Self::set_suppressed`]); `None` for a model that names none.
    pub(crate) suppressed: Option<crate::suppressed::SuppressedMask>,
    limits: EngineLimits,
    program: DenseProgram,
    /// **The key and value pools, one pair a key/value row** (Gemma 4's: a lane's slot, `KvRows::lanes`), in
    /// row order (the order of every image and of [`crate::engine::pool_device::PoolEngine::kv_pools`]); a layer reads its
    /// pair through its row (its slot).
    pools: Vec<[DeviceBuffer; 2]>,
    /// **The one allocation a counted pool's pools are ranges of** ([`dense_pools`]); `None` where each pool is its own
    /// (a one-budget reservation, Gemma 4's lanes).
    pool_arena: Option<DeviceBuffer>,
    /// **The lanes a seat holds a table region of each** ([`DenseProgram::lanes`]): one for every program but Gemma 4's.
    lanes: usize,
    /// The block-table rows, one a region (`seat * lanes + lane`), `max_blocks` entries each.
    tables: Vec<u8>,
    /// **The entry each region's table row begins at** (`seat * lanes + lane`): zero until the host writes it
    /// ([`Self::write_lane_origin`]); uploaded only where the pool has more than one lane.
    origins: Vec<u32>,
    /// **The entries each region's table row was last written with** (`seat * lanes + lane`): a ring lane's rows go up
    /// only as wide as the widest of a step's ([`Self::write_rows`]).
    table_entries: Vec<usize>,
    /// Rows a seat had in the last step: above one only each seat's last row has logits.
    last_per_seat: usize,
    /// **The rows of each seat of the last step whose logits it answered**: each seat's last (every row of a decode step),
    /// every row, or none (Gemma 4's program, [`Self::step_reading`]; the Llama-family program answers the last).
    read: RowsRead,
    /// **The rows of logits the engine keeps** ([`EngineLimits::logit_rows`], or the rows a reading of every row of a wider
    /// pass asked for, [`Self::keep_logits_for`]): a pass answering more is refused.
    logits_kept: usize,
    buffers: DenseBuffers,
    /// **The pass scratch's growable step-buffer tails** ([`held::StepTails`]): a pass carries at most their mapped rows;
    /// every buffer is a plain step buffer where no floor was named.
    tails: held::StepTails,
    /// The stream every launch of a step is queued on (blocking, so ordered against the legacy stream's copies).
    stream: Stream,
    /// The pinned regions a step's row uploads are staged through, alternating by step.
    row_staging: std::sync::Mutex<crate::row_staging::RowStaging>,
    /// The slot of `buffers.picked` and of `pick_staging` the next pick kernel writes and the next read takes.
    pick_slot: usize,
    /// The drawn rows of the chained step being queued (ABI 70; set only for the length of [`Self::submit_picks`]).
    draw: Option<crate::sampled_picker::DrawnRows>,
    /// The token sources of the chained step being queued (set only for the length of [`Self::submit_picks`]).
    chain: Option<crate::engine::ChainPlan>,
    /// **Whether the pass being queued is a chained one** ([`Self::submit_picks`]): Gemma 4's drafter counts a seat's
    /// chained steps.
    chained_pass: bool,
    /// The page-locked host buffers the pick records are copied into, one for each pick slot.
    pick_staging: [crate::driver::PinnedBuffer; 2],
    /// Whether a prompt pass takes the half-probability tensor-core attention (the `attention-qk`/`attention-pv` plan roles
    /// in half precision) instead of the exact one.
    half_prompt: bool,
    /// The position of the first row of each seat of the step in flight.
    pass_firsts: Vec<u32>,
    /// **The groups of equal-length runs of a packed prompt pass in flight** ([`Self::step_prompt_runs`]): empty for
    /// every other pass, whose seats all carry `last_per_seat` rows.
    pass_groups: Vec<layered::RunGroup>,
    /// **The head rows of the mixed pass in flight** ([`Self::step_runs`]), the pass's rows whose logits `head_logits`
    /// answers in order, each with its row of the logits buffer; empty for every other pass.
    mixed_heads: Vec<(usize, usize)>,
    /// The E4M3 cache's kernels where the pools hold E4M3 rows ([`kv_e4m3`], the scale after each row), else the f16 pool.
    kv_e4m3: Option<KvE4m3Kernels>,
    /// The recorded graphs of a decode step's launches by its rows, and what the next recording may take.
    graph_set: crate::engine::graphs::DecodeGraphSet,
    /// The splits a key head the decode attention launches while a decode step is queued (0 outside one: the plan's).
    decode_grid: std::cell::Cell<u32>,
    /// The splits a key head of the last decode attention launch.
    launched_grid: std::cell::Cell<u32>,
    /// The page-locked block a deferred step's logits are copied into ([`Self::step_submit`]), allocated at the build
    /// (`EngineShape::host_pinned_bytes` prices it).
    logits_pinned: Option<crate::driver::PinnedBuffer>,
    /// **The one-budget mode's pool reservations** (ABI 50), a key and a value pool a row, each its whole size in
    /// address space with physical memory mapped as table rows name blocks ([`Self::set_table_row`]); empty in every other
    /// mode, where the pools are allocated whole.
    pool_maps: Vec<crate::driver::GrowableBuffer>,
    /// The pool blocks mapped in every pool from block zero (the one-budget mode's frontier).
    mapped_blocks: usize,
    /// What the build's weights and step buffers take on the card ([`Self::held_on_card_bytes`]).
    weights_held: u64,
    steps_held: u64,
    /// The reservations the small weights and the small step buffers lie in: kept while the engine lives, and
    /// dropped after every buffer above that is a range of them.
    _small_weights: Option<crate::driver::GrowableBuffer>,
    _small_steps: Option<crate::driver::GrowableBuffer>,
    /// The weights and the step buffers as accounts of the card's ledger (ADR-0069 step 2a), given back with the
    /// engine.
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
    /// **The engine's place in a tensor group** ([`Self::cut_rank`]); `None` on one card.
    group: Option<DenseRank>,
    /// **A lone prompt pass cut at a layer's end** (ABI 80, Gemma 4's program): the pass a cut left, the layers the pass
    /// being queued runs, and one layer's time on the last cut ([`layered::PromptCut`]).
    prompt_cut: layered::PromptCut,
}

/// The tiling of a product of `n` rows for `m` tokens: [`kquant_gemm::product_tiling`], except that a decode
/// product too narrow to give the card [`DENSE_MIN_BLOCKS`] blocks of two warps takes one warp a block, and one of
/// up to 32 tokens narrower than [`DENSE_CHAIN_TILES`] tiles two one-group warps a block (every tiling gives the
/// same bits).
const fn dense_tiling(target: Target, n: u32, m: u32, min_blocks: u32) -> (u32, usize) {
    let tiling = kquant_gemm::product_tiling(target, m);
    if m <= 8 && (n / 16).div_ceil(tiling.0) < min_blocks {
        (1, 1)
    } else if m <= 32 && n / 16 < DENSE_CHAIN_TILES {
        (2, 1)
    } else {
        tiling
    }
}

/// Whether a product of `n` rows for `m` tokens (not one split into parts) takes the chained kernel.
const fn dense_chained(n: u32, m: u32) -> bool {
    m <= 16 && n / 16 < DENSE_CHAIN_TILES
}

impl DenseRank {
    /// **The rank `place` names, its attended rows of `attention` columns gathered into ranges of `gate`** (a step's
    /// gate buffer of `rows` rows) where it gathers them: the codes of every row, then their scales and their sums, an
    /// `f32` and an `i32` each 32 codes.
    ///
    /// # Errors
    /// Columns that are not whole 128-element steps (each rank's share of a row of codes, scales and sums is whole
    /// sixteen-byte units), or whole rows past the gate buffer.
    /// `fused` builds the program's norms behind the exchange's prelude over the partial its kernels name `partial`
    /// ([`Self::fused`]).
    fn of(
        card: &Arc<Card>,
        place: DenseRankPlace,
        (attention, gate, rows): (u32, &DeviceBuffer, usize),
        (partial, fused): (&str, FusedNorms<'_>),
    ) -> R<Self> {
        let gathered = match place.whole_attention {
            None => None,
            Some(whole) => {
                // the gather by columns is a pair's, each rank's share at `rank * attention` of the whole row
                if !attention.is_multiple_of(128) || whole != 2 * attention {
                    return Err(EngineError(format!(
                        "a rank attending {attention} of {whole} columns: a pair gathers two equal shares of whole \
                         128-element steps"
                    )));
                }
                let (codes, groups) = (rows * whole as usize, rows * (whole as usize / 32) * 4);
                if codes + 2 * groups > gate.len() {
                    return Err(EngineError(format!(
                        "the whole attended rows ({} bytes) are past the gate buffer ({})",
                        codes + 2 * groups,
                        gate.len()
                    )));
                }
                Some([
                    gate.alias(0, codes).map_err(fail)?,
                    gate.alias(codes, groups).map_err(fail)?,
                    gate.alias(codes + groups, groups).map_err(fail)?,
                ])
            }
        };
        let mut fused_modules = Vec::new();
        let fused_kernels = match place.exchange.fused_prelude(partial)? {
            Some(prelude) => fused(&prelude)?
                .into_iter()
                .map(|kernel| crate::engine::load_kernel(card, kernel, &mut fused_modules))
                .collect::<R<Vec<_>>>()?,
            None => Vec::new(),
        };
        Ok(Self {
            exchange: std::cell::RefCell::new(place.exchange),
            pass_started: false,
            #[cfg(test)]
            fail_before_launch: false,
            gathered,
            rank: place.rank,
            replicated_key_heads: place.replicated_key_heads,
            records: [
                card.alloc_pinned(crate::tp::STOP_RECORD_BYTES)
                    .map_err(fail)?,
                card.alloc_pinned(crate::tp::STOP_RECORD_BYTES)
                    .map_err(fail)?,
            ],
            fused: fused_kernels,
            _fused_modules: fused_modules,
            overlap: None,
        })
    }
}

impl DenseEngine {
    /// **Masks the model's suppressed tokens out of every row the head answers** (ABI 85), over the whole vocabulary
    /// (every rank of a dense tensor group computes the whole head).
    ///
    /// # Errors
    /// The mask kernel's load or its list's upload.
    pub(crate) fn set_suppressed(&mut self, ids: &[u32], vocabulary: u32) -> R<()> {
        self.suppressed =
            crate::suppressed::SuppressedMask::load(&self.card, ids, (0, vocabulary))?;
        Ok(())
    }
    /// Loads the llama model of `file` onto `card` with `limits`: [`Self::from_source`] over the file's shape and
    /// its tensors.
    ///
    /// # Errors
    /// Another architecture, or what [`Self::from_source`] refuses.
    pub fn from_gguf(
        card: &Arc<Card>,
        file: &mut GgufFile,
        limits: EngineLimits,
        layers_limit: Option<usize>,
    ) -> R<Self> {
        let shape = DenseShape::of(file)?;
        Self::from_source(card, &shape, &mut GgufSource(file), limits, layers_limit)
    }

    /// Loads the llama model of `shape` from `source` onto `card` with `limits`; `layers_limit` loads only the
    /// first layers (diagnostics). `source` answers the tensors by their GGUF names: `token_embd.weight` (Q4_K,
    /// `hidden` x `vocabulary`), per layer `blk.N.attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down.weight`
    /// (Q4_K or Q6_K, ggml rows) and `blk.N.attn_norm|ffn_norm.weight` (f32), then `output_norm.weight` (f32) and
    /// the untied head `output.weight` (Q4_K or Q6_K).
    ///
    /// # Errors
    /// A shape the engine does not run, missing tensors or tensors of another type or size, a card without the
    /// sm_86 K-quant products, or a driver refusal; one that ran out of memory is refused naming the declared
    /// figures.
    pub fn from_source(
        card: &Arc<Card>,
        shape: &DenseShape,
        source: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
    ) -> R<Self> {
        Self::from_source_kv(card, shape, source, limits, layers_limit, false)
    }

    /// [`Self::from_source`] with the pool allocated as an E4M3 cache when `kv_e4m3` ([`Self::set_kv_e4m3`] without the
    /// f16 pool the switch would have allocated first).
    ///
    /// # Errors
    /// As [`Self::from_source`], and a head width the E4M3 cache is not built for.
    pub fn from_source_kv(
        card: &Arc<Card>,
        shape: &DenseShape,
        source: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        kv_e4m3: bool,
    ) -> R<Self> {
        Self::from_source_kv_budget(card, shape, source, limits, layers_limit, kv_e4m3, false)
    }

    /// [`Self::from_source_kv`] with the pools under one byte budget when `one_budget` (ABI 50): each pool is reserved at its
    /// whole size and physical memory is mapped as table rows name blocks, so the workspace holds what its sequences hold
    /// and the card's ledger can share the rest with another model.
    ///
    /// # Errors
    /// As [`Self::from_source_kv`].
    pub fn from_source_kv_budget(
        card: &Arc<Card>,
        shape: &DenseShape,
        source: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        kv_e4m3: bool,
        one_budget: bool,
    ) -> R<Self> {
        Self::cut(
            card,
            shape,
            source,
            limits,
            layers_limit,
            (kv_e4m3, one_budget),
        )?
        .filled_from(source)
    }

    /// **The engine cut, for its weights to be placed as they arrive** ([`EngineCut`]): what [`Self::from_source_kv_budget`]
    /// builds before a weight is read, `source` asked only each matrix's kind and shape.
    ///
    /// # Errors
    /// As [`Self::from_source_kv_budget`], but for what the weights' bytes refuse.
    pub(crate) fn cut(
        card: &Arc<Card>,
        shape: &DenseShape,
        source: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        (kv_e4m3, one_budget): (bool, bool),
    ) -> R<EngineCut<Self>> {
        let shape = *shape;
        shape.check()?;
        if kv_e4m3 && !kv_e4m3_width_served(shape.head_dim) {
            return Err(EngineError(format!(
                "the E4M3 cache is built for heads that are a multiple of 64 up to 256, and every width the flash attention serves where it is the attention, not {}",
                shape.head_dim
            )));
        }
        let (engine, fill) = Self::build(
            card,
            shape,
            source,
            limits,
            layers_limit,
            (kv_e4m3, one_budget),
            None,
        )
        .map_err(|error| {
            if crate::engine::ran_out_of_memory(&error) {
                EngineError(dense_out_of_memory(
                    &shape,
                    &limits,
                    card.info().total_memory,
                ))
            } else {
                error
            }
        })?;
        Ok(EngineCut::of(engine, fill))
    }

    /// **One rank of a tensor group, cut** (`crate::tp`): [`Self::cut`] of the rank's `shape` (its query and key heads and
    /// its feed-forward width) over `source`, the rank's pieces, with an f16 pool cut whole for the seats; every layer
    /// meets the group's other ranks at `place`'s exchange. `layers_limit` as [`Self::cut`] (diagnostics).
    ///
    /// # Errors
    /// As [`Self::cut`], and attended rows a pair cannot gather (shares of unequal widths, columns that are not whole
    /// 128-element steps, or whole rows past the gate buffer that carries them).
    pub(crate) fn cut_rank(
        card: &Arc<Card>,
        shape: &DenseShape,
        source: &mut dyn WeightSource,
        (limits, layers_limit): (EngineLimits, Option<usize>),
        place: DenseRankPlace,
        kv_e4m3: bool,
    ) -> R<EngineCut<Self>> {
        let shape = *shape;
        shape.check()?;
        if kv_e4m3 && !kv_e4m3_width_served(shape.head_dim) {
            return Err(EngineError(format!(
                "the E4M3 key/value cache is not built for heads of {}",
                shape.head_dim
            )));
        }
        let (engine, fill) = Self::build(
            card,
            shape,
            source,
            limits,
            layers_limit,
            (kv_e4m3, false),
            Some(place),
        )
        .map_err(|error| {
            if crate::engine::ran_out_of_memory(&error) {
                EngineError(dense_out_of_memory(
                    &shape,
                    &limits,
                    card.info().total_memory,
                ))
            } else {
                error
            }
        })?;
        Ok(EngineCut::of(engine, fill))
    }

    /// **The engine cut**: every kernel, step buffer, pool and weight allocated, the weights not yet written; the
    /// [`WeightFill`] names each weight's destination, by its GGUF name, for its bytes as they arrive. `source` is asked
    /// only each matrix's kind and shape. `place` makes it a rank of a tensor group.
    #[allow(clippy::too_many_arguments)]
    fn build(
        card: &Arc<Card>,
        shape: DenseShape,
        source: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        (kv_e4m3, one_budget): (bool, bool),
        place: Option<DenseRankPlace>,
    ) -> R<(Self, WeightFill)> {
        // every weight and step buffer the build allocates is counted at what its allocation takes (the memory
        // contract's C6); the key and value pools are not: under one budget they are the pool account's, and a pool
        // cut whole for the seats goes onto the ledger with the hybrid engine's, in its own slice
        let weights_held = held::Held::open(card, held::HeldKind::Weights);
        let steps_held = held::Held::open(card, held::HeldKind::Steps);
        let t = target_of(card)?;
        if !matches!(t, Target::Sm86 | Target::Sm89 | Target::Sm121a) {
            return Err(EngineError(
                "the dense engine's K-quant products are written for sm_86 and sm_121a".into(),
            ));
        }
        if limits.seats == 0 || limits.max_rows == 0 || limits.max_blocks == 0 {
            return Err(EngineError(format!("limits {limits:?} hold no step")));
        }
        let mut keep = Vec::new();
        // heads of 512 have their split attention, but this engine's layers are not built for them yet
        if shape.head_dim == paged_flash::PAGED_FLASH_WIDE_HEAD
            || flash_decode_plan(t, shape.head_dim, shape.q_heads, shape.kv_heads, &limits)
                .is_none()
        {
            return Err(unserved_attention(
                shape.head_dim,
                shape.q_heads,
                shape.kv_heads,
            ));
        }
        let products = |q6: bool, split: bool, keep: &mut Vec<Arc<LoadedModule>>| -> R<Vec<_>> {
            // the Q4_K prompt tile of 128 rows by 64 tokens ([`GB10_Q4_PROMPT_TILING`]) on the GB10 and the RTX 3090 (-6 % a 256-token Bielik chunk there)
            let deep = (!q6 && matches!(t, Target::Sm86 | Target::Sm89 | Target::Sm121a))
                .then_some(GB10_Q4_PROMPT_TILING);
            DENSE_TILINGS
                .iter()
                .copied()
                .chain(deep)
                .map(|(rt, g)| {
                    let kernel = match (q6, split) {
                        (false, false) => kquant_gemm::q4k_gemm(t, rt, g),
                        (true, false) => kquant_gemm::q6k_gemm(t, rt, g),
                        (false, true) => kquant_gemm::q4k_gemm_split(t, rt, g),
                        (true, true) => kquant_gemm::q6k_gemm_split(t, rt, g),
                    };
                    Ok(((rt, g), load_kernel(card, e(kernel)?, keep)?))
                })
                .collect()
        };
        let q4 = products(false, false, &mut keep)?;
        let q6 = products(true, false, &mut keep)?;
        let q4_split = products(false, true, &mut keep)?;
        let q6_split = products(true, true, &mut keep)?;
        // a pair's rank runs its own columns of the whole output projection for its decode rows
        let windows = |q6: bool, keep: &mut Vec<Arc<LoadedModule>>| -> R<Vec<_>> {
            if place
                .as_ref()
                .is_none_or(|place| place.whole_attention.is_none())
            {
                return Ok(Vec::new());
            }
            DENSE_TILINGS
                .iter()
                .map(|&(rt, g)| {
                    let kernel = kquant_gemm::kquant_gemm_window(t, q6, rt, g);
                    Ok(((rt, g), load_kernel(card, e(kernel)?, keep)?))
                })
                .collect()
        };
        let q4_window = windows(false, &mut keep)?;
        let q6_window = windows(true, &mut keep)?;
        let kernels = DenseKernels {
            rms_quant: load_kernel(card, e(rms_norm::rms_quantize_f32(t, false))?, &mut keep)?,
            add_rms_quant: load_kernel(card, e(rms_norm::rms_quantize_f32(t, true))?, &mut keep)?,
            quant: load_kernel(
                card,
                e(kquant_gemm::kquant_quantize_activations(t))?,
                &mut keep,
            )?,
            q4,
            q6,
            q4_split,
            q6_split,
            q4_window,
            q6_window,
            q4_chain: load_kernel(
                card,
                e(kquant_gemm::q4k_gemm_chain(t, DENSE_CHAIN_WARPS))?,
                &mut keep,
            )?,
            q6_chain: load_kernel(
                card,
                e(kquant_gemm::q6k_gemm_chain(t, DENSE_CHAIN_WARPS))?,
                &mut keep,
            )?,
            gather: load_kernel(card, e(kquant_gemm::q4k_embedding_gather(t))?, &mut keep)?,
            gather_last: load_kernel(card, e(elementwise::gather_last_rows_f32(t))?, &mut keep)?,
            chain_ids: load_kernel(card, e(elementwise::chain_ids_u32(t))?, &mut keep)?,
            greedy_pick: load_kernel(card, e(greedy_pick::greedy_pick_f32(t))?, &mut keep)?,
            silu_quant: load_kernel(
                card,
                e(kquant_gemm::kquant_silu_quantize_activations(t))?,
                &mut keep,
            )?,
            add: load_kernel(card, e(elementwise::residual_add_f32(t))?, &mut keep)?,
            rotary: load_kernel(card, e(rotary::rotary_interleaved_f32(t))?, &mut keep)?,
            append: load_kernel(card, e(attention::kv_append_f16(t))?, &mut keep)?,
            flash_decode: {
                flash_decode_plan(t, shape.head_dim, shape.q_heads, shape.kv_heads, &limits)
                    .map(|plan| {
                        Ok::<_, EngineError>(FlashDecode {
                            decode: load_kernel(
                                card,
                                e(paged_flash_decode::paged_flash_decode_split_f16(
                                    t,
                                    shape.head_dim,
                                    plan.accumulate,
                                ))?,
                                &mut keep,
                            )?,
                            combine: load_kernel(
                                card,
                                e(paged_flash_split::paged_flash_combine_f32(
                                    t,
                                    shape.head_dim,
                                    plan.accumulate,
                                ))?,
                                &mut keep,
                            )?,
                            combine_gated: None,
                            combine_quantized: shape
                                .head_dim
                                .is_multiple_of(32)
                                .then(|| {
                                    load_kernel(
                                        card,
                                        e(paged_flash_split::paged_flash_combine_quantize_f32(
                                            t,
                                            shape.head_dim,
                                            plan.accumulate,
                                        ))?,
                                        &mut keep,
                                    )
                                })
                                .transpose()?,
                            prompt_tiles: Some(load_kernel(
                                card,
                                e(paged_flash_split::paged_flash_prompt_split_f16(
                                    t,
                                    shape.head_dim,
                                    plan.accumulate,
                                ))?,
                                &mut keep,
                            )?),
                            prompt_tiles_powers_in_halves: None,
                            stacked: None,
                            multiprocessors: card.info().multiprocessors,
                            plan,
                        })
                    })
                    .transpose()?
            },
            prompt_flash: if paged_flash::paged_flash_supports(shape.head_dim) {
                Some(load_kernel(
                    card,
                    e(paged_flash::paged_flash_prompt_f16(t, shape.head_dim))?,
                    &mut keep,
                )?)
            } else {
                None
            },
            _modules: keep,
        };
        kquant_gemm::gather_launch_config(1, shape.hidden)
            .map_err(|r| EngineError(format!("the embedding gather: {r:?}")))?;
        let mut fill = WeightFill::default();
        let (q6, table_k, table_n) = kquant_plan(source, "token_embd.weight")?;
        if q6 || table_k != shape.hidden || table_n != shape.vocabulary {
            return Err(EngineError(format!(
                "the embedding is {table_n} rows of {table_k} ({}); the gather reads Q4_K rows of the hidden width, one \
                 a token",
                if q6 { "Q6_K" } else { "Q4_K" }
            )));
        }
        let table_bytes = kquant_bytes(false, table_k, table_n);
        let embedding = held::weight_of(card, table_bytes)?;
        fill.name(
            "token_embd.weight",
            &embedding,
            (0, table_bytes),
            (WeightForm::Copy, Pull::KQuantRows),
        )?;
        let head = kmatrix(card, source, &mut fill, "output.weight")?;
        if head.k != shape.hidden || head.n != shape.vocabulary {
            return Err(EngineError(format!(
                "the head is {} x {}, not the hidden width by the vocabulary",
                head.k, head.n
            )));
        }
        let output_norm = norm(card, &mut fill, "output_norm.weight", shape.hidden)?;
        let pool_block_bytes = if kv_e4m3 {
            kv_e4m3::block_bytes(shape.kv_heads, CUDA_POOL_BLOCK_POSITIONS, shape.head_dim) as usize
        } else {
            (shape.kv_heads * CUDA_POOL_BLOCK_POSITIONS * shape.head_dim) as usize * 2
        };
        let pool_bytes = limits.pool_blocks * pool_block_bytes;
        let kv_kernels = if kv_e4m3 {
            Some(KvE4m3Kernels::load(
                card,
                (shape.q_heads, shape.kv_heads, shape.head_dim),
                &limits,
            )?)
        } else {
            None
        };
        let attention_width = shape.q_heads * shape.head_dim;
        let kv_width = shape.kv_heads * shape.head_dim;
        // the output projection's contraction: the whole attention where a pair gathers the attended rows
        let output_width = place
            .as_ref()
            .and_then(|place| place.whole_attention)
            .unwrap_or(attention_width);
        let mut layers = Vec::new();
        let mut pool_maps: Vec<crate::driver::GrowableBuffer> = Vec::new();
        for layer in 0..shape.layers.min(layers_limit.unwrap_or(usize::MAX)) {
            let n = |s: &str| format!("blk.{layer}.{s}");
            let mut host = |s: &str, k: u32, rows: u32| -> R<PlannedPart> {
                let (q6, mk, mn) = kquant_plan(source, &n(s))?;
                if mk != k || mn != rows {
                    return Err(EngineError(format!(
                        "{} is {mk} x {mn}, not {k} x {rows}",
                        n(s)
                    )));
                }
                kquant_gemm::product_launch_config(k, rows, 1, 2, 1)
                    .map_err(|r| EngineError(format!("{} ({k} x {rows}): {r:?}", n(s))))?;
                Ok((n(s), q6, mk, mn))
            };
            let (hidden, ffn) = (shape.hidden, shape.feed_forward);
            let qkv = joined(
                card,
                &mut fill,
                vec![
                    host("attn_q.weight", hidden, attention_width)?,
                    host("attn_k.weight", hidden, kv_width)?,
                    host("attn_v.weight", hidden, kv_width)?,
                ],
            )?;
            let gate_up = joined(
                card,
                &mut fill,
                vec![
                    host("ffn_gate.weight", hidden, ffn)?,
                    host("ffn_up.weight", hidden, ffn)?,
                ],
            )?;
            let mut matrix = |s: &str, k: u32, rows: u32| -> R<KMatrix> {
                let (name, q6, k, n) = host(s, k, rows)?;
                let bytes = kquant_bytes(q6, k, n);
                let data = held::weight_of(card, bytes)?;
                fill.name(
                    &name,
                    &data,
                    (0, bytes),
                    (tiles_of(q6, k), Pull::KQuantRows),
                )?;
                Ok(KMatrix { data, q6, k, n })
            };
            let out = matrix("attn_output.weight", output_width, hidden)?;
            let down = matrix("ffn_down.weight", ffn, hidden)?;
            layers.push(DenseLayer {
                attn_norm: norm(card, &mut fill, &n("attn_norm.weight"), hidden)?,
                ffn_norm: norm(card, &mut fill, &n("ffn_norm.weight"), hidden)?,
                qkv,
                out,
                gate_up,
                down,
                row: layers.len(),
                cache_scales: crate::engine::layer_cache_scales(source, layer)?,
            });
        }
        let (pools, pool_arena) = dense_pools(
            card,
            layers.len(),
            (pool_bytes, pool_block_bytes),
            one_budget,
            &mut pool_maps,
        )?;
        let max_positions = limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize;
        let (cos, sin) =
            rotary::rotary_table(shape.rope_base, shape.head_dim as usize, max_positions);
        let words = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let rows = limits.max_rows;
        let fbuf = |n: u32| held::step_zeros(card, n as usize * 4 * rows);
        let widest = dense_widest_k(&shape) as usize;
        let forward = LlamaBuffers {
            x: fbuf(shape.hidden)?,
            h_last: fbuf(shape.hidden)?,
            q: fbuf(attention_width)?,
            kproj: fbuf(kv_width)?,
            vproj: fbuf(kv_width)?,
            attn_out: fbuf(attention_width)?,
            flash_work: held::step_zeros(
                card,
                flash_decode_allocation(
                    target_of(card)?,
                    shape.head_dim,
                    shape.q_heads,
                    shape.kv_heads,
                    &limits,
                )
                .max(16) as usize,
            )?,
            proj: fbuf(shape.hidden)?,
            gate_b: fbuf(shape.feed_forward)?,
            up_b: fbuf(shape.feed_forward)?,
            xq: held::step_zeros(card, widest * rows)?,
            xd: held::step_zeros(card, widest / 32 * 4 * rows)?,
            xa: held::step_zeros(card, widest / 32 * 4 * rows)?,
        };
        let group = place
            .map(|place| {
                DenseRank::of(
                    card,
                    place,
                    (attention_width, &forward.gate_b, rows),
                    ("add", &|prelude| {
                        Ok(vec![e(rms_norm::add_rms_quantize_after_f32(t, prelude))?])
                    }),
                )
            })
            .transpose()?;
        let mut tails = held::StepTails::new(limits.max_rows, limits.max_rows);
        let buffers = DenseBuffers::new(
            card,
            &limits,
            shape.vocabulary,
            limits.max_blocks,
            &mut tails,
        )?;
        let (cos, sin) = (
            held::step_upload(card, &words(&cos))?,
            held::step_upload(card, &words(&sin))?,
        );
        let program = DenseProgram::Llama(Box::new(LlamaPart {
            shape,
            kernels,
            layers,
            embedding,
            head,
            output_norm,
            cos,
            sin,
            buffers: forward,
            min_blocks: dense_min_blocks(card.info().compute_capability),
        }));
        let mut engine = Self::assemble(
            card,
            limits,
            program,
            (pools, pool_maps),
            (buffers, kv_kernels, tails),
            (weights_held, steps_held),
        )?;
        engine.group = group;
        engine.pool_arena = pool_arena;
        Ok((engine, fill))
    }

    /// **The engine around `program`**: its pools (`pools`, and their maps under one budget), its step buffers and the E4M3
    /// cache's kernels, the build's counts of what it holds closed (`held`), and the stream, the staging and the picks every
    /// program's step reads.
    fn assemble(
        card: &Arc<Card>,
        limits: EngineLimits,
        program: DenseProgram,
        (pools, pool_maps): (Vec<[DeviceBuffer; 2]>, Vec<crate::driver::GrowableBuffer>),
        (buffers, kv_kernels, tails): (DenseBuffers, Option<KvE4m3Kernels>, held::StepTails),
        (weights_held, steps_held): (held::Held, held::Held),
    ) -> R<Self> {
        let rows = limits.max_rows;
        let vocabulary = program.vocabulary() as usize;
        let (weights_held, small_weights) = weights_held.close();
        let (steps_held, small_steps) = steps_held.close();
        let class_accounts = held::class_accounts(card, weights_held, steps_held);
        let lanes = program.lanes();
        Ok(Self {
            suppressed: None,
            transfer: crate::engine::transfer::TransferJobs::new(card, true)
                .map_err(|e| EngineError(format!("the card's transfer side: {e}")))?,
            kv: KvStreamSide::default(),
            ledger: None,
            card: card.clone(),
            limits,
            program,
            pools,
            pool_arena: None,
            lanes,
            tables: vec![0; 4 * limits.seats * lanes * limits.max_blocks],
            origins: vec![0; limits.seats * lanes],
            table_entries: vec![0; limits.seats * lanes],
            half_prompt: false,
            pass_firsts: Vec::new(),
            pass_groups: Vec::new(),
            mixed_heads: Vec::new(),
            kv_e4m3: kv_kernels,
            last_per_seat: 1,
            read: RowsRead::Last,
            logits_kept: limits.logit_rows(),
            buffers,
            tails,
            stream: card
                .create_stream(crate::driver::StreamKind::blocking())
                .map_err(fail)?,
            row_staging: std::sync::Mutex::new(
                crate::row_staging::RowStaging::new(
                    card,
                    crate::row_staging::region_bytes(limits.max_rows, limits.max_blocks, lanes),
                )
                .map_err(fail)?,
            ),
            pick_slot: 0,
            chain: None,
            draw: None,
            chained_pass: false,
            pick_staging: [
                card.alloc_pinned(16 * rows).map_err(fail)?,
                card.alloc_pinned(16 * rows).map_err(fail)?,
            ],
            graph_set: dense_graph_set(),
            decode_grid: std::cell::Cell::new(0),
            launched_grid: std::cell::Cell::new(0),
            // at the build, so no request pays its page-locking and the working set's host part prices it held
            logits_pinned: Some(
                card.alloc_pinned(limits.logit_rows() * vocabulary * 4)
                    .map_err(fail)?,
            ),
            pool_maps,
            mapped_blocks: 0,
            weights_held,
            steps_held,
            _small_weights: small_weights,
            _small_steps: small_steps,
            _class_accounts: class_accounts,
            group: None,
            prompt_cut: layered::PromptCut::default(),
        })
    }

    /// **The bytes the engine's weights and its step buffers hold on the card**, as the build counted them
    /// (`engine::held`): what its `Weights` and `Fixed` accounts of the card's ledger hold. The key and value pools are
    /// not in either.
    #[must_use]
    pub const fn held_on_card_bytes(&self) -> (u64, u64) {
        (self.weights_held, self.steps_held)
    }

    /// The model's shape.
    #[must_use]
    pub fn shape(&self) -> &DenseShape {
        self.program.shape()
    }

    /// **Whether the engine runs Gemma 4's program** ([`DenseProgram::Gemma4`]): the roads it does not take are refused by
    /// name.
    #[must_use]
    pub const fn runs_gemma4(&self) -> bool {
        matches!(self.program, DenseProgram::Gemma4(_))
    }

    /// **Whether the engine runs Muse Glimmer's program** ([`DenseProgram::MuseGlimmer`]).
    #[must_use]
    pub const fn runs_muse_glimmer(&self) -> bool {
        matches!(self.program, DenseProgram::MuseGlimmer(_))
    }

    /// **Whether the engine runs a layered program** (Gemma 4's or Muse Glimmer's: a pool laid out by lanes, weights
    /// held as the program's cut placed them).
    #[must_use]
    pub const fn runs_layered(&self) -> bool {
        matches!(
            self.program,
            DenseProgram::Gemma4(_) | DenseProgram::MuseGlimmer(_)
        )
    }

    /// Writes table region `region`'s block-table row (pool block ids of its positions, in order; a region is
    /// `seat * lanes + lane`, a seat's own with one lane); entries past `row` keep their old value, which the kernels
    /// never read.
    ///
    /// # Errors
    /// A region past the seats' lanes or a row longer than the limits.
    pub fn set_table_row(&mut self, region: usize, row: &[u32]) -> R<()> {
        self.check_region(region, row.len())?;
        // past the pool, only an id of the store that is the key/value disk tier (one depth): its blocks are read through
        // the streaming's bounce sets, never mapped
        let tier = self
            .transfer
            .deep_geometry()
            .filter(|_| self.store_is_the_tier());
        let on_the_tier = |block: u32| {
            tier.as_ref()
                .is_some_and(|tier| tier.slot_of(block).is_some())
        };
        if let Some(block) = row
            .iter()
            .find(|&&b| b as usize >= self.limits.pool_blocks && !on_the_tier(b))
        {
            return Err(EngineError(format!(
                "pool block {block} is outside the {} blocks of the pool",
                self.limits.pool_blocks
            )));
        }
        self.map_pool_for(row)?;
        self.write_table_row(region, row)
    }

    /// The refusal of a table row of `entries` entries for region `region` past the seats' lanes or the limits.
    fn check_region(&self, region: usize, entries: usize) -> R<()> {
        if region >= self.limits.seats * self.lanes || entries > self.limits.max_blocks {
            return Err(EngineError(format!(
                "table row of region {region} with {entries} entries is outside the limits"
            )));
        }
        Ok(())
    }

    /// **Writes table region `region`'s row** (`seat * lanes + lane`) with no map of its own (the shared pool manager
    /// maps the extents a row names itself), held to the table's limits.
    ///
    /// # Errors
    /// A region past the seats' lanes or a row outside the limits.
    pub(crate) fn write_table_row(&mut self, region: usize, row: &[u32]) -> R<()> {
        self.check_region(region, row.len())?;
        let at = 4 * region * self.limits.max_blocks;
        // a kept pass's seat whose row now names other blocks gives its cut up (ABI 80): what its first segments wrote
        // lies in the blocks it named
        if self.cut_holds_seat(region / self.lanes.max(1))
            && (self.table_entries[region] != row.len()
                || self.tables[at..at + 4 * row.len()]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(row)
                    .any(|(cell, block)| u32::from_le_bytes(*cell) != *block))
        {
            self.give_up_cut();
        }
        self.table_entries[region] = row.len();
        for (cell, block) in self.tables[at..at + 4 * row.len()]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(row)
        {
            *cell = block.to_le_bytes();
        }
        Ok(())
    }

    /// **Writes the entry table region `region`'s row begins at** (`seat * lanes + lane`; ADR-0069 amendment of
    /// 2026-12-05): a row of the region reads entry `(p >> 4) - origin` for position `p`, so a ring that dropped its head
    /// keeps its live blocks at the row's start.
    ///
    /// # Errors
    /// A region past the seats' lanes.
    pub fn write_lane_origin(&mut self, region: usize, origin: u32) -> R<()> {
        self.check_region(region, 0)?;
        if self.origins[region] != origin && self.cut_holds_seat(region / self.lanes.max(1)) {
            self.give_up_cut();
        }
        self.origins[region] = origin;
        Ok(())
    }

    /// **The lanes the pool is laid out by** (Gemma 4's, `KvRows::lanes`): what the seat pool cuts a seat's
    /// regions by; `None` for a program of one lane.
    #[must_use]
    pub fn kv_lanes(&self) -> Option<&tenta_pool_runtime::KvLanes> {
        self.program.kv_lanes()
    }

    /// **The positions a block of the engine's table holds**: sixteen, or `16 · s` on a rank of a Gemma 4 group cut in
    /// sequence slices (ADR-0049 amendment of 2026-12-12), whose pool block holds the rank's sixteen rows of it.
    #[must_use]
    pub fn table_block_positions(&self) -> usize {
        self.program.layered().map_or(
            crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
            LayeredProgram::table_block_positions,
        )
    }

    /// **The slices of the widest kind's cut** one except on a sliced layered rank.
    #[must_use]
    pub fn widest_slices(&self) -> usize {
        self.program
            .layered()
            .map_or(1, LayeredProgram::widest_slices)
    }

    /// **The bytes one block takes in one pool** (a layer's keys or its values): the kernels' own block
    /// ([`Self::pool_block_bytes`]). It was the reservation over the block count, which a growable reservation rounded to
    /// its granule makes larger than the block wherever the block is no divisor of the granule (an E4M3 block of 17,408
    /// bytes): every map, trim and compaction then landed past the block it named.
    fn block_bytes_a_pool(&self) -> usize {
        usize::try_from(self.pool_block_bytes()).unwrap_or(usize::MAX)
    }

    /// **Maps the pool blocks `row` names** (the one-budget mode; nothing in any other): every pool gets the blocks from the
    /// mapped frontier up to the row's highest block, zeroed, or none of them. A map the card or the device's budget cannot
    /// supply is refused as the pool being dry ([`crate::engine::POOL_FULL`]), with every pool as it was.
    fn map_pool_for(&mut self, row: &[u32]) -> R<()> {
        if self.pool_maps.is_empty() {
            return Ok(());
        }
        // a streamed engine's store ids name no block of the card
        let card = self.card_blocks();
        let Some(top) = row
            .iter()
            .filter(|block| (**block as usize) < card)
            .max()
            .map(|block| *block as usize + 1)
        else {
            return Ok(());
        };
        let block = self.block_bytes_a_pool();
        crate::engine::map_pools_through(
            &self.card,
            &mut self.pool_maps,
            &mut self.mapped_blocks,
            top,
            block,
        )
    }

    /// **This engine as the shared pool manager's device** (ADR-0069, `engine::pool_device`), `in_flight` what holds
    /// blocks now: its growable pools in extents, every attention layer's keys then its values, no scratch block, and the
    /// host store's slots past the card's blocks where it streams.
    pub(crate) fn pool_device(
        &mut self,
        in_flight: tenta_pool_runtime::InFlight,
    ) -> crate::engine::pool_device::NvidiaPoolDevice<'_, Self> {
        crate::engine::pool_device::NvidiaPoolDevice::over(self, in_flight)
    }

    /// The pool blocks mapped now (the one-budget mode's frontier; zero in every other).
    #[must_use]
    pub const fn pool_mapped_blocks(&self) -> usize {
        self.mapped_blocks
    }

    /// The bytes of one allocation granule of the pools' maps (zero outside the one-budget mode).
    #[must_use]
    pub fn growable_granule_bytes(&self) -> u64 {
        self.pool_maps
            .first()
            .map_or(0, |pool| pool.granule() as u64)
    }

    /// **Charges every map of the pools to `account`** (the card's ledger, the memory plan's A12): the bytes mapped now are
    /// registered and every later map is a grant of the device's one byte budget.
    ///
    /// # Errors
    /// The budget has no room for the bytes the pools hold mapped already.
    pub fn attach_ledger(&mut self, account: &Arc<tenta_cache::device_ledger::Account>) -> R<()> {
        for pool in &mut self.pool_maps {
            pool.attach_account(Arc::clone(account)).map_err(fail)?;
        }
        self.tails.attach_account(account)?;
        if let Some(windows) = self.kv.staged_windows_mut() {
            windows.charge_later_maps(account);
        }
        // Gemma 4's drafter's context pool becomes records of `P` (attached before the ledger, it was mapped whole)
        let card = self.card.clone();
        if let Some(drafter) = self.layered_drafter_mut() {
            drafter.draw_contexts_on(&card, Some(account))?;
        }
        self.ledger = Some(Arc::clone(account));
        Ok(())
    }

    /// **The rows one pass may carry now** (the pass scratch's mapped rows, [`held::StepTails`]): the widest pass where the
    /// build named no floor.
    #[must_use]
    pub const fn pass_rows(&self) -> usize {
        self.tails.mapped_rows()
    }

    /// **The bytes the pass scratch takes past the floor for each of `words`** (the record's bytes a word, in whole
    /// granules), with the floor's rows; `None` where no buffer grows.
    #[must_use]
    pub fn pass_scratch_words(
        &self,
        words: &[usize],
    ) -> Option<tenta_pool_runtime::PassScratchWords> {
        if self.tails.is_empty() {
            return None;
        }
        Some(tenta_pool_runtime::PassScratchWords::new(
            self.tails.floor_rows(),
            words.iter().map(|&word| (word, self.tails.bytes_at(word))),
        ))
    }

    /// **The pass scratch's bytes mapped past the floor now**, a record of `P` beside the blocks.
    #[must_use]
    pub fn pass_scratch_mapped(&self) -> u64 {
        self.tails.mapped_past_the_floor()
    }

    /// **Maps the pass scratch for passes of `rows` rows**, all or nothing: `false` with nothing mapped where `P` or the
    /// card cannot back it now.
    ///
    /// # Errors
    /// A driver refusal that is not for room.
    pub fn map_pass_scratch(&mut self, rows: usize) -> R<bool> {
        self.tails.map_to(rows)
    }

    /// **Zeroes the pass scratch's rows past the floor** (a spare taken again).
    ///
    /// # Errors
    /// A driver refusal.
    pub fn zero_pass_scratch(&self) -> R<()> {
        self.prompt_cut.scratch_moved();
        self.tails.zero_past_the_floor()
    }

    /// **Fills every key/value pool, and the step buffers of a program that names them (Muse Glimmer's), with `byte`**
    /// (a card test's poison, `tests/support/seat_history.rs`): a pass that reads only what its own rows wrote answers
    /// the same bits after it. The tables, lane origins and the engine's row buffers are kept.
    ///
    /// # Errors
    /// A driver refusal.
    #[doc(hidden)]
    pub fn poison_unwritten(&self, byte: u8) -> R<()> {
        self.card.synchronize().map_err(fail)?;
        for pool in self.pools.iter().flatten() {
            pool.fill(byte).map_err(fail)?;
        }
        if let DenseProgram::MuseGlimmer(muse) = &self.program {
            muse.poison_buffers(byte)?;
        }
        Ok(())
    }

    /// **Unmaps the pass scratch back to the floor** (after the card's work), its bytes back to `P`; answers them.
    ///
    /// # Errors
    /// A driver refusal of the unmap's wait.
    pub fn unmap_pass_scratch(&mut self) -> R<u64> {
        self.prompt_cut.scratch_moved();
        self.tails.unmap_to_the_floor()
    }

    /// **The staging windows' bytes for a prompt reaching `reach` positions**, cut by `cut` (`staged_reads`): zero where
    /// the engine reads no store in place.
    #[must_use]
    pub(crate) fn staging_windows_bytes(
        &self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> u64 {
        self.kv
            .staged_windows()
            .map_or(0, |windows| windows.bytes(reach, cut))
    }

    /// **Whether the staging windows mapped now stage a prompt reaching `reach` positions**, at most as finely cut as
    /// `cut`.
    #[must_use]
    pub(crate) fn staging_windows_hold(
        &self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> bool {
        self.kv
            .staged_windows()
            .is_some_and(|windows| windows.holds(reach, cut))
    }

    /// The staging windows' bytes mapped now, a record of `P` beside the blocks.
    #[must_use]
    pub fn staging_windows_mapped(&self) -> u64 {
        self.kv
            .staged_windows()
            .map_or(0, |windows| windows.mapped_bytes())
    }

    /// **Maps the staging windows** for a seat promised past the card whose prompt reaches `reach` positions, cut by
    /// `cut`: `false` with nothing mapped where `P` or the card cannot back them now, or the engine has none
    /// (its passes then read the store in place).
    ///
    /// # Errors
    /// A driver refusal that is not for room.
    pub(crate) fn map_staging_windows(
        &mut self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> R<bool> {
        match self.kv.staged_windows_mut() {
            Some(windows) => windows.map(reach, cut),
            None => Ok(false),
        }
    }

    /// **Unmaps the staging windows** after the card's work, answering the bytes given back to `P`.
    ///
    /// # Errors
    /// A driver refusal of the unmap's wait.
    pub fn unmap_staging_windows(&mut self) -> R<u64> {
        match self.kv.staged_windows_mut() {
            Some(windows) => windows.unmap(),
            None => Ok(0),
        }
    }

    /// **The attention this engine's streamed history is read by** ([`StreamAttention`]).
    pub(crate) fn stream_attention(&self) -> StreamAttention<'_> {
        dense_attention(&self.card, &self.program, &self.limits)
    }

    /// The streamed key/value history ([`KvStreamSide`]).
    pub(crate) const fn kv_stream(&self) -> &KvStreamSide {
        &self.kv
    }

    /// **Makes the streaming rings for `streamed_blocks` blocks of the store** (see [`KvStreamSide::make_rings`]),
    /// charged to the engine's account.
    ///
    /// # Errors
    /// A driver refusal or the budget's shortfall: no ring is left made.
    pub(crate) fn make_streaming_rings(
        &mut self,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> R<()> {
        self.program
            .refuse_for_layered("streamed key/value history")?;
        let attention = dense_attention(&self.card, &self.program, &self.limits);
        self.kv.make_rings(
            (attention, &self.stream, self.ledger.as_ref()),
            streamed_blocks,
            part_rows,
            longest,
        )
    }

    /// **Gives the streaming rings back** once nothing in flight reads them (see [`KvStreamSide::drop_rings`]).
    ///
    /// # Errors
    /// A driver refusal while waiting.
    pub(crate) fn drop_streaming_rings(&mut self) -> R<()> {
        self.kv.drop_rings(&self.stream, self.ledger.as_ref())
    }

    /// **Streams the blocks past this engine's pool** (see [`KvStreamSide::enable`]): the pool the engine was cut for
    /// stays the resident part, the block ids from its end up to `total_blocks` live in registered host memory, staged
    /// through two rings of `ring_slots` blocks, with the records of `part_rows` rows of a seat past the ring. **Gemma 4's
    /// program reads its store in place** (every slot pair's blocks in one chunk mapped into the card's address space, its
    /// attention reading a store id over the store's base, [`KvStreamSide::read_in_place`]): no ring, so `ring_slots` and
    /// `part_rows` are not read. **Call before the first step**: a decode graph recorded before it reads no store.
    ///
    /// # Errors
    /// As [`KvStreamSide::enable`]; a decode graph recorded already.
    pub(crate) fn enable_streaming(
        &mut self,
        total_blocks: usize,
        ring_slots: u32,
        part_rows: u32,
        rings_now: bool,
    ) -> R<()> {
        let in_place = self.runs_layered();
        if in_place && self.graph_set.recorded() > 0 {
            return Err(EngineError(
                "a store read in place is made before the first decode graph is recorded".into(),
            ));
        }
        let arena_block_bytes = usize::try_from(self.pool_block_bytes()).map_err(fail)?;
        self.kv.enable(
            dense_attention(&self.card, &self.program, &self.limits),
            in_place || self.one_row_attention().is_some(),
            (total_blocks, self.pools.len()),
            (arena_block_bytes, (0, 0)),
            if in_place {
                (0, 0)
            } else {
                (ring_slots, part_rows)
            },
            (rings_now, in_place),
        )?;
        // the block ids run on past the pool into the host store
        self.limits.pool_blocks = total_blocks;
        // **a store read in place is read staged by a lone prompt's pass** (`staged_reads`): windows of one split of the
        // window's longest row each, of the full layers' key heads, mapped while a seat is promised past the card
        if in_place
            && let Some(gemma) = self.program.layered()
            && let Some((_, _, kv_heads, head)) = gemma.full_lane()
        {
            let longest = u32::try_from(self.limits.max_blocks)
                .unwrap_or(u32::MAX)
                .saturating_mul(CUDA_POOL_BLOCK_POSITIONS);
            let split = paged_flash_decode::paged_flash_decode_effective_split(
                target_of(&self.card)?,
                kv_heads,
                longest,
            );
            let slot_bytes = crate::engine::staged_reads::staging_slot_bytes(
                kv_heads,
                head,
                gemma.element_bytes(),
            );
            // every query head's split records of a pass's rows (the floor's, the word of a seat past the card) at the
            // window's most splits, the most the windows map; a seat's map takes its reach's
            let target = target_of(&self.card)?;
            let rows = if self.tails.is_empty() {
                self.limits.max_rows
            } else {
                self.tails.floor_rows()
            };
            let (records_bytes, record_bytes) = crate::engine::flash_decode_plan(
                target,
                head,
                gemma.query_heads(),
                kv_heads,
                &self.limits,
            )
            .map_or((0, 0), |plan| {
                let floats = |rows, heads, splits| {
                    4 * crate::emitter::kernels::paged_flash_split::split_workspace_floats(
                        rows,
                        heads,
                        head,
                        splits,
                        plan.accumulate,
                    )
                };
                (
                    floats(rows, gemma.query_heads(), plan.splits),
                    floats(1, 1, 1),
                )
            });
            let shape = crate::engine::staged_reads::StagingShape {
                target,
                kv_heads,
                q_heads: gemma.query_heads(),
                record_bytes,
                rows,
            };
            self.kv.open_staged_windows(
                &self.card,
                (
                    split / CUDA_POOL_BLOCK_POSITIONS,
                    slot_bytes,
                    0,
                    self.limits.max_blocks,
                ),
                (
                    records_bytes,
                    crate::engine::staged_reads::StagedParts::Splits(shape),
                ),
                self.ledger.as_ref(),
            )?;
        }
        Ok(())
    }

    /// **Whether this engine streams a host store** (role 19; `engine::tier_store::streams_a_host_store_of`).
    pub(crate) fn streams_a_host_store(&self) -> bool {
        crate::engine::tier_store::streams_a_host_store_of(self)
    }

    /// **The store is the tier** (one depth, `engine::tier_store::store_is_the_tier_of`): the engine opened its pool's
    /// store as the key/value disk tier.
    pub(crate) fn store_is_the_tier(&self) -> bool {
        crate::engine::tier_store::store_is_the_tier_of(self)
    }

    /// The host bytes the tier's bounce and spill sets pin (`engine::tier_store::bounce_bytes_of`).
    pub(crate) fn bounce_bytes(&self) -> u64 {
        crate::engine::tier_store::bounce_bytes_of(self)
    }

    /// **What a seal opens the store as the tier with** (`engine::tier_store::one_depth_of`), `None` off a one-memory card
    /// or beside a host store.
    ///
    /// # Errors
    /// The card's split rule refused.
    pub(crate) fn one_depth(&self) -> R<Option<crate::engine::tier_store::OneDepth>> {
        crate::engine::tier_store::one_depth_of(self)
    }

    /// **Opens `table`'s store as the key/value disk tier** (one depth, `engine::tier_store::open_store_as_the_tier_of`,
    /// the hybrid engine's body): the tier's slots are blocks of this pool's own encoding (f16 or E4M3 with its scales).
    ///
    /// # Errors
    /// As `engine::tier_store::open_store_as_the_tier_of`.
    pub(crate) fn open_store_as_the_tier(
        &mut self,
        table: &tenta_cache::BlockTable,
        ask: &tenta_pool_runtime::deep_queue::DiskStoreAsk,
        ring_most: u32,
    ) -> R<()> {
        self.program.refuse_for_layered("key/value disk tier")?;
        crate::engine::tier_store::open_store_as_the_tier_of(self, table, ask, ring_most)
    }

    /// Drops the one-row decode attention (a card test's hook: a streamed pass is then refused by name).
    #[cfg(test)]
    pub(crate) fn drop_one_row_attention(&mut self) {
        self.program.drop_flash_decode();
        if let Some(cache) = self.kv_e4m3.as_mut() {
            cache.flash_decode = None;
        }
    }

    /// The engine's limits: its seats, blocks a seat, rows a step and pool blocks (past the card's where it streams).
    pub(crate) const fn limits(&self) -> &EngineLimits {
        &self.limits
    }

    /// **The blocks of the card's pool**: every block id below it lies on the card, every id at or past it (a streamed
    /// engine's) is a slot of the host store.
    fn card_blocks(&self) -> usize {
        self.kv.card_blocks(self.limits.pool_blocks)
    }

    /// The one-row decode attention over the engine's pool: the E4M3 cache's or the f16 pool's.
    fn one_row_attention(&self) -> Option<&FlashDecode> {
        match &self.kv_e4m3 {
            Some(cache) => cache.flash_decode.as_ref(),
            None => self.program.flash_decode(),
        }
    }

    /// The seat the pool stages from the disk tier now (see [`KvStreamSide::stage_seat`]).
    pub(crate) fn stage_seat(&mut self, seat: Option<usize>) {
        self.kv.stage_seat(seat);
    }

    /// **The card this engine runs on**: its ledger is the one its account is of.
    #[must_use]
    pub const fn card(&self) -> &Arc<Card> {
        &self.card
    }

    /// Refuses a seat outside the limits; the engine keeps nothing of a seat but its table row and its KV blocks
    /// (the host's), so there is no state of its own to reset.
    ///
    /// # Errors
    /// A slot outside the limits.
    pub(crate) fn check_seat(&self, slot: usize) -> R<()> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the limits")));
        }
        Ok(())
    }

    /// Bytes of the key and value blocks [`Self::export_blocks`] reads for `blocks` blocks: every layer's keys of
    /// the blocks, then its values.
    #[must_use]
    pub fn kv_image_bytes(&self, blocks: usize) -> u64 {
        self.pools.len() as u64 * blocks as u64 * 2 * self.pool_block_bytes()
    }

    /// The layers whose key/value blocks an image carries: every layer of the dense engine.
    pub(crate) fn cached_layers(&self) -> usize {
        self.pools.len()
    }

    /// Bytes one block of one layer's key pool (or value pool) takes: the f16 rows, the E4M3 rows with their scales, or
    /// Gemma 4's E4M3 codes (a byte an element, no scale).
    #[must_use]
    pub fn pool_block_bytes(&self) -> u64 {
        if self.program.gemma4_codes() || self.kv_e4m3.is_some() {
            kv_e4m3::block_bytes(
                self.program.kv_heads(),
                CUDA_POOL_BLOCK_POSITIONS,
                self.program.head_dim(),
            )
        } else {
            u64::from(self.program.kv_heads() * CUDA_POOL_BLOCK_POSITIONS * self.program.head_dim())
                * 2
        }
    }

    /// Whether the pools hold E4M3 rows ([`Self::set_kv_e4m3`]) or Gemma 4's E4M3 codes.
    #[must_use]
    pub fn kv_e4m3(&self) -> bool {
        self.kv_e4m3.is_some() || self.program.gemma4_codes()
    }

    /// **Switches the key/value cache to E4M3** (ADR-0050 amendment of 2026-12-16): every element is stored as one byte,
    /// its value over the layer's static key or value scale (the release's, 1.0 where it declares none; a value past 448
    /// times the scale saturates), and the attention reads the codes times the scale in the f16 kernels' summation order. Reallocates the pools (zeroed) and drops the recorded graphs, so it is
    /// called before the first step.
    ///
    /// # Errors
    /// A head width the E4M3 cache is not built for, the half-probability prompt attention on (it has no E4M3 form), or
    /// a driver refusal.
    pub fn set_kv_e4m3(&mut self) -> R<()> {
        if self.kv_e4m3.is_some() {
            return Ok(());
        }
        self.program.refuse_for_layered("E4M3 key/value cache")?;
        // the store's slots are laid out at the pool's block bytes when the engine begins to stream
        if self.kv.streams() {
            return Err(EngineError(
                "a streamed pool keeps the cache encoding it streamed with; choose the E4M3 cache before streaming".into(),
            ));
        }
        // the one-budget pools are reserved for the encoding the load named; another is a load of its own
        if !self.pool_maps.is_empty() {
            return Err(EngineError(
                "a one-budget pool keeps the cache encoding its load named; load the model with the E4M3 cache instead".into(),
            ));
        }
        let d = self.program.head_dim();
        if !kv_e4m3_width_served(d) {
            return Err(EngineError(format!(
                "the E4M3 cache is built for heads that are a multiple of 64 up to 256, and every width the flash attention serves where it is the attention, not {d}"
            )));
        }
        let card = &self.card;
        let loaded = KvE4m3Kernels::load(
            card,
            (self.program.q_heads(), self.program.kv_heads(), d),
            &self.limits,
        )?;
        if self.half_prompt && loaded.prompt_flash.is_none() && loaded.flash_decode.is_none() {
            return Err(EngineError(
                "the half-probability prompt attention over an E4M3 cache is built for sm_121a"
                    .into(),
            ));
        }
        let block =
            kv_e4m3::block_bytes(self.program.kv_heads(), CUDA_POOL_BLOCK_POSITIONS, d) as usize;
        // the old pools go first, so the card never holds both
        let layers = self.pools.len();
        self.pools.clear();
        self.pool_arena = None;
        (self.pools, self.pool_arena) = dense_pools(
            card,
            layers,
            (self.limits.pool_blocks * block, block),
            false,
            &mut Vec::new(),
        )?;
        self.graph_set = dense_graph_set();
        self.kv_e4m3 = Some(loaded);
        Ok(())
    }

    /// Reads the bytes `start..start + window.len()` of the image of pool blocks `blocks` (consecutive ids read
    /// together) into `window`, straight from the pools: the image is every layer's keys of all the blocks in order
    /// and then its values, the one `Engine::export_blocks` reads, and no byte of it is staged.
    ///
    /// # Errors
    /// A window past the image, a block outside the pool or a driver refusal.
    pub fn export_blocks(&self, blocks: &[u32], start: usize, window: &mut [u8]) -> R<()> {
        self.visit_blocks(blocks, start, window, |pool, from, bytes| {
            pool.view(from, bytes.len())
                .map_err(fail)?
                .read(bytes)
                .map_err(fail)
        })
    }

    /// Calls `body(pool, byte offset in the pool, the image's bytes for that part of a run)` for every run of
    /// consecutive blocks of every layer's keys and then values, in the order of the image, over the bytes
    /// `start..start + window.len()` of the image alone.
    fn visit_blocks(
        &self,
        blocks: &[u32],
        start: usize,
        window: &mut [u8],
        mut body: impl FnMut(&DeviceBuffer, usize, &mut [u8]) -> R<()>,
    ) -> R<()> {
        // an image is of card blocks: a store slot's bytes move through the pool device's copies
        let card = self.card_blocks();
        if let Some(block) = blocks.iter().find(|&&b| b as usize >= card) {
            return Err(EngineError(format!(
                "pool block {block} is outside the {card} blocks of the card's pool"
            )));
        }
        let one = self.pool_block_bytes() as usize;
        let image_bytes = usize::try_from(self.kv_image_bytes(blocks.len())).map_err(fail)?;
        let limit = start
            .checked_add(window.len())
            .filter(|limit| *limit <= image_bytes)
            .ok_or_else(|| EngineError("a window past the key/value image".into()))?;
        let mut at = 0;
        for pair in &self.pools {
            for pool in pair {
                let mut index = 0;
                while index < blocks.len() {
                    let mut end = index + 1;
                    while end < blocks.len() && blocks[end] == blocks[end - 1] + 1 {
                        end += 1;
                    }
                    let length = (end - index) * one;
                    let (from, to) = (at.max(start), (at + length).min(limit));
                    if from < to {
                        body(
                            pool,
                            blocks[index] as usize * one + (from - at),
                            &mut window[from - start..to - start],
                        )?;
                    }
                    at += length;
                    index = end;
                }
            }
        }
        Ok(())
    }

    /// The logits of row `row` of the last step; after a prompt pass only each seat's last row has them (every row after a
    /// step that read every row, none after one that read none: [`Self::step_reading`]).
    ///
    /// # Errors
    /// A row outside the limits, a row with no logits, or a driver refusal.
    pub fn logits(&self, row: usize) -> R<Vec<f32>> {
        if row >= self.limits.max_rows {
            return Err(EngineError(format!("row {row} is outside the limits")));
        }
        let per = match self.read {
            RowsRead::Last => self.last_per_seat,
            RowsRead::Every => 1,
            RowsRead::None => {
                return Err(EngineError(
                    "the last step read no row, so none has logits".into(),
                ));
            }
        };
        let row = if self.read == RowsRead::Last && !self.pass_groups.is_empty() {
            layered::RunGroup::logit_row(&self.pass_groups, row).ok_or_else(|| {
                EngineError(format!(
                    "row {row} has no logits: the last step was a packed prompt pass answering each run's last row"
                ))
            })?
        } else if per > 1 {
            if row % per != per - 1 {
                return Err(EngineError(format!(
                    "row {row} has no logits: the last step carried {per} rows a seat and answers each seat's last"
                )));
            }
            row / per
        } else {
            row
        };
        if row >= self.logits_kept {
            return Err(EngineError(format!(
                "row {row} has no logits: the engine keeps {}",
                self.logits_kept
            )));
        }
        let bytes = self.program.vocabulary() as usize * 4;
        let mut out = vec![0u8; bytes];
        self.buffers
            .logits
            .view(row * bytes, bytes)
            .map_err(fail)?
            .read(&mut out)
            .map_err(fail)?;
        Ok(f32_values(&out))
    }

    /// The greedy token (largest logit, lowest index among equals, never a NaN) of each of the first `rows` logit
    /// rows of the last step (every row of a decode step, each seat's last of a prompt pass), chosen on the card: the
    /// token word of [`Self::greedy_picks`], read as `GreedyPickRepr::chosen` reads it.
    ///
    /// # Errors
    /// As [`Self::greedy_picks`], and for a row with no candidate above negative infinity (no token to feed on).
    pub fn greedy(&self, rows: usize) -> R<Vec<u32>> {
        self.greedy_picks(rows)?
            .into_iter()
            .enumerate()
            .map(|(row, words)| {
                tenta_device::plugin::repr::GreedyPickRepr::of_words(words)
                    .chosen()
                    .ok_or_else(|| {
                    EngineError(format!(
                        "row {row} holds no number above negative infinity, so it selects no token"
                    ))
                })
            })
            .collect()
    }

    /// **The greedy pick of each of the first `rows` logit rows of the last step** (ABI 32 group 33), chosen on the
    /// card and answered as the four words of `GreedyPickRepr` (token, candidates, value bits, zero): the row's largest
    /// value, the lowest index holding it, never a NaN, and the count of values above negative infinity. A function of
    /// the row's values alone.
    ///
    /// # Errors
    /// More rows than the limits, a last step that read no row ([`RowsRead::None`]) or a driver refusal.
    pub fn greedy_picks(&self, rows: usize) -> R<Vec<[u32; 4]>> {
        if rows > self.logits_kept {
            return Err(EngineError(format!("{rows} rows are outside the limits")));
        }
        if self.read == RowsRead::None {
            return Err(EngineError(
                "the last step read no row, so none has a greedy pick".into(),
            ));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        self.queue_picks(rows)?;
        self.stream.synchronize().map_err(fail)?;
        Ok(self.staged_picks(self.pick_slot, rows))
    }

    /// **A decode step (one row a seat) and the greedy picks of its rows** in one wait: the pick kernel is queued
    /// behind the step's launches, and the picks are [`Self::greedy_picks`]' of the same step bit for bit.
    ///
    /// # Errors
    /// As [`Self::step`] and [`Self::greedy_picks`].
    pub fn step_picks(&mut self, rows: &[StepRow]) -> R<Vec<[u32; 4]>> {
        self.queue_with(rows, 1, false)?;
        self.queue_picks(rows.len())?;
        self.settle()?;
        Ok(self.staged_picks(self.pick_slot, rows.len()))
    }

    /// **The sampled pick of each listed row of the last step** (ABI 45 group 42), `(row, parameters)` each, drawn on the
    /// card by `sampled_pick_f32` behind the step on the engine's stream and answered as the four words of
    /// `SampledPickRepr`: the record `SampledPickRepr::of_row` gives that row under those parameters, its soft-cap (ABI
    /// 71) included, bit for bit. A row is numbered as [`Self::logits`] numbers it.
    ///
    /// # Errors
    /// A row with no logits or outside the limits (as [`Self::logits`]), a capped row named twice, or a driver refusal.
    pub fn sampled_picks(
        &self,
        picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
    ) -> R<Vec<[u32; 4]>> {
        let held = picks
            .iter()
            .map(|(row, params)| Ok((self.drawn_row(*row)?, *params)))
            .collect::<R<Vec<_>>>()?;
        self.buffers.sampler.pick(
            &self.stream,
            &self.buffers.logits,
            self.program.vocabulary(),
            &held,
        )
    }

    /// **The speculative pick of each listed row of the last step** (ABI 46 group 42), `(row, its parameters, the drafted
    /// token after it)` each, judged on the card by `speculative_pick_f32` (`SampledPicker::pick_speculative`): the record
    /// `SpeculativePickRepr::of_row` gives the row, bit for bit. `None` for a program whose drafts are not judged there.
    ///
    /// # Errors
    /// As [`Self::sampled_picks`].
    pub(crate) fn speculative_picks(
        &self,
        picks: &[JudgedRow],
    ) -> R<Option<Vec<tenta_device::plugin::repr::SpeculativePickRepr>>> {
        if !self.buffers.sampler.judges() {
            return Ok(None);
        }
        let held = picks
            .iter()
            .map(|(row, params, proposal)| Ok((self.drawn_row(*row)?, *params, *proposal)))
            .collect::<R<Vec<_>>>()?;
        self.buffers
            .sampler
            .pick_speculative(
                &self.stream,
                &self.buffers.logits,
                self.program.vocabulary(),
                &held,
            )
            .map(Some)
    }

    /// The logits row that row `row` of the last step reads.
    fn drawn_row(&self, row: u32) -> R<u32> {
        let row = row as usize;
        let per = match self.read {
            RowsRead::Last => self.last_per_seat,
            RowsRead::Every => 1,
            RowsRead::None => {
                return Err(EngineError(
                    "the last step read no row, so none has a sampled pick".into(),
                ));
            }
        };
        let packed = (self.read == RowsRead::Last && !self.pass_groups.is_empty())
            .then(|| layered::RunGroup::logit_row(&self.pass_groups, row));
        let logit_row = match packed {
            Some(found) => found,
            None => (row % per == per - 1).then_some(row / per),
        };
        logit_row
            .filter(|at| row < self.limits.max_rows && *at < self.logits_kept)
            .map(|at| at as u32)
            .ok_or_else(|| {
                EngineError(format!(
                    "row {row} has no logits to draw from (the last step carried {per} rows a seat)"
                ))
            })
    }

    /// Queues the pick kernel over the first `rows` rows of the logits on the engine's stream, into the current pick
    /// slot, and the copy of its records into that slot's pinned staging behind it.
    fn queue_picks(&self, rows: usize) -> R<()> {
        let launch = greedy_pick::launch_config(rows as u32).ok_or("greedy pick launch")?;
        let slot = self.pick_slot;
        self.program.greedy_pick().launch(
            launch.grid,
            launch.block,
            0,
            &[
                Arg::Ptr(&self.buffers.logits),
                Arg::Ptr(&self.buffers.picked[slot]),
                Arg::U32(self.program.vocabulary()),
            ],
            Some(&self.stream),
        )?;
        if let Some(draw) = &self.draw {
            let logits = (&self.buffers.logits, self.program.vocabulary());
            self.buffers.sampler.queue_over(
                &self.stream,
                logits,
                draw,
                &self.buffers.picked[slot],
            )?;
        }
        self.buffers.picked[slot]
            .view(0, 16 * rows)
            .and_then(|view| view.read_async(&self.pick_staging[slot], 0, &self.stream))
            .map_err(fail)
    }

    /// Selects the pick slot (0 or 1) of the next pick kernel and the read of its records.
    pub fn select_pick_slot(&mut self, slot: usize) {
        self.pick_slot = slot & 1;
    }

    /// Reads the picks of the first `rows` rows the pick kernel of pick slot `slot` wrote and copied (the stream has
    /// finished both).
    pub(crate) fn staged_picks(&self, slot: usize, rows: usize) -> Vec<[u32; 4]> {
        let out = &self.pick_staging[slot & 1].as_slice()[..16 * rows];
        let (records, _) = out.as_chunks::<16>();
        records
            .iter()
            .map(|record| {
                let word = |at: usize| {
                    u32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
                };
                [word(0), word(4), word(8), word(12)]
            })
            .collect()
    }

    /// Writes a step's rows (tokens, positions, lengths and each row's block-table row) to the device buffers the
    /// launches read, as copies queued on the engine's stream from pinned staging. A run of rows that read one table row
    /// (a seat's prompt rows) uploads its first rows and the card copies them into the run's other rows ([`TableRuns`]).
    /// A pool of several lanes (Gemma 4's, `KvRows::lanes`) writes each lane's table rows from its seat's region of that
    /// lane, and each lane's origins, one a row; a pool of one lane writes lane 0's table alone. A ring lane's rows go up
    /// by the same runs only as wide as the step's widest row of that lane (pitched copies), since its row holds at most
    /// the ring's bound of a window's blocks and no launch reads an entry past a row's last block: a whole row of 8,193
    /// entries a ring lane at 131,072 positions sent three times the bytes of the one lane before the rings, on the
    /// stream ahead of the pass; and the card waits for these copies at a prompt chunk's start, so a run's row is packed
    /// once, not once a pass row. A ring lane's step table on the card is pitched at the lane's own stride
    /// (`dense_gemma4::lane_table_blocks`), narrower than the host's rows of `max_blocks` entries.
    ///
    /// # Errors
    /// A ring lane's row wider than its lane's stride, refused by lane before anything is queued, or a driver refusal.
    /// **Plans a staged pass** (`staged_reads`, ADR-0069 amendment of 2026-12-08): a lone prompt's pass (`per_seat` rows,
    /// one seat) on a store read in place, whose full lane's history lies partly in the store, attends it out of the
    /// staging windows where they are mapped; every other pass is cleared and reads in place.
    fn plan_staged_pass(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        let lanes = self.lanes;
        let target = target_of(&self.card)?;
        let Some(gemma) = self.program.layered() else {
            return Ok(());
        };
        let full = gemma.full_lane();
        let Some(windows) = self.kv.staged_windows_mut() else {
            return Ok(());
        };
        windows.clear();
        let (Some((lane, slot, kv_heads, _)), [first, .., last]) = (full, rows) else {
            return Ok(());
        };
        if per_seat < 2 || rows.len() != per_seat {
            return Ok(());
        }
        let region = first.slot as usize * lanes + lane;
        if self.origins.get(region).copied() != Some(0) {
            return Ok(());
        }
        let held = self.table_entries.get(region).copied().unwrap_or(0);
        let at = region * 4 * self.limits.max_blocks;
        let Some(bytes) = self.tables.get(at..at + 4 * held) else {
            return Ok(());
        };
        let entries: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        let Some((_, _, store_from)) = self.kv.read_in_place(slot) else {
            return Ok(());
        };
        let longest = last.position + 1;
        let split =
            paged_flash_decode::paged_flash_decode_effective_split(target, kv_heads, longest);
        let Some(windows) = self.kv.staged_windows_mut() else {
            return Ok(());
        };
        windows.plan(
            lane,
            (split, longest.div_ceil(split.max(1))),
            &entries,
            (first.position / CUDA_POOL_BLOCK_POSITIONS) as usize,
            (store_from, CUDA_POOL_BLOCK_POSITIONS),
        );
        windows.begin(&self.stream)
    }

    fn write_rows(&self, rows: &[StepRow]) -> R<()> {
        // a ring lane's row goes up no wider than its entries: what lies past them on the card is another step's
        const _: () = assert!(
            crate::emitter::kernels::TABLE_ENTRIES_READ_PAST == 0,
            "a ring lane's rows are uploaded without the entries a kernel reads past a row"
        );
        let words = |v: &mut dyn Iterator<Item = u32>| -> Vec<u8> {
            v.flat_map(u32::to_le_bytes).collect()
        };
        let b = &self.buffers;
        let (per, lanes) = (4 * self.limits.max_blocks, self.lanes);
        // a streamed row's ring span names block zero: its host blocks' ids lie past the layer's pool
        let runs = TableRuns::of(rows, (per, per), |row| self.kv.pool_table_cut(row));
        let lane_table = |lane: usize, into: &mut Vec<u8>| {
            runs.build(into, |row, bytes| {
                let at = (rows[row].slot as usize * lanes + lane) * per;
                bytes.copy_from_slice(&self.tables[at..at + per]);
                if let Some(cut) = self.kv.pool_table_cut(row) {
                    cut.apply(bytes);
                }
            });
        };
        let ring = |lane: usize| match self.program.kv_lanes() {
            Some(kv_lanes) if lanes > 1 => kv_lanes
                .lanes()
                .get(lane)
                .is_some_and(|lane| lane.window.is_some()),
            _ => false,
        };
        // one a lane: a ring lane's widest row of the step and its stride, in entries; `None` for a full lane and a ring
        // lane no row of the step holds a block of
        let ring_rows = (0..lanes)
            .map(|lane| {
                let Some(gemma) = self.program.layered() else {
                    return Ok(None);
                };
                if !ring(lane) {
                    return Ok(None);
                }
                let width = rows
                    .iter()
                    .map(|row| self.table_entries[row.slot as usize * lanes + lane])
                    .max()
                    .unwrap_or(0);
                let stride = gemma.table_blocks(lane, &self.limits)? as usize;
                // a lane read in tiles takes `tiles` entries a table entry (`tenta_pool_runtime::tiled_entries`)
                if width * gemma.lane_tile(lane) as usize > stride {
                    return Err(EngineError(format!(
                        "lane {lane}: a table row of {width} entries is wider than the lane's step table rows of \
                         {stride} entries"
                    )));
                }
                Ok((width > 0).then_some((width, stride)))
            })
            .collect::<R<Vec<Option<(usize, usize)>>>>()?;
        let mut table = Vec::new();
        if !ring(0) {
            lane_table(0, &mut table);
        }
        let mut staging = self
            .row_staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        staging.begin(&self.stream).map_err(fail)?;
        let mut put = |buffer: &DeviceBuffer, bytes: &[u8]| -> R<()> {
            let view = buffer.view(0, bytes.len()).map_err(fail)?;
            staging.put(&view, bytes, &self.stream).map_err(fail)
        };
        put(&b.ids, &words(&mut rows.iter().map(|r| r.token)))?;
        put(&b.pos, &words(&mut rows.iter().map(|r| r.position)))?;
        put(&b.lens, &words(&mut rows.iter().map(|r| r.position + 1)))?;
        put(&b.runs, &words(&mut run_words(rows).into_iter()))?;
        if let Some(plan) = &self.chain {
            put(&b.chain_src, &words(&mut plan.sources.iter().copied()))?;
        }
        if let Some(draw) = &self.draw {
            let place = b.sampler.params_of(draw)?;
            staging
                .put(&place, draw.params(), &self.stream)
                .map_err(fail)?;
        }
        if !ring(0) {
            runs.upload(&table, &b.table, &mut staging, &self.stream)
                .map_err(fail)?;
        }
        if lanes > 1 {
            let Some(gemma) = self.program.layered() else {
                return Err("a pool of several lanes outside a layered program".into());
            };
            let step = gemma.step_lanes(&b.table);
            for (lane, ring_row) in ring_rows.iter().enumerate() {
                if !ring(lane) {
                    if lane > 0 {
                        lane_table(lane, &mut table);
                        runs.upload(&table, step.table(lane)?, &mut staging, &self.stream)
                            .map_err(fail)?;
                    }
                    continue;
                }
                let Some((width, stride)) = *ring_row else {
                    continue;
                };
                let tiles = gemma.lane_tile(lane) as usize;
                let narrow = runs.of_row_bytes((4 * width * tiles, 4 * stride));
                narrow.build(&mut table, |row, bytes| {
                    let at = (rows[row].slot as usize * lanes + lane) * per;
                    if tiles > 1 {
                        // (ADR-0049 amendment of 2026-12-12: a lane cut by key heads in a sliced group reads block
                        // `b`'s tile `k` at entry `tiles · b + k`)
                        let mut raw = self.tables[at..at + 4 * width].to_vec();
                        if let Some(cut) = self.kv.pool_table_cut(row) {
                            cut.apply(&mut raw);
                        }
                        bytes.copy_from_slice(&tenta_pool_runtime::tiled_entries(&raw, tiles));
                        return;
                    }
                    bytes.copy_from_slice(&self.tables[at..at + 4 * width]);
                    if let Some(cut) = self.kv.pool_table_cut(row) {
                        cut.apply(bytes);
                    }
                });
                narrow
                    .upload(&table, step.table(lane)?, &mut staging, &self.stream)
                    .map_err(fail)?;
            }
            for lane in 0..lanes {
                // a lane read in tiles begins its row at `tiles` times the table's origin
                let tiles = gemma.lane_tile(lane);
                let origins = rows
                    .iter()
                    .map(|row| {
                        self.origins
                            .get(row.slot as usize * lanes + lane)
                            .map(|origin| origin * tiles)
                            .ok_or_else(|| {
                                EngineError(format!("seat {} is outside the limits", row.slot))
                            })
                    })
                    .collect::<R<Vec<u32>>>()?;
                let bytes = words(&mut origins.into_iter());
                let view = step.origins(lane)?.view(0, bytes.len()).map_err(fail)?;
                staging.put(&view, &bytes, &self.stream).map_err(fail)?;
            }
        }
        // a staged pass's table row (`staged_reads`)
        if let Some((table, bytes)) = self
            .kv
            .staged_windows()
            .and_then(crate::engine::staged_reads::StagedWindows::table_upload)
        {
            let view = table.view(0, bytes.len()).map_err(fail)?;
            staging.put(&view, bytes, &self.stream).map_err(fail)?;
        }
        staging.seal(&self.stream).map_err(fail)
    }

    /// One step. `rows` are grouped by seat, `per_seat` consecutive rows each (1 for decode rows, a chunk's length
    /// for prefill: one seat's tokens at consecutive positions); the logits are left for [`Self::logits`] and
    /// [`Self::greedy`].
    ///
    /// # Errors
    /// More rows than the limits, rows not a multiple of `per_seat`, a chunk that is not one seat's consecutive
    /// positions, a slot outside the limits, a position past the block table, a token outside the vocabulary, or a
    /// driver refusal.
    pub fn step(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        self.step_with(rows, per_seat, false)
    }

    /// [`Self::step`] for a prompt chunk of `per_seat` rows a seat, one row included: with the half-probability prompt
    /// attention on ([`Self::set_half_prompt_attention`]) every prompt row, a chunk of one too, takes it, so a row's bits
    /// do not depend on the width of the chunk it sits in.
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn step_prompt(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        self.step_with(rows, per_seat, true)
    }

    /// Whether the one-row tensor-core attention serves every row of this engine.
    #[must_use]
    pub fn has_flash_decode(&self) -> bool {
        self.one_row_attention().is_some()
    }

    /// Turns the half-probability tensor-core prompt attention on or off.
    ///
    /// # Errors
    /// On for a head width the kernel is not built for.
    pub fn set_half_prompt_attention(&mut self, on: bool) -> R<()> {
        if on {
            self.program
                .refuse_for_layered("half-probability prompt attention")?;
        }
        if on && self.has_flash_decode() {
            self.half_prompt = true;
            return Ok(());
        }
        if on
            && self
                .kv_e4m3
                .as_ref()
                .is_some_and(|cache| cache.prompt_flash.is_none())
        {
            return Err(EngineError(
                "the half-probability prompt attention over an E4M3 cache is built for sm_121a"
                    .into(),
            ));
        }
        if on && self.program.prompt_flash().is_none() {
            return Err(EngineError(format!(
                "the half-precision prompt attention is built for heads of 64 and 128, not {}",
                self.program.head_dim()
            )));
        }
        self.half_prompt = on;
        Ok(())
    }

    /// Whether the half-probability prompt attention is on.
    #[must_use]
    pub const fn half_prompt_attention(&self) -> bool {
        self.half_prompt
    }

    /// The width the split attention kernels accumulate in; `None` where the engine has no split attention.
    #[must_use]
    pub fn split_accumulate(
        &self,
    ) -> Option<crate::emitter::kernels::paged_flash::AttentionAccumulate> {
        self.one_row_attention().map(|flash| flash.plan.accumulate)
    }

    fn step_with(&mut self, rows: &[StepRow], per_seat: usize, prompt: bool) -> R<()> {
        self.queue_with(rows, per_seat, prompt)?;
        self.settle()
    }

    /// Waits for the card to finish what a step queued, then refuses if a group rank's exchange stopped during it (a
    /// wait past its bound: the step's sums are not the group's).
    ///
    /// # Errors
    /// A driver refusal or the stopped exchange, named.
    pub(crate) fn settle(&self) -> R<()> {
        self.card.synchronize()?;
        self.group
            .as_ref()
            .map_or(Ok(()), |rank| rank.exchange.borrow().check())
    }

    /// Whether the engine is a group rank that caches every key head of the model's widest kind
    /// ([`DenseRankPlace::replicated_key_heads`]).
    pub(crate) fn replicates_key_heads(&self) -> bool {
        self.group
            .as_ref()
            .is_some_and(|rank| rank.replicated_key_heads)
    }

    pub(crate) fn reset_pass_started(&mut self) {
        if let Some(rank) = &mut self.group {
            rank.pass_started = false;
        }
    }

    pub(crate) fn pass_started(&self) -> bool {
        self.group.as_ref().is_some_and(|rank| rank.pass_started)
    }

    fn begin_rank_pass(&mut self) {
        if let Some(rank) = &mut self.group {
            rank.pass_started = true;
        }
    }

    #[cfg(test)]
    pub(crate) fn pass_failure_pending(&self) -> bool {
        self.group.as_ref().unwrap().fail_before_launch
    }

    #[cfg(test)]
    pub(crate) fn fail_next_pass_before_launch(&mut self) {
        self.group.as_mut().unwrap().fail_before_launch = true;
    }

    /// A group rank's exchange epoch and stop record; `None` on one card.
    pub(crate) fn exchange_record(&self) -> Option<R<crate::tp::StopRecord>> {
        self.group
            .as_ref()
            .map(|rank| rank.exchange.borrow().record())
    }

    /// **A prompt step whose logits are those of `read`'s rows of each seat** (decision 7): each seat's last row
    /// ([`Self::step_prompt`]'s), every row (a verify segment's, Gemma 4's program only), or none (a chunk before a
    /// prompt's last, whose rows go through no layer past the last that writes keys and values: Gemma 4's shared layers;
    /// the Llama-family program's last layer past its key and value append, the output norm and the head). Every row read
    /// answers the bits it answers in any other reading, and the keys and values written are the same bits in every
    /// reading.
    ///
    /// # Errors
    /// As [`Self::step`], and a reading the program does not take.
    pub fn step_reading(&mut self, rows: &[StepRow], per_seat: usize, read: RowsRead) -> R<()> {
        if read == RowsRead::Every && matches!(self.program, DenseProgram::Llama(_)) {
            return Err(EngineError(
                "the Llama-family program answers each seat's last row or none".into(),
            ));
        }
        self.queue_reading(rows, per_seat, true, read)?;
        self.settle()
    }

    /// **A verify pass of seats whose runs are each `per_seat` rows** (Gemma 4's program): every row's logits, as
    /// [`Self::step`] over the same rows one a seat answers them, bit for bit. A run's rows take the prompt tile road
    /// (`PassAttention`'s tiles hold every row to the one-row decode attention of its own length), so a seat's keys and
    /// values are read once a tile for all of its rows instead of once a row.
    ///
    /// # Errors
    /// As [`Self::step`], and the Llama-family program, which reads each seat's last row only.
    pub fn step_verify_runs(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        if matches!(self.program, DenseProgram::Llama(_)) {
            return Err(EngineError(
                "the Llama-family program answers each seat's last row or none".into(),
            ));
        }
        self.queue_reading(rows, per_seat, false, RowsRead::Every)?;
        self.settle()
    }

    /// **Keeps the logits of `rows` rows** (at most the limits' rows), for a reading of every row of a pass wider than
    /// [`EngineLimits::logit_rows`]: a card test comparing every prompt row's bits. A served engine keeps the logit rows
    /// alone (a pass reads each seat's last row, a decode step's or a verify segment's rows), as its working set prices.
    ///
    /// # Errors
    /// More rows than the limits, or a driver refusal.
    pub fn keep_logits_for(&mut self, rows: usize) -> R<()> {
        if rows > self.limits.max_rows {
            return Err(EngineError(format!(
                "{rows} rows of logits past the limits' {}",
                self.limits.max_rows
            )));
        }
        if rows <= self.logits_kept {
            return Ok(());
        }
        let bytes = rows * self.program.vocabulary() as usize * 4;
        self.buffers.logits = held::step_zeros(&self.card, bytes)?;
        if self.logits_pinned.is_some() {
            self.logits_pinned = Some(self.card.alloc_pinned(bytes).map_err(fail)?);
        }
        self.logits_kept = rows;
        Ok(())
    }

    /// [`Self::step_with`] without the wait: the rows written and the launches queued on the engine's stream.
    fn queue_with(&mut self, rows: &[StepRow], per_seat: usize, prompt: bool) -> R<()> {
        self.queue_reading(rows, per_seat, prompt, RowsRead::Last)
    }

    /// **A prompt pass over runs of different lengths** (`runs[i]` rows of one seat at consecutive positions, the runs
    /// in row order, every seat once), each run's last row's logits answered ([`Self::logits`] numbers a row as the pass
    /// does): Gemma 4's program where it [`gemma4::Gemma4Part::packs_prompt_runs`]. Each group of consecutive runs of one
    /// length takes the attention as a pass of that length alone (`layered::RunGroup`), and every other launch is a row's
    /// own, so each run's rows are the bits its chunk answers alone. Runs of one length are the ordinary pass
    /// ([`Self::step_reading`]).
    ///
    /// # Errors
    /// A program that does not pack, runs that are not the rows, a run that is not one seat's consecutive positions, a
    /// seat named twice, or as [`Self::step`].
    pub fn step_prompt_runs(&mut self, rows: &[StepRow], runs: &[usize]) -> R<()> {
        if !self.packs_prompt_runs() {
            return Err(EngineError(
                "this program runs no prompt pass over runs of different lengths".into(),
            ));
        }
        if runs.contains(&0) || runs.iter().sum::<usize>() != rows.len() {
            return Err(EngineError(format!(
                "runs of {runs:?} rows are not a pass of {} rows",
                rows.len()
            )));
        }
        let mut seats = std::collections::HashSet::new();
        let mut at = 0;
        for &run in runs {
            if !seats.insert(rows[at].slot) {
                return Err(EngineError(format!(
                    "a packed pass names seat {} twice",
                    rows[at].slot
                )));
            }
            at += run;
        }
        if let Some(&first) = runs.first()
            && runs.iter().all(|&run| run == first)
        {
            return self.step_reading(rows, first, RowsRead::Last);
        }
        self.queue_runs(rows, runs)?;
        self.settle()
    }

    /// **One pass over runs of different lengths beside each other** (ADR-0062's mixed pass; Gemma 4's program where it
    /// [`Self::packs_prompt_runs`]): a prompt chunk is a run of its length and a decode row a run of one token, every seat
    /// once, and `head_rows` (each a run's last row, in the pass's row numbering) are the rows whose logits
    /// [`Self::head_logits`] answers, in order. The program has no recurrence, so a run's class changes nothing: a run of
    /// one row takes the decode attention and a longer one the tile road, each run's rows the bits of its own pass alone
    /// (a decode row its lone step's, a chunk its plain pass's).
    ///
    /// # Errors
    /// A head row that is not a run's last row, or as [`Self::step_prompt_runs`].
    pub fn step_runs(&mut self, runs: &[crate::engine::MixedRun<'_>], head_rows: &[u32]) -> R<()> {
        let mut rows = Vec::with_capacity(runs.iter().map(|run| run.tokens.len()).sum());
        let mut lengths = Vec::with_capacity(runs.len());
        let mut ends = std::collections::HashSet::new();
        for run in runs {
            for (at, &token) in run.tokens.iter().enumerate() {
                rows.push(StepRow {
                    slot: run.slot,
                    token,
                    position: run.first + at as u32,
                });
            }
            lengths.push(run.tokens.len());
            ends.insert(rows.len().wrapping_sub(1));
        }
        if let Some(head) = head_rows
            .iter()
            .find(|&&head| !ends.contains(&(head as usize)))
        {
            return Err(EngineError(format!(
                "head row {head} is not a run's last row: a mixed pass answers each run's last row"
            )));
        }
        self.step_prompt_runs(&rows, &lengths)?;
        let per = self.last_per_seat;
        self.mixed_heads = head_rows
            .iter()
            .map(|&head| {
                let head = head as usize;
                let logit = if self.pass_groups.is_empty() {
                    head / per
                } else {
                    layered::RunGroup::logit_row(&self.pass_groups, head).unwrap_or(usize::MAX)
                };
                (head, logit)
            })
            .collect();
        Ok(())
    }

    /// **The logits of the mixed pass's `j`-th head row** ([`Self::step_runs`]), or of row `j` of any other pass.
    ///
    /// # Errors
    /// As [`Self::logits`].
    pub fn head_logits(&self, j: usize) -> R<Vec<f32>> {
        match self.mixed_heads.get(j) {
            Some(&(row, _)) => self.logits(row),
            None if self.mixed_heads.is_empty() => self.logits(j),
            None => Err(EngineError(format!(
                "head {j} past the mixed pass's {} heads",
                self.mixed_heads.len()
            ))),
        }
    }

    /// **The greedy picks of the first `rows` heads of the last pass**: [`Self::greedy_picks`] where the heads are the
    /// logits buffer's first rows in order (every pass but a mixed one whose heads skip a run), else `None` (the caller
    /// reads the rows).
    ///
    /// # Errors
    /// As [`Self::greedy_picks`].
    pub fn head_picks(&self, rows: usize) -> R<Option<Vec<[u32; 4]>>> {
        let in_order = self.mixed_heads.is_empty()
            || self
                .mixed_heads
                .iter()
                .take(rows)
                .enumerate()
                .all(|(at, &(_, logit))| logit == at);
        if in_order {
            self.greedy_picks(rows).map(Some)
        } else {
            Ok(None)
        }
    }

    /// **Whether [`Self::step_prompt_runs`] takes runs of different lengths**: Gemma 4's program with no per-layer inputs,
    /// on one card, under the exact prompt attention.
    #[must_use]
    pub fn packs_prompt_runs(&self) -> bool {
        let packs = self
            .program
            .layered()
            .is_some_and(LayeredProgram::packs_prompt_runs);
        packs && self.group.is_none() && !self.half_prompt
    }

    /// [`Self::queue_with`] answering the logits of `read`'s rows of each seat ([`Self::step_reading`]).
    fn queue_reading(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        prompt: bool,
        read: RowsRead,
    ) -> R<()> {
        self.queue_pass(rows, per_seat, None, prompt, read)
    }

    /// The packed prompt pass of [`Self::step_prompt_runs`], its runs checked there.
    fn queue_runs(&mut self, rows: &[StepRow], runs: &[usize]) -> R<()> {
        let widest = runs.iter().copied().max().unwrap_or(1);
        self.queue_pass(rows, widest, Some(runs), true, RowsRead::Last)
    }

    /// The pure row and logit checks shared with group cut negotiation.
    /// No waiting append or kept pass may move on a malformed request.
    pub(crate) fn validate_pass(
        &self,
        rows: &[StepRow],
        per_seat: usize,
        runs: Option<&[usize]>,
        read: RowsRead,
    ) -> R<Vec<u32>> {
        let uniform = [per_seat];
        let lengths: Vec<usize> = match runs {
            Some(runs) => runs.to_vec(),
            None if per_seat > 0 => uniform.repeat(rows.len() / per_seat),
            None => Vec::new(),
        };
        if rows.is_empty()
            || per_seat == 0
            || (runs.is_none() && !rows.len().is_multiple_of(per_seat))
            || rows.len() > self.tails.mapped_rows()
        {
            return Err(EngineError(format!(
                "{} rows of {per_seat} per seat do not fit a step of at most {} (the pass scratch's rows mapped)",
                rows.len(),
                self.tails.mapped_rows()
            )));
        }
        // **a pass answers at most the logit rows the engine keeps** (`EngineLimits::logit_rows`): each seat's last row of
        // a prompt pass, every row of a decode step or a verify segment
        let logit_rows = match read {
            RowsRead::None => 0,
            RowsRead::Last => lengths.len(),
            RowsRead::Every => rows.len(),
        };
        if logit_rows > self.logits_kept {
            return Err(EngineError(format!(
                "a pass reading {logit_rows} rows of logits past the {} the engine keeps",
                self.logits_kept
            )));
        }
        let positions = self.limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize;
        for row in rows {
            if row.slot as usize >= self.limits.seats
                || row.position as usize >= positions
                || row.token >= self.program.vocabulary()
            {
                return Err(EngineError(format!(
                    "row of seat {} at position {} with token {} is outside the limits",
                    row.slot, row.position, row.token
                )));
            }
        }
        let mut starts = Vec::with_capacity(lengths.len());
        let mut at = 0;
        for &length in &lengths {
            let chunk = &rows[at..at + length];
            if chunk
                .windows(2)
                .any(|w| w[1].slot != w[0].slot || w[1].position != w[0].position + 1)
            {
                return Err(EngineError(
                    "a chunk is not one seat's tokens at consecutive positions".into(),
                ));
            }
            starts.push(chunk[0].position);
            at += length;
        }
        Ok(starts)
    }

    /// **Queues a pass**: rows of `per_seat` a seat, or (`runs`, a packed prompt pass) the runs' rows, `per_seat` then
    /// the widest run's.
    fn queue_pass(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        runs: Option<&[usize]>,
        prompt: bool,
        read: RowsRead,
    ) -> R<()> {
        let starts = self.validate_pass(rows, per_seat, runs, read)?;
        let groups = match runs {
            Some(runs) => layered::RunGroup::of_runs(runs)?,
            None => Vec::new(),
        };
        let (kv_heads, target) = (self.program.kv_heads(), target_of(&self.card)?);
        // A cut may be surrendered and pending drafter appends popped
        // before any rank issues an exchange. Equal epochs cannot undo that.
        self.begin_rank_pass();
        self.last_per_seat = per_seat;
        self.read = read;
        self.mixed_heads.clear();
        self.pass_groups = groups;
        self.pass_firsts = starts;
        // a streamed pass's plan comes first: the rows' pool tables are written over it; the dense engine has no disk
        // tier below its store, so no row names a deep slot
        let one_row_attention = self.one_row_attention().is_some();
        // every road that queues a pass comes here (a decode step, its recorded graph, a chained or submitted step, a
        // verify): one that is not a segment of the kept pass gives the cut up where it is a prompt's, of more than one row
        // a seat, or names the kept seat (ABI 80); on a tensor group every rank queues the same rows
        let segment = self.prompt_segment();
        if self.pass_gives_up_cut(rows, per_seat, prompt) {
            self.give_up_cut();
        }
        // Gemma 4's drafter: where the pass captures, and its waiting appends queued ahead of a pass that is not a prompt's
        self.layered_drafter_before_pass(rows, prompt, segment)?;
        self.kv.begin_pass(
            rows,
            (&self.tables, self.limits.max_blocks),
            None,
            // a pass of one row a seat takes no prompt tiles (`prompt_tiles: per_seat > 1`)
            (kv_heads, target, one_row_attention, per_seat == 1),
            &self.stream,
            || {
                self.pools
                    .iter()
                    .map(|[k_pool, v_pool]| (k_pool, v_pool))
                    .collect()
            },
        )?;
        self.plan_staged_pass(rows, per_seat)?;
        self.write_rows(rows)?;
        self.launch_chain_ids(rows.len())?;
        #[cfg(test)]
        if self
            .group
            .as_mut()
            .is_some_and(|rank| std::mem::take(&mut rank.fail_before_launch))
        {
            return Err(EngineError("injected dense prelaunch failure".into()));
        }
        let m = rows.len() as u32;
        if per_seat != 1 || prompt {
            self.launches(m, per_seat, prompt)?;
        } else {
            let longest = rows.iter().map(|row| row.position + 1).max().unwrap_or(1);
            let grid = self.program.decode_grid(longest);
            self.decode_grid.set(grid);
            let launched = self.launch_decode(m, grid);
            self.decode_grid.set(0);
            launched?;
        }
        // Gemma 4's drafter appends the pass's rows behind it, on the same stream (a prompt pass's launches at the drafter's
        // next use); a cut pass's once its last segment ran
        if self.segment_stops() {
            return Ok(());
        }
        let chained = self.chained_pass;
        self.layered_drafter_follow(rows, chained)
    }

    /// Queues a decode step of `m` rows whose attention launches `grid` splits a key head: the recorded graph of `m`
    /// rows, retargeted to `grid` when it was captured with a grid that is smaller or more than twice as big (one
    /// update in place, no second graph), else the kernels directly.
    fn launch_decode(&mut self, m: u32, grid: u32) -> R<()> {
        // a step that streams a row launches its kernels directly: a recorded graph reads the layers' own pools
        if !self.graph_set.enabled() || self.kv.streams_this_step() {
            return self.launches(m, 1, false);
        }
        if self.graph_set.wants_retarget(m, grid) {
            let Some(template) = self.capture_decode(m)? else {
                // the capture was skipped, so the recorded graph keeps a grid this step must not replay: the
                // kernels directly, the graph left for a later step to retarget
                self.graph_set.note_eager_step();
                return self.launches(m, 1, false);
            };
            // the update is not made while an earlier replay of the graph may still run
            self.stream.synchronize().map_err(fail)?;
            // a refused update drops the graph, which records afresh below
            let _ = self.graph_set.retarget(m, &template, grid);
        }
        if !(self.graph_set.contains(m) || self.record_decode_graph(m)?)
            || !self.graph_set.launch(m, &self.stream)?
        {
            self.graph_set.note_eager_step();
            self.launches(m, 1, false)?;
        }
        Ok(())
    }

    /// Whether this engine can leave a decode step on the card ([`Self::step_submit`]): it always can, being one card
    /// with no exchange and no drafter.
    #[must_use]
    pub const fn defers_steps(&self) -> bool {
        true
    }

    /// **Starts a decode step (one row a seat) and returns without waiting** (ABI 36 group 35): the launches and the
    /// copy of the rows' logits into a page-locked buffer are queued on the engine's stream and an event recorded
    /// behind them; [`Self::step_collect`] answers the rows, bit for bit [`Self::step`]'s and [`Self::logits`]'.
    ///
    /// # Errors
    /// What [`Self::step`] refuses, or a driver refusal.
    pub fn step_submit(&mut self, rows: &[StepRow]) -> R<crate::engine::CardStepFlight> {
        let start = self.card.create_event().map_err(fail)?;
        start.record(Some(&self.stream)).map_err(fail)?;
        self.queue_with(rows, 1, false)?;
        // a group's other ranks compute the logits too, and the group answers its head rank's
        if self.group.as_ref().is_none_or(|rank| rank.rank == 0) {
            let bytes = self.program.vocabulary() as usize * 4;
            let Some(pinned) = self.logits_pinned.as_ref() else {
                return Err(EngineError("no pinned logits buffer".into()));
            };
            self.buffers
                .logits
                .view(0, rows.len() * bytes)
                .and_then(|view| view.read_async(pinned, 0, &self.stream))
                .map_err(fail)?;
        }
        self.queue_record(self.pick_slot)?;
        let event = self.card.create_event().map_err(fail)?;
        event.record(Some(&self.stream)).map_err(fail)?;
        Ok(crate::engine::CardStepFlight::new(start, event, rows.len()))
    }

    /// Queues the token copy of a chained step over its `rows` rows, behind the row uploads and before the launches; nothing
    /// for a step that is not chained.
    fn launch_chain_ids(&self, rows: usize) -> R<()> {
        let Some(plan) = &self.chain else {
            return Ok(());
        };
        let launch = elementwise::chain_ids_launch(rows as u32).ok_or("chain ids launch")?;
        self.program.chain_ids().launch(
            launch.grid,
            launch.block,
            0,
            &[
                Arg::Ptr(&self.buffers.ids),
                Arg::Ptr(&self.buffers.chain_src),
                Arg::Ptr(&self.buffers.picked[plan.previous_slot & 1]),
                Arg::U32(rows as u32),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// **Starts a decode step (one row a seat) and returns without waiting** (group 41): the rows written, `chain` (when
    /// there is one) copying the tokens of the rows that read the previous ticket's picks, the launches, the greedy pick of
    /// every row into pick slot `slot`, the drawn picks of the rows `draws` names, each under its own parameters, over
    /// theirs (ABI 70), and the copy of the slot's records into its pinned staging, and an event behind all
    /// of it. [`Self::collect_picks`] answers the records.
    ///
    /// # Errors
    /// What [`Self::step`] refuses, a chain or a draw that names a row the rows do not have, or a driver refusal.
    pub fn submit_picks(
        &mut self,
        rows: &[StepRow],
        chain: Option<(usize, Vec<u32>)>,
        draws: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
        slot: usize,
    ) -> R<crate::engine::CardStepFlight> {
        let chain = chain.map(|(previous_slot, sources)| crate::engine::ChainPlan {
            previous_slot,
            sources,
        });
        if chain
            .as_ref()
            .is_some_and(|plan| plan.sources.len() != rows.len())
        {
            return Err(EngineError("a chain source a row".into()));
        }
        let draw = self.buffers.sampler.draw_of_round(draws, rows.len())?;
        let start = self.card.create_event().map_err(fail)?;
        start.record(Some(&self.stream)).map_err(fail)?;
        self.select_pick_slot(slot);
        self.chain = chain;
        self.draw = draw;
        self.chained_pass = true;
        let queued = self
            .queue_with(rows, 1, false)
            .and_then(|()| self.queue_picks(rows.len()));
        self.chain = None;
        self.draw = None;
        self.chained_pass = false;
        queued?;
        self.queue_record(slot)?;
        let event = self.card.create_event().map_err(fail)?;
        event.record(Some(&self.stream)).map_err(fail)?;
        Ok(crate::engine::CardStepFlight::new(start, event, rows.len()))
    }

    /// **Waits for the step of [`Self::submit_picks`] and answers its pick records** from pick slot `slot`'s staging.
    ///
    /// # Errors
    /// A driver refusal.
    pub fn collect_picks(
        &self,
        flight: &crate::engine::CardStepFlight,
        slot: usize,
    ) -> R<Vec<[u32; 4]>> {
        flight.wait().map_err(fail)?;
        Ok(self.staged_picks(slot, flight.rows()))
    }

    /// A group rank's queue of its exchange's stop record behind the step being queued, into pick slot `slot`'s copy;
    /// nothing on one card.
    fn queue_record(&self, slot: usize) -> R<()> {
        self.group.as_ref().map_or(Ok(()), |rank| {
            rank.exchange
                .borrow()
                .queue_record(&rank.records[slot & 1], 0, &self.stream)
        })
    }

    /// **The exchange's stop record a step left on the card copied into pick slot `slot`'s** ([`Self::queue_record`]),
    /// read once that step has completed; `None` on one card.
    pub(crate) fn staged_record(&self, slot: usize) -> Option<crate::tp::StopRecord> {
        self.group.as_ref().map(|rank| {
            let words = rank.records[slot & 1].as_slice();
            let mut record = [0u8; crate::tp::STOP_RECORD_BYTES];
            record.copy_from_slice(&words[..crate::tp::STOP_RECORD_BYTES]);
            crate::tp::StopRecord::of_words(&record)
        })
    }

    /// The pick slot the next pick kernel writes ([`Self::select_pick_slot`]).
    pub(crate) const fn pick_slot(&self) -> usize {
        self.pick_slot
    }

    /// Whether this engine can chain greedy decode steps: it leaves a step on the card and makes the greedy pick there.
    #[must_use]
    pub const fn chain_supported(&self) -> bool {
        self.defers_steps()
    }

    /// **Whether queueing a decode step of these rows behind a step in flight would make the host wait for the card**: its
    /// recorded graph is to be retargeted (the longest row's grid outgrew it) or is not recorded yet (a capture). Nothing is
    /// counted or recorded by asking.
    #[must_use]
    pub fn chain_would_drain(&self, rows: &[StepRow]) -> bool {
        if !self.graph_set.enabled() {
            return false;
        }
        let m = rows.len() as u32;
        let longest = rows.iter().map(|row| row.position + 1).max().unwrap_or(1);
        let grid = self.program.decode_grid(longest);
        !self.graph_set.contains(m) || self.graph_set.would_retarget(m, grid)
    }

    /// Whether the step in `flight` has completed, without waiting.
    ///
    /// # Errors
    /// A driver refusal.
    pub fn step_done(&self, flight: &crate::engine::CardStepFlight) -> R<bool> {
        flight.is_complete().map_err(fail)
    }

    /// **Waits for the step in `flight` and writes its rows**, row `j` into `into[j]` (one vocabulary each).
    ///
    /// # Errors
    /// A step that failed on the card, destinations that are not the step's rows, or a driver refusal.
    pub fn step_collect(
        &mut self,
        flight: &crate::engine::CardStepFlight,
        into: &mut [&mut [f32]],
        copiers: usize,
    ) -> R<()> {
        flight.wait().map_err(fail)?;
        let width = self.program.vocabulary() as usize;
        if into.len() != flight.rows() || into.iter().any(|row| row.len() != width) {
            return Err(EngineError(format!(
                "{} destinations for the {} rows of a step of {width} values each",
                into.len(),
                flight.rows()
            )));
        }
        let Some(pinned) = self.logits_pinned.as_ref() else {
            return Err(EngineError("no pinned logits buffer".into()));
        };
        crate::engine::Engine::spread_rows(pinned, width, into, copiers);
        Ok(())
    }

    /// Records the decode graph of `m` rows when the card has room for it beside the margin (the hybrid engine's
    /// rule, `Engine::record_decode_graphs`); answers whether it is recorded, a declined count stepping eagerly.
    ///
    /// # Errors
    /// A driver refusal other than the card running out of memory.
    fn record_decode_graph(&mut self, m: u32) -> R<bool> {
        if !self.graph_set.worth_capturing(&self.card, m)? {
            return Ok(false);
        }
        match self.capture_decode(m)? {
            Some(template) => self
                .graph_set
                .admit(&self.card, m, self.decode_grid.get(), template),
            // the capture was skipped: nothing is recorded and the step launches its kernels directly
            None => Ok(false),
        }
    }

    /// Captures the launches of a decode step of `m` rows at the attention grid being queued; `None` where the
    /// capture was skipped (the card's capture gate was not free in time), nothing recorded and nothing queued.
    ///
    /// # Errors
    /// A driver refusal.
    fn capture_decode(&mut self, m: u32) -> R<Option<crate::driver::ffi::GraphTemplate>> {
        let Some(capture) = self.stream.begin_capture()? else {
            return Ok(None);
        };
        let launched = self.launches(m, 1, false);
        let template = capture.end();
        launched?;
        Ok(Some(template?))
    }

    /// The decode graphs the engine holds recorded now.
    #[cfg(test)]
    pub(crate) fn recorded_graphs(&self) -> usize {
        self.graph_set.recorded()
    }

    /// The decode steps that launched their kernels directly, a graph not replayed.
    #[cfg(test)]
    pub(crate) fn eager_decode_steps(&self) -> u64 {
        self.graph_set.eager_steps()
    }

    /// The splits a key head of the last decode attention launch that was queued or captured (the grid of its longest
    /// row, see [`crate::engine::flash_decode_grid`]); a replayed graph carries the grid it was captured with, up to
    /// twice the step's need. 0 before one, and where the one-row attention is not built.
    #[must_use]
    pub fn launched_decode_grid(&self) -> u32 {
        self.launched_grid.get()
    }

    /// **A pair's fused norm `kind` over `rows` rows** ([`DenseRank::fused`]): the kernel run with `args` (its own) and the
    /// exchange's prelude arguments, which all-reduces the rows' partial itself; answers whether it ran (`false` on one
    /// card, past a pair and outside [`crate::tp::FUSED_ROWS`], where the caller all-reduces before the plain norm: the
    /// same bits).
    fn fused_norm(&self, kind: usize, rows: u32, args: &[Arg<'_>]) -> R<bool> {
        let Some((rank, kernel)) = self.group.as_ref().and_then(|rank| {
            rank.fused
                .get(kind)
                .filter(|_| crate::tp::FUSED_ROWS.contains(&rows))
                .map(|kernel| (rank, kernel))
        }) else {
            return Ok(false);
        };
        let mut all = args.to_vec();
        all.extend(rank.exchange.borrow().fused_arguments());
        kernel.launch([rows, 1, 1], [256, 1, 1], 0, &all, Some(&self.stream))?;
        Ok(true)
    }

    /// Queues one step's launches, the Llama-family program's forward pass, on the engine's stream for `m` rows of
    /// `per_seat` a seat; nothing a launch takes depends on more than `m`, `per_seat` and the reading, so a recorded graph
    /// of them serves every step of that shape (a decode graph is recorded only for a decode step, which reads every row).
    /// A pass that reads no row ([`RowsRead::None`]) stops at the last layer's key and value append.
    fn launches(&self, m: u32, per_seat: usize, prompt: bool) -> R<()> {
        let llama = match &self.program {
            DenseProgram::Llama(llama) => llama,
            DenseProgram::Gemma4(gemma) => return self.gemma4_launches(gemma, m, per_seat),
            DenseProgram::MuseGlimmer(muse) => {
                return self.muse_glimmer_launches(muse, m, per_seat, prompt);
            }
        };
        let DenseShape {
            hidden,
            q_heads,
            kv_heads,
            head_dim,
            eps,
            vocabulary,
            ..
        } = llama.shape;
        let (kernels, b, io, stream) =
            (&llama.kernels, &llama.buffers, &self.buffers, &self.stream);
        let max_blocks = self.limits.max_blocks as u32;
        let cache_block_bytes = u32::try_from(self.pool_block_bytes()).map_err(fail)?;
        let l1 = |n: u32| [n.div_ceil(256), 1, 1];
        // the rows of `input` (after `input += add`) normed and quantised for the next product
        let rms_quantise = |input: &DeviceBuffer,
                            add: Option<&DeviceBuffer>,
                            gain: &DeviceBuffer,
                            rows: u32|
         -> R<()> {
            let c = rms_norm::launch_config(rows).ok_or("rms launch")?;
            let mut args = vec![Arg::Ptr(input)];
            args.extend(add.map(Arg::Ptr));
            args.extend([
                Arg::Ptr(gain),
                Arg::Ptr(&b.xq),
                Arg::Ptr(&b.xd),
                Arg::Ptr(&b.xa),
                Arg::U32(hidden),
                f(eps),
            ]);
            let kernel = if add.is_some() {
                &kernels.add_rms_quant
            } else {
                &kernels.rms_quant
            };
            kernel.launch(c.grid, c.block, 0, &args, Some(stream))?;
            Ok(())
        };
        let quantise = |input: &DeviceBuffer, k: u32, rows: u32| -> R<()> {
            let c = kquant_gemm::quantize_launch_config(k, rows).map_err(fail)?;
            kernels.quant.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(input),
                    Arg::Ptr(&b.xq),
                    Arg::Ptr(&b.xd),
                    Arg::Ptr(&b.xa),
                    Arg::U32(k),
                    Arg::U32(rows),
                ],
                Some(stream),
            )?;
            Ok(())
        };
        // the product of quantised rows (`input`: codes, scales and sums; the ones the last `quantise` left, or a pair's
        // gathered rows); `parts` splits its rows into outputs of their own (the widths of all but the last)
        let min_blocks = llama.min_blocks;
        let quantised_rows = [&b.xq, &b.xd, &b.xa];
        let products_of = |w: &KMatrix,
                           input: [&DeviceBuffer; 3],
                           outs: &[&DeviceBuffer],
                           parts: &[u32],
                           rows: u32|
         -> R<()> {
            let (kernel, c) = if outs.len() == 1 && dense_chained(w.n, rows) {
                let kernel = if w.q6 {
                    &kernels.q6_chain
                } else {
                    &kernels.q4_chain
                };
                let c = kquant_gemm::chain_launch_config(w.k, w.n, rows, DENSE_CHAIN_WARPS)
                    .map_err(fail)?;
                (kernel, c)
            } else {
                let mut tiling = dense_tiling(target_of(&self.card)?, w.n, rows, min_blocks);
                let set = match (w.q6, outs.len() > 1) {
                    (false, false) => &kernels.q4,
                    (true, false) => &kernels.q6,
                    (false, true) => &kernels.q4_split,
                    (true, true) => &kernels.q6_split,
                };
                // a card that loaded the GB10's Q4_K prompt tile runs it for prompt-sized products
                if rows > GB10_PROMPT_ROWS && set.iter().any(|(t, _)| *t == GB10_Q4_PROMPT_TILING) {
                    tiling = GB10_Q4_PROMPT_TILING;
                }
                let kernel = &set
                    .iter()
                    .find(|(t, _)| *t == tiling)
                    .ok_or("a tiling the engine did not load")?
                    .1;
                let c = kquant_gemm::product_launch_config(w.k, w.n, rows, tiling.0, tiling.1)
                    .map_err(fail)?;
                (kernel, c)
            };
            let mut args = vec![Arg::Ptr(&w.data)];
            args.extend(input.map(Arg::Ptr));
            args.extend(outs.iter().map(|o| Arg::Ptr(o)));
            args.extend([Arg::U32(w.k), Arg::U32(w.n), Arg::U32(rows)]);
            args.extend(parts.iter().map(|&p| Arg::U32(p)));
            kernel.launch(c.grid, c.block, 0, &args, Some(stream))?;
            Ok(())
        };
        let products = |w: &KMatrix, outs: &[&DeviceBuffer], parts: &[u32], rows: u32| -> R<()> {
            products_of(w, quantised_rows, outs, parts, rows)
        };
        let product = |w: &KMatrix, out: &DeviceBuffer, rows: u32| -> R<()> {
            products(w, &[out], &[], rows)
        };
        // the product of the quantised rows' `columns` columns from column `first` of the whole matrix `w` (a pair's rank's
        // own columns of the output projection), into `out`: the bits of those columns' product as a matrix of its own
        let window_product =
            |w: &KMatrix, (first, columns): (u32, u32), out: &DeviceBuffer, rows: u32| -> R<()> {
                let tiling = dense_tiling(target_of(&self.card)?, w.n, rows, min_blocks);
                let set = if w.q6 {
                    &kernels.q6_window
                } else {
                    &kernels.q4_window
                };
                let kernel = &set
                    .iter()
                    .find(|(t, _)| *t == tiling)
                    .ok_or("a window tiling the engine did not load")?
                    .1;
                let offset = (first / 256 * kquant_gemm::tile_block_bytes(w.q6)) as usize;
                let data = w.data.alias(offset, w.data.len() - offset).map_err(fail)?;
                let c = kquant_gemm::product_launch_config(columns, w.n, rows, tiling.0, tiling.1)
                    .map_err(fail)?;
                kernel.launch(
                    c.grid,
                    c.block,
                    0,
                    &[
                        Arg::Ptr(&data),
                        Arg::Ptr(&b.xq),
                        Arg::Ptr(&b.xd),
                        Arg::Ptr(&b.xa),
                        Arg::Ptr(out),
                        Arg::U32(columns),
                        Arg::U32(w.n),
                        Arg::U32(rows),
                        Arg::U32(w.k / 256),
                    ],
                    Some(stream),
                )?;
                Ok(())
            };
        // a group's sum of every rank's partial of `partial`'s rows, by the rank tree, on every rank
        let all_reduce = |partial: &DeviceBuffer, rows: u32| -> R<()> {
            match &self.group {
                Some(rank) => {
                    rank.exchange
                        .borrow_mut()
                        .all_reduce(partial, rows * hidden, Some(stream))
                }
                None => Ok(()),
            }
        };
        // the group's sum of the projection's partials added to the residual, normed with `gain` and quantised: a pair's
        // fused norm, else the all-reduce and the norm one after another (the same bits)
        let sum_rms_quantise = |gain: &DeviceBuffer, rows: u32| -> R<()> {
            let fused = self.fused_norm(
                0,
                rows,
                &[
                    Arg::Ptr(&b.x),
                    Arg::Ptr(&b.proj),
                    Arg::Ptr(gain),
                    Arg::Ptr(&b.xq),
                    Arg::Ptr(&b.xd),
                    Arg::Ptr(&b.xa),
                    Arg::U32(hidden),
                    f(eps),
                ],
            )?;
            if !fused {
                all_reduce(&b.proj, rows)?;
                rms_quantise(&b.x, Some(&b.proj), gain, rows)?;
            }
            Ok(())
        };
        // the joined matrices' products, their parts into `outs` in order
        let joined_products = |groups: &[Joined], outs: &[&DeviceBuffer], rows: u32| -> R<()> {
            let mut next = 0;
            for group in groups {
                let take = &outs[next..next + group.parts.len()];
                next += group.parts.len();
                if take.len() == 1 {
                    product(&group.matrix, take[0], rows)?;
                } else {
                    // the split product writes three parts; a third of none takes the second's buffer
                    let three = [take[0], take[1], *take.get(2).unwrap_or(&take[1])];
                    products(&group.matrix, &three, &group.parts[..2], rows)?;
                }
            }
            Ok(())
        };
        let add = |a: &DeviceBuffer, x: &DeviceBuffer, n: u32| -> R<()> {
            kernels.add.launch(
                l1(n),
                [256, 1, 1],
                0,
                &[Arg::Ptr(a), Arg::Ptr(x), Arg::Ptr(a), Arg::U32(n)],
                Some(stream),
            )?;
            Ok(())
        };
        let g = kquant_gemm::gather_launch_config(m, hidden).map_err(fail)?;
        kernels.gather.launch(
            g.grid,
            g.block,
            0,
            &[
                Arg::Ptr(&llama.embedding),
                Arg::Ptr(&io.ids),
                Arg::Ptr(&b.x),
                Arg::U32(hidden),
                Arg::U32(vocabulary),
            ],
            Some(stream),
        )?;
        // the residual of the previous layer's down product, added by the norm that follows it
        let mut pending = false;
        let headless = self.read == RowsRead::None;
        for (index, layer) in llama.layers.iter().enumerate() {
            // past the last layer's append of keys and values only the head reads the rows
            let append_only = headless && index + 1 == llama.layers.len();
            let [k_pool, v_pool] = &self.pools[layer.row];
            // set when the attention's combine already quantised its row for the output product
            let mut quantised = false;
            if pending {
                sum_rms_quantise(&layer.attn_norm, m)?;
            } else {
                rms_quantise(&b.x, None, &layer.attn_norm, m)?;
            }
            joined_products(&layer.qkv, &[&b.q, &b.kproj, &b.vproj], m)?;
            // the queries' rotary and (an f16 pool's) the keys', once for every round of the pass; the E4M3 append
            // rotates the keys itself
            let rotated: &[(&DeviceBuffer, u32)] = match &self.kv_e4m3 {
                Some(_) => &[(&b.q, q_heads)],
                None => &[(&b.q, q_heads), (&b.kproj, kv_heads)],
            };
            for &(rows, heads) in rotated {
                let rq = rotary::launch_config(m, heads, head_dim / 2).ok_or("rotary launch")?;
                kernels.rotary.launch(
                    rq.grid,
                    rq.block,
                    0,
                    &[
                        Arg::Ptr(rows),
                        Arg::Ptr(&llama.cos),
                        Arg::Ptr(&llama.sin),
                        Arg::Ptr(&io.pos),
                        Arg::U32(heads),
                        Arg::U32(head_dim),
                        Arg::U32(head_dim / 2),
                        Arg::U32(m),
                    ],
                    Some(stream),
                )?;
            }
            let append = match &self.kv_e4m3 {
                Some(cache) => KeyAppend::E4m3 {
                    append: &cache.append,
                    cos: &llama.cos,
                    sin: &llama.sin,
                    block_bytes: cache_block_bytes,
                    scales: layer.cache_scales,
                },
                None => KeyAppend::F16 {
                    append: &kernels.append,
                },
            };
            // an E4M3 pool's layer scales, every launch over it taking them last
            let cache_scales = self.kv_e4m3.as_ref().map(|_| layer.cache_scales);
            let flash_decode = self.one_row_attention();
            // without the one-row tensor-core attention, a prompt pass shares each seat's keys and values across a
            // tile of its rows
            let flash = match &self.kv_e4m3 {
                Some(cache) => cache.prompt_flash.as_ref(),
                None => kernels.prompt_flash.as_ref(),
            }
            .filter(|_| self.half_prompt && prompt && flash_decode.is_none());
            layer_rounds(
                &self.kv,
                (layer.row, stream),
                || {
                    self.pools
                        .iter()
                        .map(|[k_pool, v_pool]| (k_pool, v_pool))
                        .collect()
                },
                |ring| {
                    append.write(
                        KeyRows {
                            keys: &b.kproj,
                            values: &b.vproj,
                            positions: &io.pos,
                            kv_heads,
                            head_dim,
                            block_positions: CUDA_POOL_BLOCK_POSITIONS,
                        },
                        &write_runs(ring, m),
                        ring,
                        ([k_pool, v_pool, &io.table], max_blocks),
                        stream,
                    )?;
                    if append_only {
                        return Ok(());
                    }
                    if let Some(flash) = flash {
                        // the half-probability tensor-core attention over the pool: pointers, then the counts and the scale
                        let [q, kp, vp, tb, ln, out] =
                            [&b.q, k_pool, v_pool, &io.table, &io.lens, &b.attn_out];
                        let args = vec![
                            Arg::Ptr(q),
                            Arg::Ptr(kp),
                            Arg::Ptr(vp),
                            Arg::Ptr(tb),
                            Arg::Ptr(ln),
                            Arg::Ptr(out),
                            Arg::U32(q_heads),
                            Arg::U32(kv_heads),
                            Arg::U32(max_blocks),
                            Arg::U32(per_seat as u32),
                            f(1.0 / (head_dim as f32).sqrt()),
                        ]
                        .into_iter()
                        .chain(cache_scales.into_iter().flat_map(|(k, v)| [f(k), f(v)]))
                        .collect::<Vec<_>>();
                        let at =
                            paged_flash::paged_flash_launch_config(m, per_seat as u32, q_heads)
                                .ok_or("paged flash launch")?;
                        flash.launch(at.grid, at.block, 0, &args, Some(stream))?;
                    } else if let Some(fd) = flash_decode {
                        quantised = PassAttention {
                            runs: None,
                            stream,
                            fd,
                            target: target_of(&self.card)?,
                            q: &b.q,
                            table: &io.table,
                            table_blocks: max_blocks,
                            lens: &io.lens,
                            work: &b.flash_work,
                            out: &b.attn_out,
                            gate: None,
                            q_heads,
                            kv_heads,
                            head_dim,
                            m,
                            tokens_per: per_seat as u32,
                            pass_firsts: &self.pass_firsts,
                            decode_grid: &self.decode_grid,
                            launched_grid: &self.launched_grid,
                            prompt_tiles: per_seat > 1,
                            quantized: Some(QuantisedRows::Kquant([&b.xq, &b.xd, &b.xa])),
                            scale: 1.0 / (head_dim as f32).sqrt(),
                            cache_scales,
                            place: None,
                            select: None,
                            store: None,
                            slice: None,
                        }
                        .pass(k_pool, v_pool, ring, None)?;
                    } else {
                        return Err("an attention the engine does not hold".into());
                    }
                    Ok(())
                },
            )?;
            if append_only {
                return Ok(());
            }
            if !quantised {
                quantise(&b.attn_out, q_heads * head_dim, m)?;
            }
            let decode = per_seat == 1 && !prompt;
            // whether the projection leaves a partial the group sums before the norm
            let partial = match self
                .group
                .as_ref()
                .and_then(|rank| Some((rank, rank.gathered.as_ref()?)))
            {
                // a pair's decode rows: each rank's own columns of the whole projection, the partial sums all-reduced
                Some((rank, _)) if decode => {
                    let width = q_heads * head_dim;
                    window_product(&layer.out, (rank.rank as u32 * width, width), &b.proj, m)?;
                    true
                }
                // a pair's prompt rows: every rank's attended columns gathered as the codes the projection reads (each
                // rank's quantised 32-column groups are the whole row's), then the whole projection on every rank
                Some((rank, [codes, scales, sums])) => {
                    let width = q_heads * head_dim;
                    let fields = [
                        crate::engine::ColumnField {
                            own: &b.xq,
                            whole: codes,
                            bytes: width,
                        },
                        crate::engine::ColumnField {
                            own: &b.xd,
                            whole: scales,
                            bytes: width / 8,
                        },
                        crate::engine::ColumnField {
                            own: &b.xa,
                            whole: sums,
                            bytes: width / 8,
                        },
                    ];
                    rank.exchange
                        .borrow_mut()
                        .gather_columns(&fields, m, Some(stream))?;
                    products_of(&layer.out, [codes, scales, sums], &[&b.proj], &[], m)?;
                    false
                }
                _ => {
                    product(&layer.out, &b.proj, m)?;
                    self.group.is_some()
                }
            };
            if partial {
                sum_rms_quantise(&layer.ffn_norm, m)?;
            } else {
                rms_quantise(&b.x, Some(&b.proj), &layer.ffn_norm, m)?;
            }
            joined_products(&layer.gate_up, &[&b.gate_b, &b.up_b], m)?;
            let c = kquant_gemm::quantize_launch_config(layer.down.k, m).map_err(fail)?;
            kernels.silu_quant.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&b.gate_b),
                    Arg::Ptr(&b.up_b),
                    Arg::Ptr(&b.xq),
                    Arg::Ptr(&b.xd),
                    Arg::Ptr(&b.xa),
                    Arg::U32(layer.down.k),
                    Arg::U32(m),
                ],
                Some(stream),
            )?;
            // the down projection's partial is summed by the norm that reads it (the next layer's or the output norm)
            product(&layer.down, &b.proj, m)?;
            pending = true;
        }
        // A prompt pass needs the head of each seat's last row alone; a decode step (one row a seat) of every row.
        let head_m = if per_seat > 1 {
            if pending {
                all_reduce(&b.proj, m)?;
                add(&b.x, &b.proj, m * hidden)?;
            }
            let seats = m / per_seat as u32;
            let n = seats * hidden;
            kernels.gather_last.launch(
                l1(n),
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(&b.x),
                    Arg::Ptr(&b.h_last),
                    Arg::U32(per_seat as u32),
                    Arg::U32(hidden),
                    Arg::U32(n),
                ],
                Some(stream),
            )?;
            rms_quantise(&b.h_last, None, &llama.output_norm, seats)?;
            seats
        } else {
            if pending {
                sum_rms_quantise(&llama.output_norm, m)?;
            } else {
                rms_quantise(&b.x, None, &llama.output_norm, m)?;
            }
            m
        };
        product(&llama.head, &io.logits, head_m)?;
        // the model's suppressed tokens out of every row the head answered, before any pick reads one (ABI 85)
        if let Some(mask) = self.suppressed.as_ref() {
            mask.apply(&io.logits, head_m, stream)?;
        }
        Ok(())
    }
}

/// **The dense engine as the pool device's engine** (ADR-0069: one device for every NVIDIA engine whose pool is growable):
/// its pools every attention layer's keys then its values, the kernels' own block, no scratch block (a decode graph a row
/// count, no padded row), and where it streams the host store's chunks past its card blocks.
impl DenseEngine {
    /// **This engine's card transfer lent for one word** (its card, its compute stream, where its blocks lie now).
    pub(crate) fn card_transfer(&mut self) -> crate::engine::transfer::CardLender<'_> {
        let resolve = crate::engine::pool_device::resolve_of(&*self);
        crate::engine::transfer::CardLender {
            transfer: &mut self.transfer,
            card: &self.card,
            compute: &self.stream,
            resolve,
        }
    }
}

impl crate::engine::tier_store::OneDepthEngine for DenseEngine {
    fn tier_card(&self) -> &Arc<Card> {
        &self.card
    }

    fn tier_transfer(&self) -> &crate::engine::transfer::TransferJobs {
        &self.transfer
    }

    fn tier_transfer_mut(&mut self) -> &mut crate::engine::transfer::TransferJobs {
        &mut self.transfer
    }

    fn tier_kv(&self) -> &KvStreamSide {
        &self.kv
    }

    fn tier_kv_mut(&mut self) -> &mut KvStreamSide {
        &mut self.kv
    }

    fn tier_limits(&self) -> &EngineLimits {
        &self.limits
    }

    fn tier_kv_heads(&self) -> u32 {
        self.program.kv_heads()
    }

    fn tier_head_dim(&self) -> u32 {
        self.program.head_dim()
    }

    fn tier_cached_layers(&self) -> usize {
        self.cached_layers()
    }

    fn tier_block_bytes(&self) -> usize {
        self.block_bytes_a_pool()
    }

    fn tier_resolve(&self) -> crate::engine::pool_device::NvidiaResolve {
        crate::engine::pool_device::resolve_of(self)
    }

    fn tier_enable_streaming(
        &mut self,
        total_blocks: usize,
        ring_slots: u32,
        part_rows: u32,
    ) -> R<()> {
        self.enable_streaming(total_blocks, ring_slots, part_rows, false)
    }
}

impl crate::engine::pool_device::PoolEngine for DenseEngine {
    fn pool_maps(&self) -> &[crate::driver::GrowableBuffer] {
        &self.pool_maps
    }

    fn pool_maps_mut(&mut self) -> &mut [crate::driver::GrowableBuffer] {
        &mut self.pool_maps
    }

    fn pool_block_size(&self) -> usize {
        self.block_bytes_a_pool()
    }

    fn card_pool_blocks(&self) -> usize {
        self.card_blocks()
    }

    fn pool_frontier(&self) -> usize {
        self.mapped_blocks
    }

    fn set_pool_frontier(&mut self, blocks: usize) {
        self.mapped_blocks = blocks;
    }

    fn maps_its_pool(&self) -> bool {
        !self.pool_maps.is_empty()
    }

    fn pool_card(&self) -> &Card {
        &self.card
    }

    fn pool_stream(&self) -> &Stream {
        &self.stream
    }

    fn transfer_parts(&mut self) -> (&mut crate::engine::transfer::TransferJobs, &Stream) {
        (&mut self.transfer, &self.stream)
    }

    fn row_blocks(&self) -> usize {
        self.limits.max_blocks
    }

    fn write_row(&mut self, seat: usize, row: &[u32]) -> Result<(), EngineError> {
        self.write_table_row(seat, row)
    }

    fn kv_pools(&self) -> Vec<[&DeviceBuffer; 2]> {
        self.pools
            .iter()
            .map(|[k_pool, v_pool]| [k_pool, v_pool])
            .collect()
    }

    fn holds_scratch_block(&self) -> bool {
        false
    }

    /// A host store's chunks; none where the store is the tier (its ids are the tier's, answered by its queue).
    fn pool_store_spots(&self) -> Option<crate::engine::pool_device::StoreSpots> {
        if !self.streams_a_host_store() {
            return None;
        }
        crate::engine::pool_device::store_spots_of(&self.kv)
    }

    fn streams_a_store(&self) -> bool {
        self.streams_a_host_store()
    }

    fn store_is_the_tier(&self) -> bool {
        Self::store_is_the_tier(self)
    }

    fn deep_geometry(&self) -> Option<Arc<tenta_pool_runtime::KvDiskGeometry>> {
        self.transfer.deep_geometry()
    }

    fn deep_lost(&self) -> bool {
        self.transfer.deep_lost()
    }

    fn tier_staging(&self) -> Option<tenta_pool_runtime::TierStaging> {
        self.transfer.tier_staging()
    }

    fn store_chunk(&self, index: usize) -> Option<&crate::driver::PinnedBuffer> {
        crate::engine::pool_device::store_chunk_of(&self.kv, index)
    }

    fn register_store_extent(&mut self, index: u32) -> crate::plugin::error::NvidiaResult<bool> {
        crate::engine::pool_device::store_extent_of(&self.kv, index)
    }
}

#[cfg(test)]
mod tests {

    /// **A row's run word names its offset and the rows left in its seat's run** (`run_words`): a seat's rows at
    /// consecutive positions are one run, a seat named again at a later position or after another seat begins a new one.
    #[test]
    fn a_rows_run_word_names_its_place_in_its_seats_run() {
        let rows: Vec<StepRow> = [
            (0, 10),
            (0, 11),
            (0, 12),
            (1, 5),
            (2, 7),
            (2, 8),
            (2, 10),
            (0, 13),
        ]
        .into_iter()
        .map(|(slot, position)| StepRow {
            slot,
            token: 1,
            position,
        })
        .collect();
        let words = super::run_words(&rows);
        let split: Vec<(u32, u32)> = words.iter().map(|w| (w & 0xffff, w >> 16)).collect();
        assert_eq!(
            split,
            [
                (0, 3),
                (1, 2),
                (2, 1),
                (0, 1),
                (0, 2),
                (1, 1),
                (0, 1),
                (0, 1)
            ]
        );
        assert_eq!(super::run_words(&rows[..1]), [1 << 16]);
    }
    /// **A dense engine's graph set keeps the wait of a set nothing prices** (TF-P02-104, 2026-11-16): the working set
    /// does not charge the dense engine's graphs, so a count records only after its eager steps, never at first use.
    ///
    /// **Mutation.** Build the dense set priced: the row fails.
    #[test]
    fn a_dense_engines_graph_set_is_not_priced() {
        let set = super::dense_graph_set();
        assert!(!set.is_priced());
        assert_eq!(set.budget(), super::DENSE_GRAPH_COUNTS);
    }
    use super::*;
    use crate::engine::KQuantWeight;
    use crate::weight_fill::{RowLayout, UnitTransform};

    fn bielik_7b() -> DenseShape {
        DenseShape {
            layers: 40,
            hidden: 4096,
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e6,
            eps: 1.0e-5,
            feed_forward: 11_264,
            vocabulary: 32_128,
        }
    }

    /// **The step buffers are priced as the build allocates them on the card's target**: Bielik 7B at a served GB10
    /// start's limits (1,024 rows, 2,049 blocks a seat, 128 seats) holds **292,421,632 bytes of step buffers on sm_121a**:
    /// its build's count of 2026-11-26 (407,568,384, `evidence/TF-P02-104/gb10-dense-vram-parts-20261126.md`) less the
    /// logits of the 896 rows past [`crate::engine::PASS_LOGIT_ROWS`] (115,146,752, since 2026-12-08); the widest target's
    /// attention workspace, the figure `working_bytes` names for any card, is larger.
    /// **Mutations caught:** the widest target's workspace on every card (the figure before, 88.7 MB over the count); the
    /// seats' host-side block tables priced on the card.
    #[test]
    fn the_step_buffers_are_priced_as_the_build_allocates_them_on_its_target() {
        let shape = bielik_7b();
        let limits = EngineLimits {
            seats: 128,
            pool_blocks: 38_534,
            max_blocks: 2_049,
            max_rows: 1_024,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let on = |target| {
            crate::engine::held::held_bytes(shape.step_buffer_sizes(&limits, target), true)
        };
        assert_eq!(on(Some(Target::Sm121a)), 292_421_632);
        assert!(on(None) > on(Some(Target::Sm121a)));
        assert_eq!(
            shape.working_bytes(&limits),
            shape.step_buffer_sizes(&limits, None).iter().sum::<u64>()
        );
    }

    /// A pool block of the 7B model is 16 positions of 8 key and 8 value heads of 128 f16 a layer, over 40 layers.
    #[test]
    fn the_kv_block_and_the_refusal_name_the_declared_figures() {
        let shape = bielik_7b();
        assert_eq!(shape.kv_block_bytes_per_layer(), 2 * 8 * 16 * 128 * 2);
        assert_eq!(shape.kv_block_bytes(), 40 * 65_536);
        let limits = EngineLimits {
            seats: 32,
            pool_blocks: 10_000,
            max_blocks: 64,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let message = dense_out_of_memory(&shape, &limits, 25_000_000_000);
        assert!(message.contains(&format!(
            "{} bytes beside the weights",
            shape.working_bytes(&limits)
        )));
        assert!(message.contains(&format!(
            "{} bytes of KV pool for 10000 blocks",
            10_000 * shape.kv_block_bytes()
        )));
        assert!(message.contains("holds 25000000000 bytes in all"));
        assert!(shape.working_bytes(&limits) > 256 * shape.row_bytes());
    }

    /// A source that answers every matrix as the ggml rows it was given (the resident `amd-dense-native` planes
    /// are these rows byte for byte) and every norm as its f32 bytes.
    struct Rows {
        q6: bool,
        raw: Vec<u8>,
        k: u32,
        n: u32,
        norm: Vec<u8>,
    }

    impl WeightSource for Rows {
        fn scalar(&mut self, _name: &str) -> R<Option<f32>> {
            Ok(None)
        }
        fn mxfp4(&mut self, name: &str) -> R<crate::engine::Mxfp4Weight> {
            Err(EngineError(format!("{name}: no MXFP4 here")))
        }
        fn kind(&mut self, name: &str) -> R<WeightKind> {
            match name {
                "q8" => Ok(WeightKind::Q8),
                _ if self.q6 => Ok(WeightKind::Q6K),
                _ => Ok(WeightKind::Q4K),
            }
        }
        fn kquant(&mut self, _name: &str) -> R<KQuantWeight> {
            Ok(KQuantWeight {
                raw: self.raw.clone(),
                k: self.k,
                n: self.n,
            })
        }
        fn bf16(&mut self, name: &str) -> R<Vec<u8>> {
            Err(EngineError(format!("{name}: no BF16 here")))
        }
        fn f32s(&mut self, _name: &str) -> R<Vec<u8>> {
            Ok(self.norm.clone())
        }
    }

    fn rows(q6: bool, k: u32, n: u32) -> Rows {
        let block = if q6 { 210 } else { 144 };
        Rows {
            q6,
            raw: (0..n as usize * (k as usize / 256) * block)
                .map(|i| (i * 7 + i / 251) as u8)
                .collect(),
            k,
            n,
            norm: vec![0; 4],
        }
    }

    /// The rows `source` answers for `name`, transformed as the cut's destination transforms them.
    fn filled(source: &mut Rows, name: &str) -> R<(bool, u32, u32, Vec<u8>)> {
        let (q6, k, n) = kquant_plan(source, name)?;
        let transform = UnitTransform {
            layout: RowLayout::Rows,
            product: tiles_of(q6, k),
        };
        let raw = source.kquant(name)?.raw;
        let tiles = transform.of_units(0, &raw, None)?.data.ok_or("no codes")?.1;
        if tiles.len() != kquant_bytes(q6, k, n) {
            return Err(EngineError(format!("{name} is not its planned bytes")));
        }
        Ok((q6, k, n, tiles.into_owned()))
    }

    /// A source's ggml rows reach the product as `repack_q4k` / `repack_q6k` of exactly those bytes, so a
    /// resident plane that holds the GGUF bytes loads the same matrix as the file: the cut plans the matrix from its
    /// kind and shape, and its destination's transform of the rows is the whole repack.
    #[test]
    fn a_sources_rows_are_repacked_as_the_files() {
        for q6 in [false, true] {
            let mut source = rows(q6, 512, 32);
            let raw = source.raw.clone();
            let (is_q6, k, n, tiles) = filled(&mut source, "blk.0.attn_v.weight").unwrap();
            let expected = if q6 {
                kquant_gemm::repack_q6k(&raw, 32, 512)
            } else {
                kquant_gemm::repack_q4k(&raw, 32, 512)
            };
            assert_eq!((is_q6, k, n), (q6, 512, 32));
            assert_eq!(tiles, expected);
        }
    }

    /// Another format and a width not a whole number of blocks are refused by the plan; rows of another length are
    /// refused by the destination's transform or found short of the planned bytes.
    #[test]
    fn a_source_of_the_wrong_size_or_format_is_refused() {
        let mut short = rows(false, 512, 32);
        short.raw.truncate(short.raw.len() - 288);
        assert!(filled(&mut short, "m").is_err());
        let mut q4_as_q6 = rows(false, 512, 32);
        q4_as_q6.q6 = true;
        assert!(filled(&mut q4_as_q6, "m").is_err());
        let mut ragged = rows(false, 512, 32);
        ragged.k = 300;
        assert!(kquant_plan(&mut ragged, "m").is_err());
        assert!(kquant_plan(&mut rows(false, 512, 32), "q8").is_err());
    }

    /// The shape of plain fields is checked as the GGUF's is.
    #[test]
    fn a_shape_of_plain_fields_is_checked() {
        assert!(bielik_7b().check().is_ok());
        let mut odd = bielik_7b();
        odd.kv_heads = 5;
        assert!(odd.check().is_err());
        let mut empty = bielik_7b();
        empty.vocabulary = 0;
        assert!(empty.check().is_err());
    }

    /// **A Gemma 4 `Q4_0` product of eight tokens or fewer takes the two-warp tile on sm_86** from two tokens where it has
    /// at most 1,024 rows or its contraction is at most five quarters of its rows, and from three where its contraction
    /// is at most twice its rows; a wider product of a longer contraction, one token and every other card keep the
    /// matrix-vector build.
    ///
    /// **Mutation.** Take the tile at one token, or for E4B's `ffn_down` (10240 -> 2560): a row fails.
    #[test]
    fn a_gemma_decode_product_takes_the_tile_where_it_was_measured_faster() {
        // (k, n): E4B's gate, query, key and input gate, E2B's query and input gate, E4B's output; then E4B's wide
        // output and E2B's output; then E4B's and E2B's down
        for m in 2..=8 {
            for (k, n) in [
                (2560, 10240),
                (2560, 2048),
                (2560, 512),
                (2560, 256),
                (1536, 2048),
                (1536, 256),
                (2048, 2560),
            ] {
                assert_eq!(
                    q40_decode_tiling(Target::Sm86, k, n, m),
                    Some((2, 1)),
                    "{k}x{n} m={m}"
                );
            }
        }
        assert_eq!(q40_decode_tiling(Target::Sm86, 4096, 2560, 2), None);
        assert_eq!(q40_decode_tiling(Target::Sm86, 2048, 1536, 2), None);
        for m in 3..=8 {
            assert_eq!(
                q40_decode_tiling(Target::Sm86, 4096, 2560, m),
                Some((2, 1)),
                "m={m}"
            );
            assert_eq!(
                q40_decode_tiling(Target::Sm86, 2048, 1536, m),
                Some((2, 1)),
                "m={m}"
            );
        }
        for m in 1..=8 {
            assert_eq!(
                q40_decode_tiling(Target::Sm86, 10240, 2560, m),
                None,
                "m={m}"
            );
            assert_eq!(
                q40_decode_tiling(Target::Sm86, 6144, 1536, m),
                None,
                "m={m}"
            );
            assert_eq!(
                q40_decode_tiling(Target::Sm89, 2560, 10240, m),
                None,
                "m={m}"
            );
            assert_eq!(
                q40_decode_tiling(Target::Sm121a, 2560, 10240, m),
                None,
                "m={m}"
            );
        }
        for (k, n) in [(2560, 10240), (2560, 512), (256, 2560)] {
            assert_eq!(q40_decode_tiling(Target::Sm86, k, n, 1), None, "{k}x{n}");
        }
    }

    /// The narrow decode products (keys and values, 1024 rows) take the chained kernel up to sixteen tokens and two
    /// one-group warps a block up to 32; 4096 rows two warps a block; the wide ones and every product past 32 tokens
    /// keep the measured tiling.
    #[test]
    fn narrow_decode_products_take_the_chained_kernel_or_one_group_warps() {
        for m in [1, 8, 9, 16] {
            assert!(dense_chained(1024, m), "{m}");
            assert!(!dense_chained(4096, m), "{m}");
        }
        assert!(!dense_chained(1024, 17));
        assert_eq!(
            dense_tiling(Target::Sm86, 1024, 1, DENSE_MIN_BLOCKS),
            (1, 1)
        );
        assert_eq!(
            dense_tiling(Target::Sm86, 1024, 17, DENSE_MIN_BLOCKS),
            (2, 1)
        );
        assert_eq!(
            dense_tiling(Target::Sm86, 1024, 32, DENSE_MIN_BLOCKS),
            (2, 1)
        );
        assert_eq!(
            dense_tiling(Target::Sm86, 4096, 1, DENSE_MIN_BLOCKS),
            (2, 1)
        );
        assert_eq!(
            dense_tiling(Target::Sm86, 2048, 1, DENSE_MIN_BLOCKS),
            (1, 1)
        );
        assert_eq!(
            dense_tiling(Target::Sm86, 11_264, 1, DENSE_MIN_BLOCKS),
            (2, 1)
        );
        // an Ada card takes one warp a block for the FFN's 448 blocks too, an Ampere card does not
        assert_eq!(dense_min_blocks((8, 6)), DENSE_MIN_BLOCKS);
        assert_eq!(dense_min_blocks((8, 9)), DENSE_MIN_BLOCKS_ADA);
        assert_eq!(
            dense_tiling(Target::Sm86, 14_336, 1, dense_min_blocks((8, 9))),
            (1, 1)
        );
        assert_eq!(
            dense_tiling(Target::Sm86, 14_336, 1, dense_min_blocks((8, 6))),
            (2, 1)
        );
        assert_eq!(
            dense_tiling(Target::Sm86, 4096, 9, DENSE_MIN_BLOCKS),
            kquant_gemm::product_tiling(Target::Sm86, 9)
        );
        assert_eq!(
            dense_tiling(Target::Sm86, 1024, 33, DENSE_MIN_BLOCKS),
            (4, 4)
        );
        assert_eq!(
            dense_tiling(Target::Sm86, 1024, 256, DENSE_MIN_BLOCKS),
            (4, 4)
        );
        for m in [1, 8, 9, 16, 17, 32, 33, 256] {
            for n in [1024, 4096, 11_264, 32_128] {
                for blocks in [DENSE_MIN_BLOCKS, DENSE_MIN_BLOCKS_ADA] {
                    assert!(
                        DENSE_TILINGS.contains(&dense_tiling(Target::Sm86, n, m, blocks)),
                        "{n} {m}"
                    );
                }
            }
        }
    }

    /// **Every tiling a `Q4_0` tile product takes is one Gemma 4's program loads, and the program loads none it never
    /// takes**: [`q40_tiling`] past eight tokens on the served product widths, on every target and code width, answers only
    /// tilings of [`q40_tilings`], and over the targets every one of them; above [`Q40_PROMPT_ROWS`] tokens it answers
    /// [`Q40_PROMPT_TILING`].
    ///
    /// **Mutation.** Leave a tiling out of [`Q40_TILINGS`], add one no rule takes, answer the default tiling above 512
    /// tokens, or the GB10's prompt tiling for an affine matrix: this fails.
    #[test]
    fn every_q40_tiling_is_one_the_program_loads_and_none_is_loaded_unused() {
        let mut taken = std::collections::BTreeSet::new();
        for (target, bits) in [Target::Sm86, Target::Sm89, Target::Sm121a]
            .into_iter()
            .flat_map(|target| [0, 4, 8].map(|bits| (target, bits)))
        {
            for n in [256, 1536, 2048, 4096, 6144, 12_288, 21_504] {
                for m in 9..=2048 {
                    let tiling = q40_tiling(target, bits, n, m);
                    assert!(
                        q40_tilings(target, bits).any(|loaded| loaded == tiling),
                        "{target:?} bits={bits} n={n} m={m}: {tiling:?}"
                    );
                    taken.insert(tiling);
                }
            }
        }
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for (k, n) in [(2560, 10240), (2560, 512), (4096, 2560), (1536, 2048)] {
                for m in 1..=8 {
                    if let Some(tiling) = q40_decode_tiling(target, k, n, m) {
                        assert!(Q40_TILINGS.contains(&tiling), "{target:?} {k}x{n} m={m}");
                    }
                }
            }
        }
        assert_eq!(taken, q40_tilings(Target::Sm121a, 0).collect());
        assert_eq!(q40_tiling(Target::Sm86, 0, 1536, 513), Q40_PROMPT_TILING);
        assert_eq!(q40_tiling(Target::Sm86, 0, 1536, 512), (4, 4));
        assert_eq!(
            [9, 16, 17, 32].map(|m| q40_tiling(Target::Sm121a, 0, 21_504, m)),
            [(1, 1), (1, 1), (2, 2), (2, 2)]
        );
        for m in [GB10_Q40_PROMPT_ROWS + 1, Q40_PROMPT_ROWS] {
            let of = |bits, n| q40_tiling(Target::Sm121a, bits, n, m);
            assert_eq!(of(0, GB10_Q40_PROMPT_WIDTH), GB10_Q40_PROMPT_TILING);
            assert_ne!(of(0, GB10_Q40_PROMPT_WIDTH - 16), GB10_Q40_PROMPT_TILING);
            assert_ne!(of(4, 21_504), GB10_Q40_PROMPT_TILING);
            assert_ne!(of(8, 21_504), GB10_Q40_PROMPT_TILING);
        }
        let around = [GB10_Q40_PROMPT_ROWS, Q40_PROMPT_ROWS + 1];
        assert_eq!(
            around.map(|m| q40_tiling(Target::Sm121a, 0, 21_504, m)),
            [(4, 4), Q40_PROMPT_TILING]
        );
    }
}
