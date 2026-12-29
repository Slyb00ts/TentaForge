// =============================================================================
// File: engine.rs
// Description: The Qwen 3.8 (qwen35 hybrid, MXFP4 W4A4) forward pass on one CUDA card through this backend's own
//              kernels: resident weights, per-seat recurrent state, one shared paged FP16 KV pool addressed by the
//              block-table rows the caller writes, and a step over any number of rows (decode rows of many seats,
//              or a prefill chunk of consecutive tokens of one seat). A decode row's logits are bit-identical to its
//              single-token step whatever else is in the call (`examples/batch_step.rs` checks it), and a prompt
//              row's to the same row in a prompt pass of any width (its recurrence in 16-token groups of absolute
//              position, `delta_group_f32`; a token is a prompt token or a decode token, never both). A decode step
//              replays the CUDA graph recorded on the first step of its row count (under the kernel profile every
//              kernel launches directly).
// Example: let mut engine = Engine::from_gguf(&card, &mut file, EngineLimits { seats: 4, pool_blocks: 64, max_blocks: 16, max_rows: 32, verify_lanes: 4 })?;
// =============================================================================

// The step body binds the engine's buffers by reference once and passes them on as the examples did.
#![allow(clippy::needless_borrow)]

use std::sync::Arc;

mod dflash;
pub(crate) use dflash::RawDraft;
pub(crate) mod graphs;
pub(crate) mod halved_pass;
mod images;
mod lane;
mod overlap_probe;
pub(crate) mod pages;
mod ring_pool;
pub use images::PassImages;
pub(crate) mod copy_queue;
pub(crate) mod deep_store;
#[cfg(test)]
mod delta_probe;
pub(crate) mod held;
pub(crate) mod kv_stream;
pub(crate) mod pass_attention;
pub(crate) mod pool_device;
#[cfg(test)]
mod prompt_class_tests;
pub(crate) mod prompt_cut;
mod prompt_return;
mod runs;
pub(crate) mod staged_reads;
pub(crate) mod tier_store;
pub(crate) mod transfer;
pub(crate) mod transfer_ranks;
mod verify;
pub(crate) use dflash::ring_room_asked;
pub(crate) use dflash::take_ring_room;
pub(crate) use dflash::{
    DFLASH_CONTEXT_POSITIONS, DFLASH_RING_POSITIONS, DrafterShare, dflash_follow_seats,
};
pub use dflash::{
    DFLASH_MAX_REQUESTS, DraftSeat, dflash_device_bytes, dflash_fixed_device_bytes,
    dflash_group_device_bytes, dflash_host_bytes, dflash_pool_rings, dflash_ring_bytes,
    dflash_ring_record_bytes, dflash_sealed_image_bytes, merge_candidates, pass_graph_bytes,
    shared_dflash_device_bytes, shared_dflash_seat_record_bytes,
};
pub use graphs::{
    DECODE_GRAPH_MARGIN, GRAPH_ATTENTION_LAYER_NODES, GRAPH_BASE_BYTES, GRAPH_DRAFTER_LAYER_NODES,
    GRAPH_ESTIMATE_PERCENT, GRAPH_HEAD_NODES, GRAPH_LINEAR_LAYER_NODES, GRAPH_NODE_BYTES,
    GRAPH_RECORD_AFTER_STEPS, GRAPH_SPARE_COUNTS, GRAPH_WARMUP_ROWS, PADDED_COUNTS,
    PADDING_BOUND_PERCENT, RANK_GRAPH_ATTENTION_LAYER_NODES, RANK_GRAPH_HEAD_NODES,
    RANK_GRAPH_LINEAR_LAYER_NODES, SM86_GRAPH_BASE_BYTES, SM86_GRAPH_NODE_BYTES,
    SM121A_GRAPH_CHUNK_BYTES, decode_graph_nodes, drafter_pass_graph_nodes, graph_budget_counts,
    graph_bytes_of_nodes, graph_fits, graph_set_budget, graphs_enabled, group_warm_counts,
    measured_estimate, padded_rows, sm86_graph_bytes, warm_counts, warm_graph_rows, warm_rows_of,
};
pub(crate) use graphs::{GraphWeights, sm121a_graph_bytes};
pub(crate) use held::held_allocations;
pub use held::held_bytes;
pub(crate) use held::step_zeros;
pub use held::weights_on_card_bytes;
pub(crate) use prompt_return::PromptReturn;
pub use runs::{MIXED_ROW_QUANTUM, MixedRun};
pub use verify::{
    ALLOCATION_GRANULE, SpeculativeRun, VERIFY_LANES, VERIFY_LANES_ARE_RECORDS, VERIFY_MAX_TOKENS,
    VERIFY_PASS_ROWS, VERIFY_SAVED_SETS, honoured_verify_lanes, verify_bytes, verify_fixed_bytes,
    verify_lane_record_bytes, verify_pass_rows, verify_working_bytes,
};

use crate::driver::{
    Arg, Card, DeviceBuffer, Event, Function, GrowableBuffer, LoadedModule, Stream,
};
use crate::emitter::kernels::{
    argmax, attention, attention_prep, bf16_gemm, delta_group, elementwise, embedding_gather,
    greedy_pick, imrope, kquant_gemm, kv_e4m3, mxfp4_gemm, mxfp4_gemm_s8, mxfp4_quantize,
    paged_flash, paged_flash_decode, paged_flash_split, q8_gemm, recurrence, recurrence_runs,
    rms_norm, rotary,
};
use crate::kernel::Target;
use crate::loader::{GgufFile, f32_values, split_mxfp4};
use crate::row_staging::TableRuns;
use crate::weight_fill::{EngineCut, Pull, WeightFill, WeightForm};
use lane::SideLane;
use tenta_cache::one_budget::PoolMode;

/// Why the engine could not load or step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineError(pub String);

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EngineError {}

impl From<crate::driver::DriverError> for EngineError {
    fn from(e: crate::driver::DriverError) -> Self {
        Self(format!("{e:?}"))
    }
}

impl From<String> for EngineError {
    fn from(e: String) -> Self {
        Self(e)
    }
}

impl From<&str> for EngineError {
    fn from(e: &str) -> Self {
        Self(e.to_string())
    }
}

type R<T> = Result<T, EngineError>;

/// **Whether a build's error is the card having no memory for one of its buffers**: the driver's out-of-memory
/// answer to an allocation, or the room pre-check of a small buffer's map into its reservation
/// (`GrowableBuffer::map_beside`). One predicate for every engine that names its declared sizes in that refusal. An
/// [`EngineError`] is its sentence, so this reads the two sentences the driver layer writes.
pub(crate) fn ran_out_of_memory(error: &EngineError) -> bool {
    error.0.contains("CUDA_ERROR_OUT_OF_MEMORY")
        || error.0.contains(crate::driver::ROOM_PRECHECK_SHORT)
}

pub(crate) fn fail<E: std::fmt::Debug>(e: E) -> EngineError {
    EngineError(format!("{e:?}"))
}

/// **Fills `window` with the bytes `offset..offset + window.len()` of a page made of `parts` laid end to end** (each
/// entry a part's length), asking `read(part, from, into)` for exactly the bytes of part `part` from its byte `from`
/// that the window overlaps, in page order: a page is read a window at a time with no page-sized buffer.
///
/// # Errors
/// A window that ends past the page, or what `read` refuses.
pub(crate) fn read_page_window(
    parts: &[usize],
    offset: usize,
    window: &mut [u8],
    mut read: impl FnMut(usize, usize, &mut [u8]) -> R<()>,
) -> R<()> {
    let total = parts
        .iter()
        .try_fold(0_usize, |sum, part| sum.checked_add(*part))
        .ok_or_else(|| EngineError("a page too large to address".into()))?;
    let end = offset
        .checked_add(window.len())
        .filter(|end| *end <= total)
        .ok_or_else(|| EngineError("a window past the page".into()))?;
    let mut at = 0_usize;
    for (part, &len) in parts.iter().enumerate() {
        let (from, upto) = (offset.max(at), end.min(at + len));
        if from < upto {
            read(part, from - at, &mut window[from - offset..upto - offset])?;
        }
        at += len;
        if at >= end {
            break;
        }
    }
    Ok(())
}

/// The sizes the host fixes at load: seats (recurrent state slots), pool blocks (16 positions each), block-table
/// entries a seat may use, the most rows one step carries, and the verify lanes: the shadow copies of a seat's
/// recurrent state the seats share, one held by each multi-token run from its verify to its commit or cancel (zero:
/// the host never verifies; see [`honoured_verify_lanes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineLimits {
    pub seats: usize,
    pub pool_blocks: usize,
    pub max_blocks: usize,
    pub max_rows: usize,
    pub verify_lanes: usize,
    /// The recurrent state pages of a hybrid engine; zero means one page a seat.
    pub state_pages: usize,
    /// What the attention products accumulate in, where a compute-precision plan names it; `None` is the architecture's own
    /// ([`paged_flash_decode::FlashSplitRule::accumulate`]).
    pub attention_accumulate: Option<paged_flash::AttentionAccumulate>,
}

/// **How far past the live top the mapped pool may stand before its tail is given back** (the Apple GPU's figure, 256
/// blocks), and so a pool's extent: a trim unmaps and a later growth maps again, so a release that leaves a few blocks
/// above the live top keeps them.
pub(crate) const TRIM_BLOCKS: usize = 256;

/// The refusal of a block-table row that names blocks the one-budget pool cannot map: the card's free memory is spent.
pub const POOL_FULL: &str = "the pool's budget is spent: no memory to map for the blocks";

/// A pool of `bytes`: a plain allocation, or in the one-budget mode a reservation of that size with only the scratch
/// block (the last of `bytes / block_bytes`) mapped; the buffer a kernel reads is the same either way.
fn pool_buffer(
    card: &Arc<Card>,
    bytes: usize,
    block_bytes: usize,
    one_budget: bool,
    maps: &mut Vec<GrowableBuffer>,
) -> R<DeviceBuffer> {
    if !one_budget {
        return zeros(card, bytes);
    }
    let mut pool = reserve_pool(card, bytes, block_bytes)?;
    pool.map(bytes - block_bytes, block_bytes).map_err(fail)?;
    let view = pool.buffer();
    maps.push(pool);
    Ok(view)
}

/// **A one-budget pool's reservation of `bytes` in blocks of `block_bytes`**: whole extents of the trim's step (what a trim
/// past the live top gives back at once), as many as the table counts ([`pool_device::pool_reservation`]).
pub(crate) fn reserve_pool(
    card: &Arc<Card>,
    bytes: usize,
    block_bytes: usize,
) -> R<GrowableBuffer> {
    let granule = card.growable_granule().map_err(fail)?;
    let (extent, _) = pool_device::pool_extent(block_bytes, granule);
    card.reserve_growable(
        pool_device::pool_reservation(bytes.max(16), block_bytes, granule),
        extent,
    )
    .map_err(fail)
}

/// **Maps every one-budget pool of `maps` through block `top`** (`block` bytes a block of each), from the `mapped`
/// frontier, all of them or none: the dense engine's and VoxCPM2's keys and values, each a reservation per layer, mapped
/// as the table rows name blocks. [`POOL_FULL`] where the card or its ledger has no room.
///
/// # Errors
/// [`POOL_FULL`], or a driver refusal.
pub(crate) fn map_pools_through(
    card: &Arc<Card>,
    maps: &mut [GrowableBuffer],
    mapped: &mut usize,
    top: usize,
    block: usize,
) -> R<()> {
    if top <= *mapped {
        return Ok(());
    }
    let (from, len) = (*mapped * block, (top - *mapped) * block);
    let granule = maps[0].granule();
    let free = card.free_memory().map_err(fail)?;
    let per_pool = (from + len).div_ceil(granule) * granule - from.div_ceil(granule) * granule;
    if (per_pool * maps.len()) as u64 > free {
        return Err(EngineError(crate::engine::POOL_FULL.into()));
    }
    for index in 0..maps.len() {
        if let Err(error) = maps[index].map_beside(from, len, free) {
            // the failed pool too: a map whose runs were made and whose zeroing failed keeps them as its last map
            for done in &mut maps[..=index] {
                // a rollback's unmap the driver refuses (its wait refused inside a capture) leaves the granules
                // mapped and charged: room held until a later map takes them or a trim gives them back; said
                if let Err(refused) = done.undo_last_map() {
                    eprintln!(
                        "tenta-backend-nvidia rollback_unmap=refused kept=mapped-and-charged refusal={refused:?}"
                    );
                }
            }
            if error.is_budget_short() || error.is_out_of_memory() {
                return Err(EngineError(crate::engine::POOL_FULL.into()));
            }
            return Err(fail(error));
        }
    }
    *mapped = top;
    Ok(())
}

/// A recurrent arena of `bytes`: a plain allocation, or in the one-budget mode a reservation with nothing mapped; a page is
/// mapped when a seat takes it.
fn arena_buffer(
    card: &Arc<Card>,
    bytes: usize,
    page_bytes: usize,
    one_budget: bool,
    maps: &mut Vec<GrowableBuffer>,
) -> R<DeviceBuffer> {
    if !one_budget {
        return zeros(card, bytes);
    }
    // an arena's unit is one seat's page: a page given back is unmapped as soon as no live page shares its granules
    let arena = card
        .reserve_growable(bytes.max(16), page_bytes)
        .map_err(fail)?;
    let view = arena.buffer();
    maps.push(arena);
    Ok(view)
}

/// The refusal of a seat that needs a recurrent state page when the pool holds none free (every page held by a seat).
pub const NO_STATE_PAGE: &str = "no free recurrent state page";
/// The refusal of a state page the pool holds free by count and the card or its ledger cannot map (a shortage of memory,
/// not of pages); it opens with [`NO_STATE_PAGE`], so a road that makes room for a page reads both.
pub const NO_STATE_PAGE_ROOM: &str = "no free recurrent state page: the card has no room to map it";

/// **The rows of logits an engine keeps, and so the rows of one decode call**: a fixed pass width that does not grow with
/// the seats; a step of more rows is cut into calls by the host of the engine (`plugin/serving.rs`).
pub const PASS_LOGIT_ROWS: usize = 128;

impl EngineLimits {
    /// **The recurrent state pages the engine allocates**: `state_pages`, at most one a seat; one a seat when zero.
    #[must_use]
    pub const fn pages(&self) -> usize {
        if self.state_pages == 0 || self.state_pages > self.seats {
            self.seats
        } else {
            self.state_pages
        }
    }

    /// **Rows of logits the engine keeps**: a decode step answers one row a seat and a verify call at most 64, and a
    /// prompt pass only each seat's last row, so a pass of many prompt rows needs no logits for the rest.
    #[must_use]
    pub const fn logit_rows(&self) -> usize {
        if PASS_LOGIT_ROWS < self.max_rows {
            PASS_LOGIT_ROWS
        } else {
            self.max_rows
        }
    }
}

/// One MXFP4 matrix as the kernels read it: `n` rows of `k` elements, the code bytes (`k / 2` a row) and the E8M0
/// scale bytes (`k / 32` a row), each in row order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mxfp4Weight {
    pub data: Vec<u8>,
    pub scale: Vec<u8>,
    pub k: u32,
    pub n: u32,
}

/// One NVFP4 matrix as the kernels read it: `n` rows of `k` elements, the code bytes (`k / 2` a row, group `g` of
/// sixteen elements the eight bytes `8 g ..`, element `j` in the low nibble of byte `j` and `j + 8` in the high) and the
/// E4M3 scale bytes (`k / 16` a row), each in row order, and the matrix's tensor scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Nvfp4Weight {
    pub data: Vec<u8>,
    pub scale: Vec<u8>,
    pub scale2: f32,
    pub k: u32,
    pub n: u32,
}

/// One Q8_0 matrix: `n` rows of `k` signed codes in row order and the `f32` scale of each block of 32.
#[derive(Clone, Debug, PartialEq)]
pub struct Q8Weight {
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
    pub k: u32,
    pub n: u32,
}

/// One FP8 E4M3 matrix: `n` rows of `k` codes in row order (never a NaN code) and the `f32` scale of each row.
#[derive(Clone, Debug, PartialEq)]
pub struct Fp8Weight {
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
    pub k: u32,
    pub n: u32,
}

/// One BF16 matrix: `n` rows of `k` BF16 values, row-major little-endian bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Bf16Weight {
    pub bytes: Vec<u8>,
    pub k: u32,
    pub n: u32,
}

/// One MLX affine matrix: unsigned codes (one byte each, row-major `n` by `k`) and one `f32` scale and bias for every
/// `group` columns of a row, `n * k / group` of each, row-major. A value is `scale * code + bias`.
#[derive(Clone, Debug, PartialEq)]
pub struct AffineWeight {
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
    pub biases: Vec<f32>,
    pub k: u32,
    pub n: u32,
    pub bits: u32,
    pub group: u32,
}

/// One Q4_K, Q5_K or Q6_K matrix: `n` rows of `k` elements in ggml's blocks (144, 176 or 210 bytes a 256), row
/// order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KQuantWeight {
    pub raw: Vec<u8>,
    pub k: u32,
    pub n: u32,
}

/// How a matrix of the model is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightKind {
    /// MXFP4: 32-element blocks under E8M0 scales (the W4A4 product over `scale_vec::2X`).
    Mxfp4,
    /// NVFP4: 16-element blocks under E4M3 scales and a tensor scale (`scale_vec::4X`).
    Nvfp4,
    /// Q8_0: 32-element blocks of signed bytes under `f16` scales (the integer product).
    Q8,
    /// BF16 rows (the activation rounded to BF16, the product on the BF16 matrix unit with `f32` accumulation).
    Bf16,
    /// FP8 E4M3 rows under one `f32` scale a row and activations in E4M3 under one scale a token (the FP8 product).
    Fp8,
    /// Q4_K: ggml's 256-element super-blocks of 4-bit codes (the integer product of the K-quant kernels).
    Q4K,
    /// Q5_K: ggml's 256-element super-blocks of 5-bit codes (the Q4_K sub-block scales and minima).
    Q5K,
    /// Q6_K: ggml's 256-element super-blocks of 6-bit codes.
    Q6K,
}

/// Where the engine's weights come from: a GGUF file ([`GgufSource`]) or a sealed resident arena. Tensors are
/// named as in the GGUF (`blk.0.attn_qkv.weight`, `token_embd.weight`, ...).
pub trait WeightSource {
    /// A matrix stored as MXFP4.
    ///
    /// # Errors
    /// An unknown tensor or one of another type.
    fn mxfp4(&mut self, name: &str) -> R<Mxfp4Weight>;
    /// How the matrix `name` is stored; MXFP4 unless the source says otherwise.
    ///
    /// # Errors
    /// An unknown tensor.
    fn kind(&mut self, _name: &str) -> R<WeightKind> {
        Ok(WeightKind::Mxfp4)
    }
    /// **A matrix's `k` (elements a row) and `n` (rows)**, as an engine cut before its weights arrive plans their
    /// buffers by; a vector's elements and one row. The default reads a matrix whole as its kind (an MXFP4 kind,
    /// the default's, tried as a K-quant first), so it answers no vector or BF16 table of a source that keeps the default
    /// kind; every source that serves (a GGUF file, a load's records, a tensor group's shard) answers from the
    /// tensors' shapes without reading them.
    ///
    /// # Errors
    /// An unknown tensor, or one the default cannot read.
    fn dims(&mut self, name: &str) -> R<(u32, u32)> {
        Ok(match self.kind(name)? {
            WeightKind::Nvfp4 => {
                let w = self.nvfp4(name)?;
                (w.k, w.n)
            }
            WeightKind::Q8 => {
                let w = self.q8(name)?;
                (w.k, w.n)
            }
            WeightKind::Fp8 => {
                let w = self.fp8(name)?;
                (w.k, w.n)
            }
            WeightKind::Bf16 => {
                let w = self.bf16_matrix(name)?;
                (w.k, w.n)
            }
            WeightKind::Mxfp4 => match self.kquant(name) {
                Ok(w) => (w.k, w.n),
                Err(_) => {
                    let w = self.mxfp4(name)?;
                    (w.k, w.n)
                }
            },
            WeightKind::Q4K | WeightKind::Q5K | WeightKind::Q6K => {
                let w = self.kquant(name)?;
                (w.k, w.n)
            }
        })
    }
    /// **An MLX affine matrix's `k`, `n` and group**, as a cut plans it. The default reads the matrix whole.
    ///
    /// # Errors
    /// What [`Self::affine`] refuses.
    fn affine_shape(&mut self, name: &str) -> R<(u32, u32, u32)> {
        let w = self.affine(name)?;
        Ok((w.k, w.n, w.group))
    }
    /// **An NVFP4 matrix's tensor scale** (its `.scale` companion, 1 where it has none), without its codes. The
    /// default reads the matrix whole.
    ///
    /// # Errors
    /// What [`Self::nvfp4`] refuses.
    fn nvfp4_scale2(&mut self, name: &str) -> R<f32> {
        Ok(self.nvfp4(name)?.scale2)
    }
    /// A matrix stored as NVFP4.
    ///
    /// # Errors
    /// An unknown tensor or one of another type; a source that does not hold NVFP4.
    fn nvfp4(&mut self, name: &str) -> R<Nvfp4Weight> {
        Err(EngineError(format!("{name}: this source holds no NVFP4")))
    }
    /// A matrix stored as Q8_0.
    ///
    /// # Errors
    /// An unknown tensor or one of another type; a source that does not hold Q8_0.
    fn q8(&mut self, name: &str) -> R<Q8Weight> {
        Err(EngineError(format!("{name}: this source holds no Q8_0")))
    }
    /// A matrix stored as FP8 E4M3 rows under a scale a row.
    ///
    /// # Errors
    /// An unknown tensor or one of another type; a source that does not hold FP8.
    fn fp8(&mut self, name: &str) -> R<Fp8Weight> {
        Err(EngineError(format!("{name}: this source holds no FP8")))
    }
    /// A matrix stored as BF16 rows.
    ///
    /// # Errors
    /// An unknown tensor or one of another type; a source that does not hold BF16 matrices.
    fn bf16_matrix(&mut self, name: &str) -> R<Bf16Weight> {
        Err(EngineError(format!(
            "{name}: this source holds no BF16 matrix"
        )))
    }
    /// Whether the matrix `name` is MLX affine.
    ///
    /// # Errors
    /// An unknown tensor.
    fn is_affine(&mut self, _name: &str) -> R<bool> {
        Ok(false)
    }
    /// A matrix stored as MLX affine.
    ///
    /// # Errors
    /// An unknown tensor or one of another type; a source that holds no affine matrix.
    fn affine(&mut self, name: &str) -> R<AffineWeight> {
        Err(EngineError(format!(
            "{name}: this source holds no MLX affine"
        )))
    }
    /// A matrix stored as Q4_K, Q5_K or Q6_K (its kind says which), as ggml's rows.
    ///
    /// # Errors
    /// An unknown tensor or one of another type; a source that does not hold K-quants.
    fn kquant(&mut self, name: &str) -> R<KQuantWeight> {
        Err(EngineError(format!("{name}: this source holds no K-quant")))
    }
    /// A BF16 tensor, row-major, little-endian bytes (the embedding and the head).
    ///
    /// # Errors
    /// An unknown tensor or one of another type.
    fn bf16(&mut self, name: &str) -> R<Vec<u8>>;
    /// An f32 tensor as little-endian bytes (norms, convolution taps, `ssm_a`, `dt_bias`).
    ///
    /// # Errors
    /// An unknown tensor or one of another type.
    fn f32s(&mut self, name: &str) -> R<Vec<u8>>;
    /// **A declared optional `f32` scalar** (a cached layer's static cache scale, `F32 [1]`): `None` where the source
    /// names no tensor `name`, its one value where it names one of that type and shape. A tensor of the name of any
    /// other type or shape is refused by name, never read as absent. It is a launch word read on the host, not a
    /// resident weight, so a tensor group's weight ledger never counts it.
    ///
    /// # Errors
    /// A tensor of the name that is not one `f32`, or a read that fails.
    fn scalar(&mut self, name: &str) -> R<Option<f32>>;
}

/// The one `f32` of `bytes`, the scalar `name`'s.
///
/// # Errors
/// Bytes that are not four.
pub(crate) fn one_f32(name: &str, bytes: &[u8]) -> R<f32> {
    <[u8; 4]>::try_from(bytes)
        .map(f32::from_le_bytes)
        .map_err(|_| EngineError(format!("{name} holds {} bytes, not one f32", bytes.len())))
}

/// The weights of a GGUF file.
pub struct GgufSource<'a>(pub &'a mut GgufFile);

impl WeightSource for GgufSource<'_> {
    fn mxfp4(&mut self, name: &str) -> R<Mxfp4Weight> {
        let dims = self
            .0
            .tensors
            .get(name)
            .ok_or_else(|| EngineError(format!("no tensor {name}")))?
            .dims
            .clone();
        let (data, scale) = split_mxfp4(&self.0.read_tensor(name).map_err(fail)?);
        Ok(Mxfp4Weight {
            data,
            scale,
            k: u32::try_from(dims[0]).map_err(fail)?,
            n: u32::try_from(dims[1]).map_err(fail)?,
        })
    }

    fn kind(&mut self, name: &str) -> R<WeightKind> {
        match self.0.tensors.get(name).map(|t| t.ty) {
            Some(crate::loader::GGML_NVFP4) => Ok(WeightKind::Nvfp4),
            Some(crate::loader::GGML_Q8_0) => Ok(WeightKind::Q8),
            Some(crate::loader::GGML_Q4_K) => Ok(WeightKind::Q4K),
            Some(crate::loader::GGML_Q5_K) => Ok(WeightKind::Q5K),
            Some(crate::loader::GGML_Q6_K) => Ok(WeightKind::Q6K),
            Some(_) => Ok(WeightKind::Mxfp4),
            None => Err(EngineError(format!("no tensor {name}"))),
        }
    }

    fn nvfp4_scale2(&mut self, name: &str) -> R<f32> {
        if !self.0.tensors.contains_key(name) {
            return Err(EngineError(format!("no tensor {name}")));
        }
        let scale_name = name.replace(".weight", ".scale");
        // a matrix with no tensor scale is unscaled
        if self.0.tensors.contains_key(&scale_name) {
            f32_values(&self.0.read_tensor(&scale_name).map_err(fail)?)
                .first()
                .copied()
                .ok_or_else(|| EngineError(format!("{scale_name} is empty")))
        } else {
            Ok(1.0)
        }
    }

    fn nvfp4(&mut self, name: &str) -> R<Nvfp4Weight> {
        let dims = self
            .0
            .tensors
            .get(name)
            .ok_or_else(|| EngineError(format!("no tensor {name}")))?
            .dims
            .clone();
        let (data, scale) = crate::loader::split_nvfp4(&self.0.read_tensor(name).map_err(fail)?);
        let scale_name = name.replace(".weight", ".scale");
        // a matrix with no tensor scale is unscaled
        let scale2 = if self.0.tensors.contains_key(&scale_name) {
            f32_values(&self.0.read_tensor(&scale_name).map_err(fail)?)
                .first()
                .copied()
                .ok_or_else(|| EngineError(format!("{scale_name} is empty")))?
        } else {
            1.0
        };
        Ok(Nvfp4Weight {
            data,
            scale,
            scale2,
            k: u32::try_from(dims[0]).map_err(fail)?,
            n: u32::try_from(dims[1]).map_err(fail)?,
        })
    }

    fn dims(&mut self, name: &str) -> R<(u32, u32)> {
        let dims = &self
            .0
            .tensors
            .get(name)
            .ok_or_else(|| EngineError(format!("no tensor {name}")))?
            .dims;
        let first = *dims
            .first()
            .ok_or_else(|| EngineError(format!("{name} has no dimensions")))?;
        Ok((
            u32::try_from(first).map_err(fail)?,
            // a vector is one row
            u32::try_from(dims.get(1).copied().unwrap_or(1)).map_err(fail)?,
        ))
    }

    fn kquant(&mut self, name: &str) -> R<KQuantWeight> {
        let dims = self
            .0
            .tensors
            .get(name)
            .ok_or_else(|| EngineError(format!("no tensor {name}")))?
            .dims
            .clone();
        Ok(KQuantWeight {
            raw: self.0.read_tensor(name).map_err(fail)?,
            k: u32::try_from(dims[0]).map_err(fail)?,
            // a vector is one row
            n: u32::try_from(dims.get(1).copied().unwrap_or(1)).map_err(fail)?,
        })
    }

    fn q8(&mut self, name: &str) -> R<Q8Weight> {
        let dims = self
            .0
            .tensors
            .get(name)
            .ok_or_else(|| EngineError(format!("no tensor {name}")))?
            .dims
            .clone();
        let (codes, scales) = crate::loader::split_q8_0(&self.0.read_tensor(name).map_err(fail)?);
        Ok(Q8Weight {
            codes,
            scales,
            k: u32::try_from(dims[0]).map_err(fail)?,
            n: u32::try_from(dims[1]).map_err(fail)?,
        })
    }

    fn bf16(&mut self, name: &str) -> R<Vec<u8>> {
        self.0.read_tensor(name).map_err(fail)
    }

    fn f32s(&mut self, name: &str) -> R<Vec<u8>> {
        self.0.read_tensor(name).map_err(fail)
    }

    fn scalar(&mut self, name: &str) -> R<Option<f32>> {
        let Some(tensor) = self.0.tensors.get(name) else {
            return Ok(None);
        };
        if tensor.ty != crate::loader::GGML_F32 || tensor.dims.as_slice() != [1] {
            return Err(EngineError(format!(
                "{name} is ggml type {} of dimensions {:?}, not F32 [1]",
                tensor.ty, tensor.dims
            )));
        }
        let bytes = self.0.read_tensor(name).map_err(fail)?;
        one_f32(name, &bytes).map(Some)
    }
}

/// The bytes of the last write to each of a step's row buffers.
#[derive(Default)]
struct LastRows {
    ids: Vec<u8>,
    pos: Vec<u8>,
    lens: Vec<u8>,
    slots: Vec<u8>,
    /// The host's bytes of the last block-table write ([`TableRuns::build`]: a row a run of rows that read one table).
    table: Vec<u8>,
    /// The runs and row width of the last block-table write: with its bytes, what the device's table holds.
    table_runs: Option<TableRuns>,
    /// **The buffer the next block-table write is built in**: the one of the write before the last, kept with its
    /// room, so a pass allocates and touches no fresh table.
    next_table: Vec<u8>,
}

impl LastRows {
    /// Forgets the token bytes, for a device that wrote the token buffer itself: the next write of tokens is made
    /// whatever they equal.
    fn forget_ids(&mut self) {
        self.ids.clear();
    }

    /// **Builds the next block-table write in the kept buffer** (`build` fills it from empty) and answers whether it
    /// differs from the last write, its bytes or its runs (`runs`: the rows each host row is copied into and the row
    /// width), so only a changed table is sent ([`Self::send_table`]).
    fn build_table(&mut self, runs: &TableRuns, build: impl FnOnce(&mut Vec<u8>)) -> bool {
        self.next_table.clear();
        build(&mut self.next_table);
        self.table != self.next_table || self.table_runs.as_ref() != Some(runs)
    }

    /// **Sends the table [`Self::build_table`] built over `runs`** (`send` makes the copy): the last write is unknown
    /// while it is made, so a refused copy is made again next time, and is the built one once it is; the last write's
    /// buffer is kept for the next build.
    fn send_table(&mut self, runs: TableRuns, send: impl FnOnce(&[u8]) -> R<()>) -> R<()> {
        self.table.clear();
        self.table_runs = None;
        send(&self.next_table)?;
        std::mem::swap(&mut self.table, &mut self.next_table);
        self.table_runs = Some(runs);
        Ok(())
    }
}

/// One row of a step: the seat, its token and the token's position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepRow {
    pub slot: u32,
    pub token: u32,
    pub position: u32,
}

pub use crate::kernel::CUDA_POOL_BLOCK_POSITIONS;

/// **Today's prompt-chunk recurrence kernels before the group form** (the per-token chain over a chunk's rows, every value
/// the one-token kernel's): three on sm_86 and sm_89 (the 128-row loop of the fused kernel does not fit their instruction
/// cache), the one fused kernel on sm_121a. Loaded only by [`Engine::set_prompt_delta_chain`], a diagnostic for the
/// quality harness's comparison; the serving prompt rule is [`DeltaGroup`].
enum DeltaChunk {
    Split {
        prepare: Function,
        chain: Function,
        finish: Function,
    },
    Fused(Function),
}

/// **The prompt delta rule**: [`delta_group::delta_group_f32`] over the engine's stored state format, its rows grouped by
/// 16 tokens from the launch's first (so every launch starts on a group origin, [`Engine::admit_group_origin`]), with the
/// column parts [`delta_group::delta_group_column_parts`] names for the target, the format and the rank's value heads:
/// one part writes the final rows (the norm and gate fused), several write the raw rows and `delta_finish_f32` runs
/// after them. The parts move no bit.
pub(crate) struct DeltaGroup {
    pub(crate) kernel: Function,
    pub(crate) format: recurrence::StateFormat,
    pub(crate) parts: u32,
    pub(crate) output: delta_group::DeltaGroupOutput,
    /// `delta_finish_f32`, where the launch writes the raw rows.
    pub(crate) finish: Option<Function>,
    /// The split launch, where [`delta_group::delta_group_split`] names it for the target, the format and the rank's
    /// heads.
    pub(crate) split: Option<DeltaSplit>,
    /// The convolution fused into the one kernel ([`delta_group::delta_group_conv_f32`]), where
    /// [`delta_group::delta_group_conv_fused`] names it and the model's convolution has its four taps: a prompt chunk's
    /// rule reads the raw rows and the window, and the window is written after it ([`launch_delta_group_conv`]).
    pub(crate) conv: Option<Function>,
}

/// **The split prompt launch**: [`delta_group::delta_group_products_f32`] writes every group's record into the step
/// buffer `delta_records` ([`EngineShape::delta_records_bytes`]), then [`delta_group::delta_group_chain_f32`] runs the
/// chain over them; a pass whose records pass the buffer takes [`DeltaGroup::kernel`]. Both give the same bits.
pub(crate) struct DeltaSplit {
    pub(crate) products: Function,
    pub(crate) chain: Function,
    pub(crate) multiprocessors: u32,
}

struct Kernels {
    _modules: Vec<Arc<LoadedModule>>,
    rms: Function,
    /// The norm after the residual add `x += add` (written back), one kernel.
    add_rms: Function,
    quant: Function,
    /// The Q8_0 products' activation quantiser, their kernels (1, 2, 4 and 8 token groups a warp) and the Q8_0
    /// embedding gather.
    q8_quant: Function,
    q8_gemm: [Function; 4],
    /// The Q8 product staged through shared memory, for passes of more than eight tokens.
    q8_tiled: Function,
    /// Stages of the Q8 tiled product's ring (four on the GB10, where the deeper ring hides the copy latency).
    q8_tiled_stages: u32,
    /// The FP8 product's activation quantiser and its tiled product (loaded where the card has the E4M3 matrix unit).
    fp8: Option<(Function, Function)>,
    /// The FP8 product's 128-token tiles ([`q8_gemm::fp8_gemm_tiled_wide`], [`FP8_WIDE_STAGES`]), for the passes
    /// [`fp8_wide_for`] names: loaded on sm_121a, where they were measured.
    fp8_wide: Option<[Function; 2]>,
    /// The FP8 product's 128-token tile fed by a producer warp over a tensor map of the activation codes, 128 codes of
    /// `k` a stage ([`q8_gemm::fp8_gemm_tiled_wide_tma`], [`FP8_MAP_STAGES`]): it takes every pass [`fp8_wide_for`]
    /// gives a 128-token tile whose `k` has a map ([`Buffers::f8c_maps`]); loaded on sm_121a, where it was measured, and
    /// only for a file that holds an FP8 matrix: it is the engine's one kernel with a stack, for which the driver sets card
    /// memory aside at its load (`runtime_overhead::kernel_stack_bytes`).
    fp8_wide_map: Option<Function>,
    /// The norm (with a residual add before it, second) and the E4M3 activation quantiser as one kernel, loaded with [`Self::fp8`].
    rms_fp8: Option<[Function; 2]>,
    /// [`Self::rms_fp8`] with the normed row written in BF16 too, for a mixer whose products read E4M3 codes and, a
    /// BF16 product, the normed row rounded to BF16 (`rms_fp8_quantize_bf16_f32`, with a residual add before it second).
    rms_fp8_bf16: Option<[Function; 2]>,
    gather_q8: Function,
    /// The K-quant products' activation quantiser, their kernels by `(row tiles, token groups)` and the Q4_K embedding
    /// gather.
    kq_quant: Function,
    /// `silu(gate) * up` straight into the K-quant activation blocks of the down product.
    kq_silu_quant: Function,
    kq_q4k: Vec<((u32, usize), Function)>,
    kq_q6k: Vec<((u32, usize), Function)>,
    kq_q5k: Vec<((u32, usize), Function)>,
    /// The 128-row by 64-token tile of the K-quant prompt products, on an RTX 3090.
    kq_prompt: Option<KqPromptTile>,
    /// The chained K-quant products (Q4_K, Q5_K, Q6_K) of [`KQ_CHAIN_WARPS`] warps a block, for a decode step's narrow ones.
    kq_chain: [Function; 3],
    gather_q4k: Function,
    gather_q5k: Function,
    gather_q6k: Function,
    gemm: Gemm,
    bf16: Function,
    /// `bf16_gemm_g4` and the rounding of its input rows (`round_rows_bf16`), for heads of many rows.
    bf16_grouped: Function,
    /// The BF16 matrix products of few rows: the contraction in [`bf16_gemm::SPLITS`] runs and their fixed-order sum.
    bf16_split: Function,
    bf16_sum: Function,
    round_bf16: Function,
    gather: Function,
    gather_last: Function,
    /// `chain_ids_u32`: a chained step's tokens from the previous ticket's picks.
    chain_ids: Function,
    /// The norm, residual add and MXFP4 activation quantiser of a block-scaled model in one kernel each: `(rms, add + rms)`.
    rms_mx: Option<(WeightKind, Function, Function)>,
    /// The norm (with the residual add before it, the sum written back) and the K-quant activation quantiser in one
    /// kernel each, then the same with the Q8_0 quantiser beside: `[rms, add + rms, rms + Q8_0, add + rms + Q8_0]`;
    rms_kq: [Function; 4],
    /// The norm (with the residual add before it) and the Q8_0 activation quantiser alone in one kernel each:
    /// `[rms, add + rms]`, for a layer whose mixer reads only Q8_0 codes.
    rms_q8: [Function; 2],
    gather_rows: Function,
    argmax: Function,
    greedy_pick: Function,
    silu: Function,
    /// `silu(gate) * up` straight into the MXFP4 activation codes of the down product (not for NVFP4).
    silu_quant: Option<(WeightKind, Function)>,
    /// sm_86 with MXFP4 activations: the quantisers that also store the products' decoded operands
    /// (`mxfp4_decode_activations_paired`), so the decode needs no kernel of its own.
    decoded: Option<DecodedQuantisers>,
    add: Function,
    sigmoid: Function,
    split: Function,
    rotary: Function,
    append: Function,
    /// sm_86, a head of 256: the split, both head norms, both rotaries and the append of an attention layer in one
    /// kernel (`attention_prep_f16`).
    prep: Option<Function>,
    /// The tensor-core one-row attention of every decode-shaped row over an f16 cache (decode, a verify run's rows, a
    /// prompt row of one): `paged_flash_decode_split_f16` and `paged_flash_combine_f32` at a fixed grid of splits, so a
    /// recorded decode graph can launch it.
    flash_decode: Option<FlashDecode>,
    /// The E4M3 cache's quantising append (the keys already rotated), loaded for an engine built with E4M3 pools
    /// ([`Engine::from_source_in_kv`]).
    e4m3: Option<Function>,
    conv: Function,
    /// The convolution of a chunk of 16 or more rows, parallel over its tokens, and the window write after it.
    conv_chunk: Function,
    conv_commit: Function,
    /// The per-token delta rule: a decode step's rows (one a seat), every decode-class row.
    delta: Function,
    /// The prompt delta rule ([`DeltaGroup`]): every prompt-class row, a one-token prompt pass included. `None` for a
    /// BF16-stored state, whose prompt rows keep today's chain ([`Self::delta_chunk`]): the group kernel stores its
    /// state f16 or `f32` only.
    delta_group: Option<DeltaGroup>,
    /// Today's prompt kernels in the group kernel's place: a BF16-stored state's prompt rule, and otherwise only the
    /// diagnostic [`Engine::set_prompt_delta_chain`]; `None` on every other serving engine.
    delta_chunk: Option<DeltaChunk>,
    /// The same two over runs of different lengths and a separate output window and state (verification).
    conv_runs: Function,
    delta_runs: Function,
}

/// The software-pipelined MXFP4 prompt products the engine loads, `(tokens, stages, ksteps, row_tiles)`:
/// [`mxfp4_gemm::mxfp4_w4a4_gemm_pipelined`]'s 128-token tile (two row tiles a warp; one for long contractions)
/// and its 64-token tile with 256 elements of `k` a stage.
const PIPELINED: [(u32, u32, u32, u32); 3] = [(128, 3, 2, 2), (128, 3, 2, 1), (64, 3, 4, 2)];

pub(crate) fn pipelined_kernel(
    t: Target,
    i: usize,
) -> Result<crate::emitter::PtxKernel, crate::emitter::EmitError> {
    let (tokens, stages, ksteps, rows) = PIPELINED[i];
    mxfp4_gemm::mxfp4_w4a4_gemm_pipelined(t, tokens, stages, ksteps, rows)
}

/// The fused feed-forward products ([`mxfp4_gemm::mxfp4_w4a4_gemm_pipelined_silu`], and Gemma 4's
/// [`mxfp4_gemm::mxfp4_w4a4_gemm_pipelined_geglu`]), `(tokens, stages, ksteps)`: the 128-token tile where
/// [`pipelined_for`] picks a 128-token tile, else the 64-token tile of 256 elements a stage.
pub(crate) const PIPELINED_FUSED: [(u32, u32, u32); 2] = [(128, 3, 2), (64, 3, 4)];

/// The fused feed-forward product `i` of [`PIPELINED_FUSED`]: the SiLU's, or Gemma 4's GeGLU where `geglu`.
pub(crate) fn pipelined_fused_kernel(
    t: Target,
    i: usize,
    geglu: bool,
) -> Result<crate::emitter::PtxKernel, crate::emitter::EmitError> {
    let (tokens, stages, ksteps) = PIPELINED_FUSED[i];
    if geglu {
        mxfp4_gemm::mxfp4_w4a4_gemm_pipelined_geglu(t, tokens, stages, ksteps)
    } else {
        mxfp4_gemm::mxfp4_w4a4_gemm_pipelined_silu(t, tokens, stages, ksteps)
    }
}

/// Which of [`PIPELINED_FUSED`] takes the feed-forward's `gate` and `up` over a pass of `m` tokens and a contraction
/// of `k` into `n` columns: the passes [`pipelined_for`] gives a pipelined product, with `n` a multiple of 64.
pub(crate) const fn pipelined_fused_for(k: u32, n: u32, m: u32) -> Option<usize> {
    if !n.is_multiple_of(64) {
        return None;
    }
    match pipelined_for(k, m) {
        Some(0 | 1) => Some(0),
        Some(_) => Some(1),
        None => None,
    }
}

/// Whether the 128-token tile beats the 64-token one over `m` tokens (the tail tile is computed whole and its stores are
/// predicated on `m`, so every output element is the same chain of `mma`: the same bits whatever the tile). The wide
/// tile runs about 11 % faster a token, so it pays when it adds no more tiles' worth of padding than the narrow one: a
/// whole number of tiles, or a tail of more than 64 tokens (GB10, Qwen 27B MXFP4, 64 layers: 630 rows 259.5 -> 230.2 ms,
/// 1,000 rows 420.8 -> 369.7 ms, bits identical; 260 rows 135.8 -> 161.7 ms and 400 rows 183.7 -> 198.7 ms with a tail of
/// 64 or less).
const fn wide_tiles_pay(m: u32) -> bool {
    let tail = m % 128;
    tail == 0 || tail > 64
}

/// Which of [`PIPELINED`] takes a pass of `m` tokens over a contraction of `k`: a pass for which [`wide_tiles_pay`]
/// takes the 128-token tile (from 256 tokens; a contraction past 8,192 only from 512, where it beats the 64-token one), the
/// others from 129 tokens the 64-token tile with `k` a multiple of 256; `None` keeps the earlier kernels.
const fn pipelined_for(k: u32, m: u32) -> Option<usize> {
    if m >= 256 && wide_tiles_pay(m) && k.is_multiple_of(128) && (k <= 8192 || m >= 512) {
        Some(if k <= 8192 { 0 } else { 1 })
    } else if m >= mxfp4_gemm::TILED_DEEP_MIN_TOKENS && k.is_multiple_of(256) {
        Some(2)
    } else {
        None
    }
}

/// **The block-scaled W4A4 product kernel of a pass**: one of the kernels every block-scaled product loads, each the
/// same bits for a row (the MXFP4 products' identity tests), so the choice moves time only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockScaledKernel {
    /// MXFP4 only: [`PIPELINED`]'s kernel `i`.
    Pipelined(usize),
    /// The 128-token tile with three stages.
    Wide,
    /// MXFP4 only: the 64-token tile with 256 elements of `k` a stage.
    K256,
    /// The tiled product with four stages.
    Deep,
    /// The shared-memory tiled product.
    Tiled,
    /// The decode product of up to eight tokens: [`DECODE_UNROLLS`]`[i]` k-steps a group.
    Decode(usize),
}

/// **Which block-scaled product takes a pass of `m` rows over a contraction of `k`**, `mxfp4` where the MXFP4-only
/// kernels are loaded: a function of the pass's row count and `k` alone. The software-pipelined products where
/// [`pipelined_for`] names one, then whole 128-token tiles (a 256-row chunk: the wide tile reads each weight tile half
/// as often) for a contraction of at most 8,192, then from [`mxfp4_gemm::TILED_DEEP_MIN_TOKENS`] rows the 256-element
/// stage (`k` a multiple of 256) or the deep tile, past eight rows the tiled product, and else the decode product.
pub(crate) const fn block_scaled_kernel(k: u32, m: u32, mxfp4: bool) -> BlockScaledKernel {
    if mxfp4 && let Some(i) = pipelined_for(k, m) {
        BlockScaledKernel::Pipelined(i)
    } else if m >= 256
        && m.is_multiple_of(mxfp4_gemm::TILED_WIDE_TOKENS)
        && k <= 8192
        && k.is_multiple_of(128)
    {
        BlockScaledKernel::Wide
    } else if mxfp4 && m >= mxfp4_gemm::TILED_DEEP_MIN_TOKENS && k.is_multiple_of(256) {
        BlockScaledKernel::K256
    } else if m >= mxfp4_gemm::TILED_DEEP_MIN_TOKENS && k.is_multiple_of(128) {
        BlockScaledKernel::Deep
    } else if m > 8 && k.is_multiple_of(128) {
        BlockScaledKernel::Tiled
    } else {
        let steps = k / 64;
        BlockScaledKernel::Decode(if steps.is_multiple_of(DECODE_UNROLLS[3]) {
            3
        } else if steps.is_multiple_of(DECODE_UNROLLS[2]) {
            2
        } else if steps.is_multiple_of(DECODE_UNROLLS[1]) {
            1
        } else {
            0
        })
    }
}

/// The k-steps a group of the block-scaled decode products the engines load (`mxfp4_gemm::nvfp4_w4a4_gemm_tile_major`
/// and its MXFP4 twin), the largest that divides `k / 64` taken: the same bits at every unroll, twelve read the GB10's
/// memory 4 to 6 % faster than four at Gemma 4 31B's feed-forward shapes, sixteen 4 to 6 % faster than four at
/// Qwen3.8 27B's (whose 80 and 272 steps twelve does not divide; one row, NVFP4: `K 5120 N 34816` 446.0 against
/// 475.4 us, `K 17408 N 5120` 236.1 against 246.3, `the_time_of_the_nvfp4_decode_tile`, 2026-12-15).
pub(crate) const DECODE_UNROLLS: [u32; 4] = [1, 4, 12, 16];

/// **The launch of `kernel`** over `n` rows of `k` by `m` tokens, `nvfp4` for the NVFP4 products' shared memory.
///
/// # Errors
/// A shape the kernel refuses, by its refusal.
pub(crate) fn block_scaled_launch(
    kernel: BlockScaledKernel,
    [k, n, m]: [u32; 3],
    nvfp4: bool,
) -> Result<crate::kernel::LaunchConfig, String> {
    let shown = |e: mxfp4_gemm::GemmShapeRefusal| format!("{e:?}");
    match kernel {
        BlockScaledKernel::Pipelined(i) => {
            let (tokens, stages, ksteps, _) = PIPELINED[i];
            mxfp4_gemm::launch_config_pipelined(k, n, m, tokens, stages, ksteps).map_err(shown)
        }
        BlockScaledKernel::Wide => {
            mxfp4_gemm::launch_config_tiled_wide(k, n, m, nvfp4).map_err(shown)
        }
        BlockScaledKernel::K256 => mxfp4_gemm::launch_config_tiled_k256(k, n, m).map_err(shown),
        BlockScaledKernel::Deep => {
            mxfp4_gemm::launch_config_tiled_deep(k, n, m, nvfp4).map_err(shown)
        }
        BlockScaledKernel::Tiled => mxfp4_gemm::launch_config_tiled(k, n, m).map_err(shown),
        BlockScaledKernel::Decode(i) => {
            mxfp4_gemm::launch_config_deep(k, n, m, DECODE_UNROLLS[i], nvfp4).map_err(shown)
        }
    }
}

/// The software-pipelined NVFP4 prompt product the engine loads, `(tokens, stages, row_tiles)`
/// ([`mxfp4_gemm::nvfp4_w4a4_gemm_pipelined`]): the 128-token tile with three stages and two row tiles a warp.
pub(crate) const NVFP4_PIPELINED: (u32, u32, u32) = (128, 3, 2);

/// The stages of the FP8 product's 128-token tile the engine loads ([`q8_gemm::fp8_gemm_tiled_wide`]): two (two
/// blocks a multiprocessor) and three, chosen by [`fp8_wide_for`].
pub(crate) const FP8_WIDE_STAGES: [u32; 2] = [2, 3];

/// **The stages of the FP8 product's tensor-map tile** ([`q8_gemm::fp8_gemm_tiled_wide_tma`], 128 codes of `k` a stage,
/// 32 KB): three. It takes every pass [`fp8_wide_for`] gives a 128-token tile, the same bits
/// (`tests/fp8_gemm_identity.rs`). Measured on the GB10 against the better of the copy-fed tile's two and three stages
/// (`fp8_gemm_probe`, a hundred launches): at 1,024 rows +12.4 % (`k` 5,120 into 6,144), +11.2 % (into 10,240), +10.5 %
/// (`k` 6,144 into 5,120), +20.2 % (`k` 17,408), +6.0 % (`k` 5,120 into 1,024); from 385 to 768 rows +9.8 to +23.8 %.
/// Two stages of 128 codes were level with the copy-fed tile, and a stage of 64 codes 4 to 17 % behind it.
pub(crate) const FP8_MAP_STAGES: u32 = 3;

/// **Which of the FP8 product's 128-token tiles a pass of `m` tokens over `k` into `n` columns takes**, an index into
/// [`FP8_WIDE_STAGES`], or `None` for the 64-token tile: a function of the pass's row count and the product's shape
/// alone. Every tile gives a row the same bits (`tests/fp8_gemm_identity.rs`), so the choice moves time only. A tail is
/// `m mod 128`.
///
/// | product | two stages | three stages |
/// |---|---|---|
/// | `n` at most 1,024 (`attn_k`, `attn_v`) | from 385 rows | - |
/// | `n` past 1,024 | from 768 rows on whole tiles or a tail past 64 | `k` at most 6,144: from 462 rows to 767 on whole tiles or a tail past 64 |
///
/// Every other pass keeps the 64-token tile. Measured on the GB10 (`fp8_gemm_probe`, a hundred launches, the percent
/// the 128-token tile, its warps four by two, is ahead of the 64-token one): two stages at 1,024 rows +20 (`k`
/// 5,120 into 6,144), +21 (into 10,240), +14 (`k` 6,144 into 5,120), +18 (into 12,288), +21 (into 17,408), +17 (`k`
/// 17,408), at 768 +11 to +19; `n` 1,024 from 385 to 768 rows +21 to +32, at 1,024 +14; three stages at 462, 512 and
/// 640 rows +7 to +18 with `k` at most 6,144 (`k` 17,408 -1 to +3), at 576 (a tail of 64) -4 to +6, at 256 to 448 -8 to
/// +6.
const fn fp8_wide_for(k: u32, n: u32, m: u32) -> Option<usize> {
    let tail = m % 128;
    let whole = tail == 0 || tail > 64;
    if n <= 1024 {
        if m >= 385 { Some(0) } else { None }
    } else if m >= 768 && whole {
        Some(0)
    } else if k <= 6144 && m >= 462 && m < 768 && whole {
        Some(1)
    } else {
        None
    }
}

/// **Whether the pipelined NVFP4 product takes a pass of `m` tokens over a contraction of `k`**: a function of the
/// pass's row count and `k` alone. Every NVFP4 product kernel gives a row the same bits
/// (`tests/nvfp4_gemm_identity.rs`), so the choice moves time only. The kernel is loaded with every NVFP4 model on a
/// card with the block-scaled FP4 unit, whether or not a pass of the model ever qualifies (one module).
///
/// | pass of `m` rows, tail `m mod 128` | `k` at most 8,192 (gate, up) | `k` past 8,192 (down) |
/// |---|---|---|
/// | 1 to 8 | the decode product | the decode product |
/// | 9 to 63 | the 64-token tile | the 64-token tile |
/// | 64 to 128 (a verify pass) | **pipelined** | **pipelined** |
/// | 129 to 255 | the deep tile (64 tokens, four stages) | the deep tile |
/// | 256 to 511, whole 128-token tiles (256, 384) | the wide tile (128 tokens, three stages) | the deep tile |
/// | 256 to 511, a tail of 1 to 64 | the deep tile | the deep tile |
/// | 256 to 511, a tail past 64 | **pipelined** | **pipelined** |
/// | from 512, any tail | **pipelined** | **pipelined** |
///
/// From 512 rows the last 128-token tile may be partial: its warps whose eight-token groups all lie past `m` issue the
/// stage copies and barriers and nothing else, so a 1,024-row prompt chunk and its decode riders (1,025 to 1,087 rows)
/// cross the weights once, where a tail of 1 to 63 rows apart had crossed them twice (54.85 ms a 1,030-row pass on the
/// GB10).
///
/// Measured on the GB10 (`the_time_of_each_nvfp4_prompt_kernel`, us a launch, a hundred launches): `k` 5,120 into
/// 17,408 columns at 1,024 rows wide 929 -> 822, at 462 deep 528 -> 422, at 576 deep 558 -> 506; 17,408 into 5,120 at
/// 1,024 deep 857 -> 633, at 462 441 -> 413, at 576 506 -> 475. A tail block costs the 128-token tile more than a
/// whole one (513 rows 612 against deep's 550; 257 rows 488 against 355) and at a tail of 32 rows the two tie (544
/// rows). At 256 and 384 rows the pipelined tile is 3 to 4 % ahead of the wide one alone (310 against 318, 366
/// against 382) and nothing in a served 384-token prompt (128.7 against 130.0 ms of products over three prompts),
/// so those passes keep the wide tile; for the down product there the deep tile is as fast as any (302 and 341).
///
/// **A verify pass of 64 to 128 rows** (eight seats of eight to sixteen rows) takes one 128-token tile, so the weights
/// are read once where the 64-token tile reads them twice past 64 rows, and the feed-forward's gate and up run as the
/// fused kernel whose epilogue writes the down product's codes, with no `f32` row, activation kernel or quantiser
/// between (`the_time_of_the_feed_forward_roads_at_verify_widths`, us a layer over every layer's weights from memory,
/// the two-kernel road against the fused one): Gemma 4 31B's 5,376 into 21,504 at 64 rows 1,052 -> 980, at 96
/// 1,133 -> 993, at 128 1,207 -> 1,000; Qwen 3.8's 5,120 into 17,408 at 64 774 -> 742, at 96 828 -> 741, at 128
/// 865 -> 732. Below 64 the fused road is not ahead on both (Gemma 4 from 48, 1,017 -> 988; Qwen 3.8 788 against
/// 748 at 48, 866 against 734 at 32), so a narrower pass keeps the 64-token tile.
pub(crate) const fn nvfp4_pipelined_for(k: u32, m: u32) -> bool {
    let tail = m % 128;
    k.is_multiple_of(128)
        && ((m >= NVFP4_PIPELINED_VERIFY_FROM && m <= 128) || (m >= 256 && (m >= 512 || tail > 64)))
}

/// The narrowest pass the pipelined NVFP4 product takes ([`nvfp4_pipelined_for`]'s verify passes, 64 to 128 rows).
pub(crate) const NVFP4_PIPELINED_VERIFY_FROM: u32 = 64;

/// The W4A4 product of the card's architecture: the block-scaled `mma` where there is one, else the BF16 `mma`
/// over activations decoded once into `xb` (weights are then tile-major, see `mxfp4_gemm_s8`).
enum Gemm {
    /// Over tile-major weights (`mxfp4_gemm::tile_major_repack`): the decode product (a pass of up to eight tokens;
    /// the one with one and the one with four k-steps in flight) and, past eight tokens, the shared-memory tiled
    /// product. Every kernel gives the same bits.
    BlockScaled {
        decode: [Function; DECODE_UNROLLS.len()],
        tiled: Function,
        /// The tiled product with four stages of dynamic shared memory, from 129 tokens.
        tiled_deep: Function,
        /// The 128-token tile with three stages, for passes of a whole number of 128-token tiles.
        tiled_wide: Function,
        /// MXFP4 only: the 64-token tile with 256 elements of `k` a stage, for contractions of a multiple of 256.
        tiled_k256: Option<Function>,
        /// MXFP4 only: the software-pipelined products ([`PIPELINED`]: the 128-token tile with two and with one row
        /// tile a warp, the 64-token tile with 256 elements of `k` a stage), the same bits as the others.
        pipelined: Option<[Function; 3]>,
        /// MXFP4 only: the feed-forward's `gate` and `up` products with `silu(gate) * up` quantised into the down
        /// product's activation codes in their epilogue ([`PIPELINED_FUSED`]), the bits of the two products and
        /// `mxfp4_silu_quantize_f32`.
        pipelined_silu: Option<[Function; 2]>,
        /// NVFP4 only: the software-pipelined product ([`NVFP4_PIPELINED`]) for the passes [`nvfp4_pipelined_for`]
        /// names, the same bits as the others (`tests/nvfp4_gemm_identity.rs`).
        nvfp4_pipelined: Option<Function>,
        /// NVFP4 only: the feed-forward's `gate` and `up` products with `silu(gate) * up` quantised into the down
        /// product's NVFP4 codes in their epilogue ([`mxfp4_gemm::nvfp4_w4a4_gemm_pipelined_silu`]), the bits of the
        /// two products and `nvfp4_silu_quantize_f32`, for the passes [`nvfp4_pipelined_for`] names.
        nvfp4_pipelined_silu: Option<Function>,
    },
    Bf16Mma {
        /// The activations decoded in nibble order (`mxfp4_decode_activations_paired`), which every product reads.
        decode: Function,
        /// The products over the whole contraction (eight pieces).
        whole: Box<S8Products>,
        /// A tensor-parallel rank's products over its slice of a split contraction: its pieces of the eight.
        split: Option<Box<S8Products>>,
        /// Which of them runs: [`s8_product`] weighs the card's multiprocessors.
        multiprocessors: u32,
        xb: DeviceBuffer,
        xsf: DeviceBuffer,
        /// `tree_parts_f32` of 4, 8 and 2 parts.
        trees: [Function; 3],
    },
}

/// The MXFP4 activation quantisers of an sm_86 engine that store the operands of the products beside the codes: the
/// plain one and `silu(gate) * up`.
struct DecodedQuantisers {
    quant: Function,
    silu_quant: Function,
}

/// The sm_86 products over one count of pieces, all the same bits: the one of a warp a piece and one to four token
/// groups (`mxfp4_w4a4_gemm_s8_g*_paired`), and the shared-memory tiled one of 8 and of 4 row tiles a block.
struct S8Products {
    narrow: [Function; 4],
    tiled_r8: Function,
    tiled_r4: Function,
    /// The tiled product of eight row tiles and [`mxfp4_gemm_s8::TILED_S8_WIDE_TOKENS`] tokens a block, of a prompt
    /// pass of [`mxfp4_gemm_s8::TILED_S8_WIDE_FROM`] tokens or more.
    tiled_wide: Function,
    /// The tiled product of four row tiles with its contraction cut into four and into eight parts
    /// (`mxfp4_w4a4_gemm_s8_tiled_parts`), on a whole contraction only.
    parts: Option<[Function; 2]>,
    /// The tiled product of eight row tiles with its contraction cut into two parts, for a prompt pass whose product has
    /// too few blocks to fill a card of many multiprocessors ([`S8Product::PromptParts`]), on a whole contraction only.
    prompt_parts: Option<Function>,
    /// The narrow one-group product of two, three and four products of one input in one launch
    /// (`mxfp4_w4a4_gemm_s8_grouped`), on a whole contraction only.
    grouped: Option<[Function; 3]>,
}

/// The Q4_K and Q6_K products of [`KQ_PROMPT_TILING`] (the Q6_K one's two stages are dynamic shared memory) and the
/// card's multiprocessors, which [`kquant_prompt_tile`] weighs.
struct KqPromptTile {
    q4k: Function,
    q6k: Function,
    q6k_shared: u32,
    multiprocessors: u32,
}

/// The K-quant prompt tiling of eight row tiles and eight token groups a block.
const KQ_PROMPT_TILING: (u32, usize) = (8, 8);

/// Whether a K-quant product of `n` rows and `m` tokens (past 32) runs [`KQ_PROMPT_TILING`] instead of
/// [`kquant_gemm::product_tiling`]'s four row tiles and four token groups (the same bits): a large block does four
/// small blocks' work about 15 % faster, so it is taken when the large blocks a multiprocessor (rounded up) cost
/// less at that rate than the small ones. RTX 3090, 256 tokens, Q4_K: 17408 x 5120 500 -> 433 us, 5120 x 17408 518
/// -> 422 us, 10240 x 5120 296 -> 252 us, 5120 x 6144 187 -> 154 us; kept small: 6144 x 5120 (182 against 192 us),
/// 1024 x 5120 (43 against 70 us).
const fn kquant_prompt_tile(n: u32, m: u32, multiprocessors: u32) -> bool {
    let large = (n.div_ceil(128) * m.div_ceil(64)).div_ceil(multiprocessors);
    let small = (n.div_ceil(64) * m.div_ceil(32)).div_ceil(multiprocessors);
    m > 32 && 400 * large < 115 * small
}

/// The sm_86 product the engine runs: every choice gives the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum S8Product {
    /// `mxfp4_w4a4_gemm_s8_g{groups}_paired` of this many token groups (`mxfp4_gemm_s8::launch_config_pieces`).
    Narrow(usize),
    /// `mxfp4_w4a4_gemm_s8_tiled` of this many row tiles, 8 or 4 (`mxfp4_gemm_s8::tiled_launch_config`).
    Tiled(u32),
    /// `mxfp4_w4a4_gemm_s8_tiled_parts` of four row tiles and this many parts, 4 or 8, then `tree_parts_f32`.
    Parts(u32),
    /// `mxfp4_w4a4_gemm_s8_tiled_parts` of eight row tiles and two parts, then `tree_parts_f32`: a prompt pass's product
    /// of few blocks on a card of many multiprocessors.
    PromptParts,
}

/// The product of `n` rows (a multiple of 16) and `m` tokens on a card of `multiprocessors`. Past 32 tokens (a
/// prompt pass) the tiled one of 8 row tiles where `mxfp4_gemm_s8::prompt_product_is_tiled`, else four token
/// groups. A decode step's (1 to 32 tokens): the narrow product's time grows with `m` times its row tiles (every
/// 16-row tile reads the tokens' activations again); the tiled one reads them once a block and costs about the same
/// for 1 to 32 tokens, by the warps the busiest multiprocessor carries (`w`, of 8 or 4 row tiles a block, whichever
/// is fewer) and never less than about seven warps' worth. The tiled one is taken when `m * n / 16 > 1100 * max(7,
/// w)`. RTX 3090 (`tests/sm86_mxfp4_gemm.rs` `decode_product_candidates_timing`, 27B shapes whole and as ranks of 2
/// and 4, 1 to 32 tokens): the rule's total is within 1.1 % of the fastest candidate's, against 24 % above it for the
/// earlier choice (token groups alone, the other operand order); `K = 5120`, `N = 17408` at 24 tokens 73.7 us tiled
/// against 102.3 us for three groups and 123.5 us for four, at 32 tokens 72.3 against 151.8 us; `N = 5120` keeps
/// three groups at 24 tokens (32.0 against 37.5 us).
const fn s8_product(n: u32, m: u32, multiprocessors: u32) -> S8Product {
    if m > 32 {
        return if mxfp4_gemm_s8::prompt_product_is_tiled(n, m) {
            S8Product::Tiled(mxfp4_gemm_s8::TILED_S8_ROW_TILES)
        } else {
            S8Product::Narrow(mxfp4_gemm_s8::token_groups(m))
        };
    }
    let row_tiles = n / 16;
    let (w8, w4) = (
        8 * row_tiles.div_ceil(8).div_ceil(multiprocessors),
        4 * row_tiles.div_ceil(4).div_ceil(multiprocessors),
    );
    let (rt, w) = if w4 < w8 { (4, w4) } else { (8, w8) };
    let floor = if w > 7 { w } else { 7 };
    if m as u64 * row_tiles as u64 > 1100 * floor as u64 {
        S8Product::Tiled(rt)
    } else {
        S8Product::Narrow(mxfp4_gemm_s8::token_groups(m))
    }
}

/// Decode products narrower than this many 16-row tiles (at most sixteen tokens) take the chained K-quant kernel
/// (the dense engine measured the same cut on an RTX 3090: Q6_K 4096 -> 1024, one row 12.3 -> 6.4 us;
/// unmeasured on other cards).
const KQ_CHAIN_TILES: u32 = 128;
/// The warps a block of a chained K-quant product.
const KQ_CHAIN_WARPS: u32 = 4;

/// **The long narrow decode products a card chains** ([`kquant_chained`]): the most 16-row tiles, the least contraction
/// of a Q4_K product and the least of a Q5_K or Q6_K one; `None` for a card where none was measured.
#[derive(Clone, Copy)]
struct LongChainCut {
    tiles: u32,
    k_q4k: u32,
    k: u32,
}

/// [`LongChainCut`] of each target: sm_86 alone was measured.
const fn long_chain_cut(target: Target) -> Option<LongChainCut> {
    match target {
        Target::Sm86 => Some(LongChainCut {
            tiles: 160,
            k_q4k: 6144,
            k: 4096,
        }),
        _ => None,
    }
}

/// Whether a K-quant product of `kind`, `k` by `n` rows, for `m` tokens takes the chained kernel on `target`: a product
/// narrower than [`KQ_CHAIN_TILES`] tiles for at most sixteen tokens; and where the target has a [`long_chain_cut`], one
/// of at most eight tokens and the cut's tiles whose contraction is long, where a tile's walk over `k` sets the time
/// (sm_86: 160 tiles, `k` of 6,144 or more, 4,096 or more for Q5_K and Q6_K; an RTX 3090, 50 launches each, chained
/// against `r2_g1`: Q4_K 9216 -> 2560 one
/// row 27.8 -> 20.5 us, eight 30.0 -> 25.2; Q6_K the same 33.3 -> 26.1 and 34.1 -> 30.4; Q5_K 4096 -> 2560 15.1 -> 12.0
/// and 15.8 -> 13.7; Q4_K 6144 -> 2048 18.9 -> 12.7 and 19.9 -> 15.8; not Q4_K 4096 -> 2560, 10.4 both and eight rows
/// 11.9 -> 12.7; not sixteen rows, nor 5,120 rows; `evidence/TF-P02-104/nvidia-decode-products-20261206.md`). Every
/// kernel answers the same bits.
const fn kquant_chained(target: Target, kind: WeightKind, k: u32, n: u32, m: u32) -> bool {
    let tiles = n / 16;
    if m <= 16 && tiles < KQ_CHAIN_TILES {
        return true;
    }
    let Some(cut) = long_chain_cut(target) else {
        return false;
    };
    let least = if matches!(kind, WeightKind::Q4K) {
        cut.k_q4k
    } else {
        cut.k
    };
    m <= 8 && tiles <= cut.tiles && k >= least
}

/// Head rows from which a BF16 head runs `bf16_gemm_g4` over its input rounded once (`round_rows_bf16`), the same
/// bits as `bf16_gemm`: the warp's weight fragments serve 32 tokens, so the head is read from L2 once instead of once
/// for every eight tokens. RTX 3090, Qwen 3.8 27B (5120 x 248320), 32 rows: 4.31 -> 3.04 ms (590 -> 836 GB/s of
/// weights).
const HEAD_GROUPED_ROWS: u32 = 17;

/// Decode rows from which a whole product no wider than [`parts_width`] runs [`S8Product::Parts`]: at 17 to 32 rows
/// the tiled product of four row tiles cut into four parts (eight for one under a wave of warps), every part a
/// quarter of the contraction, against the narrow or tiled product that walks the whole contraction in 80 blocks
/// or fewer. RTX 3090, Qwen 3.8 27B, `tp_step`, nsys kernel sums a step at 32 / 24 / 17 rows (us): `ffn_down`
/// 17408 x 5120 7327 / 5833 / 4652 -> 4132 / 4052 / 3974; `ssm_out` and `attn_output` 6144 x 5120 2720 / 2084 /
/// 1870 -> 1888 / 1863 / 1829; the gate 5120 x 6144 1828 / 1818 / 1637 -> 1358 / 1304 / 1253; `ssm_alpha` and
/// `ssm_beta` 5120 x 48 1190 / 886 / 818 -> 588 / 582 / 577; `attn_k` and `attn_v` 5120 x 1024 433 / 339 / 305 ->
/// 283 / 274 / 260. The wider products (10240, 12288, 17408) gain nothing cut and keep theirs.
const PARTS_MIN_ROWS: u32 = 17;

/// The most rows of a prompt pass whose product may run [`S8Product::PromptParts`]: the two parts' f32 are held beside
/// the pass ([`parts_capacity`]).
const PROMPT_PARTS_MAX_ROWS: u32 = 512;

/// The widest product output the parts run for: the hidden or the recurrent inner width, whichever is wider.
const fn parts_width(shape: &EngineShape) -> u32 {
    let inner = shape.value_heads * shape.width;
    if inner > shape.hidden {
        inner
    } else {
        shape.hidden
    }
}

/// The f32 the parts of a product cut across blocks hold: four parts of [`parts_width`] for up to 32 rows.
fn parts_capacity(shape: &EngineShape, limits: &EngineLimits) -> u32 {
    let decode = 4 * parts_width(shape) * limits.max_rows.min(32) as u32;
    let prompt =
        2 * parts_width(shape) * limits.max_rows.min(PROMPT_PARTS_MAX_ROWS as usize) as u32;
    decode.max(prompt)
}

/// [`s8_product`] for a product of `k` pieces' contraction ([`mxfp4_gemm_s8::CANONICAL_PIECES`] for a whole one) on
/// an engine whose outputs past `width` are not cut: [`S8Product::Parts`] where [`PARTS_MIN_ROWS`] says, of four
/// parts, or eight when four row tiles a block leave fewer warps than the card has multiprocessors.
fn s8_product_cut(n: u32, m: u32, multiprocessors: u32, pieces: u32, width: u32) -> S8Product {
    if pieces == mxfp4_gemm_s8::CANONICAL_PIECES && (PARTS_MIN_ROWS..=32).contains(&m) && n <= width
    {
        let warps = 4 * n.div_ceil(64);
        return S8Product::Parts(if warps < multiprocessors { 8 } else { 4 });
    }
    if pieces == mxfp4_gemm_s8::CANONICAL_PIECES
        && (33..PROMPT_PARTS_MAX_ROWS).contains(&m)
        && n <= width
        && multiprocessors > mxfp4_gemm_s8::TILED_S8_WIDE_MAX_MULTIPROCESSORS
        && mxfp4_gemm_s8::prompt_product_is_tiled(n, m)
    {
        let blocks = m.div_ceil(mxfp4_gemm_s8::TILED_S8_TOKENS)
            * (n / 16).div_ceil(mxfp4_gemm_s8::TILED_S8_ROW_TILES);
        // fewer blocks than two and a half to a multiprocessor (two blocks fit) leave the last wave mostly empty
        if 2 * blocks <= 5 * multiprocessors {
            return S8Product::PromptParts;
        }
    }
    s8_product(n, m, multiprocessors)
}

impl S8Products {
    fn load(
        card: &Arc<Card>,
        t: Target,
        pieces: u32,
        keep: &mut Vec<Arc<LoadedModule>>,
    ) -> R<Box<Self>> {
        let mut narrow = Vec::new();
        for groups in 1..=4 {
            let kernel = e(mxfp4_gemm_s8::mxfp4_w4a4_gemm_s8_paired(
                t,
                groups,
                pieces as usize,
            ))?;
            narrow.push(load_kernel(card, kernel, keep)?);
        }
        let tiled = |rt: usize, tokens: u32, keep: &mut Vec<Arc<LoadedModule>>| {
            let kernel = e(mxfp4_gemm_s8::mxfp4_w4a4_gemm_s8_tiled(
                t,
                rt,
                pieces as usize,
                tokens,
            ))?;
            load_kernel(card, kernel, keep)
        };
        let parts = if pieces == mxfp4_gemm_s8::CANONICAL_PIECES {
            let cut = |parts: usize, keep: &mut Vec<Arc<LoadedModule>>| {
                let kernel = e(mxfp4_gemm_s8::mxfp4_w4a4_gemm_s8_tiled_parts(
                    t,
                    4,
                    pieces as usize,
                    parts,
                ))?;
                load_kernel(card, kernel, keep)
            };
            Some([cut(4, keep)?, cut(8, keep)?])
        } else {
            None
        };
        let prompt_parts = if pieces == mxfp4_gemm_s8::CANONICAL_PIECES {
            let kernel = e(mxfp4_gemm_s8::mxfp4_w4a4_gemm_s8_tiled_parts(
                t,
                mxfp4_gemm_s8::TILED_S8_ROW_TILES as usize,
                pieces as usize,
                2,
            ))?;
            Some(load_kernel(card, kernel, keep)?)
        } else {
            None
        };
        let grouped = if pieces == mxfp4_gemm_s8::CANONICAL_PIECES {
            let mut loaded = Vec::new();
            for parts in 2..=4 {
                let kernel = e(mxfp4_gemm_s8::mxfp4_w4a4_gemm_s8_grouped(t, parts))?;
                loaded.push(load_kernel(card, kernel, keep)?);
            }
            Some(
                loaded
                    .try_into()
                    .map_err(|_| "three grouped product kernels")?,
            )
        } else {
            None
        };
        Ok(Box::new(Self {
            narrow: narrow.try_into().map_err(|_| "four product kernels")?,
            tiled_r8: tiled(
                mxfp4_gemm_s8::TILED_S8_ROW_TILES as usize,
                mxfp4_gemm_s8::TILED_S8_TOKENS,
                keep,
            )?,
            tiled_r4: tiled(4, mxfp4_gemm_s8::TILED_S8_TOKENS, keep)?,
            tiled_wide: tiled(
                mxfp4_gemm_s8::TILED_S8_ROW_TILES as usize,
                mxfp4_gemm_s8::TILED_S8_WIDE_TOKENS,
                keep,
            )?,
            parts,
            prompt_parts,
            grouped,
        }))
    }
}

/// **One array of a gather by columns** ([`Exchange::gather_columns`]): this rank's `bytes` a row of `own`, rows packed,
/// and `whole`, whose rows hold both ranks' columns of its pair `{2k, 2k + 1}`, rank `r`'s at byte `(r mod 2) * bytes`
/// of its row.
pub(crate) struct ColumnField<'a> {
    pub own: &'a DeviceBuffer,
    pub whole: &'a DeviceBuffer,
    pub bytes: u32,
}

/// A tensor-parallel rank's exchange (`crate::tp`): every product whose contraction the group splits leaves this
/// rank's partial sum of its pieces, which [`Exchange::all_reduce`] replaces in place with the group's sum by the
/// rank tree before the residual add.
pub(crate) trait Exchange: Send {
    /// The pieces of the canonical eight this rank holds of every split contraction.
    fn pieces(&self) -> u32;
    /// The ranks of the group.
    fn ranks(&self) -> usize;
    /// Queues the all-reduce of `elements` f32 of `partial` behind the work queued on `stream` (the card's legacy
    /// stream when `None`).
    ///
    /// # Errors
    /// A driver refusal.
    fn all_reduce(
        &mut self,
        partial: &DeviceBuffer,
        elements: u32,
        stream: Option<&Stream>,
    ) -> R<()>;
    /// The rows `[lo, hi)` this rank owns of a pass of `rows` when the pass runs its reductions by rows
    /// ([`Exchange::reduce_scatter`], the owner's residual add, norm and quantiser, [`Exchange::gather`]); `None` when
    /// it all-reduces.
    fn owned_rows(&self, rows: u32) -> Option<(u32, u32)>;
    /// Capacity and per-level receive stride, both in f32 elements, for a row push.
    fn row_space(&self) -> Option<(u32, u32)>;
    /// Queues the reduce-scatter of `rows` rows of `width` f32 of `partial`: this rank's own rows
    /// ([`Exchange::owned_rows`]) end holding the group's sum, by the rank tree, of every rank's rows; the other rows
    /// hold no defined value.
    ///
    /// # Errors
    /// A length past the exchange's capacity or a driver refusal.
    fn reduce_scatter(
        &mut self,
        partial: &DeviceBuffer,
        rows: u32,
        width: u32,
        stream: Option<&Stream>,
    ) -> R<()>;
    /// Queues the gather, in place, of `rows` rows of each of one or two row-major arrays (`(array, bytes a row)`,
    /// a multiple of 16 bytes): every rank ends holding every rank's own rows of each.
    ///
    /// # Errors
    /// A length past the exchange's area or a driver refusal.
    fn gather(
        &mut self,
        fields: &[(&DeviceBuffer, u32)],
        rows: u32,
        stream: Option<&Stream>,
    ) -> R<()>;
    /// Queues the gather by columns of `rows` rows of each of `fields` inside every pair of ranks `{2k, 2k + 1}` (the
    /// whole group on a pair; a grid's key-head group of two sequence slices past it,
    /// `tenta_tensor_parallel::partition::grid_group_ranks`): every rank ends holding, in each field's `whole`, both
    /// ranks' columns of every row of its pair, each at its place. Every rank of the group takes the call.
    ///
    /// # Errors
    /// A group the pairwise exchange does not run, a row's columns that are not whole sixteen-byte units of both
    /// arrays, a length past the exchange's area, or a driver refusal.
    fn gather_columns(
        &mut self,
        fields: &[ColumnField<'_>],
        rows: u32,
        stream: Option<&Stream>,
    ) -> R<()>;
    /// Refuses, naming the rank and the word, once this rank's exchange stopped (a wait ran out of its bound, or
    /// another rank's did); read after the card has finished a step.
    ///
    /// # Errors
    /// The stop, or a driver refusal.
    fn check(&self) -> R<()>;
    /// This rank's epoch and stop record.
    ///
    /// # Errors
    /// A driver refusal.
    fn record(&self) -> R<crate::tp::StopRecord>;
    /// Queues the copy of this rank's epoch and stop record (its words as [`crate::tp::StopRecord::of_words`] reads
    /// them) into `into` at byte `at`, behind the work queued on `stream`: a step left on the card reads its record there
    /// once it has completed, with no wait on the card's other work.
    ///
    /// # Errors
    /// A copy past `into` or a driver refusal.
    fn queue_record(&self, into: &crate::driver::PinnedBuffer, at: usize, stream: &Stream)
    -> R<()>;
    /// **This rank's all-reduce as a row kernel's prelude** (`crate::tp::exchange::fused_prelude`), the partial the
    /// outer kernel's parameter `partial`: a pair's norm then runs the exchange of its rows itself, a count of
    /// `crate::tp::FUSED_ROWS`, bit for bit [`Exchange::all_reduce`] and the norm one after another. `None` for a
    /// group that has none (past a pair).
    ///
    /// # Errors
    /// A rank outside its group.
    fn fused_prelude(&self, partial: &str) -> R<Option<crate::emitter::KernelPrelude>>;
    /// The arguments of the prelude's parameters, after the outer kernel's own.
    fn fused_arguments(&self) -> Vec<Arg<'static>>;
}

/// **A decode step left on the card** (ABI 36 group 35): the event recorded behind its launches and the copy of its
/// logits into the engine's page-locked buffer, and the rows it carried; a tensor group's step also the event behind
/// each other rank's part of it ([`Self::joined`]).
pub struct CardStepFlight {
    /// Recorded on the stream before the step's rows are written.
    start: Event,
    event: Event,
    /// The events behind the other ranks' parts of a tensor group's step, in rank order; empty on one card.
    others: Vec<Event>,
    rows: usize,
}

impl CardStepFlight {
    /// A flight of `rows` rows, `start` recorded before it and `event` behind it.
    pub(crate) const fn new(start: Event, event: Event, rows: usize) -> Self {
        Self {
            start,
            event,
            others: Vec::new(),
            rows,
        }
    }

    /// **A tensor group's step, one flight a rank in rank order**: the first rank's flight (its start, its rows), complete
    /// once every rank's event is. `None` for no flight.
    pub(crate) fn joined(flights: Vec<Self>) -> Option<Self> {
        let mut flights = flights.into_iter();
        let mut first = flights.next()?;
        first.others.extend(flights.map(|flight| flight.event));
        Some(first)
    }

    /// The card's time from the start event to the end of the step, once it has completed (nanoseconds).
    pub(crate) fn device_nanos(&self) -> Option<u128> {
        let milliseconds = self.event.elapsed_ms_since(&self.start).ok()?;
        Some((f64::from(milliseconds.max(0.0)) * 1.0e6) as u128)
    }

    /// The rows the step carried.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Whether every card of the step has passed its event, without waiting.
    pub(crate) fn is_complete(&self) -> Result<bool, crate::driver::DriverError> {
        for event in std::iter::once(&self.event).chain(&self.others) {
            if !event.wait_within(std::time::Duration::ZERO)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Waits for every card's event.
    pub(crate) fn wait(&self) -> Result<(), crate::driver::DriverError> {
        std::iter::once(&self.event)
            .chain(&self.others)
            .try_for_each(Event::synchronize)
    }
}

/// **Where a chained step reads its tokens** (ABI 44 group 41): a row's entry in `sources` is the row of the previous
/// ticket's pick slot whose token it reads, or [`crate::emitter::kernels::elementwise::CHAIN_SOURCE_NONE`] for a row that
/// keeps the token its [`StepRow`] carries. `previous_slot` is the pick slot that ticket's pick kernel wrote.
#[derive(Clone, Debug)]
pub(crate) struct ChainPlan {
    pub(crate) previous_slot: usize,
    pub(crate) sources: Vec<u32>,
}

/// The host threads that copy a step's logits block into its destinations ([`Engine::logits_into`]), over every rank
/// of a tensor group: past eight the copy stops getting faster on the 16-core host it was measured on.
pub const LOGITS_COPY_THREADS: usize = 8;

/// The refusal of an engine whose allocations did not fit the card, naming what the limits declare: the step buffers
/// and every seat's recurrent state ([`EngineShape::working_bytes`]) and the KV pool, beside the weights.
fn out_of_memory(
    shape: &EngineShape,
    limits: &EngineLimits,
    total: u64,
    state_value_bytes: u32,
) -> String {
    let pool = limits.pool_blocks as u64
        * shape.kv_block_bytes_per_layer()
        * shape.attention_layers() as u64;
    format!(
        "the card ran out of memory: these limits declare {} bytes beside the weights ({} step buffers for {} rows, {} of \
         recurrent state for {} seats, the rest the block tables) and {pool} bytes of KV pool for {} blocks; the card \
         holds {total} bytes in all, and the weights take most of it",
        shape.working_bytes_in(limits, state_value_bytes),
        limits.max_rows as u64 * shape.row_bytes(),
        limits.max_rows,
        limits.pages() as u64 * shape.seat_state_bytes_in(state_value_bytes),
        limits.pages(),
        limits.pool_blocks
    )
}

/// **The row stride of a pass's pool table** ([`Engine::choose_table_stride`]): a pass of several rows a seat (`narrow`)
/// with no streamed row (`streamed`) uploads its longest row's blocks (`prompt_blocks`), every other pass the window's
/// (`max_blocks`).
#[must_use]
pub(crate) const fn table_stride_of(
    narrow: bool,
    streamed: bool,
    prompt_blocks: usize,
    max_blocks: usize,
) -> usize {
    if narrow && !streamed {
        prompt_blocks
    } else {
        max_blocks
    }
}

/// **Each seat's blocks of a pass that reaches below the card, or none for a resident pass** (`begin_streamed_step`):
/// each distinct seat's blocks through its reach in the pass (its last row's position + 1) are read in place from the
/// host's `tables` (`max_blocks` little-endian ids a seat); where none is at or past `resident` (the first id below the
/// card) the pass streams nothing and no table is copied. **The same test as `KvStreamPlan::of_tail_in_place`'s** (a
/// seat whose lead of card blocks covers every block it uses is not streamed), so the plan is none either way and the
/// bits are unchanged. Where a seat does reach past the card, each seat's blocks through its reach are copied once, the
/// rows borrowing their seat's: the plan reads a seat's table no further (`table.get(..used)`) and the deep refusal a
/// row's no further than its own block. A seat whose reach passes its table answers the blocks it has, for the plan
/// to refuse by name.
/// **The plan's refusals come first, the same**: more rows than the window table holds (`max_rows`) is refused here
/// as `of_tail_in_place` refuses it, before the early answer, so a resident pass is refused where the plan would
/// refuse it (the plan's only refusal ahead of its seats' lead; a seat outside its table is answered the blocks above).
///
/// # Errors
/// [`StreamRefusal::RowsPastTheTable`]: more than `max_rows` rows.
///
/// [`StreamRefusal::RowsPastTheTable`]: tenta_pool_runtime::stream_plan::StreamRefusal::RowsPastTheTable
#[allow(clippy::chunks_exact_to_as_chunks)]
pub(crate) fn tables_of_a_streamed_pass(
    rows: &[StepRow],
    tables: &[u8],
    (max_blocks, max_rows): (usize, usize),
    resident: u32,
) -> Result<
    Option<std::collections::BTreeMap<u32, Vec<u32>>>,
    tenta_pool_runtime::stream_plan::StreamRefusal,
> {
    if rows.len() > max_rows {
        return Err(
            tenta_pool_runtime::stream_plan::StreamRefusal::RowsPastTheTable {
                rows: rows.len(),
                most: max_rows,
            },
        );
    }
    let width = 4 * max_blocks;
    let mut reach = std::collections::BTreeMap::<u32, u32>::new();
    for row in rows {
        let seat = reach.entry(row.slot).or_insert(0);
        *seat = (*seat).max(row.position.saturating_add(1));
    }
    let below = reach.iter().any(|(&slot, &len)| {
        let used = (len as usize).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let at = slot as usize * width;
        used > max_blocks
            || tables.get(at..at + 4 * used).is_none_or(|ids| {
                ids.chunks_exact(4).any(|word| {
                    u32::from_le_bytes([word[0], word[1], word[2], word[3]]) >= resident
                })
            })
    });
    Ok(below.then(|| {
        reach
            .into_iter()
            .map(|(slot, len)| {
                let used = (len as usize)
                    .div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize)
                    .min(max_blocks);
                let at = slot as usize * width;
                let ids = tables.get(at..at + 4 * used).map_or_else(Vec::new, |seat| {
                    seat.chunks_exact(4)
                        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                        .collect()
                });
                (slot, ids)
            })
            .collect()
    }))
}

/// **Each row's table of a streamed pass**: its seat's blocks from [`tables_of_a_streamed_pass`], borrowed (`seats`
/// holds each seat the rows name; none answers no block, for the plan to refuse by name).
pub(crate) fn row_tables_of<'a>(
    rows: &[StepRow],
    seats: &'a std::collections::BTreeMap<u32, Vec<u32>>,
) -> Vec<&'a [u32]> {
    rows.iter()
        .map(|row| seats.get(&row.slot).map_or(&[][..], Vec::as_slice))
        .collect()
}

/// The target of `card`, or the refusal of a card this backend has no kernels for.
pub(crate) fn target_of(card: &Card) -> R<Target> {
    target_of_capability(card.info().compute_capability)
}

/// The target of a card of `compute_capability`, or the refusal of one this backend has no kernels for.
pub(crate) fn target_of_capability(compute_capability: (u32, u32)) -> R<Target> {
    match compute_capability {
        (12, 1) => Ok(Target::Sm121a),
        (8, 6) => Ok(Target::Sm86),
        // Ada (RTX 4090): the Ampere profile's PTX (`.target sm_86`, `mma.sync` f16/bf16/tf32/s8,
        // `ldmatrix`, `cp.async`) runs unchanged on sm_89; its FP8 forms are a profile of their own.
        (8, 9) => Ok(Target::Sm89),
        other => Err(EngineError(format!(
            "no kernels for compute capability {other:?}"
        ))),
    }
}

pub(crate) fn load_kernel(
    card: &Arc<Card>,
    kernel: crate::emitter::PtxKernel,
    keep: &mut Vec<Arc<LoadedModule>>,
) -> R<Function> {
    let module = card.load_ptx(kernel.image.text()).map_err(fail)?;
    let function = module.function(&kernel.descriptor.name).map_err(fail)?;
    keep.push(module);
    Ok(function)
}

pub(crate) fn e<T>(r: Result<T, crate::emitter::EmitError>) -> R<T> {
    r.map_err(fail)
}

#[track_caller]
pub(crate) fn upload(card: &Arc<Card>, bytes: &[u8]) -> R<DeviceBuffer> {
    let buffer = card.alloc(bytes.len().max(16)).map_err(fail)?;
    buffer.write(bytes).map_err(fail)?;
    Ok(buffer)
}

#[track_caller]
pub(crate) fn zeros(card: &Arc<Card>, bytes: usize) -> R<DeviceBuffer> {
    let buffer = card.alloc(bytes.max(16)).map_err(fail)?;
    buffer.fill(0).map_err(fail)?;
    Ok(buffer)
}

pub(crate) fn f(v: f32) -> Arg<'static> {
    Arg::U32(v.to_bits())
}

/// A W4A4 matrix resident on the device; `pieces` of the canonical eight its contraction is cut into here (eight
/// on one card, a rank's share of them where the group splits the contraction).
struct Mxfp4 {
    data: DeviceBuffer,
    scale: DeviceBuffer,
    k: u32,
    n: u32,
    pieces: u32,
    kind: WeightKind,
    /// The matrix's tensor scale (NVFP4; one for every other kind).
    scale2: f32,
}

/// The host's own request for the host embedding (`tenta`'s slot derivation, [`keep_host_embedding_for_drafter`]): by
/// default for every hybrid model on a discrete card.
static HOST_EMBEDDING_FOR_DRAFTER: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// **Whether the embedding table stays in host memory** (a BF16 table of a hybrid model only; the engine's own rule at
/// its load): the host's request for the drafter decides ([`keep_host_embedding_for_drafter`]). (The developer switch
/// `TENTA_NVIDIA_HOST_EMBEDDING=1|0` that beat it is deleted by the no-environment rule.)
#[must_use]
pub fn host_embedding_requested() -> bool {
    HOST_EMBEDDING_FOR_DRAFTER.load(std::sync::atomic::Ordering::Relaxed)
}

/// **The host asks (or stops asking) for the host embedding** (process-wide, in process; a worker-hosted backend does not
/// see it).
pub fn keep_host_embedding_for_drafter(keep: bool) {
    HOST_EMBEDDING_FOR_DRAFTER.store(keep, std::sync::atomic::Ordering::Relaxed);
}

/// **The bytes the backend would keep in host memory if the host asked** ([`keep_host_embedding_for_drafter`]): the
/// BF16 embedding of a hybrid shape (`vocabulary x hidden x 2`, an upper bound the host holds to the manifest); zero for
/// a dense shape.
#[must_use]
pub fn host_embedding_offer(vocabulary: u64, hidden: u64, hybrid: bool) -> u64 {
    if hybrid {
        vocabulary.saturating_mul(hidden).saturating_mul(2)
    } else {
        0
    }
}

/// A table the model reads by token or by vocabulary row: the embedding and the head.
enum Table {
    Bf16(DeviceBuffer),
    /// Q8_0 codes (the embedding row-major, the head tile-major) and `f32` block scales.
    Q8 {
        codes: DeviceBuffer,
        scales: DeviceBuffer,
    },
    /// An FP8 E4M3 head, tile-major, under one `f32` scale a row.
    Fp8 {
        codes: DeviceBuffer,
        scales: DeviceBuffer,
    },
    /// A Q4_K embedding in ggml's rows.
    Q4K(DeviceBuffer),
    /// A Q6_K head in the K-quant products' tile-major layout.
    Q6K(DeviceBuffer),
    /// A Q5_K embedding in ggml's rows (`kquant_q5k_gather_f32`).
    Q5K(DeviceBuffer),
    /// A Q6_K embedding in ggml's rows (`kquant_q6k_gather_f32`); a tied head is repacked from the same bytes.
    Q6KRows(DeviceBuffer),
}

fn weight(
    card: &Arc<Card>,
    source: &mut dyn WeightSource,
    fill: &mut WeightFill,
    name: &str,
) -> R<Mxfp4> {
    weight_cut(card, source, fill, name, mxfp4_gemm_s8::CANONICAL_PIECES)
}

/// **A matrix cut**: planned from the source's kind and shape (nothing of it read), its codes and scales allocated
/// unwritten, and named in `fill` in the form its product reads.
fn weight_cut(
    card: &Arc<Card>,
    source: &mut dyn WeightSource,
    fill: &mut WeightFill,
    name: &str,
    pieces: u32,
) -> R<Mxfp4> {
    let kind = source.kind(name)?;
    let (k, n) = source.dims(name)?;
    let (ku, nu) = (k as usize, n as usize);
    let whole = |rows: u32, columns: u32| n.is_multiple_of(rows) && k.is_multiple_of(columns);
    let mut split = |form: WeightForm,
                     pull: Pull,
                     (data, scale): (usize, usize)|
     -> R<(DeviceBuffer, DeviceBuffer)> {
        let codes = held::weight_of(card, data)?;
        let scales = held::weight_of(card, scale)?;
        fill.name_split(name, (&codes, &scales), (data, scale), (form, pull))?;
        Ok((codes, scales))
    };
    let matrix = |data, scale, kind, scale2| Mxfp4 {
        data,
        scale,
        k,
        n,
        pieces,
        kind,
        scale2,
    };
    match kind {
        WeightKind::Nvfp4 => {
            if matches!(target_of(card)?, Target::Sm86 | Target::Sm89) {
                return Err(EngineError(format!(
                    "{name}: NVFP4 needs the block-scaled matrix unit"
                )));
            }
            // whole blocks of two steps' scales (`mxfp4_gemm::nvfp4_scale_tile_major_repack`)
            if !whole(16, 128) {
                return Err(EngineError(format!(
                    "{name}: an NVFP4 matrix of {n} rows by {k} columns"
                )));
            }
            let scale2 = source.nvfp4_scale2(name)?;
            let (data, scale) = split(
                WeightForm::Nvfp4Tiles { k },
                Pull::Nvfp4,
                (nu * ku / 2, nu * ku / 16),
            )?;
            Ok(matrix(data, scale, WeightKind::Nvfp4, scale2))
        }
        WeightKind::Q8 => {
            if !whole(16, 32) {
                return Err(EngineError(format!(
                    "{name}: a Q8_0 matrix of {n} rows by {k} columns"
                )));
            }
            let (data, scale) = split(
                WeightForm::Q8Tiles { k },
                Pull::Q8,
                (nu * ku, nu * ku / 32 * 4),
            )?;
            Ok(matrix(data, scale, WeightKind::Q8, 1.0))
        }
        WeightKind::Bf16 => {
            if !whole(16, 64) || pieces != 8 {
                return Err(EngineError(format!(
                    "{name}: a BF16 matrix of {n} rows by {k} columns"
                )));
            }
            let data = held::weight_of(card, nu * ku * 2)?;
            fill.name(
                name,
                &data,
                (0, nu * ku * 2),
                (WeightForm::Bf16Tiles { k }, Pull::Bf16),
            )?;
            Ok(matrix(
                data,
                held::upload_weight(card, &[0u8; 16])?,
                WeightKind::Bf16,
                1.0,
            ))
        }
        WeightKind::Fp8 => {
            if !target_of(card)?.supports_fp8_mma() || pieces != 8 {
                return Err(EngineError(format!(
                    "{name}: FP8 needs the E4M3 matrix unit and a whole card"
                )));
            }
            if !whole(16, 32) {
                return Err(EngineError(format!(
                    "{name}: an FP8 matrix of {n} rows by {k} columns"
                )));
            }
            let (data, scale) = split(WeightForm::Fp8Tiles { k }, Pull::Fp8, (nu * ku, nu * 4))?;
            Ok(matrix(data, scale, WeightKind::Fp8, 1.0))
        }
        kind @ (WeightKind::Q4K | WeightKind::Q5K | WeightKind::Q6K) => {
            if !whole(16, 256) {
                return Err(EngineError(format!(
                    "{name}: a K-quant matrix of {n} by {k}"
                )));
            }
            let (form, block) = match kind {
                WeightKind::Q4K => (WeightForm::Q4kTiles { k }, 144),
                WeightKind::Q5K => (WeightForm::Q5kTiles { k }, 176),
                _ => (WeightForm::Q6kTiles { k }, 210),
            };
            let bytes = nu * ku / 256 * block;
            let data = held::weight_of(card, bytes)?;
            fill.name(name, &data, (0, bytes), (form, Pull::KQuantRows))?;
            Ok(matrix(
                data,
                held::upload_weight(card, &[0u8; 16])?,
                kind,
                1.0,
            ))
        }
        WeightKind::Mxfp4 => {
            let s8 = matches!(target_of(card)?, Target::Sm86 | Target::Sm89);
            if !whole(16, if s8 { 32 } else { 64 }) {
                return Err(EngineError(format!(
                    "{name}: an MXFP4 matrix of {n} rows by {k} columns"
                )));
            }
            let form = if s8 {
                WeightForm::Mxfp4S8 { k }
            } else {
                WeightForm::Mxfp4Tiles { k }
            };
            let (data, scale) = split(form, Pull::Mxfp4, (nu * ku / 2, nu * ku / 32))?;
            Ok(matrix(data, scale, WeightKind::Mxfp4, 1.0))
        }
    }
}

/// **A cached layer's static cache scales** (`k_scale`, `v_scale`; ADR-0050 amendment of 2026-12-16): the release's
/// declared scales its converted file carries as `blk.<layer>.attn_k.cache_scale` and `attn_v.cache_scale` (`F32 [1]`,
/// the multiplier a code's value is read back by), or 1 for both where the file declares none (vLLM's default for a
/// static FP8 cache without a checkpoint's scales: a magnitude to 448 is held, past it saturates). A pool of half
/// precision reads neither.
///
/// # Errors
/// One of the two declared without the other, a tensor of either name that is not `F32 [1]`, or a scale that is not a
/// positive normal number.
pub(crate) fn layer_cache_scales(source: &mut dyn WeightSource, layer: usize) -> R<(f32, f32)> {
    let mut read = |plane: &str| -> R<Option<f32>> {
        let name = format!("blk.{layer}.attn_{plane}.cache_scale");
        // absent only where the source names no such tensor ([`WeightSource::scalar`]); one it names is `F32 [1]` or
        // refused by name
        let Some(value) = source.scalar(&name)? else {
            return Ok(None);
        };
        if !(value.is_normal() && value > 0.0) {
            return Err(EngineError(format!(
                "{name} is {value}, not a positive normal scale"
            )));
        }
        Ok(Some(value))
    };
    match (read("k")?, read("v")?) {
        (Some(keys), Some(values)) => Ok((keys, values)),
        (None, None) => Ok((1.0, 1.0)),
        _ => Err(EngineError(format!(
            "blk.{layer} declares one of its two cache scales"
        ))),
    }
}

/// **A vector cut**: its `f32` values' bytes allocated unwritten and named in `fill`.
fn vector(
    card: &Arc<Card>,
    source: &mut dyn WeightSource,
    fill: &mut WeightFill,
    name: &str,
) -> R<DeviceBuffer> {
    let (k, n) = source.dims(name)?;
    let bytes = k as usize * n as usize * 4;
    let buffer = held::weight_of(card, bytes)?;
    fill.name(name, &buffer, (0, bytes), (WeightForm::Copy, Pull::F32s))?;
    Ok(buffer)
}

enum Mixer {
    Delta {
        qkv: Mxfp4,
        gate: Mxfp4,
        alpha: Mxfp4,
        beta: Mxfp4,
        out: Mxfp4,
        conv: DeviceBuffer,
        a: DeviceBuffer,
        dt_bias: DeviceBuffer,
        norm: DeviceBuffer,
        window: DeviceBuffer,
        state: DeviceBuffer,
    },
    Attention {
        q: Mxfp4,
        k: Mxfp4,
        v: Mxfp4,
        out: Mxfp4,
        q_norm: DeviceBuffer,
        k_norm: DeviceBuffer,
        k_pool: DeviceBuffer,
        v_pool: DeviceBuffer,
        /// The layer's static cache scales ([`layer_cache_scales`]), read by an E4M3 pool's writer and readers.
        cache_scales: (f32, f32),
    },
}

impl Layer {
    /// Whether any matrix of the layer is Q4_K or Q6_K.
    fn has_kq(&self) -> bool {
        self.matrices()
            .into_iter()
            .any(|w| matches!(w.kind, WeightKind::Q4K | WeightKind::Q5K | WeightKind::Q6K))
    }

    /// Whether any matrix of the layer is MXFP4 or NVFP4.
    fn has_fp4(&self) -> bool {
        self.matrices()
            .into_iter()
            .any(|w| matches!(w.kind, WeightKind::Mxfp4 | WeightKind::Nvfp4))
    }

    /// Whether any matrix of the layer is FP8.
    fn has_fp8(&self) -> bool {
        self.matrices()
            .into_iter()
            .any(|w| w.kind == WeightKind::Fp8)
    }

    /// Whether any matrix of the layer is Q8_0.
    fn has_q8(&self) -> bool {
        self.matrices()
            .into_iter()
            .any(|w| w.kind == WeightKind::Q8)
    }

    fn matrices(&self) -> Vec<&Mxfp4> {
        let mixer: Vec<&Mxfp4> = match &self.mixer {
            Mixer::Delta {
                qkv,
                gate,
                alpha,
                beta,
                out,
                ..
            } => vec![qkv, gate, alpha, beta, out],
            Mixer::Attention { q, k, v, out, .. } => vec![q, k, v, out],
        };
        mixer
            .into_iter()
            .chain([&self.ffn_gate, &self.ffn_up, &self.ffn_down])
            .collect()
    }
}

struct Layer {
    attn_norm: DeviceBuffer,
    post_norm: DeviceBuffer,
    ffn_gate: Mxfp4,
    ffn_up: Mxfp4,
    ffn_down: Mxfp4,
    mixer: Mixer,
}

/// The records and the combine of a rank's key-split half-probability prompt attention.
struct FlashSplit {
    combine: Function,
    _module: Arc<LoadedModule>,
    workspace: DeviceBuffer,
    splits: u32,
}

/// The model's shape, read from the GGUF metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineShape {
    pub layers: usize,
    pub hidden: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub width: u32,
    pub key_heads: u32,
    pub value_heads: u32,
    pub taps: u32,
    pub interval: usize,
    pub vocabulary: u32,
    pub feed_forward: u32,
}

/// **The registered host bytes of the streamed key/value store** of `attention_layers` layers whose pool holds
/// `streamed_blocks` blocks past its resident prefix, a block of one layer `block_bytes_per_layer` bytes of keys and
/// values together (f16, or E4M3 codes) and `lane_bytes_per_layer` of the layer's lane past them (the
/// `Stream` engine's indexer lane, which a spilled block takes with it; zero for every other engine): the keys, values and
/// lanes of every attention layer's streamed blocks and one spare block.
#[must_use]
pub(crate) const fn streamed_store_bytes(
    attention_layers: usize,
    (block_bytes_per_layer, lane_bytes_per_layer): (u64, u64),
    streamed_blocks: u64,
) -> u64 {
    kv_stream::host_store_bytes(
        attention_layers,
        streamed_blocks as usize,
        (block_bytes_per_layer / 2) as usize,
        (attention_layers, lane_bytes_per_layer as usize),
    )
}

/// **The registrations of [`streamed_store_bytes`], one entry a piece**: the store's chunks and its spare block, as
/// the engine registers them ([`kv_stream::host_store_pieces`]; `mapped` a store read in place, Gemma 4's and the
/// `Stream` engine's).
#[must_use]
pub(crate) fn streamed_store_pieces(
    attention_layers: usize,
    (block_bytes_per_layer, lane_bytes_per_layer): (u64, u64),
    streamed_blocks: u64,
    mapped: bool,
) -> Vec<u64> {
    kv_stream::host_store_pieces(
        attention_layers,
        streamed_blocks as usize,
        (block_bytes_per_layer / 2) as usize,
        (attention_layers, lane_bytes_per_layer as usize),
        mapped,
    )
}

/// **Bytes one pool block of one cached layer of `shape` takes**, keys and values: E4M3 codes (a byte an element, the
/// layer's static scales the launch's, [`kv_e4m3::block_bytes`]) under `kv_e4m3`, else half precision.
#[must_use]
pub(crate) const fn pool_block_bytes_of(shape: &EngineShape, kv_e4m3: bool) -> u64 {
    if kv_e4m3 {
        2 * kv_e4m3::block_bytes(shape.kv_heads, CUDA_POOL_BLOCK_POSITIONS, shape.head_dim)
    } else {
        shape.kv_block_bytes_per_layer()
    }
}

/// Where a pass row's key and value go, and the entries of a row of the table: the layer's own pools and table (`own`,
/// rows of `own_blocks`), or (a row of a streamed seat) the round's ring and its table
/// (a part of a seat past the ring that does not hold a row's block writes the row's key and value to the ring's spare slot)
fn write_target<'a>(
    ring: Option<&kv_stream::LayerRing<'a>>,
    to: kv_stream::WriteTo,
    (own, own_blocks): ([&'a DeviceBuffer; 3], u32),
) -> ([&'a DeviceBuffer; 3], u32) {
    match (ring, to) {
        (Some(ring), kv_stream::WriteTo::Ring) => {
            ([ring.keys, ring.values, ring.table], ring.table_blocks)
        }
        (Some(ring), kv_stream::WriteTo::Scratch) => {
            ([ring.keys, ring.values, ring.scratch], ring.table_blocks)
        }
        _ => (own, own_blocks),
    }
}

/// Every attention layer's own pools (keys, values), in layer order.
fn attention_pools(layers: &[Layer]) -> Vec<kv_stream::LayerPool<'_>> {
    layers
        .iter()
        .filter_map(|layer| match &layer.mixer {
            Mixer::Attention { k_pool, v_pool, .. } => Some((k_pool, v_pool)),
            _ => None,
        })
        .collect()
}

/// **The attention of an engine of `shape` on `card` at `limits`** a streamed history is read by.
pub(crate) fn attention_of<'a>(
    card: &'a Arc<Card>,
    shape: &EngineShape,
    limits: &'a EngineLimits,
) -> kv_stream::StreamAttention<'a> {
    kv_stream::StreamAttention {
        card,
        kv_heads: shape.kv_heads,
        q_heads: shape.q_heads,
        head_dim: shape.head_dim,
        limits,
    }
}

/// **The ring slots made for `streamed_blocks` blocks of the store**: as many, at least `floor` (one split of the longest
/// row, so a part of a span past the ring holds whole splits), at most `most` (the cut's): a seat whose span is past the
/// ring is attended in parts, the same bits.
fn ring_slots_for(most: u32, floor: usize, streamed_blocks: usize) -> u32 {
    let wanted = u32::try_from(streamed_blocks.max(floor)).unwrap_or(u32::MAX);
    wanted.min(most)
}

/// **The card bytes a streamed engine of `shape` at `limits` holds beside its pools** (rings, tables and the records of
/// a seat past the ring), the figure its buffers are allocated by.
#[must_use]
pub(crate) fn streamed_device_bytes(
    shape: &EngineShape,
    limits: &EngineLimits,
    (target, kv_e4m3): (Target, bool),
    (ring_slots, part_rows): (u32, u32),
) -> u64 {
    kv_stream::device_bytes(kv_stream::device_shape_of(
        (shape.q_heads, shape.kv_heads, shape.head_dim),
        limits,
        target,
        (pool_block_bytes_of(shape, kv_e4m3) / 2) as usize,
        (ring_slots, part_rows),
    ))
}

/// The resident model, its seats' recurrent state, the shared KV pool and the step buffers on one card.
pub struct Engine {
    /// The card's transfer jobs (group 44), first so they drop (their stream waited) before any pool they name.
    transfer: transfer::TransferJobs,
    card: Arc<Card>,
    /// **The tokens no pick of the model's rows answers** (ABI 85): masked out of the head's rows right after the head,
    /// over this card's columns of the vocabulary ([`Self::set_suppressed`]); `None` for a model that names none.
    suppressed: Option<crate::suppressed::SuppressedMask>,
    shape: EngineShape,
    limits: EngineLimits,
    kernels: Kernels,
    layers: Vec<Layer>,
    embedding: Table,
    head: Table,
    /// **The bytes the weights hold on the card** ([`held`]).
    weights_held: u64,
    /// The reservation the weights smaller than a granule lie in, kept while the engine lives.
    _small_weights: Option<GrowableBuffer>,
    /// The reservation the step buffers smaller than a granule lie in.
    _small_steps: Option<GrowableBuffer>,
    /// **The weights and the step buffers as accounts of the card's ledger** (ADR-0069 step 2a: `Weights`, `Fixed`), held
    /// while the engine lives and given back with it.
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
    /// How the recurrent state is stored (`F32` unless an option chose a lower precision).
    state_format: recurrence::StateFormat,
    /// Whether the attention layers' pools hold E4M3 codes (a byte an element under the layer's static scales,
    /// [`layer_cache_scales`]) in place of half precision.
    kv_e4m3: bool,
    /// Whether the step in flight leaves out the vocabulary head ([`Self::step_headless`]).
    skip_head: bool,
    /// Whether any matrix (a layer's or the head) is Q4_K or Q6_K: the K-quant activations are quantised too.
    has_kq: bool,
    /// Whether any matrix is MXFP4 or NVFP4 (otherwise nothing reads the block-scaled activation codes).
    has_fp4: bool,
    /// Whether any layer matrix is Q8_0 (the Q8 activations are quantised beside the FP4 ones).
    has_q8: bool,
    /// Whether any layer matrix is FP8 (its activations are quantised to E4M3 beside the others').
    has_fp8: bool,
    /// Rows of the vocabulary head this engine computes: the vocabulary on one card, a rank's share of it.
    head_rows: u32,
    output_norm: DeviceBuffer,
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    tables: Vec<u8>,
    /// Rows a seat had in the last step: above one only each seat's last row has logits (see [`Self::logits`]).
    last_per_seat: usize,
    /// The bytes [`Self::write_rows`] last wrote to each row buffer.
    last_rows: std::sync::Mutex<LastRows>,
    buffers: Buffers,
    exchange: Option<Box<dyn Exchange>>,
    /// The stream every launch of a step and the copies of its rows are queued on (a blocking stream, so it is ordered
    /// against the legacy stream's host-embedding, seat and logits copies).
    stream: Stream,
    /// The streamed key/value history ([`kv_stream::KvStreamSide`]): nothing streamed until [`Self::enable_streaming`].
    kv: kv_stream::KvStreamSide,
    /// The pinned regions a step's row uploads are staged through, alternating by step.
    row_staging: std::sync::Mutex<crate::row_staging::RowStaging>,
    /// The slot of `buffers.picked` and of `pick_staging` the next pick kernel writes and the next read takes.
    pick_slot: usize,
    /// The drawn rows of the chained step being queued (ABI 70; set only for the length of [`Self::submit_picks`]).
    draw: Option<crate::sampled_picker::DrawnRows>,
    /// The token sources of the chained step being queued (set only for the length of [`Self::submit_picks`]).
    chain: Option<ChainPlan>,
    /// The side stream a decode graph's recording forks independent launches onto (see [`lane`]), and whether the
    /// recording running now does ([`Self::record_decode_graph`] sets it for the length of the capture).
    lane: Option<SideLane>,
    lane_on: bool,
    /// A group rank's `nvidia-tp-overlap-probe` ([`overlap_probe`]), where it was asked.
    overlap_probe: Option<overlap_probe::OverlapProbe>,
    /// A group rank's side stream for the passes it runs in halves ([`halved_pass`]), where the group's rule is on.
    halved: Option<halved_pass::HalvedPass>,
    /// The recorded graphs of a decode step's launches (one row a seat) by its rows, at most `max_rows` of them, and
    /// what the next recording may take (none under the kernel profile). A prefill chunk spreads its launches over its
    /// tokens and launches them directly.
    graph_set: graphs::DecodeGraphSet,
    /// The decode row counts graphs are recorded of ([`warm_counts`]): a decode step of rows up to the last runs as the
    /// next of them, its other rows padded (no seat, the scratch block), so its graph serves it.
    graph_counts: Vec<u32>,
    /// The page-locked host buffer [`Self::logits_into`] reads a step's logits rows into, allocated at the seal ([`Self::record_decode_graphs`]) or
    /// on its first use, [`EngineLimits::logit_rows`] rows of the engine's head wide.
    logits_pinned: Option<crate::driver::PinnedBuffer>,
    /// The page-locked host buffers the pick records of a step are copied into, one for each pick slot.
    pick_staging: [crate::driver::PinnedBuffer; 2],
    /// The sampled pick kernel and its buffers (ABI 45, group 42).
    sampler: crate::sampled_picker::SampledPicker,
    /// Shadow lanes and saved inputs for speculative verification (see [`Engine::enable_verify`]).
    verify: Option<verify::VerifyState>,
    /// The verify pass the layer loop is running, if it is one.
    verify_plan: Option<verify::PassPlan>,
    /// The arrays of a mixed pass (see [`Engine::step_runs`]), allocated on first use.
    runs: Option<runs::RunsState>,
    /// The mixed pass the layer loop is running, if it is one.
    runs_plan: Option<runs::RunsPlan>,
    /// The DFlash drafter, when one is attached (see [`Engine::attach_dflash`]).
    dflash: Option<Box<dflash::DraftState>>,
    /// Whether this rank belongs to a tensor group with a drafter (a share of it on every rank): the group then says, step by step, whether
    /// the pass is the drafter's ([`Self::set_drafter_pass`]); a card alone is in the drafter's pass whenever a drafter
    /// is attached.
    group_member: bool,
    /// Whether the pass this engine runs is the drafter's: it captures the residual the drafter follows (a pass by rows
    /// gathers the residual rows after each captured layer, see [`Self::capture_gather`]), has no fused residual add on
    /// the all-reduce path and is not padded to a recorded count. Every rank of a group runs the same pass.
    drafter_pass: bool,
    /// Whether the pass about to run is passed over by the drafter ([`Self::set_pass_over`]): a card alone runs it as a
    /// plain pass (nothing captured, the fused norms) and its ring bookkeeping moves as an append would.
    pass_over: bool,
    /// The layers whose residual the drafter captures, for a group member: a pass that runs its reductions by rows
    /// gathers the residual rows to every rank after each of them, so that every rank holds the whole residual.
    capture_gather: Vec<usize>,
    /// The splits a key head the decode attention launches while a decode step is queued (0 outside one: the plan's).
    decode_grid: std::cell::Cell<u32>,
    /// The splits a key head of the last decode attention launch.
    launched_grid: std::cell::Cell<u32>,
    /// The decode graphs of the drafter's pass of a group member, swapped in for [`Self::graph_set`] while it runs.
    drafter_graphs: graphs::DecodeGraphSet,
    /// The half-probability tensor-core prompt attention (`paged_flash_prompt_f16`, or `_e4m3` over an E4M3 pool) and
    /// its module, loaded when it is turned on ([`Engine::set_half_prompt_attention`]): every prompt row takes it.
    prompt_flash: Option<(Function, Arc<LoadedModule>)>,
    /// A tensor-parallel rank's half-probability attention runs its keys in fixed splits ([`paged_flash_split`]): the
    /// combine kernel and the splits' records.
    flash_split: Option<FlashSplit>,
    /// The positions the step in flight reaches (its longest row's length): the splits a launch needs.
    prompt_positions: u32,
    /// **The row stride of the pool table the step in flight uploads and its launches read**: a prompt or verify pass's
    /// [`kv_stream::StreamAttention::table_blocks_for`] of its longest row (its blocks to a whole split and one split past them), a decode
    /// step's (its graphs are recorded over it) and a streamed engine's `max_blocks`. Every reader of the card's table
    /// takes the stride as an argument, so a row reads the same block ids at any stride: the same bits.
    table_stride: usize,
    /// A test's knob: every step uploads its tables at `max_blocks` (the stride before the pass's width).
    #[cfg(test)]
    wide_tables: bool,
    /// The position of the first row of each seat of the step in flight.
    pass_firsts: Vec<u32>,
    /// Whether the step in flight is a prompt chunk ([`Engine::step_prompt`]) of an engine whose prompt attention is
    /// the half-probability one.
    prompt_step: bool,
    /// **Whether the step in flight is of the prompt class** (a prompt word's pass, [`Engine::step_prompt`]), whatever its
    /// width: its recurrent rows take the prompt delta rule ([`DeltaGroup`]), a one-token pass included, and it is never
    /// replayed from a recorded decode graph. A step of several rows a seat is a prompt pass too (no decode word carries
    /// consecutive rows of one seat); a step of one row a seat outside the prompt words is a decode step.
    prompt_class: bool,
    /// The device staging of the recurrent snapshots at the 256-row boundaries inside one wide prompt pass
    /// ([`Interior`]); `None` where the engine's pass is narrower than [`INTERIOR_ROWS_FLOOR`].
    interior: Option<Interior>,
    /// The seat and first position of the single-seat step in flight, which a pass with an [`Interior`] captures
    /// under; cleared when the step is done.
    pass_seat: Option<(usize, u32)>,
    /// The state page of the seat of [`Self::pass_seat`].
    pass_page: usize,
    /// Which recurrent state page each seat holds.
    state_pages: std::sync::Mutex<pages::RecurrentPagePool>,
    /// The prompt call that stopped at a layer's end ([`prompt_cut`]).
    cut: prompt_cut::PromptCut,
    /// The rotary positions and image rows handed over for the next pass (empty until used).
    images: images::ImageSupport,
    /// The attention pools of the one-budget mode (a K and a V pool a cached layer, in layer order), each reserved at its
    /// whole size and mapped as blocks are named; empty in every other mode.
    pool_maps: Vec<GrowableBuffer>,
    /// The bytes of one block in one pool, and the blocks (from block 0) mapped in every pool: the table rows seen so far
    /// name no block past it. Lowest-first block allocation keeps the mapped part a prefix.
    pool_block_bytes: usize,
    mapped_blocks: usize,
    /// The recurrent arenas of the one-budget mode and the pages mapped in each: a page is mapped when a seat takes it, and
    /// the pages above the highest one held are given back by [`Self::trim_state_pages`].
    state_maps: std::sync::Mutex<StateMaps>,
    /// **The card's account this engine's maps are charged to** (the memory plan's A12), once it joined the ledger
    /// ([`Self::attach_ledger`]): a drafter attached later charges its ring records to it.
    ledger: Option<std::sync::Arc<tenta_cache::device_ledger::Account>>,
}

/// The one-budget mode's recurrent arenas: a window arena then a state arena a delta layer, and what one page holds in each.
struct StateMaps {
    arenas: Vec<GrowableBuffer>,
    window_page_bytes: usize,
    state_page_bytes: usize,
    mapped_pages: usize,
}

impl StateMaps {
    /// The ranges of each arena that mapping the pages up to and including `page` asks for (from the mapped frontier), and
    /// the bytes those maps take in whole granules.
    fn ranges_up_to(&self, page: usize) -> (Vec<(usize, usize)>, usize) {
        let Some(granule) = self.arenas.first().map(GrowableBuffer::granule) else {
            return (Vec::new(), 0);
        };
        let pages = (page + 1).saturating_sub(self.mapped_pages);
        let ranges: Vec<(usize, usize)> = (0..self.arenas.len())
            .map(|index| {
                let one = if index % 2 == 0 {
                    self.window_page_bytes
                } else {
                    self.state_page_bytes
                };
                (self.mapped_pages * one, pages * one)
            })
            .collect();
        let needed = ranges
            .iter()
            .map(|(from, len)| (from + len).div_ceil(granule) - from.div_ceil(granule))
            .sum::<usize>()
            * granule;
        (ranges, needed)
    }
}

/// **The engine's arenas as the state page table's memory** (ADR-0069 step 4b, ruling 5): the frontier map
/// ([`Engine::map_state_page`], every arena up to the page, layer-major) and the zeroing of a page stay the engine's.
struct EnginePages<'a>(&'a Engine);

impl pages::PageMemory for EnginePages<'_> {
    fn map_up_to(&mut self, page: usize) -> R<bool> {
        match self.0.map_state_page(page) {
            Ok(()) => Ok(true),
            Err(error) if error.0 == NO_STATE_PAGE_ROOM => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn zero(&mut self, page: usize) -> R<()> {
        self.0.zero_page(page)
    }

    fn frontier(&self) -> Option<usize> {
        let maps = self
            .0
            .state_maps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (!maps.arenas.is_empty()).then_some(maps.mapped_pages)
    }
}

/// **The recurrent snapshots at the 256-row boundaries inside one prompt pass of a single seat.** A pass of
/// 1,024 rows runs each delta layer's recurrence as consecutive 256-row segments (the very arithmetic of four passes
/// of 256: the kernels' bits do not depend on how the tokens are cut into launches) and, after every segment but the
/// last, copies the live state into this staging; the convolution window at a boundary is the last `taps` inputs
/// before it, written by `conv_window_commit_f32` pointed at the staging. A boundary's page is laid out as
/// [`Engine::snapshot_slot`]'s (every delta layer's window then state), one page after another, so one copy reads
/// it out. Valid until the next word that changes any seat's state.
struct Interior {
    /// `boundaries` pages, then [`INTERIOR_SLOT_BYTES`] of zeros (the slot-zero array of the window commits).
    buffer: DeviceBuffer,
    boundaries: usize,
    page: usize,
    /// What the last captured pass holds: the seat, the position of its first row and its rows.
    held: std::sync::Mutex<Option<InteriorHeld>>,
}

#[derive(Clone, Copy)]
struct InteriorHeld {
    slot: usize,
    first: u32,
    rows: u32,
    /// With a drafter attached, what its context of the seat stood at once the pass's follow had run: the position it
    /// holds rows up to (`None`: unknown) and the first position its ring holds. A boundary's context section is
    /// valid only while both are still so (the ring has changed since otherwise).
    drafter: Option<(Option<usize>, usize)>,
}

/// Bytes of zeros after the staging pages: the device array `[0]` that names slot zero to the window commit.
const INTERIOR_SLOT_BYTES: usize = 256;
/// The rows between the snapshot boundaries inside a pass: the host's prefix grid ([`NVIDIA_PROMPT_PASS`]).
const INTERIOR_GRID: u32 = 256;
/// Most boundaries inside one pass the staging holds (a pass of 1,024 rows has three).
const INTERIOR_MAX_BOUNDARIES: usize = 3;

/// The narrowest prompt pass that keeps the staging of the snapshots inside it: 1,024 rows (the passes a host may cut its
/// prompts in without a snapshot at every 256 rows). A constant, as every pass width is (it was the environment switch
/// `TENTA_NVIDIA_INTERIOR_SNAPSHOTS`, whose `off` and 512-row `on` were developer roads, deleted by the no-environment rule).
const INTERIOR_ROWS_FLOOR: usize = 4 * INTERIOR_GRID as usize;

/// The boundaries inside one pass of `max_rows` rows that the staging holds (zero: none).
const fn interior_boundaries(max_rows: usize) -> usize {
    if max_rows < INTERIOR_ROWS_FLOOR {
        return 0;
    }
    let boundaries = max_rows / INTERIOR_GRID as usize - 1;
    if boundaries < INTERIOR_MAX_BOUNDARIES {
        boundaries
    } else {
        INTERIOR_MAX_BOUNDARIES
    }
}

/// The one-row tensor-core attention's kernels and launch shape ([`flash_decode_plan`]).
pub(crate) struct FlashDecode {
    pub(crate) decode: Function,
    pub(crate) combine: Function,
    /// The combine that also applies the attention output gate (`sigmoid_mul_f32`), writing the gated row.
    pub(crate) combine_gated: Option<Function>,
    /// The combine that hands its row to a quantiser instead of storing it (an engine whose attention output feeds a
    /// product directly): the K-quant quantiser's (`pass_attention::QuantisedRows::Kquant`) or the activation blocks'
    /// (`QuantisedRows::Blocks`, the windowed build), as the engine's `PassAttention::quantized` names.
    pub(crate) combine_quantized: Option<Function>,
    /// The key-split tile kernel of a prompt pass (the half-precision cache), whose rows take the decode attention's bits.
    pub(crate) prompt_tiles: Option<Function>,
    /// **The scaled pool's tile that keeps its planes' powers in the halves** where [`Self::prompt_tiles`] takes them
    /// into the scales ([`paged_flash_split::CodePowers`], [`pass_attention::code_tiles_powers_in_halves`]): launched
    /// for a layer whose scales [`paged_flash_split::CodePowers::of_layer`] keeps in the halves; `None` where the
    /// builds are one.
    pub(crate) prompt_tiles_powers_in_halves: Option<Function>,
    /// **The stacked decode kernel** (`paged_flash_decode_split_stacked_f16`, a windowed f16 pool under `f32`
    /// accumulators): a block takes a stack of a seat's run's rows, each row the bits of [`Self::decode`] alone; launched
    /// where a pass names its rows' run words (`PassAttention::runs`).
    pub(crate) stacked: Option<Function>,
    /// The card's SMs, over which a tile launch spreads its walking blocks (`PromptSplitLaunch::spread`).
    pub(crate) multiprocessors: u32,
    pub(crate) plan: FlashDecodePlan,
}

/// **The shape of the one-row tensor-core attention of an engine over `limits`**: the positions a split covers (the
/// numerics of a row), the splits of the whole window (a launch's fixed grid, so a decode graph can record it) and
/// the rows a launch carries so that its workspace stays within [`FLASH_DECODE_BUDGET_BYTES`] (more where the prompt workspace holds more).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FlashDecodePlan {
    /// The architecture whose split rule the plan was cut under (the grid follows the same rule).
    pub target: Target,
    pub split: u32,
    pub splits: u32,
    pub rows: u32,
    /// What the split kernels' matrix products accumulate in.
    pub accumulate: paged_flash::AttentionAccumulate,
}

impl FlashDecodePlan {
    /// The floats of workspace that a row of `q_heads` heads of `head_dim` takes in a launch: what the launch asks for and
    /// what the load allocates ([`flash_decode_allocation`]).
    pub(crate) const fn row_floats(&self, q_heads: u32, head_dim: u32) -> usize {
        paged_flash_split::split_workspace_floats(
            1,
            q_heads,
            head_dim,
            self.splits,
            self.accumulate,
        )
    }

    /// The floats of the records that a launch of the `rows` rows of a pass asks for at the most.
    pub(crate) fn launch_floats(&self, q_heads: u32, head_dim: u32, rows: u32) -> usize {
        rows.min(self.rows) as usize * self.row_floats(q_heads, head_dim)
    }
}

/// Whether an E4M3 cache is built for heads of `head_dim`: every width the one-row flash attention serves.
pub(crate) fn kv_e4m3_width_served(head_dim: u32) -> bool {
    paged_flash::paged_flash_supports(head_dim)
}

/// The refusal of a model whose attention shape the one attention order does not serve.
pub(crate) fn unserved_attention(head_dim: u32, q_heads: u32, kv_heads: u32) -> EngineError {
    EngineError(format!(
        "the attention of {q_heads} query heads over {kv_heads} key heads of width {head_dim} is not served: \
         the one attention order needs a width that is a multiple of 16 from 64 to 256 (of 32 past 144), a query head count \
         that is a multiple of the key head count, and at most 16 query heads a key head"
    ))
}

/// The bytes of workspace one launch of the one-row tensor-core attention may use at the least: what a launch always
/// had.
const FLASH_DECODE_BUDGET_BYTES: u64 = 48 << 20;

/// The most a launch may use: eight rows of the widest plan (512 splits) of the 24-head, 256-wide models (102 MB; 66 MB
/// for 32 heads of 128), so a step of eight seats is one launch and a recorded graph keeps its launch count whatever the
/// window. A launch's budget is the least above [`FLASH_DECODE_BUDGET_BYTES`] that the prompt pass's tile workspace
/// already holds (up to this figure), so the working set, the larger of the two ([`flash_decode_bytes`]), is the one it
/// always was, whatever the window or the rows.
const FLASH_DECODE_BUDGET_MOST_BYTES: u64 = 112 << 20;

/// [`FlashDecodePlan`] of a model of `head_dim`, `q_heads` and `kv_heads` over `limits`, or `None` where the kernel is
/// not built for it.
#[must_use]
pub(crate) fn flash_decode_plan(
    target: Target,
    head_dim: u32,
    q_heads: u32,
    kv_heads: u32,
    limits: &EngineLimits,
) -> Option<FlashDecodePlan> {
    if !paged_flash_decode::paged_flash_decode_supports(head_dim, q_heads, kv_heads) {
        return None;
    }
    let window = u32::try_from(limits.max_blocks)
        .ok()?
        .saturating_mul(CUDA_POOL_BLOCK_POSITIONS);
    let split = paged_flash_decode::paged_flash_decode_split_positions(target, kv_heads);
    let splits = window.div_ceil(split).clamp(
        1,
        paged_flash_decode::paged_flash_decode_max_splits(target, kv_heads),
    );
    // the workspace is priced in records of `f32` columns whatever the accumulation (half columns fill half of it), so
    // a launch's budget and rows are the same under either
    let prompt_bytes = paged_flash_split::prompt_tile_all_heads_bytes(
        q_heads,
        head_dim,
        splits,
        paged_flash::AttentionAccumulate::F32,
    );
    let budget = prompt_bytes.clamp(FLASH_DECODE_BUDGET_BYTES, FLASH_DECODE_BUDGET_MOST_BYTES);
    let rows =
        paged_flash_decode::paged_flash_decode_rows_per_launch(budget, q_heads, head_dim, splits)
            .min(u32::try_from(limits.max_rows).unwrap_or(u32::MAX));
    Some(FlashDecodePlan {
        target,
        split,
        splits,
        rows,
        accumulate: limits
            .attention_accumulate
            .unwrap_or(paged_flash_decode::flash_split_rule(target).accumulate),
    })
}

/// The figures of the engine's own [`flash_decode_plan`] for a window: the positions of a split, the splits of the window
/// and the rows a launch carries, or `None` where the kernel is not built for the model.
#[must_use]
pub fn flash_decode_figures(
    target: Target,
    head_dim: u32,
    q_heads: u32,
    kv_heads: u32,
    limits: &EngineLimits,
) -> Option<(u32, u32, u32)> {
    flash_decode_plan(target, head_dim, q_heads, kv_heads, limits)
        .map(|plan| (plan.split, plan.splits, plan.rows))
}

/// The splits a key head a decode launch needs to hold its longest row (`longest` positions): the splits the row is cut
/// into, rounded up to a power of two (so the recorded decode graph is retargeted only when the longest row doubles) and
/// capped by the plan's. This is the launch's grid; the kernel's own cap (`plan.splits`) and the record stride stay the
/// plan's, so every row keeps the bits of its effective split, and a block past a row's splits would only have exited.
#[must_use]
pub(crate) fn flash_decode_grid(plan: &FlashDecodePlan, kv_heads: u32, longest: u32) -> u32 {
    flash_decode_grid_by(plan, kv_heads, longest, |kv_heads, len| {
        paged_flash_decode::paged_flash_decode_effective_split(plan.target, kv_heads, len)
    })
}

/// [`flash_decode_grid`] over `effective_split(kv_heads, len)`, the positions a split covers in a row of `len`: the
/// kernels' own rule (so the grid follows it wherever it differs, as the cap of another architecture does), never a
/// copy of it.
pub(crate) fn flash_decode_grid_by(
    plan: &FlashDecodePlan,
    kv_heads: u32,
    longest: u32,
    effective_split: impl Fn(u32, u32) -> u32,
) -> u32 {
    let longest = longest.max(1);
    longest
        .div_ceil(effective_split(kv_heads, longest))
        .next_power_of_two()
        .min(plan.splits)
        .max(1)
}

/// Bytes of the one-row attention's workspace the placement charges where it names no card's target (zero where the
/// attention is not built): the most any target allocates ([`flash_decode_allocation`]).
pub(crate) fn flash_decode_bytes(
    head_dim: u32,
    q_heads: u32,
    kv_heads: u32,
    limits: &EngineLimits,
) -> u64 {
    Target::ALL
        .into_iter()
        .map(|target| flash_decode_allocation(target, head_dim, q_heads, kv_heads, limits))
        .max()
        .unwrap_or(0)
}

/// Bytes of the one-row attention's workspace a card of `target` allocates: always the records of one full decode launch
/// of its own plan ([`FlashDecodePlan::rows`]), so no pass, whatever its rows, launches past the buffer. No other
/// target's plan bounds them: a launch's rows are whole, so a plan of fewer splits may fill more of the same budget.
///
/// The GB10 launches a prompt tile in groups of heads (one head's records the least) and keeps no more than that beside
/// it. Every other target keeps the larger of the decode launch and the prompt tile over all heads, by sm_89's plan (the
/// widest) in records of `f32` columns: sm_86's records of half columns ([`paged_flash::RecordColumns::of`]) fill half of
/// it, so a prompt tile launch holds twice the head-tiles (measured faster than a workspace cut to half columns,
/// `evidence/TF-P02-104/nvidia-half-split-records-20261204.md`).
pub(crate) fn flash_decode_allocation(
    target: Target,
    head_dim: u32,
    q_heads: u32,
    kv_heads: u32,
    limits: &EngineLimits,
) -> u64 {
    flash_decode_plan(target, head_dim, q_heads, kv_heads, limits).map_or(0, |plan| {
        let own = plan.launch_floats(q_heads, head_dim, plan.rows) as u64 * 4;
        if target == Target::Sm121a {
            let tile = paged_flash_split::prompt_workspace_floats(
                head_dim,
                paged_flash_split::prompt_tile_splits(head_dim, plan.splits, plan.accumulate),
                plan.accumulate,
            );
            return own.max(tile as u64 * 4);
        }
        let single = paged_flash::AttentionAccumulate::F32;
        flash_decode_plan(Target::Sm89, head_dim, q_heads, kv_heads, limits).map_or(own, |widest| {
            let (rows, splits) = (widest.rows as usize, widest.splits);
            let launch =
                paged_flash_split::split_workspace_floats(rows, q_heads, head_dim, splits, single);
            let tile =
                paged_flash_split::prompt_tile_all_heads_bytes(q_heads, head_dim, splits, single);
            own.max(launch as u64 * 4).max(tile)
        })
    })
}

/// **The block indices the attention kernels address, where a streamed pool's ring reaches past them** (`None` where it
/// does not): a ring is its own buffer whose slots a ring launch numbers from zero, the spare slot past them too, so every
/// index up to `ring_slots` is one the kernels multiply in a 32-bit word ([`crate::plugin::kernel_block_indices`]); the
/// resident blocks are held to the same bound where the pool is cut (`addressable_pool_blocks`).
pub(crate) fn ring_past_the_kernels(ring_slots: u32, kv_values: u64) -> Option<u64> {
    let indices = crate::plugin::kernel_block_indices(kv_values);
    (u64::from(ring_slots) + 1 > indices).then_some(indices)
}

struct Buffers {
    x: DeviceBuffer,
    h: DeviceBuffer,
    h_last: DeviceBuffer,
    proj: DeviceBuffer,
    tmp: DeviceBuffer,
    qd: DeviceBuffer,
    qs: DeviceBuffer,
    /// The Q8_0 products' quantised activations: `s8` codes and `f32` block scales.
    q8c: DeviceBuffer,
    q8s: DeviceBuffer,
    /// The FP8 products' quantised activations: E4M3 codes and one `f32` scale a token.
    f8c: DeviceBuffer,
    /// **[`Self::f8c`] as tensor maps**, one a contraction the model's FP8 products may read (`k` a multiple of 128: the
    /// hidden width, the attention's and the recurrence's inner widths, the feed-forward's), each a device copy of the
    /// 128-byte map over `[rows][k]` codes in boxes of 128 codes by 128 rows with the 128-byte swizzle; empty off
    /// sm_121a. A product whose `k` has none keeps the copy-fed tile.
    f8c_maps: Vec<(u32, DeviceBuffer)>,
    f8s: DeviceBuffer,
    /// The K-quant products' quantised activations: `s8` codes, `f32` block scales and `s32` block sums.
    kqx: DeviceBuffer,
    kqd: DeviceBuffer,
    kqa: DeviceBuffer,
    mixed: DeviceBuffer,
    z: DeviceBuffer,
    alpha: DeviceBuffer,
    beta: DeviceBuffer,
    conv_out: DeviceBuffer,
    attended: DeviceBuffer,
    gate_b: DeviceBuffer,
    up_b: DeviceBuffer,
    act_b: DeviceBuffer,
    qfull: DeviceBuffer,
    qrow: DeviceBuffer,
    qgate: DeviceBuffer,
    kproj: DeviceBuffer,
    vproj: DeviceBuffer,
    attn_out: DeviceBuffer,
    /// The records of the one-row tensor-core attention ([`FlashDecodePlan::rows`] rows a launch).
    flash_work: DeviceBuffer,
    attn_gated: DeviceBuffer,
    logits: DeviceBuffer,
    /// The pick records of the pick kernels, two slots: a chained ticket alternates them, every other step uses the slot
    /// [`Engine::pick_slot`] names.
    picked: [DeviceBuffer; 2],
    ids: DeviceBuffer,
    /// The row of the previous ticket's picks each row of a chained step reads its token from.
    chain_src: DeviceBuffer,
    pos: DeviceBuffer,
    lens: DeviceBuffer,
    slots: DeviceBuffer,
    table: DeviceBuffer,
    /// The partial sums of the BF16 matrix products (`bf16_gemm_split`): [`bf16_gemm::SPLITS`] planes of `f32`.
    bf16_parts: DeviceBuffer,
    /// The head's input rows rounded to BF16 once, for `bf16_gemm_g4` ([`HEAD_GROUPED_ROWS`]).
    head_x: DeviceBuffer,
    /// The parts of a product cut across blocks ([`S8Product::Parts`]), [`parts_capacity`] f32.
    parts_out: DeviceBuffer,
    /// The split prompt launch's group records ([`EngineShape::delta_records_bytes`]), where the table splits it.
    delta_records: Option<DeviceBuffer>,
}

/// **Bytes of one seat's recurrent state in one delta layer**, stored as `format`: the one size every reader of a state arena
/// (the arena's cut, the in-pass staging, the one-budget page maps, snapshots and restores, the capture's views) and the
/// kernels' page index use. Never an arena's length over its pages: a one-budget arena is a reservation rounded up to the
/// map granule, and that quotient was a megabyte past a page at two pages (the GB10's `--max-sequences 2` start failed).
pub(crate) const fn state_page_bytes(
    shape: &EngineShape,
    format: recurrence::StateFormat,
) -> usize {
    (shape.value_heads * shape.width * shape.width) as usize * format.bytes() as usize
}

impl Engine {
    /// Bytes of one seat's recurrent state in one delta layer, in the storage format.
    fn state_bytes_per_seat(&self) -> usize {
        state_page_bytes(&self.shape, self.state_format)
    }

    /// The storage format of the recurrent state.
    #[must_use]
    pub const fn state_format(&self) -> recurrence::StateFormat {
        self.state_format
    }

    /// The shape of the model in `file`.
    ///
    /// # Errors
    /// A missing or malformed metadata key.
    pub fn shape_of(file: &GgufFile) -> R<EngineShape> {
        let u = |k: &str| file.unsigned(k).map_err(fail);
        Ok(EngineShape {
            // a model with a multi-token-prediction block keeps it after its last layer: the engine runs the others
            layers: (u("qwen35.block_count")?
                - file.unsigned("qwen35.nextn_predict_layers").unwrap_or(0))
                as usize,
            hidden: u("qwen35.embedding_length")? as u32,
            q_heads: u("qwen35.attention.head_count")? as u32,
            kv_heads: u("qwen35.attention.head_count_kv")? as u32,
            head_dim: u("qwen35.attention.key_length")? as u32,
            rotary_dim: u("qwen35.rope.dimension_count")? as usize,
            rope_base: file.float("qwen35.rope.freq_base").map_err(fail)?,
            eps: file
                .float("qwen35.attention.layer_norm_rms_epsilon")
                .map_err(fail)?,
            width: u("qwen35.ssm.state_size")? as u32,
            key_heads: u("qwen35.ssm.group_count")? as u32,
            value_heads: u("qwen35.ssm.time_step_rank")? as u32,
            taps: u("qwen35.ssm.conv_kernel")? as u32,
            interval: u("qwen35.full_attention_interval")? as usize,
            feed_forward: u("qwen35.feed_forward_length")? as u32,
            vocabulary: file
                .tensors
                .get("token_embd.weight")
                .ok_or_else(|| EngineError("no embedding".into()))?
                .dims[1] as u32,
        })
    }

    /// Loads the model of `file` onto `card` with `limits`; `layers_limit` loads only the first layers (diagnostics).
    ///
    /// # Errors
    /// Missing tensors, a driver refusal or a kernel that does not build.
    pub fn from_gguf(
        card: &Arc<Card>,
        file: &mut GgufFile,
        limits: EngineLimits,
        layers_limit: Option<usize>,
    ) -> R<Self> {
        let shape = Self::shape_of(file)?;
        Self::from_source(card, &shape, &mut GgufSource(file), limits, layers_limit)
    }

    /// Loads the model of `shape` from `source` onto `card` with `limits`.
    ///
    /// # Errors
    /// Missing tensors, a driver refusal or a kernel that does not build.
    pub fn from_source(
        card: &Arc<Card>,
        shape: &EngineShape,
        file: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
    ) -> R<Self> {
        Self::from_source_with(card, shape, file, limits, layers_limit, None, false)
    }

    /// [`Self::from_source`] with the recurrent state stored in `state_format` (the plan's `recurrent-state` role).
    ///
    /// # Errors
    /// As [`Self::from_source`].
    pub fn from_source_in(
        card: &Arc<Card>,
        shape: &EngineShape,
        file: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        state_format: recurrence::StateFormat,
    ) -> R<Self> {
        Self::from_source_in_kv(card, shape, file, limits, layers_limit, state_format, false)
    }

    /// [`Self::from_source_in`] with the attention pools allocated as an E4M3 cache when `kv_e4m3` (a code an element under
    /// the layer's static scales, the dense engine's layout; the keys are rotated in `f32` first, then quantised).
    ///
    /// # Errors
    /// As [`Self::from_source`], and a head width the E4M3 cache is not built for under `kv_e4m3`.
    pub fn from_source_in_kv(
        card: &Arc<Card>,
        shape: &EngineShape,
        file: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        state_format: recurrence::StateFormat,
        kv_e4m3: bool,
    ) -> R<Self> {
        Self::from_source_in_kv_budget(
            card,
            shape,
            file,
            limits,
            layers_limit,
            state_format,
            kv_e4m3,
            false,
        )
    }

    /// [`Self::from_source_in_kv`] in the internal **one-budget** pool mode (ADR-0067 step 4, the memory plan of
    /// 2026-11-14): with `one_budget` the attention pools are reserved at their whole size and physical memory is
    /// mapped into them as seats' block-table rows name blocks ([`Self::set_table_row`]), and given back by
    /// [`Self::trim_pool`], so the pool's bytes are the mapped granules and not the load's reservation. Without it
    /// (every path today) the pools are plain allocations, byte for byte as before. Reached from tests and the
    /// host-test harness until the wire pool kind of the flip maps onto it.
    ///
    /// # Errors
    /// As [`Self::from_source_in_kv`], and a card without virtual memory management under `one_budget`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_source_in_kv_budget(
        card: &Arc<Card>,
        shape: &EngineShape,
        file: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        state_format: recurrence::StateFormat,
        kv_e4m3: bool,
        one_budget: bool,
    ) -> R<Self> {
        Self::cut(
            card,
            shape,
            file,
            (limits, layers_limit),
            state_format,
            (kv_e4m3, one_budget),
        )?
        .filled_from(file)
    }

    /// **The engine cut, for its weights to be placed as they arrive** ([`EngineCut`]): what
    /// [`Self::from_source_in_kv_budget`] builds before a weight is read; the finish takes the embedding the host keeps.
    ///
    /// # Errors
    /// As [`Self::from_source_in_kv_budget`], but for what the weights' bytes refuse.
    pub(crate) fn cut(
        card: &Arc<Card>,
        shape: &EngineShape,
        file: &mut dyn WeightSource,
        (limits, layers_limit): (EngineLimits, Option<usize>),
        state_format: recurrence::StateFormat,
        (kv_e4m3, one_budget): (bool, bool),
    ) -> R<EngineCut<Self>> {
        if kv_e4m3 && !kv_e4m3_width_served(shape.head_dim) {
            return Err(EngineError(
                "the E4M3 cache is built for heads that are a multiple of 64 up to 256, and every width the flash attention serves where it is the attention".into(),
            ));
        }
        Self::build(
            card,
            shape,
            file,
            limits,
            layers_limit,
            None,
            state_format,
            kv_e4m3,
            one_budget,
        )
        .map_err(|error| {
            if ran_out_of_memory(&error) {
                EngineError(out_of_memory(
                    shape,
                    &limits,
                    card.info().total_memory,
                    state_format.bytes(),
                ))
            } else {
                error
            }
        })
        .map(|(engine, fill)| EngineCut::new(fill, move |_| Ok(engine)))
    }

    /// [`Self::from_source`] for one rank of a tensor group: `source` answers the rank's shards, `shape` is the
    /// rank's, and every product whose contraction the group splits (`ssm_out`, `attn_output`, `ffn_down`) runs
    /// over the rank's pieces and is completed by `exchange` before the residual add. Its pools hold E4M3 codes under
    /// `kv_e4m3` (the rank's own key heads, each layer's static scales the whole model's), else half precision.
    ///
    /// # Errors
    /// What [`Self::from_source`] refuses, a card without the BF16 `mma` product, or a head width the E4M3 cache is not
    /// built for under `kv_e4m3`.
    pub(crate) fn from_source_with(
        card: &Arc<Card>,
        shape: &EngineShape,
        file: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        exchange: Option<Box<dyn Exchange>>,
        kv_e4m3: bool,
    ) -> R<Self> {
        if kv_e4m3 && !kv_e4m3_width_served(shape.head_dim) {
            return Err(EngineError(format!(
                "the E4M3 key/value cache is not built for heads of {}",
                shape.head_dim
            )));
        }
        // the direct road (examples, tests) keeps the exact `f32` state; a served model takes its plan's
        let state_format = recurrence::StateFormat::F32;
        Self::build(
            card,
            shape,
            file,
            limits,
            layers_limit,
            exchange,
            state_format,
            kv_e4m3,
            false,
        )
        .map_err(|error| {
            if ran_out_of_memory(&error) {
                EngineError(out_of_memory(
                    shape,
                    &limits,
                    card.info().total_memory,
                    state_format.bytes(),
                ))
            } else {
                error
            }
        })
        .and_then(|(engine, fill)| EngineCut::new(fill, move |_| Ok(engine)).filled_from(file))
    }

    /// **The engine cut**: every kernel, step buffer, pool and weight allocated, the weights not yet written; the
    /// [`WeightFill`] names each weight's destination, by its name, for its bytes as they arrive. `file` is asked only
    /// each tensor's kind and shape (and an NVFP4 matrix's tensor scale).
    #[allow(clippy::too_many_arguments)]
    fn build(
        card: &Arc<Card>,
        shape: &EngineShape,
        file: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        exchange: Option<Box<dyn Exchange>>,
        state_format: recurrence::StateFormat,
        kv_e4m3: bool,
        one_budget: bool,
    ) -> R<(Self, WeightFill)> {
        let shape = *shape;
        let split_pieces = exchange
            .as_ref()
            .map_or(mxfp4_gemm_s8::CANONICAL_PIECES, |x| x.pieces());
        let layers_n = shape.layers.min(layers_limit.unwrap_or(usize::MAX));
        let t = target_of(card)?;
        // every weight the build uploads is counted at what its allocation takes (the memory contract's C6), packed end to
        // end in one reservation
        let weights_held = held::Held::open_packed(card, held::HeldKind::Weights);
        let steps_held = held::Held::open(card, held::HeldKind::Steps);
        let mut keep = Vec::new();
        // the model's FP4 format: layer 0's feed-forward gate is FP4 in every profile this engine runs
        let fp4 = file.kind("blk.0.ffn_gate.weight")?;
        if fp4 == WeightKind::Q8 {
            return Err(EngineError("the feed-forward gate is Q8_0, not FP4".into()));
        }
        let nv = fp4 == WeightKind::Nvfp4;
        let mut q8_gemm_kernels = Vec::new();
        for groups in [1, 2, 4, 8] {
            q8_gemm_kernels.push(load_kernel(
                card,
                e(q8_gemm::q8_gemm_s8(t, groups))?,
                &mut keep,
            )?);
        }
        // the tilings the K-quant products take over every pass width
        let mut tilings: Vec<(u32, usize)> = Vec::new();
        for rows in 1..=1024u32 {
            let tiling = kquant_gemm::product_tiling(t, rows);
            if !tilings.contains(&tiling) {
                tilings.push(tiling);
            }
        }
        let mut kq_q4k = Vec::new();
        let mut kq_q6k = Vec::new();
        let mut kq_q5k = Vec::new();
        for &(row_tiles, groups) in &tilings {
            kq_q4k.push((
                (row_tiles, groups),
                load_kernel(
                    card,
                    e(kquant_gemm::q4k_gemm(t, row_tiles, groups))?,
                    &mut keep,
                )?,
            ));
            kq_q5k.push((
                (row_tiles, groups),
                load_kernel(
                    card,
                    e(kquant_gemm::q5k_gemm(t, row_tiles, groups))?,
                    &mut keep,
                )?,
            ));
            kq_q6k.push((
                (row_tiles, groups),
                load_kernel(
                    card,
                    e(kquant_gemm::q6k_gemm(t, row_tiles, groups))?,
                    &mut keep,
                )?,
            ));
        }
        // measured on the GB10: four stages 7-20 % faster than three at every shape, five and six no better
        let q8_tiled_stages = if t == Target::Sm121a {
            4
        } else {
            mxfp4_gemm::TILED_STAGES
        };
        // heads of 512 have their split attention, but this engine's gated and quantised combines are not built for
        // them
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
        let mut kernels = Kernels {
            kq_quant: load_kernel(
                card,
                e(kquant_gemm::kquant_quantize_activations(t))?,
                &mut keep,
            )?,
            kq_silu_quant: load_kernel(
                card,
                e(kquant_gemm::kquant_silu_quantize_activations(t))?,
                &mut keep,
            )?,
            kq_q4k,
            kq_q6k,
            kq_q5k,
            // measured on the RTX 3090 (compute capability 8.6) only
            kq_chain: [
                load_kernel(
                    card,
                    e(kquant_gemm::q4k_gemm_chain(t, KQ_CHAIN_WARPS))?,
                    &mut keep,
                )?,
                load_kernel(
                    card,
                    e(kquant_gemm::q5k_gemm_chain(t, KQ_CHAIN_WARPS))?,
                    &mut keep,
                )?,
                load_kernel(
                    card,
                    e(kquant_gemm::q6k_gemm_chain(t, KQ_CHAIN_WARPS))?,
                    &mut keep,
                )?,
            ],
            kq_prompt: if card.info().compute_capability == (8, 6) {
                let (rt, groups) = KQ_PROMPT_TILING;
                let q6k = e(kquant_gemm::q6k_gemm(t, rt, groups))?;
                Some(KqPromptTile {
                    q4k: load_kernel(card, e(kquant_gemm::q4k_gemm(t, rt, groups))?, &mut keep)?,
                    q6k_shared: q6k.descriptor.bounds.max_dynamic_shared_bytes,
                    q6k: load_kernel(card, q6k, &mut keep)?,
                    multiprocessors: card.info().multiprocessors,
                })
            } else {
                None
            },
            gather_q4k: load_kernel(card, e(kquant_gemm::q4k_embedding_gather(t))?, &mut keep)?,
            gather_q5k: load_kernel(card, e(kquant_gemm::q5k_embedding_gather(t))?, &mut keep)?,
            gather_q6k: load_kernel(card, e(kquant_gemm::q6k_embedding_gather(t))?, &mut keep)?,
            rms: load_kernel(card, e(rms_norm::rms_norm_f32(t))?, &mut keep)?,
            add_rms: load_kernel(card, e(rms_norm::add_rms_norm_f32(t))?, &mut keep)?,
            quant: if nv {
                load_kernel(card, e(mxfp4_quantize::nvfp4_quantize_f32(t))?, &mut keep)?
            } else {
                load_kernel(card, e(mxfp4_quantize::mxfp4_quantize_f32(t))?, &mut keep)?
            },
            q8_quant: load_kernel(card, e(q8_gemm::q8_quantize_f32(t))?, &mut keep)?,
            q8_gemm: q8_gemm_kernels.try_into().map_err(|_| "four Q8 kernels")?,
            q8_tiled: if q8_tiled_stages == mxfp4_gemm::TILED_STAGES {
                load_kernel(card, e(q8_gemm::q8_gemm_s8_tiled(t))?, &mut keep)?
            } else {
                load_kernel(
                    card,
                    e(q8_gemm::q8_gemm_s8_tiled_stages(t, q8_tiled_stages))?,
                    &mut keep,
                )?
            },
            q8_tiled_stages,
            fp8_wide: if t == Target::Sm121a {
                Some([
                    load_kernel(
                        card,
                        e(q8_gemm::fp8_gemm_tiled_wide(t, FP8_WIDE_STAGES[0]))?,
                        &mut keep,
                    )?,
                    load_kernel(
                        card,
                        e(q8_gemm::fp8_gemm_tiled_wide(t, FP8_WIDE_STAGES[1]))?,
                        &mut keep,
                    )?,
                ])
            } else {
                None
            },
            // (loaded behind the weights, for a file that holds an FP8 matrix)
            fp8_wide_map: None,
            fp8: if t.supports_fp8_mma() {
                Some((
                    load_kernel(card, e(q8_gemm::fp8_quantize_f32(t))?, &mut keep)?,
                    load_kernel(
                        card,
                        e(q8_gemm::fp8_gemm_tiled_stages(t, q8_gemm::FP8_TILED_STAGES))?,
                        &mut keep,
                    )?,
                ))
            } else {
                None
            },
            rms_fp8: if t == Target::Sm121a {
                Some([
                    load_kernel(
                        card,
                        e(rms_norm::rms_fp8_quantize_f32(t, false))?,
                        &mut keep,
                    )?,
                    load_kernel(card, e(rms_norm::rms_fp8_quantize_f32(t, true))?, &mut keep)?,
                ])
            } else {
                None
            },
            rms_fp8_bf16: if t == Target::Sm121a {
                Some([
                    load_kernel(
                        card,
                        e(rms_norm::rms_fp8_quantize_bf16_f32(t, false))?,
                        &mut keep,
                    )?,
                    load_kernel(
                        card,
                        e(rms_norm::rms_fp8_quantize_bf16_f32(t, true))?,
                        &mut keep,
                    )?,
                ])
            } else {
                None
            },
            gather_q8: load_kernel(card, e(q8_gemm::embedding_gather_q8_f32(t))?, &mut keep)?,
            gemm: if matches!(t, Target::Sm86 | Target::Sm89) {
                Gemm::Bf16Mma {
                    decode: load_kernel(
                        card,
                        e(mxfp4_gemm_s8::mxfp4_decode_activations_paired(t))?,
                        &mut keep,
                    )?,
                    whole: S8Products::load(card, t, mxfp4_gemm_s8::CANONICAL_PIECES, &mut keep)?,
                    split: if split_pieces == mxfp4_gemm_s8::CANONICAL_PIECES {
                        None
                    } else {
                        Some(S8Products::load(card, t, split_pieces, &mut keep)?)
                    },
                    multiprocessors: card.info().multiprocessors,
                    xb: held::step_zeros(card, widest_k(&shape) as usize * limits.max_rows)?,
                    xsf: held::step_zeros(card, widest_k(&shape) as usize / 8 * limits.max_rows)?,
                    trees: [
                        load_kernel(card, e(mxfp4_gemm_s8::tree_parts_f32(t, 4))?, &mut keep)?,
                        load_kernel(card, e(mxfp4_gemm_s8::tree_parts_f32(t, 8))?, &mut keep)?,
                        load_kernel(card, e(mxfp4_gemm_s8::tree_parts_f32(t, 2))?, &mut keep)?,
                    ],
                }
            } else if exchange.is_some() {
                return Err(EngineError(
                    "a tensor-parallel rank needs the sm_86 product of its pieces".into(),
                ));
            } else if nv {
                Gemm::BlockScaled {
                    decode: DECODE_UNROLLS
                        .map(|unroll| {
                            load_kernel(
                                card,
                                e(mxfp4_gemm::nvfp4_w4a4_gemm_tile_major(t, unroll))?,
                                &mut keep,
                            )
                        })
                        .into_iter()
                        .collect::<Result<Vec<_>, _>>()?
                        .try_into()
                        .map_err(|_| EngineError("the decode products".into()))?,
                    tiled: load_kernel(card, e(mxfp4_gemm::nvfp4_w4a4_gemm_tiled(t))?, &mut keep)?,
                    tiled_deep: load_kernel(
                        card,
                        e(mxfp4_gemm::nvfp4_w4a4_gemm_tiled_deep(t))?,
                        &mut keep,
                    )?,
                    tiled_wide: load_kernel(
                        card,
                        e(mxfp4_gemm::nvfp4_w4a4_gemm_tiled_wide(t))?,
                        &mut keep,
                    )?,
                    tiled_k256: None,
                    pipelined: None,
                    pipelined_silu: None,
                    nvfp4_pipelined: Some(load_kernel(
                        card,
                        e(mxfp4_gemm::nvfp4_w4a4_gemm_pipelined(
                            t,
                            NVFP4_PIPELINED.0,
                            NVFP4_PIPELINED.1,
                            NVFP4_PIPELINED.2,
                        ))?,
                        &mut keep,
                    )?),
                    nvfp4_pipelined_silu: Some(load_kernel(
                        card,
                        e(mxfp4_gemm::nvfp4_w4a4_gemm_pipelined_silu(
                            t,
                            NVFP4_PIPELINED.0,
                            NVFP4_PIPELINED.1,
                        ))?,
                        &mut keep,
                    )?),
                }
            } else {
                Gemm::BlockScaled {
                    decode: DECODE_UNROLLS
                        .map(|unroll| {
                            load_kernel(
                                card,
                                e(mxfp4_gemm::mxfp4_w4a4_gemm_tile_major(t, unroll))?,
                                &mut keep,
                            )
                        })
                        .into_iter()
                        .collect::<Result<Vec<_>, _>>()?
                        .try_into()
                        .map_err(|_| EngineError("the decode products".into()))?,
                    tiled: load_kernel(card, e(mxfp4_gemm::mxfp4_w4a4_gemm_tiled(t))?, &mut keep)?,
                    tiled_deep: load_kernel(
                        card,
                        e(mxfp4_gemm::mxfp4_w4a4_gemm_tiled_deep(t))?,
                        &mut keep,
                    )?,
                    tiled_wide: load_kernel(
                        card,
                        e(mxfp4_gemm::mxfp4_w4a4_gemm_tiled_wide(t))?,
                        &mut keep,
                    )?,
                    tiled_k256: Some(load_kernel(
                        card,
                        e(mxfp4_gemm::mxfp4_w4a4_gemm_tiled_k256(t))?,
                        &mut keep,
                    )?),
                    pipelined: Some([
                        load_kernel(card, e(pipelined_kernel(t, 0))?, &mut keep)?,
                        load_kernel(card, e(pipelined_kernel(t, 1))?, &mut keep)?,
                        load_kernel(card, e(pipelined_kernel(t, 2))?, &mut keep)?,
                    ]),
                    pipelined_silu: Some([
                        load_kernel(card, e(pipelined_fused_kernel(t, 0, false))?, &mut keep)?,
                        load_kernel(card, e(pipelined_fused_kernel(t, 1, false))?, &mut keep)?,
                    ]),
                    nvfp4_pipelined: None,
                    nvfp4_pipelined_silu: None,
                }
            },
            bf16: load_kernel(card, e(bf16_gemm::bf16_gemm(t))?, &mut keep)?,
            bf16_grouped: load_kernel(card, e(bf16_gemm::bf16_gemm_grouped(t))?, &mut keep)?,
            round_bf16: load_kernel(card, e(bf16_gemm::round_rows_bf16(t))?, &mut keep)?,
            bf16_split: load_kernel(card, e(bf16_gemm::bf16_gemm_split(t))?, &mut keep)?,
            bf16_sum: load_kernel(card, e(bf16_gemm::bf16_sum_splits(t))?, &mut keep)?,
            gather_last: load_kernel(card, e(elementwise::gather_last_rows_f32(t))?, &mut keep)?,
            chain_ids: load_kernel(card, e(elementwise::chain_ids_u32(t))?, &mut keep)?,
            rms_kq: [
                load_kernel(card, e(rms_norm::rms_quantize_f32(t, false))?, &mut keep)?,
                load_kernel(card, e(rms_norm::rms_quantize_f32(t, true))?, &mut keep)?,
                load_kernel(card, e(rms_norm::rms_quantize_q8_f32(t, false))?, &mut keep)?,
                load_kernel(card, e(rms_norm::rms_quantize_q8_f32(t, true))?, &mut keep)?,
            ],
            rms_q8: [
                load_kernel(card, e(rms_norm::rms_q8_quantize_f32(t, false))?, &mut keep)?,
                load_kernel(card, e(rms_norm::rms_q8_quantize_f32(t, true))?, &mut keep)?,
            ],
            rms_mx: Some(if nv {
                (
                    WeightKind::Nvfp4,
                    load_kernel(
                        card,
                        e(rms_norm::rms_nvfp4_quantize_f32(t, false))?,
                        &mut keep,
                    )?,
                    load_kernel(
                        card,
                        e(rms_norm::rms_nvfp4_quantize_f32(t, true))?,
                        &mut keep,
                    )?,
                )
            } else {
                (
                    WeightKind::Mxfp4,
                    load_kernel(
                        card,
                        e(rms_norm::rms_mxfp4_quantize_f32(t, false))?,
                        &mut keep,
                    )?,
                    load_kernel(
                        card,
                        e(rms_norm::rms_mxfp4_quantize_f32(t, true))?,
                        &mut keep,
                    )?,
                )
            }),
            gather_rows: load_kernel(card, e(elementwise::gather_indexed_rows_f32(t))?, &mut keep)?,
            argmax: load_kernel(card, e(argmax::argmax_f32(t))?, &mut keep)?,
            greedy_pick: load_kernel(card, e(greedy_pick::greedy_pick_f32(t))?, &mut keep)?,
            gather: load_kernel(
                card,
                e(embedding_gather::embedding_gather_bf16_f32(t))?,
                &mut keep,
            )?,
            silu: load_kernel(card, e(elementwise::silu_gate_f32(t))?, &mut keep)?,
            silu_quant: Some(if nv {
                (
                    WeightKind::Nvfp4,
                    load_kernel(
                        card,
                        e(mxfp4_quantize::nvfp4_silu_quantize_f32(t))?,
                        &mut keep,
                    )?,
                )
            } else {
                (
                    WeightKind::Mxfp4,
                    load_kernel(
                        card,
                        e(mxfp4_quantize::mxfp4_silu_quantize_f32(t))?,
                        &mut keep,
                    )?,
                )
            }),
            decoded: if matches!(t, Target::Sm86 | Target::Sm89) && !nv {
                Some(DecodedQuantisers {
                    quant: load_kernel(
                        card,
                        e(mxfp4_quantize::mxfp4_quantize_decode_f32(t))?,
                        &mut keep,
                    )?,
                    silu_quant: load_kernel(
                        card,
                        e(mxfp4_quantize::mxfp4_silu_quantize_decode_f32(t))?,
                        &mut keep,
                    )?,
                })
            } else {
                None
            },
            add: load_kernel(card, e(elementwise::residual_add_f32(t))?, &mut keep)?,
            sigmoid: load_kernel(card, e(elementwise::sigmoid_mul_f32(t))?, &mut keep)?,
            split: load_kernel(card, e(elementwise::split_query_gate_f32(t))?, &mut keep)?,
            rotary: load_kernel(card, e(rotary::rotary_f32(t))?, &mut keep)?,
            append: load_kernel(card, e(attention::kv_append_f16(t))?, &mut keep)?,
            prep: (matches!(t, Target::Sm86 | Target::Sm89)
                && shape.head_dim == attention_prep::HEAD_WIDTH)
                .then(|| load_kernel(card, e(attention_prep::attention_prep_f16(t))?, &mut keep))
                .transpose()?,
            flash_decode: {
                flash_decode_plan(t, shape.head_dim, shape.q_heads, shape.kv_heads, &limits)
                    .map(|plan| {
                        Ok::<_, EngineError>(FlashDecode {
                            decode: load_kernel(
                                card,
                                e(if kv_e4m3 {
                                    paged_flash_decode::paged_flash_decode_split_e4m3(
                                        t,
                                        shape.head_dim,
                                        plan.accumulate,
                                    )
                                } else {
                                    paged_flash_decode::paged_flash_decode_split_f16(
                                        t,
                                        shape.head_dim,
                                        plan.accumulate,
                                    )
                                })?,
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
                            combine_quantized: None,
                            combine_gated: Some(load_kernel(
                                card,
                                e(paged_flash_split::paged_flash_combine_gated_f32(
                                    t,
                                    shape.head_dim,
                                    plan.accumulate,
                                ))?,
                                &mut keep,
                            )?),
                            prompt_tiles: Some(load_kernel(
                                card,
                                e(if kv_e4m3 {
                                    paged_flash_split::paged_flash_prompt_split_e4m3(
                                        t,
                                        shape.head_dim,
                                        plan.accumulate,
                                        paged_flash_split::CodePowers::Scales,
                                    )
                                } else {
                                    paged_flash_split::paged_flash_prompt_split_f16(
                                        t,
                                        shape.head_dim,
                                        plan.accumulate,
                                    )
                                })?,
                                &mut keep,
                            )?),
                            prompt_tiles_powers_in_halves: if kv_e4m3 {
                                pass_attention::code_tiles_powers_in_halves(
                                    card,
                                    (shape.head_dim, plan),
                                    &mut keep,
                                )?
                            } else {
                                None
                            },
                            stacked: None,
                            multiprocessors: card.info().multiprocessors,
                            plan,
                        })
                    })
                    .transpose()?
            },
            e4m3: if kv_e4m3 {
                Some(load_kernel(
                    card,
                    e(kv_e4m3::kv_quantise_append_e4m3(t))?,
                    &mut keep,
                )?)
            } else {
                None
            },
            conv_runs: load_kernel(
                card,
                e(recurrence_runs::conv_silu_runs_f32(
                    t,
                    recurrence::PageStride::Packed,
                ))?,
                &mut keep,
            )?,
            delta_runs: load_kernel(
                card,
                e(recurrence_runs::delta_rule_runs_f32_in(
                    t,
                    shape.width,
                    state_format,
                    recurrence::OutputGate::Silu,
                    recurrence::PageStride::Packed,
                ))?,
                &mut keep,
            )?,
            conv: load_kernel(
                card,
                e(recurrence::conv_silu_f32(t, recurrence::PageStride::Packed))?,
                &mut keep,
            )?,
            conv_chunk: load_kernel(
                card,
                e(recurrence::conv_silu_chunk_f32(
                    t,
                    recurrence::PageStride::Packed,
                ))?,
                &mut keep,
            )?,
            conv_commit: load_kernel(
                card,
                e(recurrence::conv_window_commit_f32(
                    t,
                    recurrence::PageStride::Packed,
                ))?,
                &mut keep,
            )?,
            delta: load_kernel(
                card,
                e(recurrence::delta_rule_f32_in(
                    t,
                    shape.width,
                    state_format,
                    recurrence::OutputGate::Silu,
                    recurrence::PageStride::Packed,
                ))?,
                &mut keep,
            )?,
            delta_group: if state_format == recurrence::StateFormat::Bf16 {
                None
            } else {
                Some({
                    let parts =
                        delta_group::delta_group_column_parts(t, state_format, shape.value_heads);
                    let output = if parts == 1 {
                        delta_group::DeltaGroupOutput::Final
                    } else {
                        delta_group::DeltaGroupOutput::Raw
                    };
                    DeltaGroup {
                        kernel: load_kernel(
                            card,
                            e(delta_group::delta_group_f32(
                                t,
                                shape.width,
                                state_format,
                                output,
                                recurrence::OutputGate::Silu,
                                recurrence::PageStride::Packed,
                            ))?,
                            &mut keep,
                        )?,
                        format: state_format,
                        parts,
                        output,
                        finish: if parts == 1 {
                            None
                        } else {
                            Some(load_kernel(
                                card,
                                e(recurrence::delta_finish_f32(
                                    t,
                                    shape.width,
                                    recurrence::OutputGate::Silu,
                                ))?,
                                &mut keep,
                            )?)
                        },
                        split: if delta_group::delta_group_split(t, state_format, shape.value_heads)
                        {
                            Some(DeltaSplit {
                                products: load_kernel(
                                    card,
                                    e(delta_group::delta_group_products_f32(
                                        t,
                                        shape.width,
                                        state_format,
                                    ))?,
                                    &mut keep,
                                )?,
                                chain: load_kernel(
                                    card,
                                    e(delta_group::delta_group_chain_f32(
                                        t,
                                        shape.width,
                                        state_format,
                                        output,
                                        recurrence::OutputGate::Silu,
                                    ))?,
                                    &mut keep,
                                )?,
                                multiprocessors: card.info().multiprocessors,
                            })
                        } else {
                            None
                        },
                        conv: if delta_group::delta_group_conv_fused(
                            t,
                            state_format,
                            shape.value_heads,
                        ) && shape.taps == delta_group::CONV_TAPS
                        {
                            Some(load_kernel(
                                card,
                                e(delta_group::delta_group_conv_f32(
                                    t,
                                    shape.width,
                                    state_format,
                                    recurrence::OutputGate::Silu,
                                ))?,
                                &mut keep,
                            )?)
                        } else {
                            None
                        },
                    }
                })
            },
            delta_chunk: if state_format == recurrence::StateFormat::Bf16 {
                Some(prompt_chain_kernels(
                    card,
                    t,
                    shape.width,
                    state_format,
                    &mut keep,
                )?)
            } else {
                None
            },
            _modules: keep,
        };
        let mut fill = WeightFill::default();
        // a model with no `output.weight` ties its head to the Q6_K embedding's rows: their `(k, n)`
        let mut tied_embedding: Option<(u32, u32)> = None;
        let embedding = match file.kind("token_embd.weight") {
            Ok(WeightKind::Q8) => {
                let (k, n) = file.dims("token_embd.weight")?;
                if !k.is_multiple_of(32) {
                    return Err(EngineError(format!(
                        "a Q8_0 embedding of {k} columns is not whole blocks"
                    )));
                }
                let (data, scale) = (n as usize * k as usize, n as usize * k as usize / 32 * 4);
                let codes = held::weight_of(card, data)?;
                let scales = held::weight_of(card, scale)?;
                fill.name_split(
                    "token_embd.weight",
                    (&codes, &scales),
                    (data, scale),
                    (WeightForm::Q8Rows { k }, Pull::Q8),
                )?;
                Table::Q8 { codes, scales }
            }
            Ok(kind @ (WeightKind::Q4K | WeightKind::Q5K | WeightKind::Q6K)) => {
                let (k, n) = file.dims("token_embd.weight")?;
                if k != shape.hidden || !k.is_multiple_of(256) {
                    return Err(EngineError(format!(
                        "a K-quant embedding of {k} columns does not fit the model"
                    )));
                }
                let tied = kind == WeightKind::Q6K && file.kind("output.weight").is_err();
                let block_bytes = match kind {
                    WeightKind::Q4K => 144_usize,
                    WeightKind::Q5K => 176,
                    _ => 210,
                };
                let row_bytes = k as usize / 256 * block_bytes;
                let raw_bytes = n as usize * row_bytes;
                let form = (
                    WeightForm::Plain {
                        step: block_bytes as u32,
                        k,
                    },
                    Pull::KQuantRows,
                );
                if tied {
                    tied_embedding = Some((k, n));
                }
                let table = if host_embedding_requested() {
                    // **A K-quant embedding kept in host memory** (the host asked): raw ggml blocks in mapped host pages,
                    // read by the table's own gather kernel over the link: the same bits as the whole table on the card
                    eprintln!(
                        "tenta host_embedding=on bytes={raw_bytes} format={kind:?} (the host asked)"
                    );
                    let table = card.alloc_pinned_mapped_view(raw_bytes).map_err(fail)?;
                    fill.name("token_embd.weight", &table, (0, raw_bytes), form)?;
                    table
                } else {
                    let table = held::weight_of(card, raw_bytes)?;
                    fill.name("token_embd.weight", &table, (0, raw_bytes), form)?;
                    table
                };
                match kind {
                    WeightKind::Q4K => Table::Q4K(table),
                    WeightKind::Q5K => Table::Q5K(table),
                    _ => Table::Q6KRows(table),
                }
            }
            _ => {
                let (k, n) = file.dims("token_embd.weight")?;
                let bytes = k as usize * n as usize * 2;
                let form = (WeightForm::Plain { step: 512, k }, Pull::Bf16);
                // A BF16 embedding is read one row a token. Where the host asks, the table stays in mapped host memory and
                // the same gather kernel reads a token's row over the link: the same bits with 2.5 GB of the 27B off the card.
                if host_embedding_requested() {
                    eprintln!("tenta host_embedding=on bytes={bytes} (the host asked)");
                    let table = card.alloc_pinned_mapped_view(bytes).map_err(fail)?;
                    fill.name("token_embd.weight", &table, (0, bytes), form)?;
                    Table::Bf16(table)
                } else {
                    let table = held::weight_of(card, bytes)?;
                    fill.name("token_embd.weight", &table, (0, bytes), form)?;
                    Table::Bf16(table)
                }
            }
        };
        let (head, head_rows) = match file.kind("output.weight") {
            Ok(WeightKind::Q8) => {
                let (k, n) = file.dims("output.weight")?;
                if k != shape.hidden
                    || n > shape.vocabulary
                    || !n.is_multiple_of(16)
                    || !k.is_multiple_of(32)
                {
                    return Err(EngineError(format!(
                        "a Q8_0 head of {n} rows by {k} columns does not fit the model"
                    )));
                }
                let (data, scale) = (n as usize * k as usize, n as usize * k as usize / 32 * 4);
                let codes = held::weight_of(card, data)?;
                let scales = held::weight_of(card, scale)?;
                fill.name_split(
                    "output.weight",
                    (&codes, &scales),
                    (data, scale),
                    (WeightForm::Q8Tiles { k }, Pull::Q8),
                )?;
                (Table::Q8 { codes, scales }, n)
            }
            Ok(WeightKind::Fp8) => {
                let (k, n) = file.dims("output.weight")?;
                if !target_of(card)?.supports_fp8_mma()
                    || k != shape.hidden
                    || n > shape.vocabulary
                    || !n.is_multiple_of(16)
                    || !k.is_multiple_of(32)
                {
                    return Err(EngineError(format!(
                        "an FP8 head of {n} rows by {k} columns does not fit the model or the card"
                    )));
                }
                let (data, scale) = (n as usize * k as usize, n as usize * 4);
                let codes = held::weight_of(card, data)?;
                let scales = held::weight_of(card, scale)?;
                fill.name_split(
                    "output.weight",
                    (&codes, &scales),
                    (data, scale),
                    (WeightForm::Fp8Tiles { k }, Pull::Fp8),
                )?;
                (Table::Fp8 { codes, scales }, n)
            }
            Ok(WeightKind::Q6K) => {
                let (k, n) = file.dims("output.weight")?;
                if k != shape.hidden
                    || n > shape.vocabulary
                    || !n.is_multiple_of(16)
                    || !k.is_multiple_of(256)
                {
                    return Err(EngineError(format!(
                        "a Q6_K head of {n} rows by {k} columns does not fit the model"
                    )));
                }
                let bytes = n as usize * k as usize / 256 * 210;
                let tiles = held::weight_of(card, bytes)?;
                fill.name(
                    "output.weight",
                    &tiles,
                    (0, bytes),
                    (WeightForm::Q6kTiles { k }, Pull::KQuantRows),
                )?;
                (Table::Q6K(tiles), n)
            }
            Err(_) if tied_embedding.is_some() => {
                // a model that ties its head to a Q6_K embedding: the embedding's own rows are the head
                let (k, n) = tied_embedding.take().ok_or("no embedding")?;
                if n > shape.vocabulary || !n.is_multiple_of(16) {
                    return Err(EngineError(format!(
                        "a tied Q6_K head of {n} rows does not fit the model"
                    )));
                }
                let bytes = n as usize * k as usize / 256 * 210;
                let tiles = held::weight_of(card, bytes)?;
                fill.name(
                    "token_embd.weight",
                    &tiles,
                    (0, bytes),
                    (WeightForm::Q6kTiles { k }, Pull::KQuantRows),
                )?;
                (Table::Q6K(tiles), n)
            }
            _ => {
                let (k, head_rows) = file.dims("output.weight")?;
                if k != shape.hidden || head_rows > shape.vocabulary {
                    return Err(EngineError(format!(
                        "a head of {head_rows} rows by {k} columns is not whole rows of the vocabulary"
                    )));
                }
                let bytes = head_rows as usize * k as usize * 2;
                let table = held::weight_of(card, bytes)?;
                fill.name(
                    "output.weight",
                    &table,
                    (0, bytes),
                    (WeightForm::Plain { step: 512, k }, Pull::Bf16),
                )?;
                (Table::Bf16(table), head_rows)
            }
        };
        let output_norm = vector(card, file, &mut fill, "output_norm.weight")?;
        // the pool's blocks and one more, the scratch block a padded row's key and value go to
        let pool_bytes = (limits.pool_blocks + 1)
            * if kv_e4m3 {
                kv_e4m3::block_bytes(shape.kv_heads, CUDA_POOL_BLOCK_POSITIONS, shape.head_dim)
                    as usize
            } else {
                (shape.kv_heads * CUDA_POOL_BLOCK_POSITIONS * shape.head_dim) as usize * 2
            };
        // one block's bytes in one pool (the scratch block is the last of the pool's `pool_blocks + 1`)
        let pool_block_bytes = pool_bytes / (limits.pool_blocks + 1);
        let mut pool_maps: Vec<GrowableBuffer> = Vec::new();
        // the recurrent window and state arenas of every delta layer (a window then a state a layer), one-budget mode
        let mut state_maps: Vec<GrowableBuffer> = Vec::new();
        let arena_pages = limits.pages() + prompt_cut::cut_pages(one_budget);
        let mut layers = Vec::new();
        for layer in 0..layers_n {
            let n = |s: &str| format!("blk.{layer}.{s}");
            let full = (layer + 1) % shape.interval == 0;
            let mixer = if full {
                Mixer::Attention {
                    q: weight(card, file, &mut fill, &n("attn_q.weight"))?,
                    k: weight(card, file, &mut fill, &n("attn_k.weight"))?,
                    v: weight(card, file, &mut fill, &n("attn_v.weight"))?,
                    out: weight_cut(
                        card,
                        file,
                        &mut fill,
                        &n("attn_output.weight"),
                        split_pieces,
                    )?,
                    q_norm: vector(card, file, &mut fill, &n("attn_q_norm.weight"))?,
                    k_norm: vector(card, file, &mut fill, &n("attn_k_norm.weight"))?,
                    cache_scales: layer_cache_scales(file, layer)?,
                    k_pool: pool_buffer(
                        card,
                        pool_bytes,
                        pool_block_bytes,
                        one_budget,
                        &mut pool_maps,
                    )?,
                    v_pool: pool_buffer(
                        card,
                        pool_bytes,
                        pool_block_bytes,
                        one_budget,
                        &mut pool_maps,
                    )?,
                }
            } else {
                Mixer::Delta {
                    qkv: weight(card, file, &mut fill, &n("attn_qkv.weight"))?,
                    gate: weight(card, file, &mut fill, &n("attn_gate.weight"))?,
                    alpha: weight(card, file, &mut fill, &n("ssm_alpha.weight"))?,
                    beta: weight(card, file, &mut fill, &n("ssm_beta.weight"))?,
                    out: weight_cut(card, file, &mut fill, &n("ssm_out.weight"), split_pieces)?,
                    conv: vector(card, file, &mut fill, &n("ssm_conv1d.weight"))?,
                    a: vector(card, file, &mut fill, &n("ssm_a"))?,
                    dt_bias: vector(card, file, &mut fill, &n("ssm_dt.bias"))?,
                    norm: vector(card, file, &mut fill, &n("ssm_norm.weight"))?,
                    window: arena_buffer(
                        card,
                        arena_pages * (shape.taps * channels(&shape)) as usize * 4,
                        (shape.taps * channels(&shape)) as usize * 4,
                        one_budget,
                        &mut state_maps,
                    )?,
                    state: arena_buffer(
                        card,
                        arena_pages * state_page_bytes(&shape, state_format),
                        state_page_bytes(&shape, state_format),
                        one_budget,
                        &mut state_maps,
                    )?,
                }
            };
            layers.push(Layer {
                attn_norm: vector(card, file, &mut fill, &n("attn_norm.weight"))?,
                post_norm: vector(card, file, &mut fill, &n("post_attention_norm.weight"))?,
                ffn_gate: weight(card, file, &mut fill, &n("ffn_gate.weight"))?,
                ffn_up: weight(card, file, &mut fill, &n("ffn_up.weight"))?,
                ffn_down: weight_cut(card, file, &mut fill, &n("ffn_down.weight"), split_pieces)?,
                mixer,
            });
        }
        if t == Target::Sm121a
            && (matches!(head, Table::Fp8 { .. }) || layers.iter().any(Layer::has_fp8))
        {
            let mut module = Vec::new();
            kernels.fp8_wide_map = Some(load_kernel(
                card,
                e(q8_gemm::fp8_gemm_tiled_wide_tma(t, FP8_MAP_STAGES))?,
                &mut module,
            )?);
            kernels._modules.append(&mut module);
        }
        let max_positions = limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize;
        let (cos, sin) = rotary::rotary_table(shape.rope_base, shape.rotary_dim, max_positions);
        let words = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let rows = limits.max_rows;
        let big = shape.feed_forward as usize;
        let widest = widest_k(&shape) as usize;
        let fbuf = |n: usize| held::step_zeros(card, n * 4 * rows);
        let hidden = shape.hidden as usize;
        let inner = (shape.value_heads * shape.width) as usize;
        let qd_n = (shape.q_heads * shape.head_dim) as usize;
        let kv_n = (shape.kv_heads * shape.head_dim) as usize;
        let f8c = held::step_zeros(card, widest * rows)?;
        let f8c_maps = if t == Target::Sm121a {
            fp8_map_widths(&shape)
                .into_iter()
                .map(|k| -> R<(u32, DeviceBuffer)> {
                    let map = card
                        .encode_tensor_map_2d(
                            &f8c.view(0, f8c.len()).map_err(fail)?,
                            u64::from(k),
                            rows as u64,
                            u64::from(k),
                            128,
                            128,
                            3,
                        )
                        .map_err(fail)?;
                    Ok((k, held::step_upload(card, &map)?))
                })
                .collect::<R<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let buffers = Buffers {
            x: fbuf(hidden)?,
            h: fbuf(hidden)?,
            h_last: fbuf(hidden)?,
            proj: fbuf(hidden)?,
            tmp: fbuf(hidden)?,
            qd: held::step_zeros(card, widest / 2 * rows)?,
            qs: held::step_zeros(card, widest / 16 * rows)?,
            q8c: held::step_zeros(card, widest * rows)?,
            q8s: held::step_zeros(card, widest / 8 * rows)?,
            f8c,
            f8c_maps,
            f8s: held::step_zeros(card, rows * 4)?,
            kqx: held::step_zeros(card, widest * rows)?,
            kqd: held::step_zeros(card, widest / 8 * rows)?,
            kqa: held::step_zeros(card, widest / 8 * rows)?,
            mixed: fbuf(channels(&shape) as usize)?,
            z: fbuf(inner)?,
            alpha: fbuf(coefficient_rows(&shape) as usize)?,
            beta: fbuf(coefficient_rows(&shape) as usize)?,
            conv_out: fbuf(channels(&shape) as usize)?,
            attended: fbuf(inner)?,
            gate_b: fbuf(big)?,
            up_b: fbuf(big)?,
            act_b: fbuf(big)?,
            qfull: fbuf(2 * qd_n)?,
            qrow: fbuf(qd_n)?,
            qgate: fbuf(qd_n)?,
            kproj: fbuf(kv_n)?,
            vproj: fbuf(kv_n)?,
            attn_out: fbuf(qd_n)?,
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
            attn_gated: fbuf(qd_n)?,
            logits: held::step_zeros(card, limits.logit_rows() * head_rows as usize * 4)?,
            picked: [
                held::step_zeros(card, 16 * rows)?,
                held::step_zeros(card, 16 * rows)?,
            ],
            ids: held::step_zeros(card, 4 * rows)?,
            chain_src: held::step_zeros(card, 4 * rows)?,
            pos: held::step_zeros(card, 4 * rows)?,
            lens: held::step_zeros(card, 4 * rows)?,
            slots: held::step_zeros(card, 4 * rows)?,
            table: held::step_zeros(card, 4 * rows * limits.max_blocks)?,
            head_x: held::step_zeros(card, 2 * hidden * rows)?,
            bf16_parts: held::step_zeros(
                card,
                bf16_gemm::SPLITS as usize * 4 * coefficient_rows(&shape) as usize * rows,
            )?,
            parts_out: held::step_zeros(card, parts_capacity(&shape, &limits) as usize * 4)?,
            delta_records: match shape.delta_records_bytes(
                &limits,
                Some(target_of(card)?),
                state_format.bytes(),
            ) {
                0 => None,
                bytes => Some(held::step_zeros(card, bytes as usize)?),
            },
        };
        // the snapshot staging of a wide single-seat prompt pass (a tensor-group rank keeps its own share of the page)
        let interior = {
            let boundaries = interior_boundaries(limits.max_rows);
            let deltas = layers
                .iter()
                .filter(|layer| matches!(layer.mixer, Mixer::Delta { .. }))
                .count();
            if boundaries == 0 || deltas == 0 {
                None
            } else {
                let page = deltas
                    * ((shape.taps * channels(&shape)) as usize * 4
                        + state_page_bytes(&shape, state_format));
                Some(Interior {
                    buffer: held::step_zeros(card, boundaries * page + INTERIOR_SLOT_BYTES)?,
                    boundaries,
                    page,
                    held: std::sync::Mutex::new(None),
                })
            }
        };
        let kept = prompt_cut::kept_bytes(&shape, &limits, one_budget);
        let cut = prompt_cut::PromptCut::new(card, kept)?;
        // a rank of a tensor group is offered no image word (span.rs lends no card transfer for a group): no staging bank
        let moves_images = exchange.is_none();
        // a rank of a tensor group records every count and never pads: padding is verified on one card only
        let lane_wanted = graphs_enabled() && exchange.is_none();
        let overlap_probed = exchange.is_some() && crate::diagnostics::tp_overlap_probe_on();
        let halved = match exchange.as_ref() {
            Some(group) => halved_pass::halved_pass_rule(target_of(card)?, group.ranks())
                .map(|priority| halved_pass::HalvedPass::new(card, priority))
                .transpose()?,
            None => None,
        };
        let graph_counts = if exchange.is_some() {
            group_warm_counts(&limits)
        } else {
            warm_counts(&limits)
        };
        let (cos, sin) = (
            held::step_upload(card, &words(&cos))?,
            held::step_upload(card, &words(&sin))?,
        );
        let sampler =
            crate::sampled_picker::SampledPicker::new(card, target_of(card)?, limits.logit_rows())?;
        let (weights_held, small_weights) = weights_held.close();
        let (steps_held, small_steps) = steps_held.close();
        let class_accounts = held::class_accounts(card, weights_held, steps_held);
        // one state page over every delta layer's window and state: the page record's charge
        let page_record_bytes = (layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Delta { .. }))
            .count()
            * ((shape.taps * channels(&shape)) as usize * 4
                + state_page_bytes(&shape, state_format))) as u64;
        let engine = Self {
            transfer: transfer::TransferJobs::new(card, moves_images)
                .map_err(|e| EngineError(format!("the card's transfer side: {e}")))?,
            card: card.clone(),
            shape,
            limits,
            kernels,
            state_format,
            kv_e4m3,
            has_q8: layers.iter().any(Layer::has_q8),
            has_fp8: layers.iter().any(Layer::has_fp8),
            skip_head: false,
            suppressed: None,
            has_kq: layers.iter().any(Layer::has_kq) || matches!(head, Table::Q6K(_)),
            has_fp4: layers.iter().any(Layer::has_fp4),
            layers,
            embedding,
            head,
            head_rows,
            output_norm,
            cos,
            sin,
            tables: vec![0; 4 * limits.seats * limits.max_blocks],
            last_per_seat: 1,
            last_rows: std::sync::Mutex::new(LastRows::default()),
            buffers,
            exchange,
            stream: card
                .create_stream(crate::driver::StreamKind::blocking())
                .map_err(fail)?,
            kv: kv_stream::KvStreamSide::default(),
            row_staging: std::sync::Mutex::new(
                crate::row_staging::RowStaging::new(
                    card,
                    crate::row_staging::region_bytes(limits.max_rows, limits.max_blocks, 1),
                )
                .map_err(fail)?,
            ),
            pick_slot: 0,
            chain: None,
            draw: None,
            lane: if lane_wanted {
                Some(SideLane::new(card)?)
            } else {
                None
            },
            lane_on: false,
            overlap_probe: if overlap_probed {
                Some(overlap_probe::OverlapProbe::new(card)?)
            } else {
                None
            },
            halved,
            graph_set: {
                let mut set = graphs::DecodeGraphSet::priced(GRAPH_SPARE_COUNTS);
                let (pinned, spare) = graph_set_budget(false, false, &graph_counts);
                set.set_budget(&pinned, spare);
                set
            },
            graph_counts,
            logits_pinned: None,
            pick_staging: [
                card.alloc_pinned(16 * rows).map_err(fail)?,
                card.alloc_pinned(16 * rows).map_err(fail)?,
            ],
            sampler,
            verify: None,
            verify_plan: None,
            runs: None,
            runs_plan: None,
            dflash: None,
            group_member: false,
            drafter_pass: false,
            pass_over: false,
            capture_gather: Vec::new(),
            decode_grid: std::cell::Cell::new(0),
            launched_grid: std::cell::Cell::new(0),
            drafter_graphs: graphs::DecodeGraphSet::priced(dflash::dflash_follow_seats()),
            prompt_flash: None,
            flash_split: None,
            prompt_positions: 0,
            table_stride: limits.max_blocks,
            #[cfg(test)]
            wide_tables: false,
            pass_firsts: Vec::new(),
            prompt_step: false,
            prompt_class: false,
            interior,
            pass_seat: None,
            pass_page: 0,
            state_pages: std::sync::Mutex::new(pages::RecurrentPagePool::with_shadows(
                limits.seats,
                limits.pages(),
                prompt_cut::cut_pages(one_budget),
                false,
                page_record_bytes,
            )),
            cut,
            images: images::ImageSupport::new(),
            pool_maps,
            pool_block_bytes,
            mapped_blocks: 0,
            state_maps: std::sync::Mutex::new(StateMaps {
                arenas: state_maps,
                window_page_bytes: (shape.taps * channels(&shape)) as usize * 4,
                state_page_bytes: state_page_bytes(&shape, state_format),
                mapped_pages: 0,
            }),
            ledger: None,
            weights_held,
            _small_weights: small_weights,
            _small_steps: small_steps,
            _class_accounts: class_accounts,
        };
        Ok((engine, fill))
    }

    /// Turns the half-probability tensor-core prompt attention on or off for an engine without the one-row tensor-core
    /// attention: on, every prompt row ([`Self::step_prompt`], a chunk of one included) takes `paged_flash_prompt_f16`
    /// (`_e4m3` over an E4M3 pool; a tensor-parallel rank takes the key-split `paged_flash_split_f16` and its combine), so
    /// a row's bits do not depend on the width of the chunk it sits in. An engine with the one-row attention gives every
    /// row, prompt rows included, that attention's bits, whatever this says.
    ///
    /// # Errors
    /// On for a head width the kernel is not built for, an E4M3 pool on a card other than sm_121a or on a tensor-parallel
    /// rank, or a driver refusal loading the kernel.
    pub fn set_half_prompt_attention(&mut self, on: bool) -> R<()> {
        if !on {
            self.prompt_flash = None;
            self.flash_split = None;
            return Ok(());
        }
        // (the one-row attention's kernel is loaded where the shape holds it, `EngineShape::one_row_attention`: the
        // condition `EngineShape::split_workspace_held` prices the workspace below by)
        if self.prompt_flash.is_some() || self.kernels.flash_decode.is_some() {
            return Ok(());
        }
        let head_dim = self.shape.head_dim;
        if !paged_flash::paged_flash_supports(head_dim) {
            return Err(EngineError(format!(
                "the half-precision prompt attention is built for heads of 64, 128 and 256, not {head_dim}"
            )));
        }
        let t = target_of(&self.card)?;
        if self.exchange.is_some() {
            if self.kv_e4m3 {
                return Err(EngineError(
                    "the half-probability prompt attention of a tensor-parallel rank is built for a half-precision cache"
                        .into(),
                ));
            }
            let mut keep = Vec::new();
            let function = load_kernel(
                &self.card,
                e(paged_flash_split::paged_flash_prompt_split_f16(
                    t,
                    head_dim,
                    paged_flash::AttentionAccumulate::F32,
                ))?,
                &mut keep,
            )?;
            let combine = load_kernel(
                &self.card,
                e(paged_flash_split::paged_flash_combine_f32(
                    t,
                    head_dim,
                    paged_flash::AttentionAccumulate::F32,
                ))?,
                &mut keep,
            )?;
            let splits = self.shape.split_count(&self.limits);
            let workspace = self
                .card
                .alloc(self.shape.split_workspace_bytes(&self.limits))
                .map_err(fail)?;
            let module = keep.pop().ok_or("the kernel's module")?;
            self.prompt_flash = Some((function, keep.pop().ok_or("the kernel's module")?));
            self.flash_split = Some(FlashSplit {
                combine,
                _module: module,
                workspace,
                splits,
            });
            return Ok(());
        }
        let kernel = if self.kv_e4m3 {
            e(paged_flash::paged_flash_prompt_e4m3(t, head_dim))?
        } else {
            e(paged_flash::paged_flash_prompt_f16(t, head_dim))?
        };
        let mut keep = Vec::new();
        let function = load_kernel(&self.card, kernel, &mut keep)?;
        let module = keep.pop().ok_or("the kernel's module")?;
        self.prompt_flash = Some((function, module));
        Ok(())
    }

    /// Drops the one-row tensor-core attention, as an engine of a model the kernel is not built for (a query group of
    /// more than 16 heads a key head) has none: every row then takes the attention [`Self::set_half_prompt_attention`]
    /// turns on.
    #[cfg(test)]
    pub(crate) fn drop_one_row_attention(&mut self) {
        self.kernels.flash_decode = None;
    }

    /// Whether prompt rows and decode rows take one attention, so a pass may hold both: no prompt attention of its own is
    /// turned on.
    #[must_use]
    pub const fn one_attention_order(&self) -> bool {
        self.prompt_flash.is_none()
    }

    /// Whether the half-probability prompt attention is on.
    #[must_use]
    pub const fn half_prompt_attention(&self) -> bool {
        self.prompt_flash.is_some() || self.kernels.flash_decode.is_some()
    }

    /// The width the split attention kernels accumulate in; `None` where the engine has no split attention.
    #[must_use]
    pub fn split_accumulate(&self) -> Option<paged_flash::AttentionAccumulate> {
        self.kernels
            .flash_decode
            .as_ref()
            .map(|flash| flash.plan.accumulate)
    }

    /// [`Self::step`] (or [`Self::step_headless`] when `headless`) for a prompt chunk of `per_seat` rows a seat, one
    /// included: with the half-probability prompt attention on, every row of it takes that attention.
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn step_prompt(&mut self, rows: &[StepRow], per_seat: usize, headless: bool) -> R<()> {
        self.prompt_step = self.prompt_flash.is_some();
        self.prompt_class = true;
        let stepped = if headless {
            self.step_headless(rows, per_seat)
        } else {
            self.step(rows, per_seat)
        };
        self.prompt_step = false;
        self.prompt_class = false;
        stepped
    }

    /// **Whether this engine runs a recurrence** (a hybrid model's delta-rule layers), whose prompt rows are grouped
    /// by [`tenta_schedule::DELTA_GROUP_TOKENS`] of absolute position.
    #[must_use]
    pub fn recurrent(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| matches!(layer.mixer, Mixer::Delta { .. }))
    }

    /// **A prompt pass of a recurrent model must start every seat's rows on a group origin** (NVIDIA's
    /// `admit_group_origin`, the FLA design note's section 1): the prompt delta rule groups a pass's rows by 16 tokens
    /// from its first, so a pass, a packed run or a mixed pass's prompt run starting anywhere else would answer other
    /// bits than the same rows in another cut. Every start the host makes satisfies it (position 0, the prefill chunk
    /// grid, a prefix attach and an in-pass snapshot at 256); anything else is refused by name before anything is
    /// uploaded. `firsts` are the first positions of the prompt runs.
    ///
    /// # Errors
    /// The first position that is not a multiple of [`tenta_schedule::DELTA_GROUP_TOKENS`], named.
    pub fn admit_group_origin(&self, firsts: impl IntoIterator<Item = u32>) -> R<()> {
        let group = tenta_schedule::DELTA_GROUP_TOKENS as u32;
        if !self.recurrent() {
            return Ok(());
        }
        match firsts
            .into_iter()
            .find(|first| !first.is_multiple_of(group))
        {
            None => Ok(()),
            Some(first) => Err(EngineError(format!(
                "group-origin: a prompt run of a recurrent model starts at position {first}, not a multiple of \
                 {group}: the prompt delta rule's groups start where its launch starts, so another start would \
                 answer other bits"
            ))),
        }
    }

    /// **Diagnostic: the prompt delta rule of today's kernels** (the per-token chain over a pass's rows, every value the
    /// one-token kernel's: `delta_rule_chunk_f32` on sm_121a, the prepare, chain and finish elsewhere) in place of the
    /// group form, on (`true`) or off. For the quality harness's comparison of the two roads on one engine; the serving
    /// rule is the group form, and no serving road calls this.
    ///
    /// # Errors
    /// A kernel that does not build or load.
    pub fn set_prompt_delta_chain(&mut self, on: bool) -> R<()> {
        if self.kernels.delta_group.is_none() {
            // a BF16-stored state has no group form: its prompt rule is today's chain whatever is asked
            return Ok(());
        }
        if !on {
            self.kernels.delta_chunk = None;
            return Ok(());
        }
        if self.kernels.delta_chunk.is_some() {
            return Ok(());
        }
        let t = target_of(&self.card)?;
        let (width, format) = (self.shape.width, self.state_format);
        let chain = prompt_chain_kernels(&self.card, t, width, format, &mut self.kernels._modules)?;
        self.kernels.delta_chunk = Some(chain);
        Ok(())
    }

    /// Rows of the vocabulary head this engine computes: the vocabulary on one card, a rank's share of it.
    #[must_use]
    pub const fn head_rows(&self) -> u32 {
        self.head_rows
    }

    /// Whether the rotary of a decode step turns at shifted positions (a seat after an image run).
    #[must_use]
    pub fn rope_shifted(&self) -> bool {
        self.rope_mode() == images::RopeMode::Text
    }

    /// The seats this engine was cut for.
    #[must_use]
    pub const fn seat_limit(&self) -> usize {
        self.limits.seats
    }

    /// The model's shape.
    #[must_use]
    pub const fn shape(&self) -> &EngineShape {
        &self.shape
    }

    /// **Maps the pool blocks `row` names** (one-budget mode; nothing in any other): every pool of every cached layer gets
    /// the blocks from the mapped frontier up to the row's highest block, zeroed, or none of them. A map the card cannot
    /// supply is refused as the pool being dry, with every pool as it was.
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
        if top <= self.mapped_blocks {
            return Ok(());
        }
        let (from, len) = (
            self.mapped_blocks * self.pool_block_bytes,
            (top - self.mapped_blocks) * self.pool_block_bytes,
        );
        // the card's free memory (`Card::free_memory`) is the bound, for every pool at once (Windows pages a map past the card out)
        let granule = self.pool_maps[0].granule();
        let free = self.card.free_memory().map_err(fail)?;
        let per_pool = (from + len).div_ceil(granule) * granule - from.div_ceil(granule) * granule;
        if (per_pool * self.pool_maps.len()) as u64 > free {
            return Err(EngineError(POOL_FULL.into()));
        }
        for index in 0..self.pool_maps.len() {
            if let Err(error) = self.pool_maps[index].map_beside(from, len, free) {
                // the failed pool too: a map whose runs were made and whose zeroing failed keeps them as its last map
                for done in &mut self.pool_maps[..=index] {
                    // a rollback's unmap the driver refuses (its wait refused inside a capture) leaves the granules
                    // mapped and charged: room held until a later map takes them or a trim gives them back; said
                    if let Err(refused) = done.undo_last_map() {
                        eprintln!(
                            "tenta-backend-nvidia rollback_unmap=refused kept=mapped-and-charged refusal={refused:?}"
                        );
                    }
                }
                // the device's one byte budget being spent is the pool being dry, as the card's own free memory is
                if error.is_budget_short() || error.is_out_of_memory() {
                    return Err(EngineError(POOL_FULL.into()));
                }
                return Err(fail(error));
            }
        }
        self.mapped_blocks = top;
        Ok(())
    }

    /// **Charges every map of this engine to `account`** (the card's ledger, the memory plan's A12): the pools', the recurrent
    /// arenas' and a drafter's ring records' bytes mapped now are registered, and every later map is a grant of the
    /// device's one byte budget, so several workspaces on one card share it. Nothing outside the one-budget mode has a map.
    ///
    /// # Errors
    /// The budget has no room for the bytes this engine holds mapped already.
    pub fn attach_ledger(
        &mut self,
        account: &std::sync::Arc<tenta_cache::device_ledger::Account>,
    ) -> R<()> {
        for pool in &mut self.pool_maps {
            pool.attach_account(std::sync::Arc::clone(account))
                .map_err(fail)?;
        }
        let mut maps = self
            .state_maps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for arena in &mut maps.arenas {
            arena
                .attach_account(std::sync::Arc::clone(account))
                .map_err(fail)?;
        }
        drop(maps);
        self.dflash_attach_ledger(account)?;
        self.ledger = Some(std::sync::Arc::clone(account));
        Ok(())
    }

    /// **Whether the engine's pool is one byte budget** (the one-budget mode: its attention pools are reservations mapped
    /// as blocks are named).
    #[must_use]
    pub fn is_one_budget(&self) -> bool {
        !self.pool_maps.is_empty()
    }

    /// **The card this engine runs on**: its ledger is the one its account is of.
    #[must_use]
    pub fn card(&self) -> &Arc<Card> {
        &self.card
    }

    /// **The pool blocks mapped now** (one-budget mode: the frontier every block below is mapped up to; zero in any other).
    #[must_use]
    pub const fn pool_mapped_blocks(&self) -> usize {
        self.mapped_blocks
    }

    /// **The bytes of one allocation granule** of this engine's growable maps (zero outside the one-budget mode).
    #[must_use]
    pub fn growable_granule_bytes(&self) -> u64 {
        self.pool_maps
            .first()
            .map_or(0, |pool| pool.granule() as u64)
    }

    /// **The bytes the next recurrent page's map takes** (one-budget mode: the granules past the mapped frontier of every
    /// window and state arena, which a page's own bytes round up to; zero in any other, and zero where the page the next
    /// seat is given, the lowest free one, lies below the frontier and is mapped already): the room a seat's page or a
    /// verify shadow asks the pool's tail for.
    #[must_use]
    pub fn next_state_page_map_bytes(&self) -> u64 {
        let lowest = self
            .state_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .lowest_free();
        let maps = self
            .state_maps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if lowest.is_some_and(|page| (page as usize) < maps.mapped_pages) {
            return 0;
        }
        maps.ranges_up_to(maps.mapped_pages).1 as u64
    }

    /// **The bytes `takes` more pages or shadows map before they are taken** (one-budget mode): each take is the lowest free
    /// page, so the arenas are mapped up to the `takes`-th free one, granules rounded. Zero where that one is mapped already
    /// or no take is asked, and the next page's where fewer are free (such a take is refused by count).
    #[must_use]
    pub fn state_takes_map_bytes(&self, takes: usize) -> u64 {
        let Some(last) = takes.checked_sub(1) else {
            return 0;
        };
        let page = self
            .state_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .nth_free(last);
        let maps = self
            .state_maps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        maps.ranges_up_to(page.map_or(maps.mapped_pages, |page| page as usize))
            .1 as u64
    }

    /// The bytes the attention pools hold mapped now over every cached layer (the whole reservation in every mode but the
    /// one-budget mode's, where it is the mapped granules).
    #[must_use]
    pub fn pool_mapped_bytes(&self) -> usize {
        self.pool_maps
            .iter()
            .map(GrowableBuffer::mapped_bytes)
            .sum()
    }

    /// Writes seat `slot`'s block-table row (pool block ids of its positions, in order); entries past `row` keep
    /// their old value, which the kernels never read.
    ///
    /// # Errors
    /// A slot or a row longer than the limits.
    pub fn set_table_row(&mut self, slot: usize, row: &[u32]) -> R<()> {
        if slot >= self.limits.seats || row.len() > self.limits.max_blocks {
            return Err(EngineError(format!(
                "table row of seat {slot} with {} entries is outside the limits",
                row.len()
            )));
        }
        self.map_pool_for(row)?;
        self.write_table_row(slot, row)
    }

    /// **Writes seat `slot`'s table row** where the kernels read it, mapping nothing: [`Self::set_table_row`] less its map
    /// of the pool through the row's top.
    ///
    /// # Errors
    /// A slot or a row outside the limits.
    pub(crate) fn write_table_row(&mut self, slot: usize, row: &[u32]) -> R<()> {
        if slot >= self.limits.seats || row.len() > self.limits.max_blocks {
            return Err(EngineError(format!(
                "table row of seat {slot} with {} entries is outside the limits",
                row.len()
            )));
        }
        let at = 4 * slot * self.limits.max_blocks;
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

    /// **What [`Self::set_table_row`] of seat `slot` changes**, to put back with [`Self::restore_table_row`]: the seat's
    /// table cells and the pool's mapped frontier.
    #[must_use]
    pub(crate) fn table_row_mark(&self, slot: usize) -> (Vec<u8>, usize) {
        let at = 4 * slot * self.limits.max_blocks;
        let cells = self
            .tables
            .get(at..at + 4 * self.limits.max_blocks)
            .map_or_else(Vec::new, <[u8]>::to_vec);
        (cells, self.mapped_blocks)
    }

    /// **Puts seat `slot`'s table row back as [`Self::table_row_mark`] took it** (a tensor group's write another rank
    /// refused): the cells, and the blocks the write mapped past the frontier, unmapped and given back to the device's
    /// budget exactly as the last map made them. Nothing is unmapped where the write mapped nothing.
    ///
    /// # Errors
    /// A driver refusal of the unmap.
    pub(crate) fn restore_table_row(&mut self, slot: usize, mark: (Vec<u8>, usize)) -> R<()> {
        let (cells, frontier) = mark;
        let at = 4 * slot * self.limits.max_blocks;
        if let Some(table) = self.tables.get_mut(at..at + cells.len()) {
            table.copy_from_slice(&cells);
        }
        if self.mapped_blocks > frontier {
            // the frontier first: a pool whose unmap fails keeps granules a later map skips, never a frontier past
            // unmapped ones; every pool is tried and the first refusal answered
            self.mapped_blocks = frontier;
            let mut first = None;
            for pool in &mut self.pool_maps {
                if let Err(error) = pool.undo_last_map() {
                    first.get_or_insert(error);
                }
            }
            if let Some(error) = first {
                return Err(fail(error));
            }
        }
        Ok(())
    }

    /// Whether a table row's write may map pool blocks (a one-budget engine's growable pools): only then can it take
    /// anything a refusal must give back.
    #[must_use]
    pub(crate) fn maps_pool(&self) -> bool {
        !self.pool_maps.is_empty()
    }

    /// **The recurrent state page of seat `slot`**, taken from the pool when the seat holds none (and zeroed if the page
    /// was used before), so a seat that has never run reads a zero state exactly as an arena of one page a seat did.
    ///
    /// # Errors
    /// A slot outside the limits, no free page, or a driver refusal.
    pub(crate) fn page_for(&self, slot: usize) -> R<usize> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the limits")));
        }
        // the shared table takes the page (ADR-0069 step 4b) and the engine's arenas back it: mapped up to it under the one
        // byte budget, zeroed where a seat held it before; a refusal takes nothing, and a dirty page stays dirty
        let taken = self
            .state_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take(slot, &mut EnginePages(self))?;
        match taken {
            pages::PageTake::Taken(page) => Ok(page),
            pages::PageTake::NoPage => Err(EngineError(NO_STATE_PAGE.into())),
            pages::PageTake::NoRoom => Err(EngineError(NO_STATE_PAGE_ROOM.into())),
        }
    }

    /// The page the pass in flight reads and writes for seat `slot`: the copy a segment of a stopped call walks, or the
    /// seat's own.
    fn pass_page_of(&self, slot: usize) -> R<usize> {
        let walked = self.cut.segment.as_ref().and_then(|cut| cut.page(slot));
        walked.map_or_else(|| self.page_for(slot), |page| Ok(page as usize))
    }

    /// The page seat `slot` holds, if any.
    pub(crate) fn page_held(&self, slot: usize) -> Option<usize> {
        self.state_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .page(slot)
            .map(|page| page as usize)
    }

    /// How many of `seats` hold no state page yet (zero for a model with no recurrent layer): the pages a step of
    /// them would take.
    #[must_use]
    pub fn state_pages_missing(&self, seats: &[usize]) -> usize {
        if self.snapshot_page_bytes() == 0 {
            return 0;
        }
        let pool = self
            .state_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        seats
            .iter()
            .filter(|seat| pool.page(**seat).is_none())
            .count()
    }

    /// **The bytes the seats `promised` names still want of `P` for their state pages** (the shared demand over the page
    /// table, [`pages::RecurrentPagePool::records_still_wanted`]); zero for a model with no recurrent layer.
    #[must_use]
    pub fn state_records_still_wanted(&self, promised: &[usize]) -> u64 {
        if self.snapshot_page_bytes() == 0 {
            return 0;
        }
        self.state_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .records_still_wanted(|seat| promised.contains(&seat))
    }

    /// Takes seat `slot`'s state page now (a no-op for a model with no recurrent layer).
    ///
    /// # Errors
    /// A slot outside the limits, [`NO_STATE_PAGE`] (every page held), [`NO_STATE_PAGE_ROOM`] (a page the card or its
    /// ledger cannot map) or a driver refusal.
    pub fn acquire_state_page(&self, slot: usize) -> R<()> {
        if self.snapshot_page_bytes() == 0 {
            return Ok(());
        }
        self.page_for(slot).map(drop)
    }

    /// Zeroes page `page` of every delta layer's window and state arena: the fills queued on the engine's stream and waited for
    /// once.
    fn zero_page(&self, page: usize) -> R<()> {
        let channels = channels(&self.shape) as usize;
        let window = self.shape.taps as usize * channels * 4;
        let state = self.state_bytes_per_seat();
        for layer in &self.layers {
            if let Mixer::Delta {
                window: w,
                state: s,
                ..
            } = &layer.mixer
            {
                w.view(page * window, window)
                    .map_err(fail)?
                    .fill_async(0, &self.stream)
                    .map_err(fail)?;
                s.view(page * state, state)
                    .map_err(fail)?
                    .fill_async(0, &self.stream)
                    .map_err(fail)?;
            }
        }
        self.stream.synchronize().map_err(fail)
    }

    /// **Maps the recurrent pages up to and including `page`** (one-budget mode; nothing in any other): every window and
    /// state arena of every delta layer gets the pages from the mapped frontier up to `page`, zeroed, or none of them. The
    /// card's free memory is the bound, as for the attention pools; a refusal is [`NO_STATE_PAGE_ROOM`], a shortage of memory.
    fn map_state_page(&self, page: usize) -> R<()> {
        let mut maps = self
            .state_maps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if maps.arenas.is_empty() || page < maps.mapped_pages {
            return Ok(());
        }
        let (ranges, needed) = maps.ranges_up_to(page);
        // one reading of the card's free memory for every arena, as the attention pools take theirs
        let free = self.card.free_memory().map_err(fail)?;
        // the budget is asked for the whole page before its first arena is mapped, as the stream engine's pages ask it
        if needed as u64 > free || maps.arenas[0].budget_refuses(needed as u64, free) {
            return Err(EngineError(NO_STATE_PAGE_ROOM.into()));
        }
        for (index, &(from, len)) in ranges.iter().enumerate() {
            if maps.arenas[index].map_beside(from, len, free).is_err() {
                for done in &mut maps.arenas[..index] {
                    // a rollback's unmap the driver refuses (its wait refused inside a capture) leaves the granules
                    // mapped and charged: room held until a later map takes them or a trim gives them back; said
                    if let Err(refused) = done.undo_last_map() {
                        eprintln!(
                            "tenta-backend-nvidia rollback_unmap=refused kept=mapped-and-charged refusal={refused:?}"
                        );
                    }
                }
                return Err(EngineError(NO_STATE_PAGE_ROOM.into()));
            }
        }
        maps.mapped_pages = page + 1;
        Ok(())
    }

    /// **Gives the recurrent pages above the highest one a seat holds back to the card** (one-budget mode): every granule
    /// wholly past the live pages is unmapped in every arena, a page a seat holds never. **Then the drafter's spare ring
    /// records** are given back to `P` ([`Self::dflash_give_back_spare_rings`]): this is the road the host asks room by
    /// (its `give_back_spare_records` and every trim before a promise or a batch is refused). With ruling 2's hysteresis
    /// on (ADR-0069 step 4b, NVIDIA's since its serving part) a released ring stays a spare until here or until a serving
    /// road that released it for its bytes gives it back. Answers the bytes returned.
    ///
    /// # Errors
    /// A driver refusal.
    pub fn trim_state_pages(&self) -> R<usize> {
        let pages = self.trim_state_page_frontier()?;
        let rings = usize::try_from(self.dflash_give_back_spare_rings()?).unwrap_or(usize::MAX);
        Ok(pages.saturating_add(rings))
    }

    /// The pages' half of [`Self::trim_state_pages`]: the frontier lowered to the highest page held, the shared table told.
    fn trim_state_page_frontier(&self) -> R<usize> {
        let mut pool = self
            .state_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let freed = self.trim_state_maps(pool.top());
        let frontier = pages::PageMemory::frontier(&EnginePages(self));
        pool.note_frontier(frontier);
        freed
    }

    /// Unmaps the recurrent arenas past `live` pages (one-budget mode).
    fn trim_state_maps(&self, live: usize) -> R<usize> {
        let mut maps = self
            .state_maps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if maps.arenas.is_empty() || live >= maps.mapped_pages {
            return Ok(0);
        }
        // the pages past `live` are no longer counted mapped before any is unmapped: an unmap refused part-way leaves some
        // granules mapped, which a later page's map skips, never a page taken as mapped over unmapped granules
        let mapped = std::mem::replace(&mut maps.mapped_pages, live);
        let mut freed = 0;
        for index in 0..maps.arenas.len() {
            let one = if index % 2 == 0 {
                maps.window_page_bytes
            } else {
                maps.state_page_bytes
            };
            // the granule holding the end of the mapped pages goes too when no live page is in it
            let (granule, reserved) = (maps.arenas[index].granule(), maps.arenas[index].reserved());
            let from = live * one;
            let end = (mapped * one).next_multiple_of(granule).min(reserved);
            freed += maps.arenas[index].unmap(from, end - from).map_err(fail)?;
        }
        Ok(freed)
    }

    /// **The most bytes the one-budget mode's arenas hold mapped past what blocks and pages need**: one granule over each
    /// attention pool and each recurrent arena, a granule being whole (the memory plan's section 3.2, charged by formula).
    /// Zero outside the one-budget mode.
    #[must_use]
    pub fn one_budget_fixed_slack(&self) -> u64 {
        let state_arenas = self
            .state_maps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .arenas
            .len();
        let granule = self
            .pool_maps
            .first()
            .map_or(0, |pool| pool.granule() as u64);
        (self.pool_maps.len() + state_arenas) as u64 * granule
    }

    /// The bytes the recurrent arenas hold mapped now over every delta layer.
    #[must_use]
    pub fn state_mapped_bytes(&self) -> usize {
        self.state_maps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .arenas
            .iter()
            .map(GrowableBuffer::mapped_bytes)
            .sum()
    }

    /// **Gives seat `slot`'s recurrent state page back to the pool** (a release); the page is zeroed when it is next taken.
    pub fn release_state_page(&self, slot: usize) {
        self.state_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .give_back(slot);
    }

    /// The state pages the engine holds and how many are free.
    #[must_use]
    pub fn state_pages_free(&self) -> (usize, usize) {
        let pool = self
            .state_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (pool.pages(), pool.free_pages())
    }

    /// The free state pages with memory behind them (one-budget mode: below the arenas' frontier).
    #[must_use]
    pub fn state_pages_spare(&self) -> usize {
        self.state_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .spare_pages()
    }

    /// Zeroes seat `slot`'s convolution window and recurrent state (the KV blocks are the host's).
    ///
    /// # Errors
    /// A slot outside the limits or a driver refusal.
    pub fn reset_slot(&self, slot: usize) -> R<()> {
        let held = self.page_for(slot)?;
        self.forget_interior();
        // zeroed on the card: no host buffer of zeros copied in, two pageable copies a layer
        self.zero_page(held)
    }

    /// The bytes of one recurrent snapshot of a seat: its convolution window and recurrent state of every delta
    /// layer, in layer order (the page [`Self::snapshot_slot`] writes and [`Self::restore_slot`] reads).
    #[must_use]
    pub fn snapshot_page_bytes(&self) -> u64 {
        let channels = channels(&self.shape) as usize;
        let window = self.shape.taps as usize * channels * 4;
        let state = self.state_bytes_per_seat();
        let deltas = self
            .layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Delta { .. }))
            .count();
        (deltas * (window + state)) as u64
    }

    /// Reads seat `slot`'s recurrent state and convolution window (every delta layer's, the window then the state)
    /// to the host: the seat's whole non-cache state, which a restore into an empty seat stands up again.
    ///
    /// # Errors
    /// A slot outside the limits or a driver refusal.
    pub fn snapshot_slot(&self, slot: usize) -> R<Vec<u8>> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the limits")));
        }
        // a seat that holds no page has the state of a seat that never ran: zero
        let Some(held) = self.page_held(slot) else {
            return Ok(vec![
                0;
                usize::try_from(self.snapshot_page_bytes())
                    .map_err(|_| fail("page"))?
            ]);
        };
        let channels = channels(&self.shape) as usize;
        let window = self.shape.taps as usize * channels * 4;
        let state = self.state_bytes_per_seat();
        // The pages are written before the driver copies into them: a zeroed allocation maps them lazily, and a
        // device-to-host copy into pages not yet touched runs at a hundredth of its speed (1.1 s for 151 MB).
        let bytes = usize::try_from(self.snapshot_page_bytes()).map_err(|_| fail("page"))?;
        let mut page = Vec::with_capacity(bytes);
        page.resize(bytes, 0xA5);
        let mut at = 0;
        for layer in &self.layers {
            if let Mixer::Delta {
                window: w,
                state: s,
                ..
            } = &layer.mixer
            {
                w.view(held * window, window)
                    .map_err(fail)?
                    .read(&mut page[at..at + window])
                    .map_err(fail)?;
                at += window;
                s.view(held * state, state)
                    .map_err(fail)?
                    .read(&mut page[at..at + state])
                    .map_err(fail)?;
                at += state;
            }
        }
        Ok(page)
    }

    /// **The bytes `offset..offset + window.len()` of the page [`Self::snapshot_slot`] reads**, copied straight from seat
    /// `slot`'s convolution windows and states into `window`: the same layout (every delta layer's window then its state,
    /// in layer order), and only the parts the window overlaps are read, so a seat's page leaves a window at a time with
    /// no page-sized host buffer (ABI 49 group 43). A seat that holds no page reads zeros, as `snapshot_slot` answers it.
    ///
    /// # Errors
    /// A slot outside the limits, a window past the page or a driver refusal.
    pub fn snapshot_slot_window(&self, slot: usize, offset: usize, window: &mut [u8]) -> R<()> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the limits")));
        }
        let channels = channels(&self.shape) as usize;
        let conv = self.shape.taps as usize * channels * 4;
        let state = self.state_bytes_per_seat();
        let deltas: Vec<(&DeviceBuffer, &DeviceBuffer)> = self
            .layers
            .iter()
            .filter_map(|layer| match &layer.mixer {
                Mixer::Delta {
                    window: w,
                    state: s,
                    ..
                } => Some((w, s)),
                Mixer::Attention { .. } => None,
            })
            .collect();
        let parts: Vec<usize> = deltas.iter().flat_map(|_| [conv, state]).collect();
        let Some(held) = self.page_held(slot) else {
            return read_page_window(&parts, offset, window, |_, _, into| {
                into.fill(0);
                Ok(())
            });
        };
        read_page_window(&parts, offset, window, |part, from, into| {
            let (w, s) = deltas[part / 2];
            let (buffer, base) = if part % 2 == 0 {
                (w, held * conv)
            } else {
                (s, held * state)
            };
            buffer
                .view(base + from, into.len())
                .map_err(fail)?
                .read(into)
                .map_err(fail)
        })
    }

    /// A page-locked host buffer of `bytes` on this engine's card.
    ///
    /// # Errors
    /// A driver refusal.
    pub fn pinned_page(&self, bytes: usize) -> R<crate::driver::PinnedBuffer> {
        self.card.alloc_pinned(bytes).map_err(fail)
    }

    /// What allocates page-locked host pages of `bytes` on this engine's card, from any thread.
    #[must_use]
    pub fn pinned_page_maker(&self, bytes: usize) -> crate::driver::PinnedPageMaker {
        self.card.pinned_page_maker(bytes)
    }

    /// [`Self::snapshot_slot`] without waiting: queues the same copies, in the same order, into `pinned` from byte
    /// `offset` on (a tensor group's rank writes its part of the group's page there) on the engine's own stream and
    /// records an event after them. Everything queued on the stream before this call (the
    /// steps that produced the state) runs before the copies, and every step queued after it runs after them, so the
    /// page is exactly the state at this call. `pinned` is complete once the returned event has been waited for. On a
    /// failure the stream is drained first, so nothing is left writing into `pinned`.
    ///
    /// # Errors
    /// A slot outside the limits, a page that does not fit the buffer at `offset` or a driver refusal.
    pub fn snapshot_slot_async(
        &self,
        slot: usize,
        pinned: &crate::driver::PinnedBuffer,
        offset: usize,
    ) -> R<crate::driver::Event> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the limits")));
        }
        let held = self.page_for(slot)?;
        if (offset as u64)
            .checked_add(self.snapshot_page_bytes())
            .is_none_or(|end| end > pinned.len() as u64)
        {
            return Err(EngineError(
                "the snapshot page does not fit the pinned buffer at its offset".into(),
            ));
        }
        let channels = channels(&self.shape) as usize;
        let window = self.shape.taps as usize * channels * 4;
        let state = self.state_bytes_per_seat();
        let queued = (|| -> R<crate::driver::Event> {
            let mut at = offset;
            for layer in &self.layers {
                if let Mixer::Delta {
                    window: w,
                    state: s,
                    ..
                } = &layer.mixer
                {
                    w.view(held * window, window)
                        .map_err(fail)?
                        .read_async(pinned, at, &self.stream)
                        .map_err(fail)?;
                    at += window;
                    s.view(held * state, state)
                        .map_err(fail)?
                        .read_async(pinned, at, &self.stream)
                        .map_err(fail)?;
                    at += state;
                }
            }
            let event = self.card.create_event().map_err(fail)?;
            event.record(Some(&self.stream)).map_err(fail)?;
            Ok(event)
        })();
        if queued.is_err() {
            let _ = self.stream.synchronize();
        }
        queued
    }

    /// Notes where the drafter's context of the lone seat stands after the pass's follow, which a boundary's context
    /// section is valid against.
    fn mark_interior_drafter(&self) {
        let (Some(interior), Some(state)) = (&self.interior, self.dflash.as_ref()) else {
            return;
        };
        let mut held = interior
            .held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(held) = held.as_mut() {
            held.drafter = Some(state.context_mark(held.slot));
        }
    }

    /// Forgets the snapshots inside the last prompt pass: any word that changes a seat's state ends them.
    fn forget_interior(&self) {
        if let Some(interior) = &self.interior {
            *interior
                .held
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    /// Whether this engine keeps the recurrent snapshot at the 256-row boundaries inside a wide single-seat prompt
    /// pass ([`Interior`]): the staging is built (a drafter attached or not: the context rows of a boundary are in its ring, [`Self::dflash_context_export_at`]).
    #[must_use]
    pub fn interior_snapshots(&self) -> bool {
        self.interior.is_some()
    }

    /// Whether the drafter's context of the seat is still what the last pass's follow left (always, without a drafter).
    fn interior_drafter_current(&self, held: InteriorHeld) -> bool {
        match self.dflash.as_ref() {
            None => true,
            Some(state) => {
                held.drafter.is_some() && held.drafter == Some(state.context_mark(held.slot))
            }
        }
    }

    /// The rows from the first row of the last prompt pass to the boundary at absolute `position`, when seat `slot`
    /// ran that pass alone, the pass was wider than `position`'s distance, and nothing has changed any seat's state
    /// since; `None` otherwise (the page is then a miss). The pass's end is not a boundary inside it: that is the
    /// live state.
    #[must_use]
    pub fn interior_rows(&self, slot: usize, position: u64) -> Option<u32> {
        let held = (*self
            .interior
            .as_ref()?
            .held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner))?;
        if !self.interior_drafter_current(held) {
            return None;
        }
        let rows = position.checked_sub(u64::from(held.first))?;
        let inside = held.slot == slot
            && rows > 0
            && rows < u64::from(held.rows)
            && rows.is_multiple_of(u64::from(INTERIOR_GRID));
        inside.then(|| u32::try_from(rows).ok()).flatten()
    }

    /// [`Self::snapshot_slot_async`] for the boundary `rows` into the last prompt pass of seat `slot` (see
    /// [`Self::interior_rows`]): the same page, laid out the same, as the seat's state read once a pass of exactly
    /// `rows` rows had ended. Queued on the engine's stream after the pass that wrote the staging.
    ///
    /// # Errors
    /// No staging for that seat and boundary (the caller answers a miss), a page that does not fit the buffer at
    /// `offset`, or a driver refusal; the stream is drained first on a failure.
    pub fn snapshot_interior_async(
        &self,
        slot: usize,
        rows: u32,
        pinned: &crate::driver::PinnedBuffer,
        offset: usize,
    ) -> R<crate::driver::Event> {
        let interior = self
            .interior
            .as_ref()
            .ok_or_else(|| EngineError("this engine keeps no snapshots inside a pass".into()))?;
        let held = *interior
            .held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let valid = held.is_some_and(|held| {
            self.interior_drafter_current(held)
                && held.slot == slot
                && rows > 0
                && rows < held.rows
                && rows.is_multiple_of(INTERIOR_GRID)
        });
        if !valid {
            return Err(EngineError(
                "no snapshot of that seat at that boundary inside the last pass".into(),
            ));
        }
        if offset
            .checked_add(interior.page)
            .is_none_or(|end| end > pinned.len())
        {
            return Err(EngineError(
                "the snapshot page does not fit the pinned buffer at its offset".into(),
            ));
        }
        let at = (rows / INTERIOR_GRID) as usize - 1;
        let queued = (|| -> R<crate::driver::Event> {
            interior
                .buffer
                .view(at * interior.page, interior.page)
                .map_err(fail)?
                .read_async(pinned, offset, &self.stream)
                .map_err(fail)?;
            let event = self.card.create_event().map_err(fail)?;
            event.record(Some(&self.stream)).map_err(fail)?;
            Ok(event)
        })();
        if queued.is_err() {
            let _ = self.stream.synchronize();
        }
        queued
    }

    /// [`Self::snapshot_interior_async`] read synchronously to the host.
    ///
    /// # Errors
    /// As [`Self::snapshot_interior_async`].
    pub fn snapshot_interior(&self, slot: usize, rows: u32) -> R<Vec<u8>> {
        let interior = self
            .interior
            .as_ref()
            .ok_or_else(|| EngineError("this engine keeps no snapshots inside a pass".into()))?;
        let held = *interior
            .held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let valid = held.is_some_and(|held| {
            self.interior_drafter_current(held)
                && held.slot == slot
                && rows > 0
                && rows < held.rows
                && rows.is_multiple_of(INTERIOR_GRID)
        });
        if !valid {
            return Err(EngineError(
                "no snapshot of that seat at that boundary inside the last pass".into(),
            ));
        }
        // the pages are written before the driver copies into them (a copy into untouched pages is slow)
        let mut page = Vec::with_capacity(interior.page);
        page.resize(interior.page, 0xA5);
        let at = (rows / INTERIOR_GRID) as usize - 1;
        // ordered on the legacy stream after the pass's launches (the engine's stream blocks against it)
        interior
            .buffer
            .view(at * interior.page, interior.page)
            .map_err(fail)?
            .read(&mut page)
            .map_err(fail)?;
        Ok(page)
    }

    /// Writes a page [`Self::snapshot_slot`] read into seat `slot`'s window and state.
    ///
    /// # Errors
    /// A slot outside the limits, a page of another size or a driver refusal.
    pub fn restore_slot(&self, slot: usize, page: &[u8]) -> R<()> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the limits")));
        }
        if page.len() as u64 != self.snapshot_page_bytes() {
            return Err(EngineError("a snapshot page of another size".into()));
        }
        let held = self.page_for(slot)?;
        self.forget_interior();
        let channels = channels(&self.shape) as usize;
        let window = self.shape.taps as usize * channels * 4;
        let state = self.state_bytes_per_seat();
        let mut at = 0;
        for layer in &self.layers {
            if let Mixer::Delta {
                window: w,
                state: s,
                ..
            } = &layer.mixer
            {
                w.view(held * window, window)
                    .map_err(fail)?
                    .write(&page[at..at + window])
                    .map_err(fail)?;
                at += window;
                s.view(held * state, state)
                    .map_err(fail)?
                    .write(&page[at..at + state])
                    .map_err(fail)?;
                at += state;
            }
        }
        Ok(())
    }

    /// [`Self::restore_slot`] without waiting: queues the same copies, in the same order, from `pinned` at byte
    /// `offset` on (a tensor group's rank reads its part of the group's page there) on the engine's own stream and
    /// records an event after them. Every step queued on the stream after this call reads the restored state, so the
    /// caller need not wait; `pinned` must stay allocated and unwritten until the event completes. On a failure the
    /// stream is drained first, so nothing is left reading `pinned`.
    ///
    /// # Errors
    /// A slot outside the limits, a page that does not fit the buffer at `offset` or a driver refusal.
    pub fn restore_slot_async(
        &self,
        slot: usize,
        pinned: &crate::driver::PinnedBuffer,
        offset: usize,
    ) -> R<crate::driver::Event> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the limits")));
        }
        let held = self.page_for(slot)?;
        self.forget_interior();
        if (offset as u64)
            .checked_add(self.snapshot_page_bytes())
            .is_none_or(|end| end > pinned.len() as u64)
        {
            return Err(EngineError(
                "the snapshot page does not fit the pinned buffer at its offset".into(),
            ));
        }
        let channels = channels(&self.shape) as usize;
        let window = self.shape.taps as usize * channels * 4;
        let state = self.state_bytes_per_seat();
        let queued = (|| -> R<crate::driver::Event> {
            let mut at = offset;
            for layer in &self.layers {
                if let Mixer::Delta {
                    window: w,
                    state: s,
                    ..
                } = &layer.mixer
                {
                    w.view(held * window, window)
                        .map_err(fail)?
                        .write_async(pinned, at, &self.stream)
                        .map_err(fail)?;
                    at += window;
                    s.view(held * state, state)
                        .map_err(fail)?
                        .write_async(pinned, at, &self.stream)
                        .map_err(fail)?;
                    at += state;
                }
            }
            let event = self.card.create_event().map_err(fail)?;
            event.record(Some(&self.stream)).map_err(fail)?;
            Ok(event)
        })();
        if queued.is_err() {
            let _ = self.stream.synchronize();
        }
        queued
    }

    /// The views of seat `slot`'s snapshot page in page order (every delta layer's convolution window, then its
    /// recurrent state), with the page held by the seat; the seat's own state and the records of
    /// [`Self::snapshot_slot_record`] are copied range by range between them.
    fn page_views(&self, held: usize) -> R<Vec<crate::driver::DeviceView<'_>>> {
        let channels = channels(&self.shape) as usize;
        let window = self.shape.taps as usize * channels * 4;
        let state = self.state_bytes_per_seat();
        let mut views = Vec::new();
        for layer in &self.layers {
            if let Mixer::Delta {
                window: w,
                state: s,
                ..
            } = &layer.mixer
            {
                views.push(w.view(held * window, window).map_err(fail)?);
                views.push(s.view(held * state, state).map_err(fail)?);
            }
        }
        Ok(views)
    }

    /// A device buffer of `bytes` on this engine's card for a snapshot record, and what the card can still give.
    ///
    /// # Errors
    /// A driver refusal (out of memory included).
    pub fn record_page(&self, bytes: usize) -> R<DeviceBuffer> {
        self.card.alloc(bytes).map_err(fail)
    }

    /// The bytes the card reports free now (the figure a refused record shrinks the budget to).
    ///
    /// # Errors
    /// A driver refusal.
    pub fn device_free_bytes(&self) -> R<u64> {
        self.card.free_memory().map_err(fail)
    }

    /// [`Self::snapshot_slot_async`] into a **device record** (a [`DeviceBuffer`] of this card, byte `offset` on)
    /// instead of page-locked host memory: the same ranges in the same order, copied device to device on the engine's
    /// own stream, then an event. The record is the state at this call whatever is queued after it, and complete once
    /// the event has been waited for; no host byte is touched, and on unified memory no page is pinned.
    ///
    /// # Errors
    /// A slot outside the limits, a record that does not fit at `offset` or a driver refusal; the stream is then
    /// drained, so nothing is left writing the record.
    pub fn snapshot_slot_record(
        &self,
        slot: usize,
        record: &DeviceBuffer,
        offset: usize,
    ) -> R<crate::driver::Event> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the limits")));
        }
        let held = self.page_for(slot)?;
        self.copy_record(held, record, offset, true)
    }

    /// [`Self::restore_slot_async`] from a device record ([`Self::snapshot_slot_record`]'s page): device to device on
    /// the engine's stream, an event after it; every step queued after this call reads the restored state.
    ///
    /// # Errors
    /// As [`Self::snapshot_slot_record`].
    pub fn restore_slot_record(
        &self,
        slot: usize,
        record: &DeviceBuffer,
        offset: usize,
    ) -> R<crate::driver::Event> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the limits")));
        }
        let held = self.page_for(slot)?;
        self.forget_interior();
        self.copy_record(held, record, offset, false)
    }

    /// The copies of [`Self::snapshot_slot_record`] (`into_record`) and [`Self::restore_slot_record`].
    fn copy_record(
        &self,
        held: usize,
        record: &DeviceBuffer,
        offset: usize,
        into_record: bool,
    ) -> R<crate::driver::Event> {
        if (offset as u64)
            .checked_add(self.snapshot_page_bytes())
            .is_none_or(|end| end > record.len() as u64)
        {
            return Err(EngineError(
                "the snapshot page does not fit the record at its offset".into(),
            ));
        }
        let queued = (|| -> R<crate::driver::Event> {
            let mut at = offset;
            for view in self.page_views(held)? {
                let len = view.len();
                let other = record.view(at, len).map_err(fail)?;
                if into_record {
                    view.copy_to_async(&other, &self.stream).map_err(fail)?;
                } else {
                    other.copy_to_async(&view, &self.stream).map_err(fail)?;
                }
                at += len;
            }
            let event = self.card.create_event().map_err(fail)?;
            event.record(Some(&self.stream)).map_err(fail)?;
            Ok(event)
        })();
        if queued.is_err() {
            let _ = self.stream.synchronize();
        }
        queued
    }

    /// The cached (attention) layers this engine holds: the shape's, or fewer where the load stopped at a layer.
    #[must_use]
    pub fn cached_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Attention { .. }))
            .count()
    }

    /// Bytes one pool block of one cached layer takes on the card, keys and values: E4M3 rows or half precision.
    #[must_use]
    pub fn pool_block_bytes_per_layer(&self) -> u64 {
        pool_block_bytes_of(&self.shape, self.kv_e4m3)
    }

    /// Whether the pools hold E4M3 rows ([`Self::from_source_in_kv`]).
    #[must_use]
    pub const fn kv_e4m3(&self) -> bool {
        self.kv_e4m3
    }

    /// Bytes of the key and value blocks [`Self::export_blocks`] reads for `blocks` blocks: every attention layer's
    /// keys of the blocks, then its values.
    #[must_use]
    pub fn kv_image_bytes(&self, blocks: usize) -> u64 {
        let layers = self
            .layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Attention { .. }))
            .count() as u64;
        layers * blocks as u64 * self.pool_block_bytes_per_layer()
    }

    /// Reads the bytes `start..start + window.len()` of the image of pool blocks `blocks` (consecutive ids read
    /// together) into `window`, straight from the pools: the image is every attention layer's keys of all the blocks
    /// in order and then its values, and no byte of it is staged.
    ///
    /// # Errors
    /// A window past the image, a block outside the pool or a driver refusal.
    pub fn export_blocks(&self, blocks: &[u32], start: usize, window: &mut [u8]) -> R<()> {
        let one = (self.pool_block_bytes_per_layer() / 2) as usize;
        self.visit_blocks(blocks, one, start, window, |pool, from, bytes| {
            pool.view(from, bytes.len())
                .map_err(fail)?
                .read(bytes)
                .map_err(fail)
        })
    }

    /// Calls `body(pool, byte offset in the pool, the image's bytes for that part of a run)` for every run of
    /// consecutive blocks of every attention layer's keys and then values, in the order of the image, over the bytes
    /// `start..start + window.len()` of the image alone.
    fn visit_blocks(
        &self,
        blocks: &[u32],
        one: usize,
        start: usize,
        window: &mut [u8],
        mut body: impl FnMut(&DeviceBuffer, usize, &mut [u8]) -> R<()>,
    ) -> R<()> {
        let image_bytes = self.kv_image_bytes(blocks.len()) as usize;
        let limit = start
            .checked_add(window.len())
            .filter(|limit| *limit <= image_bytes)
            .ok_or_else(|| EngineError("a window past the key/value image".into()))?;
        let mut at = 0;
        for layer in &self.layers {
            let Mixer::Attention { k_pool, v_pool, .. } = &layer.mixer else {
                continue;
            };
            for pool in [k_pool, v_pool] {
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

    /// The logits of row `row` of the last step (a tensor-parallel rank's: its rows of the vocabulary).
    ///
    /// # Errors
    /// A row outside the limits or a driver refusal.
    pub fn logits(&self, row: usize) -> R<Vec<f32>> {
        if row >= self.limits.max_rows {
            return Err(EngineError(format!("row {row} is outside the limits")));
        }
        // A prompt pass runs the head on each seat's last row alone: row `s * per_seat + per_seat - 1` is seat `s`'s.
        let per = self.last_per_seat;
        let row = if per > 1 {
            if row % per != per - 1 {
                return Err(EngineError(format!(
                    "row {row} has no logits: the last step carried {per} rows a seat and answers each seat's last"
                )));
            }
            row / per
        } else {
            row
        };
        if row >= self.limits.logit_rows() {
            return Err(EngineError(format!("row {row} has no logits")));
        }
        let bytes = self.head_rows as usize * 4;
        let mut out = vec![0u8; bytes];
        self.buffers
            .logits
            .view(row * bytes, bytes)
            .map_err(fail)?
            .read(&mut out)
            .map_err(fail)?;
        Ok(f32_values(&out))
    }

    /// **The logits of the first `into.len()` rows of the last step**, row `j` into `into[j]` (each the engine's head
    /// rows wide: a tensor-parallel rank's share of the vocabulary), what [`Self::logits`]`(j)` answers bit for bit.
    /// One asynchronous copy of the whole block into a page-locked buffer on the engine's stream, then one host copy a
    /// row straight into its destination, the rows shared out over up to `copiers` host threads.
    ///
    /// # Errors
    /// A step that carried more than one row a seat, more rows than have logits, a destination of another width, or
    /// a driver refusal.
    pub fn logits_into(&mut self, into: &mut [&mut [f32]], copiers: usize) -> R<()> {
        let rows = into.len();
        if self.last_per_seat != 1 {
            return Err(EngineError(format!(
                "the last step carried {} rows a seat: its logits are read a row at a time",
                self.last_per_seat
            )));
        }
        if rows > self.limits.logit_rows() {
            return Err(EngineError(format!(
                "{rows} rows of logits past the step's"
            )));
        }
        let width = self.head_rows as usize;
        if into.iter().any(|row| row.len() != width) {
            return Err(EngineError(format!(
                "a logits destination that is not {width} wide"
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let bytes = width * 4;
        self.ensure_pinned_logits()?;
        let Some(pinned) = self.logits_pinned.as_ref() else {
            return Err(EngineError("no pinned logits buffer".into()));
        };
        let copied = self
            .buffers
            .logits
            .view(0, rows * bytes)
            .and_then(|view| view.read_async(pinned, 0, &self.stream));
        // drained on a refusal too, so nothing is left writing into the buffer
        let synchronized = self.stream.synchronize();
        copied.map_err(fail)?;
        synchronized.map_err(fail)?;
        Self::spread_rows(pinned, width, into, copiers);
        Ok(())
    }

    /// Copies the first `into.len()` rows of `width` values out of the page-locked buffer into `into`, shared out over
    /// up to `copiers` host threads (one host thread copies about 9 GB/s here).
    pub(crate) fn spread_rows(
        pinned: &crate::driver::PinnedBuffer,
        width: usize,
        into: &mut [&mut [f32]],
        copiers: usize,
    ) {
        let rows = into.len();
        if rows == 0 {
            return;
        }
        let (words, _) = pinned.as_slice()[..rows * width * 4].as_chunks::<4>();
        let per = rows.div_ceil(copiers.clamp(1, rows));
        let copy = |into: &mut [&mut [f32]], words: &[[u8; 4]]| {
            for (row, source) in into.iter_mut().zip(words.chunks_exact(width)) {
                for (value, word) in row.iter_mut().zip(source) {
                    *value = f32::from_le_bytes(*word);
                }
            }
        };
        if per == rows {
            copy(into, words);
        } else {
            std::thread::scope(|scope| {
                for (into, words) in into.chunks_mut(per).zip(words.chunks(per * width)) {
                    scope.spawn(move || copy(into, words));
                }
            });
        }
    }

    /// Whether this engine can leave a decode step on the card and answer it later ([`Self::step_submit`]): one card
    /// with no tensor-parallel exchange and no drafter to follow the rows. Anything else steps
    /// synchronously.
    #[must_use]
    pub fn defers_steps(&self) -> bool {
        self.exchange.is_none() && self.dflash.is_none() && !self.group_member && !self.drafter_pass
    }

    /// **Starts a decode step (one row a seat) and returns without waiting** (ABI 36 group 35): the step's launches
    /// and the copy of its logits into the engine's page-locked buffer are queued on the engine's stream, an event
    /// recorded behind them. [`Self::step_collect`] then answers the rows, bit for bit what [`Self::step`] and
    /// [`Self::logits_into`] answer; nothing else may run on this engine in between.
    ///
    /// # Errors
    /// An engine that cannot defer ([`Self::defers_steps`]), what [`Self::step`] refuses, or a driver refusal.
    pub fn step_submit(&mut self, rows: &[StepRow]) -> R<CardStepFlight> {
        if !self.defers_steps() {
            return Err(EngineError(
                "this engine steps synchronously (a group or a drafter)".into(),
            ));
        }
        let start = self.card.create_event().map_err(fail)?;
        start.record(Some(&self.stream)).map_err(fail)?;
        self.queue_step(rows, 1, 0)?;
        let bytes = self.head_rows as usize * 4;
        self.ensure_pinned_logits()?;
        let Some(pinned) = self.logits_pinned.as_ref() else {
            return Err(EngineError("no pinned logits buffer".into()));
        };
        self.buffers
            .logits
            .view(0, rows.len() * bytes)
            .and_then(|view| view.read_async(pinned, 0, &self.stream))
            .map_err(fail)?;
        let event = self.card.create_event().map_err(fail)?;
        event.record(Some(&self.stream)).map_err(fail)?;
        Ok(CardStepFlight::new(start, event, rows.len()))
    }

    /// Whether the step in `flight` has completed, without waiting (a failed step is not: [`Self::step_collect`]
    /// answers it).
    ///
    /// # Errors
    /// A driver refusal.
    pub fn step_done(&self, flight: &CardStepFlight) -> R<bool> {
        flight.is_complete().map_err(fail)
    }

    /// **Waits for the step in `flight` and writes its rows**, row `j` into `into[j]` (the head's width each),
    /// shared out over up to `copiers` host threads.
    ///
    /// # Errors
    /// A step that failed on the card, a number of destinations other than the step's rows, a destination of another
    /// width, or a driver refusal.
    pub fn step_collect(
        &mut self,
        flight: &CardStepFlight,
        into: &mut [&mut [f32]],
        copiers: usize,
    ) -> R<()> {
        // waited for first, so a destination refused below leaves nothing running
        flight.wait().map_err(fail)?;
        let width = self.head_rows as usize;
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
        Self::spread_rows(pinned, width, into, copiers);
        Ok(())
    }

    /// The page-locked block the logits rows are read into, allocated here the first time and at the seal
    /// ([`Self::record_decode_graphs`]) so that no request pays for page-locking it (about 100 ms for 128 seats of a
    /// 248,320-wide vocabulary).
    fn ensure_pinned_logits(&mut self) -> R<()> {
        if self.logits_pinned.is_none() {
            let bytes = self.head_rows as usize * 4;
            self.logits_pinned = Some(
                self.card
                    .alloc_pinned(self.limits.logit_rows() * bytes)
                    .map_err(fail)?,
            );
        }
        Ok(())
    }

    /// **Records the decode-step graph of every warm row count up to `rows`** (the engine's [`warm_counts`], capped
    /// at the step's limits) that is not recorded yet, without running any: what the first decode step of each count
    /// would record, so no served step pays for it. It also allocates the logits rows' page-locked buffer; no graph is recorded when graphs are off. Stops at the first count the card has
    /// no room for beside the margin ([`graph_fits`]): that count and the ones after it record on first use, or step
    /// eagerly. Answers the counts recorded.
    ///
    /// # Errors
    /// A driver refusal while recording.
    pub fn record_decode_graphs(&mut self, rows: usize) -> R<usize> {
        self.ensure_pinned_logits()?;
        if !self.graph_set.enabled() {
            return Ok(0);
        }
        let top = rows
            .min(self.limits.max_rows)
            .min(self.limits.logit_rows())
            .min(self.limits.seats);
        let counts: Vec<u32> = self
            .graph_counts
            .iter()
            .copied()
            .filter(|&m| m as usize <= top)
            .collect();
        let mut recorded = 0;
        for m in &counts {
            if self.graph_set.contains(*m) {
                continue;
            }
            if !self.record_decode_graph(*m)? {
                break;
            }
            recorded += 1;
        }
        if recorded > 0 {
            eprintln!(
                "tenta nvidia decode_graphs recorded_ahead={recorded} counts={counts:?} held={} budget={} last_card_bytes={} \
                 longest_capture_us={}",
                self.graph_set.recorded(),
                self.graph_set.budget_text(),
                self.graph_set.last_bytes(),
                crate::driver::ffi::longest_capture_us(),
            );
        }
        Ok(recorded)
    }

    /// **Sets the decode row counts graphs are recorded of** (ascending, each within the step's limits; see
    /// [`warm_counts`]), forgets the graphs recorded and gives the set the budget of the pass it serves
    /// ([`Self::budget_graph_set`]): an empty list pads nothing; a count then records at its first use while one of the
    /// [`GRAPH_SPARE_COUNTS`] is free, and after [`GRAPH_RECORD_AFTER_STEPS`] steps once both are held (the drafter's
    /// pass of a card alone holds as many counts as the list and the spare ones).
    ///
    /// # Errors
    /// A count of zero, past the step's limits or out of order.
    pub fn set_graph_counts(&mut self, counts: &[u32]) -> R<()> {
        let cap = warm_rows_of(usize::MAX, &self.limits) as u32;
        if counts.iter().any(|&c| c == 0 || c > cap) || !counts.is_sorted_by(|a, b| a < b) {
            return Err(EngineError(format!(
                "graph counts {counts:?} are not ascending counts of 1 to {cap}"
            )));
        }
        self.graph_counts = counts.to_vec();
        self.graph_set.clear();
        self.budget_graph_set();
        self.images.shifted_graphs.clear();
        self.drafter_graphs.clear();
        Ok(())
    }

    /// **Diagnostic: the host time of turning the decode graph of `from` rows into that of `to` rows** with one
    /// `cuGraphExecUpdate` instead of a graph of its own (`examples/graph_padding.rs`): `from`'s graph is instantiated,
    /// `to`'s launches captured, and the update timed `times` times alternating between the two templates (the median
    /// answered). Nothing is kept: the engine's recorded graphs are untouched.
    ///
    /// # Errors
    /// A driver refusal, an update the driver refuses (a changed kernel or topology) included.
    pub fn graph_update_time(
        &mut self,
        from: u32,
        to: u32,
        times: usize,
    ) -> R<std::time::Duration> {
        self.choose_table_stride(false);
        let capture = |engine: &mut Self, m: u32| -> R<crate::driver::ffi::GraphTemplate> {
            let capture = engine
                .stream
                .begin_capture()?
                .ok_or("the capture was skipped: the card's capture gate was not free")?;
            // a capture records no probe event (the probe opens and reports only on a pass outside a capture) and
            // runs no pass in halves
            let probe = engine.overlap_probe.take();
            let halved = engine.halved.take();
            let launched = engine.launches(m, 1);
            engine.overlap_probe = probe;
            engine.halved = halved;
            let template = capture.end();
            launched?;
            Ok(template?)
        };
        let first = capture(self, from)?;
        let second = capture(self, to)?;
        let back = capture(self, from)?;
        let mut exec = first.instantiate()?;
        let mut spans = Vec::with_capacity(times);
        for i in 0..times.max(1) {
            let template = if i % 2 == 0 { &second } else { &back };
            let started = std::time::Instant::now();
            exec.update_from(template)?;
            spans.push(started.elapsed());
        }
        spans.sort_unstable();
        Ok(spans[spans.len() / 2])
    }

    /// **Records the decode graph of `m` rows when the card has room for it**: the capture (host memory only) counts
    /// its nodes, and it is instantiated only when the card's free figure holds its estimate (what this engine's graphs
    /// measured a node, else [`graph_bytes_of_nodes`]) beside the margin. Answers whether the graph is recorded; a
    /// declined count is named once and its steps launch their kernels directly, with the same bits.
    ///
    /// # Errors
    /// A driver refusal other than the card running out of memory.
    fn record_decode_graph(&mut self, m: u32) -> R<bool> {
        if !self.graph_set.worth_capturing(&self.card, m)? {
            return Ok(false);
        }
        // nothing runs while the stream records, so a tensor group's ranks record theirs independently
        // a graph recorded ahead of any step (the seal's warm counts) starts at the smallest grid and grows with the
        // first steps' rows; the drafter's keeps the plan's, which its steps never retarget
        let ahead = self.decode_grid.get() == 0
            && !self.drafter_pass
            && self.kernels.flash_decode.is_some();
        if ahead {
            self.decode_grid.set(1);
        }
        let captured = self.capture_decode(m);
        let grid = match (self.decode_grid.get(), self.kernels.flash_decode.as_ref()) {
            (0, Some(fd)) => fd.plan.splits,
            (grid, _) => grid,
        };
        if ahead {
            self.decode_grid.set(0);
        }
        match captured? {
            Some(template) => self.graph_set.admit(&self.card, m, grid, template),
            // the capture was skipped: nothing is recorded and the step launches its kernels directly
            None => Ok(false),
        }
    }

    /// **Records the decode graph of `m` rows into the set as a served step of that width would** (a card test's
    /// instrument of what each width's graph takes; the set's budget gives back the least recently replayed past it).
    ///
    /// # Errors
    /// As [`Self::record_decode_graph`].
    #[cfg(test)]
    pub(crate) fn record_graph_of(&mut self, m: u32) -> R<bool> {
        self.record_decode_graph(m)
    }

    /// **Names a decode graph a served step recorded at its first use** (the seal's are named once, by
    /// [`Self::record_decode_graphs`]): `tenta nvidia decode_graph recorded rows=.. pass=plain|drafter|drafter-group
    /// nodes=.. card_bytes=.. held=.. budget=..|none evicted=..`, of the set the step runs (a group member's drafter's
    /// pass runs its own, see [`Self::launch_pass`]).
    fn name_lazy_recording(&self, m: u32) {
        let pass = match (self.drafter_pass, self.group_member) {
            (false, _) => "plain",
            (true, false) => "drafter",
            (true, true) => "drafter-group",
        };
        eprintln!(
            "tenta nvidia decode_graph recorded rows={m} pass={pass} nodes={} card_bytes={} held={} budget={} evicted={}",
            self.graph_set.nodes(m).unwrap_or(0),
            self.graph_set.last_bytes(),
            self.graph_set.recorded(),
            self.graph_set.budget_text(),
            self.graph_set.evictions(),
        );
    }

    /// Captures the launches of a decode step of `m` rows at the attention grid being queued; `None` where the
    /// capture was skipped (the card's capture gate was not free in time: [`crate::driver::Stream::begin_capture`]),
    /// nothing recorded and nothing queued.
    ///
    /// # Errors
    /// A driver refusal.
    fn capture_decode(&mut self, m: u32) -> R<Option<crate::driver::ffi::GraphTemplate>> {
        // a decode graph is recorded over the window's stride, whatever the last step's was
        self.choose_table_stride(false);
        let Some(capture) = self.stream.begin_capture()? else {
            return Ok(None);
        };
        self.lane_on = self.lane.is_some() && !self.drafter_pass;
        // a capture records no probe event (the probe opens and reports only on a pass outside a capture) and runs no
        // pass in halves
        let probe = self.overlap_probe.take();
        let halved = self.halved.take();
        let launched = self.launches(m, 1);
        self.overlap_probe = probe;
        self.halved = halved;
        self.lane_on = false;
        let template = capture.end();
        launched?;
        Ok(Some(template?))
    }

    /// The splits a key head of the last decode attention launch that was queued or captured (the grid of its longest
    /// row, see [`flash_decode_grid`]); a replayed graph carries the grid it was captured with, up to twice the step's
    /// need. 0 before one, and where the one-row attention is not built.
    #[must_use]
    pub fn launched_decode_grid(&self) -> u32 {
        self.launched_grid.get()
    }

    /// Sets the card memory a decode-graph recording leaves free after its graph (see [`DECODE_GRAPH_MARGIN`]).
    pub const fn set_graph_margin(&mut self, bytes: u64) {
        self.graph_set.set_margin(bytes);
        self.images.shifted_graphs.set_margin(bytes);
        self.drafter_graphs.set_margin(bytes);
    }

    /// The decode row counts with a recorded graph.
    #[must_use]
    pub fn recorded_graphs(&self) -> usize {
        self.graph_set.recorded()
    }

    /// The nodes of the recorded decode graph of `m` rows, if one is recorded.
    #[must_use]
    pub fn graph_nodes(&self, m: u32) -> Option<usize> {
        self.graph_set.nodes(m)
    }

    /// The decode steps that launched their kernels directly because their graph did not fit the card.
    #[must_use]
    pub const fn eager_decode_steps(&self) -> u64 {
        self.graph_set.eager_steps()
    }

    /// **Gives the decode graph set the budget of the pass it serves** (the working set's [`graph_budget_counts`]):
    /// the plain pass pins its padded counts ([`Self::graph_counts`], recorded at the seal, a step padded to them) and
    /// holds [`GRAPH_SPARE_COUNTS`] more; a card alone in the drafter's pass, whose steps are never padded, pins none and
    /// holds as many counts by their last replay, each recorded at its first use while one is free. One set either way:
    /// the drafter's pass records no count the set holds of the plain pass (the attach clears it).
    pub(crate) fn budget_graph_set(&mut self) {
        let (pinned, spare) =
            graph_set_budget(self.dflash.is_some(), self.group_member, &self.graph_counts);
        self.graph_set.set_budget(&pinned, spare);
    }

    /// The decode graph set's budget: the counts it pins and how many more it holds ([`Self::budget_graph_set`]).
    #[must_use]
    pub fn graph_budget(&self) -> (Vec<u32>, usize) {
        self.graph_set.budget_parts()
    }

    /// The decode row counts whose graph was declined for want of card memory (each named once).
    #[must_use]
    pub fn declined_graph_counts(&self) -> usize {
        self.graph_set.declined()
    }

    /// The decode graphs dropped so far to keep within the spare counts ([`GRAPH_SPARE_COUNTS`]).
    #[must_use]
    pub const fn evicted_graphs(&self) -> u64 {
        self.graph_set.evictions()
    }

    /// The estimate of the next decode graph of `nodes` nodes (see [`Self::record_decode_graphs`]).
    #[must_use]
    pub const fn graph_estimate(&self, nodes: u64) -> u64 {
        self.graph_set.estimate(nodes)
    }

    /// The greedy token (the index of the largest logit, the lowest index among equals, never a NaN) of each of the
    /// first `rows` rows of the last step, chosen on the card: a row's answer is a function of its logits alone.
    ///
    /// # Errors
    /// More rows than the limits, an engine that holds only a part of the vocabulary, or a driver refusal.
    pub fn greedy(&self, rows: usize) -> R<Vec<u32>> {
        self.greedy_into(rows, &self.buffers.picked[self.pick_slot()])
    }

    /// [`Self::greedy`] answered through `target` (at least `4 x rows` bytes), so a caller whose answer must not
    /// overwrite the pick records of the step in `picked` keeps its own.
    ///
    /// # Errors
    /// As [`Self::greedy`].
    pub fn greedy_into(&self, rows: usize, target: &DeviceBuffer) -> R<Vec<u32>> {
        if rows > self.limits.logit_rows() {
            return Err(EngineError(format!("{rows} rows are outside the limits")));
        }
        if self.head_rows != self.shape.vocabulary {
            return Err(EngineError(
                "greedy needs the whole vocabulary on this card".into(),
            ));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let launch = argmax::launch_config(rows as u32).ok_or("argmax launch")?;
        self.kernels.argmax.launch(
            launch.grid,
            launch.block,
            0,
            &[
                Arg::Ptr(&self.buffers.logits),
                Arg::Ptr(target),
                Arg::U32(self.head_rows),
            ],
            Some(&self.stream),
        )?;
        self.stream.synchronize().map_err(fail)?;
        let mut out = vec![0u8; 4 * rows];
        target
            .view(0, 4 * rows)
            .map_err(fail)?
            .read(&mut out)
            .map_err(fail)?;
        let (quads, _) = out.as_chunks::<4>();
        Ok(quads.iter().map(|c| u32::from_le_bytes(*c)).collect())
    }

    /// **The greedy pick of each of the first `rows` rows of the last step** (ABI 32 group 33), chosen on the card and
    /// answered as the four words of `GreedyPickRepr` (token, candidates, value bits, zero) over this card's
    /// `head_rows` columns, the token counted from this card's first column: the row's largest value, the lowest
    /// index holding it, never a NaN, and the count of values above negative infinity. A function of the row's
    /// values alone.
    ///
    /// # Errors
    /// More rows than the limits, a step that carried more than one row a seat, or a driver refusal.
    pub fn greedy_picks(&self, rows: usize) -> R<Vec<[u32; 4]>> {
        if self.last_per_seat != 1 {
            return Err(EngineError(format!(
                "the last step carried {} rows a seat: its picks are made a row at a time",
                self.last_per_seat
            )));
        }
        if rows > self.limits.logit_rows() {
            return Err(EngineError(format!("{rows} rows are outside the limits")));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        self.queue_picks(rows)?;
        self.stream.synchronize().map_err(fail)?;
        self.read_picks(rows)
    }

    /// **The sampled pick of each listed row of the last step** (ABI 45 group 42), `(row, parameters)` each, drawn on
    /// the card and answered as the four words of `SampledPickRepr` (token, candidates, draws, zero): the record
    /// `SampledPickRepr::of_row` gives that row under those parameters, bit for bit. A function of the row's
    /// values and the parameters alone.
    ///
    /// # Errors
    /// A row outside the limits, an engine that holds only a part of the vocabulary, a step that carried more than
    /// one row a seat, or a driver refusal.
    pub fn sampled_picks(
        &self,
        picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
    ) -> R<Vec<[u32; 4]>> {
        if self.head_rows != self.shape.vocabulary {
            return Err(EngineError(
                "a sampled pick needs the whole vocabulary on this card".into(),
            ));
        }
        if self.last_per_seat != 1 {
            return Err(EngineError(format!(
                "the last step carried {} rows a seat: its picks are made a row at a time",
                self.last_per_seat
            )));
        }
        if picks
            .iter()
            .any(|(row, _)| *row as usize >= self.limits.logit_rows())
        {
            return Err(EngineError("a sampled row is outside the limits".into()));
        }
        self.sampler
            .pick(&self.stream, &self.buffers.logits, self.head_rows, picks)
    }

    /// Reserves the room [`Self::sampled_picks_of_rows`] copies `rows` whole rows of `width` into.
    ///
    /// # Errors
    /// A driver refusal.
    pub fn reserve_sampled_rows(&mut self, rows: usize, width: usize) -> R<()> {
        self.sampler.reserve_lent(rows, width)
    }

    /// **The sampled picks of whole rows held by the host** (a tensor group's rows, which no card holds whole),
    /// `rows[j]` under `params[j]`: copied to this card and picked by the kernel of [`Self::sampled_picks`], so each
    /// record is `SampledPickRepr::of_row` of the row, bit for bit.
    ///
    /// # Errors
    /// Rows of different widths, more rows than the engine keeps, or a driver refusal.
    pub fn sampled_picks_of_rows(
        &mut self,
        rows: &[&[f32]],
        params: &[tenta_device::plugin::repr::SamplingParamsRepr],
    ) -> R<Vec<[u32; 4]>> {
        self.sampler.pick_lent(&self.stream, rows, params)
    }

    /// Queues the pick kernel over the first `rows` rows of the logits on the engine's stream.
    fn queue_picks(&self, rows: usize) -> R<()> {
        let launch = greedy_pick::launch_config(rows as u32).ok_or("greedy pick launch")?;
        let slot = self.pick_slot();
        self.kernels.greedy_pick.launch(
            launch.grid,
            launch.block,
            0,
            &[
                Arg::Ptr(&self.buffers.logits),
                Arg::Ptr(&self.buffers.picked[slot]),
                Arg::U32(self.head_rows),
            ],
            Some(&self.stream),
        )?;
        if let Some(draw) = &self.draw {
            let logits = (&self.buffers.logits, self.head_rows);
            self.sampler
                .queue_over(&self.stream, logits, draw, &self.buffers.picked[slot])?;
        }
        self.buffers.picked[slot]
            .view(0, 16 * rows)
            .and_then(|view| view.read_async(&self.pick_staging[slot], 0, &self.stream))
            .map_err(fail)
    }

    /// The pick slot of the next pick kernel and of the read of its records.
    const fn pick_slot(&self) -> usize {
        self.pick_slot
    }

    /// Selects the pick slot (0 or 1) of the next pick kernel and the read of its records.
    pub fn select_pick_slot(&mut self, slot: usize) {
        self.pick_slot = slot & 1;
    }

    /// Reads the picks of the first `rows` rows the queued pick kernel wrote and copied (the stream has finished both).
    fn read_picks(&self, rows: usize) -> R<Vec<[u32; 4]>> {
        let out = &self.pick_staging[self.pick_slot()].as_slice()[..16 * rows];
        let (quads, _) = out.as_chunks::<16>();
        Ok(quads
            .iter()
            .map(|record| {
                let word = |at: usize| {
                    u32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
                };
                [word(0), word(4), word(8), word(12)]
            })
            .collect())
    }

    /// **A decode step (one row a seat) and the greedy picks of its rows** in one wait: the pick kernel is queued
    /// behind the step's launches, so the card is waited for once, and the picks are [`Self::greedy_picks`]' of the same
    /// step bit for bit.
    ///
    /// # Errors
    /// As [`Self::step`] and [`Self::greedy_picks`].
    pub fn step_picks(&mut self, rows: &[StepRow]) -> R<Vec<[u32; 4]>> {
        self.step_queued(rows, 1, rows.len())?;
        self.read_picks(rows.len())
    }

    /// **The logits of the listed rows of the last step** (ascending, each below the rows the step had), row
    /// `wanted[j]` into `into[j]` (this card's `head_rows` wide): one asynchronous copy a listed row into the
    /// page-locked buffer, then the host copy of [`Self::logits_into`]. The rows a step answered with a pick never
    /// cross.
    ///
    /// # Errors
    /// A step that carried more than one row a seat, a row past the limits, a destination of another width, or a
    /// driver refusal.
    pub fn logits_rows_into(
        &mut self,
        wanted: &[usize],
        into: &mut [&mut [f32]],
        copiers: usize,
    ) -> R<()> {
        let rows = wanted.len();
        if self.last_per_seat != 1 {
            return Err(EngineError(format!(
                "the last step carried {} rows a seat: its logits are read a row at a time",
                self.last_per_seat
            )));
        }
        if rows != into.len() || wanted.iter().any(|row| *row >= self.limits.logit_rows()) {
            return Err(EngineError("rows of logits past the step's".into()));
        }
        let width = self.head_rows as usize;
        if into.iter().any(|row| row.len() != width) {
            return Err(EngineError(format!(
                "a logits destination that is not {width} wide"
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let bytes = width * 4;
        self.ensure_pinned_logits()?;
        let Some(pinned) = self.logits_pinned.as_ref() else {
            return Err(EngineError("no pinned logits buffer".into()));
        };
        let copied: R<()> = wanted.iter().enumerate().try_for_each(|(at, row)| {
            self.buffers
                .logits
                .view(row * bytes, bytes)
                .and_then(|view| view.read_async(pinned, at * bytes, &self.stream))
                .map_err(fail)
        });
        let synchronized = self.stream.synchronize();
        copied?;
        synchronized.map_err(fail)?;
        let (words, _) = pinned.as_slice()[..rows * bytes].as_chunks::<4>();
        let per = rows.div_ceil(copiers.clamp(1, rows));
        let copy = |into: &mut [&mut [f32]], words: &[[u8; 4]]| {
            for (row, source) in into.iter_mut().zip(words.chunks_exact(width)) {
                for (value, word) in row.iter_mut().zip(source) {
                    *value = f32::from_le_bytes(*word);
                }
            }
        };
        if per == rows {
            copy(into, words);
        } else {
            std::thread::scope(|scope| {
                for (into, words) in into.chunks_mut(per).zip(words.chunks(per * width)) {
                    scope.spawn(move || copy(into, words));
                }
            });
        }
        Ok(())
    }

    /// Writes a step's rows (tokens, positions, lengths, each seat's slot and each row's block-table row) to the
    /// device buffers the launches read.
    fn write_rows(&self, rows: &[StepRow], per_seat: usize) -> R<()> {
        // the stride is chosen after the step's stream plan (`choose_table_stride`): a pass with a streamed row uploads
        // the window's table
        debug_assert!(
            !self
                .kv
                .streaming
                .as_ref()
                .is_some_and(kv_stream::Streaming::streams_a_row)
                || self.table_stride == self.limits.max_blocks,
            "a streamed pass uploads the window's table"
        );
        let (limits, tables) = (&self.limits, &self.tables);
        let Buffers {
            ids: ids_d,
            pos: pos_d,
            lens: len_d,
            slots: slots_d,
            table: table_d,
            ..
        } = &self.buffers;
        // A buffer whose bytes are those of the last write is not written again (a seat's slot and block-table row
        // stay the same for many steps); a refused write leaves its buffer unknown, so the next one is made.
        let mut last = self
            .last_rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut staging = self
            .row_staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        staging.begin(&self.stream).map_err(fail)?;
        let mut put = |buffer: &DeviceBuffer, last: &mut Vec<u8>, bytes: Vec<u8>| -> R<()> {
            if *last == bytes {
                return Ok(());
            }
            last.clear();
            let view = buffer.view(0, bytes.len()).map_err(fail)?;
            staging.put(&view, &bytes, &self.stream).map_err(fail)?;
            *last = bytes;
            Ok(())
        };
        let LastRows {
            ids,
            pos,
            lens,
            slots,
            ..
        } = &mut *last;
        put(
            ids_d,
            ids,
            rows.iter().flat_map(|r| r.token.to_le_bytes()).collect(),
        )?;
        put(
            pos_d,
            pos,
            rows.iter().flat_map(|r| r.position.to_le_bytes()).collect(),
        )?;
        put(
            len_d,
            lens,
            rows.iter()
                .flat_map(|r| (r.position + 1).to_le_bytes())
                .collect(),
        )?;
        // the recurrence kernels read a state-arena page a row: the seat's own, taken here at its first step
        let mut pages = Vec::with_capacity(rows.len().div_ceil(per_seat) * 4);
        for r in rows.iter().step_by(per_seat) {
            pages.extend_from_slice(&(self.pass_page_of(r.slot as usize)? as u32).to_le_bytes());
        }
        put(slots_d, slots, pages)?;
        // the host's tables hold a seat's row at `max_blocks`; the step uploads each row's first `table_stride`, a run
        // of rows that read the same table (a seat's prompt rows) from its first rows, the card copying them on
        let (seat_bytes, row_bytes) = (4 * limits.max_blocks, 4 * self.table_stride);
        let runs = TableRuns::of(rows, (row_bytes, row_bytes), |row| {
            self.kv.pool_table_cut(row)
        });
        let changed = last.build_table(&runs, |blocks| {
            runs.build(blocks, |row, bytes| {
                let at = rows[row].slot as usize * seat_bytes;
                bytes.copy_from_slice(&tables[at..at + row_bytes]);
                if let Some(cut) = self.kv.pool_table_cut(row) {
                    cut.apply(bytes);
                }
            });
        });
        if changed {
            let sent = runs.clone();
            last.send_table(sent, |blocks| {
                runs.upload(blocks, table_d, &mut staging, &self.stream)
                    .map_err(fail)
            })?;
        }
        if let Some(plan) = &self.chain {
            let sources = plan.sources.iter().flat_map(|source| source.to_le_bytes());
            let view = self
                .buffers
                .chain_src
                .view(0, 4 * plan.sources.len())
                .map_err(fail)?;
            staging
                .put(&view, &sources.collect::<Vec<u8>>(), &self.stream)
                .map_err(fail)?;
        }
        if let Some(draw) = &self.draw {
            let place = self.sampler.params_of(draw)?;
            staging
                .put(&place, draw.params(), &self.stream)
                .map_err(fail)?;
        }
        staging.seal(&self.stream).map_err(fail)?;
        drop(staging);
        drop(last);
        self.write_pass_images(rows.len())
    }

    /// Forgets that the token buffer holds what [`Self::write_rows`] last wrote, for a device program that wrote the
    /// buffer itself: the next step writes its tokens whatever they equal to the last write.
    pub fn forget_written_ids(&self) {
        self.last_rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .forget_ids();
    }

    /// Queues the token copy of a chained step over its `rows` rows, behind the row uploads and before the launches; nothing
    /// for a step that is not chained. The device writes the token buffer then, so the host's copy of it is forgotten.
    fn launch_chain_ids(&self, rows: usize) -> R<()> {
        let Some(plan) = &self.chain else {
            return Ok(());
        };
        let launch = elementwise::chain_ids_launch(rows as u32).ok_or("chain ids launch")?;
        self.kernels.chain_ids.launch(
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
        self.forget_written_ids();
        Ok(())
    }

    /// **Starts a decode step (one row a seat) and returns without waiting** (group 41): the rows written, `chain` (when
    /// there is one) copying the tokens of the rows that read the previous ticket's picks, the launches, the greedy pick of
    /// every row into pick slot `slot`, the drawn picks of the rows `draws` names, each under its own parameters, over
    /// theirs (ABI 70), and the copy of the slot's records into its pinned staging, and an event behind all of
    /// it. [`Self::collect_picks`] answers the records.
    ///
    /// # Errors
    /// An engine that cannot leave a step on the card, a chain that does not name a source a row, a draw of no row, what
    /// [`Self::step`] refuses, or a driver refusal.
    pub fn submit_picks(
        &mut self,
        rows: &[StepRow],
        chain: Option<(usize, Vec<u32>)>,
        draws: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
        slot: usize,
    ) -> R<CardStepFlight> {
        let chain = chain.map(|(previous_slot, sources)| ChainPlan {
            previous_slot,
            sources,
        });
        if !self.chain_supported() {
            return Err(EngineError("this engine cannot chain decode steps".into()));
        }
        if chain
            .as_ref()
            .is_some_and(|plan| plan.sources.len() != rows.len())
        {
            return Err(EngineError("a chain source a row".into()));
        }
        let draw = self.sampler.draw_of_round(draws, rows.len())?;
        let start = self.card.create_event().map_err(fail)?;
        start.record(Some(&self.stream)).map_err(fail)?;
        self.select_pick_slot(slot);
        self.chain = chain;
        self.draw = draw;
        let queued = self.queue_step(rows, 1, rows.len());
        self.chain = None;
        self.draw = None;
        queued?;
        let event = self.card.create_event().map_err(fail)?;
        event.record(Some(&self.stream)).map_err(fail)?;
        Ok(CardStepFlight::new(start, event, rows.len()))
    }

    /// **Waits for the step of [`Self::submit_picks`] and answers its pick records** from pick slot `slot`'s staging.
    ///
    /// # Errors
    /// A driver refusal.
    pub fn collect_picks(&self, flight: &CardStepFlight, slot: usize) -> R<Vec<[u32; 4]>> {
        flight.wait().map_err(fail)?;
        let out = &self.pick_staging[slot & 1].as_slice()[..16 * flight.rows()];
        let (records, _) = out.as_chunks::<16>();
        Ok(records
            .iter()
            .map(|record| {
                let word = |at: usize| {
                    u32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
                };
                [word(0), word(4), word(8), word(12)]
            })
            .collect())
    }

    /// Whether this engine can chain greedy decode steps: one card that leaves a step on the stream, whose rows are the
    /// plain token and position buffers (no shifted rotary positions of an image seat).
    #[must_use]
    pub fn chain_supported(&self) -> bool {
        self.defers_steps()
            && self.rope_mode() == images::RopeMode::Plain
            && self.head_rows == self.shape.vocabulary
    }

    /// **Whether queueing a decode step of these rows behind a step in flight would make the host wait for the card**: its
    /// padded count has no recorded graph yet (a capture) or its recorded graph is to be retargeted (the longest row's grid
    /// outgrew it). Nothing is counted or recorded by asking.
    #[must_use]
    pub fn chain_would_drain(&self, rows: &[StepRow]) -> bool {
        if !self.graph_set.enabled() {
            return false;
        }
        // the drafter's pass is not padded and never retargeted (see [`Self::launch_pass_in`])
        if self.drafter_pass {
            let set = if self.group_member {
                &self.drafter_graphs
            } else {
                &self.graph_set
            };
            return !set.contains(rows.len() as u32);
        }
        let m = padded_rows(rows.len() as u32, &self.graph_counts);
        let longest = rows.iter().map(|row| row.position + 1).max().unwrap_or(0);
        let grid = self.kernels.flash_decode.as_ref().map_or(0, |fd| {
            flash_decode_grid(&fd.plan, self.shape.kv_heads, longest)
        });
        !self.graph_set.contains(m) || self.graph_set.would_retarget(m, grid)
    }

    /// **Chooses the row stride of the pool table the step about to be written uploads and its launches read**
    /// ([`Self::table_stride`]); every road that writes a step's rows calls it first. A pass of several rows a seat
    /// (`narrow`: a prompt or a mixed pass) uploads its rows' tables at its own width, [`kv_stream::StreamAttention::table_blocks_for`] of its longest
    /// row (`prompt_positions`), not the whole window's (a 1,024-row pass of a 2,510-position prompt: 64 MiB at
    /// `max_blocks`, built and copied synchronously between passes, against 0.7 MB); a decode step (its graphs are
    /// recorded over the stride), a verify and a pass with a streamed row keep `max_blocks`. **A
    /// streamed engine's pass with no streamed row is narrow** (its plan is none: [`kv_stream::Streaming::streams_a_row`]),
    /// so a store or a tier opened beside the pool costs a prompt pass nothing until a row reaches it; a queued step
    /// chooses after its stream plan.
    pub(super) fn choose_table_stride(&mut self, narrow: bool) {
        #[cfg(test)]
        let narrow = narrow && !self.wide_tables;
        let streamed = self
            .kv
            .streaming
            .as_ref()
            .is_some_and(kv_stream::Streaming::streams_a_row);
        self.table_stride = table_stride_of(
            narrow,
            streamed,
            self.stream_attention()
                .table_blocks_for(self.prompt_positions as usize),
            self.limits.max_blocks,
        );
    }

    /// **Writes rows `real..padded` of a decode step as padding**: token 0 at position 0 of no seat
    /// (`recurrence::NO_SEAT`: the convolution and the delta rule skip the row), every block-table entry the scratch
    /// block past the card's pool ([`Self::card_blocks`]: a streamed engine's block ids run on into the host store, and
    /// its scratch block is still the card arena's last), so its key and value land there and its attention reads only
    /// them. Nothing a padded row computes reaches a real row (every other kernel is row-independent) and its logits are
    /// never read.
    fn write_padding(&self, real: usize, padded: usize) -> R<()> {
        let count = padded - real;
        if count == 0 {
            return Ok(());
        }
        let Buffers {
            ids,
            pos,
            lens,
            slots,
            table,
            ..
        } = &self.buffers;
        let words = |value: u32, n: usize| -> Vec<u8> {
            std::iter::repeat_n(value.to_le_bytes(), n)
                .flatten()
                .collect()
        };
        let mut staging = self
            .row_staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut at = |buffer: &DeviceBuffer, row_words: usize, bytes: &[u8]| {
            buffer
                .view(real * row_words * 4, count * row_words * 4)
                .and_then(|view| staging.put(&view, bytes, &self.stream))
                .map_err(fail)
        };
        at(ids, 1, &words(0, count))?;
        at(pos, 1, &words(0, count))?;
        at(lens, 1, &words(1, count))?;
        at(slots, 1, &words(recurrence::NO_SEAT, count))?;
        let blocks = self.table_stride;
        at(
            table,
            blocks,
            &words(
                u32::try_from(self.card_blocks()).unwrap_or(u32::MAX),
                count * blocks,
            ),
        )?;
        staging.seal(&self.stream).map_err(fail)
    }

    /// [`Self::step`] for a prompt chunk that decides nothing: the pass leaves out the vocabulary head, so no row of it
    /// has logits ([`Self::logits`] answers the previous step's). A decode step, or an engine with a drafter attached
    /// (which follows the target's choices), takes the whole step.
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn step_headless(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        if per_seat == 1 || self.drafter_pass {
            // a decode step's rows are all read, and the drafter follows the target's choices
            return self.step(rows, per_seat);
        }
        self.skip_head = true;
        let stepped = self.step(rows, per_seat);
        self.skip_head = false;
        stepped
    }

    /// One step. `rows` are grouped by seat, `per_seat` consecutive rows each (1 for decode rows, a chunk's length
    /// for prefill: its tokens at consecutive positions); every row's logits are left for [`Self::logits`].
    ///
    /// # Errors
    /// More rows than the limits, rows not a multiple of `per_seat`, a chunk that is not one seat's consecutive
    /// positions, a slot outside the limits, a position past the block table, or a driver refusal.
    pub fn step(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        self.step_queued(rows, per_seat, 0)
    }

    /// Queues a step's launches: a decode step as its recorded graph (recorded now when it is the first of its row count),
    /// padded to the recorded counts, anything else directly.
    fn launch_pass(&mut self, rows: u32, per_seat: usize, decode: bool) -> R<()> {
        let drafters = self.group_member && self.drafter_pass;
        if drafters {
            std::mem::swap(&mut self.graph_set, &mut self.drafter_graphs);
        }
        let launched = self.launch_pass_in(rows, per_seat, decode);
        if drafters {
            std::mem::swap(&mut self.graph_set, &mut self.drafter_graphs);
        }
        launched
    }

    /// [`Self::launch_pass`] over the graph set in place.
    fn launch_pass_in(&mut self, rows: u32, per_seat: usize, decode: bool) -> R<()> {
        let mut m = rows;
        // a step that streams no row is the resident engine's step, and replays its graph
        let graphs = self.graph_set.enabled()
            && self
                .kv
                .streaming
                .as_ref()
                .is_none_or(|streaming| !streaming.streams_this_step());
        if graphs && decode && !self.drafter_pass {
            // the same padded count on every rank of a tensor group, whatever each recorded
            let padded = padded_rows(m, &self.graph_counts);
            self.write_padding(m as usize, padded as usize)?;
            m = padded;
        }
        let grid = if decode && !self.drafter_pass {
            self.kernels.flash_decode.as_ref().map_or(0, |fd| {
                flash_decode_grid(&fd.plan, self.shape.kv_heads, self.prompt_positions)
            })
        } else {
            0
        };
        self.decode_grid.set(grid);
        let launched = if !graphs || !decode {
            self.launches(m, per_seat)
        } else {
            self.launch_decode_graph(m, per_seat, grid)
        };
        self.decode_grid.set(0);
        launched
    }

    /// Queues the recorded graph of a decode step of `m` rows whose attention launches `grid` splits a key head,
    /// retargeted to `grid` (one update in place, no second graph) when it was captured with a smaller grid or one more
    /// than twice as big; the kernels directly where there is no graph.
    fn launch_decode_graph(&mut self, m: u32, per_seat: usize, grid: u32) -> R<()> {
        if self.graph_set.wants_retarget(m, grid) {
            let Some(template) = self.capture_decode(m)? else {
                // the capture was skipped, so the recorded graph keeps a grid this step must not replay: the
                // kernels directly, the graph left for a later step to retarget
                self.graph_set.note_eager_step();
                return self.launches(m, per_seat);
            };
            // the update is not made while an earlier replay of the graph may still run
            self.stream.synchronize()?;
            // a refused update drops the graph, which records afresh below
            let _ = self.graph_set.retarget(m, &template, grid);
        }
        let recorded = !self.graph_set.contains(m) && self.record_decode_graph(m)?;
        if recorded {
            self.name_lazy_recording(m);
        }
        if !(recorded || self.graph_set.contains(m)) || !self.graph_set.launch(m, &self.stream)? {
            self.graph_set.note_eager_step();
            self.launches(m, per_seat)?;
        }
        Ok(())
    }

    /// Plans a streamed engine's step over `rows` (before [`Self::write_rows`] writes them, which reads the plan) and
    /// queues the first attention layer's staging; the step of an engine that is not streamed needs nothing.
    ///
    /// # Errors
    /// A row the ring cannot stage.
    ///
    /// **A pass none of whose rows reaches a block below the card is the resident pass** ([`tables_of_a_streamed_pass`]):
    /// decided per pass from its rows' own blocks, read in place, before anything else; its plan is cleared and no row's
    /// table is copied, no ring made or dropped and no stream waited on.
    ///
    /// `in_place_rows`: no row of the pass takes the prompt tiles, so a decode or verify row may read its whole tier
    /// splits in place (`kv_stream::in_place_reads`).
    fn begin_streamed_step(&mut self, rows: &[StepRow], in_place_rows: bool) -> R<()> {
        let deep = tier_store::deep_rows_refused_against(
            self.transfer.deep_geometry(),
            self.store_is_the_tier(),
        );
        let (kv_heads, target) = (self.shape.kv_heads, target_of(&self.card)?);
        self.kv.begin_pass(
            rows,
            (&self.tables, self.limits.max_blocks),
            deep,
            (
                kv_heads,
                target,
                self.kernels.flash_decode.is_some(),
                in_place_rows,
            ),
            &self.stream,
            || attention_pools(&self.layers),
        )
    }

    /// **Streams the blocks past this engine's pool**: the pool the engine was cut for (every block it holds on the card)
    /// stays the resident part, and the block ids from its end up to `total_blocks` live in registered host memory
    /// (registered once, here), staged through two rings of `ring_slots` blocks, with the records of `part_rows` rows of a
    /// seat past the ring. A seat's blocks are in id order, the first ids resident. **Call before the first step.**
    ///
    /// # Errors
    /// An engine without a one-row flash decode, a pool of no block, fewer total blocks than the pool holds, or a driver
    /// refusal.
    pub(crate) fn enable_streaming(
        &mut self,
        total_blocks: usize,
        ring_slots: u32,
        part_rows: u32,
        rings_now: bool,
    ) -> R<()> {
        let attention_layers = self
            .layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Attention { .. }))
            .count();
        self.kv.enable(
            attention_of(&self.card, &self.shape, &self.limits),
            self.kernels.flash_decode.is_some(),
            (total_blocks, attention_layers),
            (
                (pool_block_bytes_of(&self.shape, self.kv_e4m3) / 2) as usize,
                (0, 0),
            ),
            (ring_slots, part_rows),
            (rings_now, false),
        )?;
        // the block ids run on past the pool into the host store
        self.limits.pool_blocks = total_blocks;
        Ok(())
    }

    /// **Holds the staging sets of a stage window to `slots` blocks a set** (see [`kv_stream::KvStreamSide::reserve_stage_sets`]).
    pub(crate) fn reserve_stage_sets(&mut self, slots: u32) {
        self.kv.reserve_stage_sets(slots);
    }

    /// **The seat the pool stages from the disk tier now** (see [`kv_stream::KvStreamSide::stage_seat`]).
    pub(crate) fn stage_seat(&mut self, seat: Option<usize>) {
        self.kv.stage_seat(seat);
    }

    /// Makes the next staged pass's read of load `load` fail (a card test's hook).
    #[cfg(test)]
    pub(crate) fn fail_tier_read_at(&self, load: Option<usize>) {
        self.kv.fail_tier_read_at(load);
    }

    /// The staged passes and the tier's blocks they read so far (a diagnostic of tests).
    #[cfg(test)]
    pub(crate) fn staged_took(&self) -> Option<tenta_pool_runtime::stage_reads::StageTook> {
        self.kv.staged_took()
    }

    /// **The attention this engine's streamed history is read by** ([`kv_stream::StreamAttention`]).
    pub(crate) fn stream_attention(&self) -> kv_stream::StreamAttention<'_> {
        attention_of(&self.card, &self.shape, &self.limits)
    }

    /// **The blocks one split of a row of `len` positions covers** on this engine's card and key heads (the one-row decode
    /// attention's split rule): what a seat's store run grows by at a spill.
    ///
    /// # Errors
    /// A card without kernels.
    pub(crate) fn split_blocks_at(&self, len: usize) -> R<usize> {
        self.stream_attention().split_blocks_at(len)
    }

    /// **The blocks of the card's pool**: every block id below it is a block of the card, every id at or past it (a streamed
    /// engine's) a slot of the host store.
    #[must_use]
    pub(crate) fn card_blocks(&self) -> usize {
        self.kv.card_blocks(self.limits.pool_blocks)
    }

    /// **Copies spilled card blocks into their store slots** (the ring design note's 17.3): every attention layer's keys
    /// and values of each `(card block, store id)`, runs of consecutive blocks one copy, queued on the engine's stream, so
    /// the copies follow every step that wrote the blocks and come before every step that writes a freed card block, and
    /// the next streamed step's copy stream (which waits for the step's start) reads the slots after them. **A tensor
    /// group's ranks' own until the group map** (`NvidiaTensorGroup::spill_blocks` on every rank); one card's engine spills
    /// through the shared room road, its pool device's copies (`SeatPool::card_room_for`).
    ///
    /// # Errors
    /// An engine that does not stream, a card block outside the card's pool or a store id outside the store, or a driver
    /// refusal.
    pub(crate) fn spill_blocks(&self, moves: &[(u32, u32)]) -> R<()> {
        let streaming = self
            .kv
            .streaming
            .as_ref()
            .ok_or_else(|| EngineError("a spill into an engine that does not stream".into()))?;
        let resident = streaming.resident_blocks();
        let one = streaming.block_bytes();
        if moves
            .iter()
            .any(|(card, store)| *card >= resident || *store < resident)
        {
            return Err(EngineError(
                "a spill names a block outside the card's pool or the store".into(),
            ));
        }
        let pools = self.attention_pools();
        for piece in
            pool_device::spill_pieces(moves, pools.len(), resident, streaming.store_layout(), one)
        {
            let buffer = streaming.store_buffer(piece.chunk).map_err(|_| {
                EngineError(format!(
                    "slot {} of the host store is not registered",
                    piece.slot
                ))
            })?;
            pools[piece.layer][piece.side]
                .view(piece.pool_offset, piece.bytes)
                .and_then(|view| view.read_async(buffer, piece.chunk_offset, &self.stream))
                .map_err(fail)?;
        }
        Ok(())
    }

    /// **The card bytes the streaming rings take for `streamed_blocks` blocks of the store** (see
    /// [`kv_stream::KvStreamSide::ring_bytes_for`]).
    #[must_use]
    pub(crate) fn streaming_ring_bytes_for(
        &self,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> u64 {
        self.kv
            .ring_bytes_for(self.stream_attention(), streamed_blocks, part_rows, longest)
    }

    /// **Whether the rings made carry rows of `longest` positions** (see [`kv_stream::KvStreamSide::rings_carry`]).
    #[must_use]
    pub(crate) fn rings_carry(&self, longest: usize) -> bool {
        self.kv.rings_carry(self.stream_attention(), longest)
    }

    /// The rows of a seat past the ring a row group holds at most (the widest step's); zero for an engine that is not
    /// streamed.
    #[must_use]
    pub(crate) fn streaming_part_rows_most(&self) -> u32 {
        self.kv.part_rows_most()
    }

    /// **Makes the streaming rings for `streamed_blocks` blocks of the store** (see
    /// [`kv_stream::KvStreamSide::make_rings`]), charged to the engine's account.
    ///
    /// # Errors
    /// A driver refusal or the budget's shortfall: no ring is left made.
    pub(crate) fn make_streaming_rings(
        &mut self,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> R<()> {
        let attention = attention_of(&self.card, &self.shape, &self.limits);
        self.kv.make_rings(
            (attention, &self.stream, self.ledger.as_ref()),
            streamed_blocks,
            part_rows,
            longest,
        )
    }

    /// **Holds a streamed engine's ring to `splits` splits of the window's longest row** and its row groups to
    /// `part_rows` rows, a test's small ring (one split its floor).
    ///
    /// # Errors
    /// A driver refusal.
    #[cfg(test)]
    pub(crate) fn hold_ring_to_splits(&mut self, splits: u32, part_rows: u32) -> R<()> {
        let attention = attention_of(&self.card, &self.shape, &self.limits);
        self.kv
            .hold_ring_to_splits((attention, &self.stream), splits, part_rows)
    }

    /// **Gives the streaming rings back** once nothing in flight reads them; the next streaming seat makes them again.
    ///
    /// # Errors
    /// A driver refusal while waiting.
    pub(crate) fn drop_streaming_rings(&mut self) -> R<()> {
        self.kv.drop_rings(&self.stream, self.ledger.as_ref())
    }

    /// **Whether this engine streams a host store** (`enable_streaming`): its spills are its pool device's copies.
    pub(crate) const fn streams(&self) -> bool {
        self.kv.streams()
    }

    /// The host store's slots, the ones its reservation at start registered (zero for an engine that is not streamed).
    pub(crate) fn store_slots(&self) -> usize {
        self.kv.store_slots()
    }

    /// The host bytes the store has registered now (zero for an engine that is not streamed), the one-depth tier's bounce
    /// sets among them.
    pub(crate) fn store_registered_bytes(&self) -> u64 {
        self.kv.host_bytes() + self.bounce_bytes()
    }

    /// The card bytes a streamed engine's streaming holds beside its pools (zero for an engine that is not streamed).
    pub(crate) fn streamed_device_bytes(&self) -> u64 {
        self.kv.device_bytes()
    }

    /// Turns the timing of the streamed copies on or off (a diagnostic of tests; nothing without streaming).
    #[cfg(test)]
    pub(crate) fn time_streamed_copies(&self, on: bool) {
        self.kv.time_copies(on);
    }

    /// The milliseconds the copy stream spent copying since the last read and the bytes it moved (zero without
    /// streaming).
    ///
    /// # Errors
    /// A driver refusal.
    #[cfg(test)]
    pub(crate) fn streamed_copy_time(&self) -> R<(f64, u64)> {
        self.kv.copy_time()
    }

    /// The limits the engine was cut for.
    pub(crate) const fn limits(&self) -> &EngineLimits {
        &self.limits
    }

    /// The host bytes a streamed engine's store has registered now (zero for an engine that is not streamed): a
    /// diagnostic beside the store's whole bytes, which the host prices.
    #[cfg(test)]
    pub(crate) fn streamed_host_bytes(&self) -> u64 {
        self.kv.host_bytes()
    }

    /// The host bytes a streamed engine's store and a disk tier's staging sets register at most (zero for an engine that is
    /// not streamed).
    pub(crate) fn streamed_host_capacity(&self) -> u64 {
        self.kv.host_capacity()
    }

    /// The host bytes the host would charge for this engine's streamed store, from the engine's shape and pool alone.
    #[cfg(test)]
    pub(crate) fn streamed_host_charge(&self, resident_blocks: u32) -> u64 {
        let attention_layers = self
            .layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Attention { .. }))
            .count();
        streamed_store_bytes(
            attention_layers,
            (self.pool_block_bytes_per_layer(), 0),
            self.limits
                .pool_blocks
                .saturating_sub(resident_blocks as usize) as u64,
        )
    }

    /// The host store of the `layer`-th attention layer: keys and values of its first `slots` slots, gathered (what a
    /// streamed engine holds of the blocks past its resident prefix).
    #[cfg(test)]
    pub(crate) fn streamed_host(&self, layer: usize, slots: usize) -> Option<(Vec<u8>, Vec<u8>)> {
        self.kv.host(layer, slots)
    }

    /// The rows of the streamed steps so far that attended their seat's resident tail in the pool (0 unstreamed).
    #[cfg(test)]
    pub(crate) fn streamed_tail_rows(&self) -> u64 {
        self.kv.tail_rows()
    }

    /// Queues a step: the rows written, the launches (and the pick kernel of the first `picks` rows when `picks` is not
    /// zero, a decode step of a single row a seat) on the engine's stream, without waiting for any of it.
    fn queue_step(&mut self, rows: &[StepRow], per_seat: usize, picks: usize) -> R<()> {
        if rows.is_empty()
            || per_seat == 0
            || !rows.len().is_multiple_of(per_seat)
            || rows.len() > self.limits.max_rows
            || rows.len() / per_seat > self.limits.logit_rows()
        {
            return Err(EngineError(format!(
                "{} rows of {per_seat} per seat do not fit a step of at most {}",
                rows.len(),
                self.limits.max_rows
            )));
        }
        for row in rows {
            if row.slot as usize >= self.limits.seats
                || row.position as usize
                    >= self.limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize
            {
                return Err(EngineError(format!(
                    "row of seat {} at position {} is outside the limits",
                    row.slot, row.position
                )));
            }
        }
        // a prompt tile and its block table are one chunk's, so a chunk is one seat's rows
        for chunk in rows.chunks(per_seat) {
            if chunk
                .windows(2)
                .any(|w| w[1].slot != w[0].slot || w[1].position != w[0].position + 1)
            {
                return Err(EngineError(
                    "a chunk is not one seat's tokens at consecutive positions".into(),
                ));
            }
        }
        let prompt = per_seat > 1 || self.prompt_class;
        if prompt {
            self.admit_group_origin(rows.iter().step_by(per_seat).map(|row| row.position))?;
        }
        self.drop_cut_before(prompt, rows);
        self.last_per_seat = per_seat;
        self.prompt_positions = rows.iter().map(|row| row.position + 1).max().unwrap_or(0);
        self.pass_firsts = rows
            .iter()
            .step_by(per_seat)
            .map(|row| row.position)
            .collect();
        self.forget_interior();
        self.pass_seat = (rows.len() == per_seat && per_seat > 1)
            .then(|| (rows[0].slot as usize, rows[0].position));
        // a streamed step's plan comes first: its rows' pool tables name no block past the layers' resident ones
        // a pass of one row a seat takes no prompt tiles (`prompt_tiles` asks more than one)
        if let Err(error) = self.begin_streamed_step(rows, per_seat == 1) {
            self.pass_seat = None;
            return Err(error);
        }
        // after the stream plan: a pass with no streamed row is narrow on a streamed engine too
        self.choose_table_stride(prompt || self.prompt_step);
        let written = self.write_rows(rows, per_seat);
        if written.is_err() {
            self.pass_seat = None;
        }
        written?;
        self.launch_chain_ids(rows.len())?;
        if let Some((seat, _)) = self.pass_seat {
            self.pass_page = self.pass_page_of(seat)?;
        }
        let m = rows.len() as u32;
        // (a prompt row of one is not a recorded decode step: its recurrence is the prompt rule, and with the
        // half-probability attention its attention is the prompt one)
        let decode = !prompt && !self.prompt_step && self.rope_mode() != images::RopeMode::Image;
        // a decode step turning its rotary at shifted positions (a seat after an image run) is a graph of its own: the
        // recorded launches read the shifted positions' buffer
        let shifted = decode && self.rope_mode() == images::RopeMode::Text;
        if shifted {
            std::mem::swap(&mut self.graph_set, &mut self.images.shifted_graphs);
        }
        let launched = self.launch_pass(m, per_seat, decode);
        if shifted {
            std::mem::swap(&mut self.graph_set, &mut self.images.shifted_graphs);
        }
        launched?;
        self.pass_seat = None;
        if picks > 0 {
            self.queue_picks(picks)?;
        }
        Ok(())
    }

    /// [`Self::step`] with the pick kernel of the first `picks` rows queued behind the step's launches when `picks`
    /// is not zero, so the one wait covers both: [`Self::queue_step`], the wait for the card and the drafter's follow
    /// of the rows.
    fn step_queued(&mut self, rows: &[StepRow], per_seat: usize, picks: usize) -> R<()> {
        self.queue_step(rows, per_seat, picks)?;
        self.settle()?;
        if self.dflash.is_some() && !self.stops_short() {
            let runs: Vec<dflash::ContextRun> = rows
                .chunks(per_seat)
                .enumerate()
                .map(|(i, chunk)| dflash::ContextRun {
                    slot: chunk[0].slot as usize,
                    first: chunk[0].position as usize,
                    count: chunk.len(),
                    row: i * per_seat,
                })
                .collect();
            self.dflash_follow(&runs);
            self.mark_interior_drafter();
            // what the target chose after each row it has logits for: every row of a decode step, each seat's last
            // row of a prompt pass
            let chosen: Vec<(usize, usize, usize)> = if per_seat == 1 {
                rows.iter()
                    .map(|row| (row.slot as usize, row.position as usize, 1))
                    .collect()
            } else {
                rows.chunks(per_seat)
                    .map(|chunk| {
                        (
                            chunk[0].slot as usize,
                            chunk[chunk.len() - 1].position as usize,
                            1,
                        )
                    })
                    .collect()
            };
            self.dflash_note_selected(&chosen);
        }
        Ok(())
    }

    /// Waits for the card to finish what a step queued, then refuses if a tensor-parallel rank's exchange stopped
    /// during it (a wait past its bound: the step's sums are not the group's).
    ///
    /// # Errors
    /// A driver refusal or the stopped exchange, named.
    pub(crate) fn settle(&self) -> R<()> {
        self.card.synchronize()?;
        self.exchange
            .as_ref()
            .map_or(Ok(()), |exchange| exchange.check())
    }

    /// Waits for every operation queued on this engine's card (bounded: a tensor-parallel rank's waits end by their
    /// budget).
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn drain(&self) -> R<()> {
        Ok(self.card.synchronize()?)
    }

    /// A tensor-parallel rank's exchange epoch and stop record; `None` on one card.
    pub(crate) fn exchange_record(&self) -> Option<R<crate::tp::StopRecord>> {
        self.exchange.as_ref().map(|exchange| exchange.record())
    }

    /// The passes this rank ran in halves ([`halved_pass`]), `None` where its group's rule is off.
    #[cfg(test)]
    pub(crate) fn halved_passes(&self) -> Option<u64> {
        self.halved.as_ref().map(|halved| halved.passes)
    }

    /// Takes the halves away from this rank: its every pass runs wide.
    #[cfg(test)]
    pub(crate) fn take_halves_away(&mut self) {
        self.halved = None;
    }

    /// Queues one step's launches on the engine's stream for `m` rows of `per_seat` a seat, reading the rows'
    /// tokens, positions, lengths, seats and block-table rows from the device buffers [`Self::step`] wrote: nothing
    /// a launch takes depends on more than `m` and `per_seat` (the exchange's epoch lives on the card), so a
    /// recorded graph of them serves every step of that shape.
    #[allow(clippy::too_many_lines)]
    /// **Masks the model's suppressed tokens out of every row the head answers** (ABI 85): `first` is this card's first
    /// column of the vocabulary (zero on one card, the rank's base in a tensor group), its head rows the window.
    ///
    /// # Errors
    /// The mask kernel's load or its list's upload.
    pub(crate) fn set_suppressed(&mut self, ids: &[u32], first: u32) -> R<()> {
        self.suppressed =
            crate::suppressed::SuppressedMask::load(&self.card, ids, (first, self.head_rows))?;
        Ok(())
    }

    fn launches(&mut self, m: u32, per_seat: usize) -> R<()> {
        let Self {
            shape,
            limits,
            kernels,
            layers,
            embedding,
            head,
            head_rows,
            has_q8,
            has_fp8,
            has_kq,
            has_fp4,
            skip_head,
            output_norm,
            cos,
            sin,
            buffers,
            exchange,
            stream,
            verify,
            verify_plan,
            runs,
            runs_plan,
            dflash,
            drafter_pass,
            capture_gather,
            decode_grid,
            launched_grid,
            prompt_flash,
            flash_split,
            prompt_positions,
            table_stride,
            pass_firsts,
            prompt_step,
            prompt_class,
            interior,
            pass_seat,
            pass_page,
            images,
            lane,
            lane_on,
            kv,
            state_format,
            overlap_probe,
            halved,
            suppressed,
            cut,
            ..
        } = self;
        let span = cut
            .segment
            .as_ref()
            .map_or(0..layers.len(), |segment| segment.layers.clone());
        let rope_mode = images.mode();
        let (buffers, stream) = (&*buffers, &*stream);
        // the stream the closures below queue on: the step's, or for a moment the lane's
        let cur = std::cell::Cell::new(stream);
        let lane = lane.as_ref().filter(|_| {
            *lane_on
                && *has_kq
                && !*has_fp4
                && exchange.is_none()
                && !*drafter_pass
                && verify_plan.is_none()
                && runs_plan.is_none()
                && per_seat == 1
        });
        // the recurrent layers before the first one of this pass
        let is_delta = |layer: &&Layer| matches!(layer.mixer, Mixer::Delta { .. });
        let mut delta_index = layers[..span.start].iter().filter(is_delta).count();
        let EngineShape {
            hidden,
            q_heads,
            kv_heads,
            head_dim,
            rotary_dim,
            eps,
            width,
            key_heads,
            value_heads,
            taps,
            vocabulary,
            ..
        } = *shape;
        // the row stride of the table this step uploaded (`Engine::table_stride`), every table reader's argument
        let max_blocks = *table_stride as u32;
        let block_positions = CUDA_POOL_BLOCK_POSITIONS;
        let cache_block_bytes = kv_e4m3::block_bytes(kv_heads, block_positions, head_dim) as u32;
        let channels = channels(shape);
        let Buffers {
            x,
            h,
            h_last,
            proj,
            tmp,
            qd,
            qs,
            q8c,
            q8s,
            f8c,
            f8c_maps,
            f8s,
            kqx,
            kqd,
            kqa,
            mixed,
            z,
            alpha,
            beta,
            conv_out,
            attended,
            gate_b,
            up_b,
            act_b,
            qfull,
            qrow,
            qgate,
            kproj,
            vproj,
            attn_out,
            flash_work,
            attn_gated,
            logits,
            picked: _,
            ids: ids_d,
            chain_src: _,
            pos: pos_d,
            lens: len_d,
            slots: slots_d,
            table: table_d,
            head_x,
            bf16_parts,
            parts_out,
            delta_records,
        } = buffers;
        let (cos_d, sin_d) = (&*cos, &*sin);
        // the buffer the rotary kernels read their positions from: the sequence positions, or the shifted ones handed over
        let rope_d: &DeviceBuffer = match (rope_mode, images.buffers.as_ref()) {
            (images::RopeMode::Plain, _) | (_, None) => &pos_d,
            (_, Some(held)) => &held.rope,
        };
        let seat_count = m / per_seat as u32;
        let tokens_per = per_seat as u32;
        let l1 = |n: u32| [n.div_ceil(256), 1, 1];
        let layer_list = &*layers;
        let embedding = &*embedding;
        let head = &*head;
        let output_norm = &*output_norm;
        let kernels = &*kernels;
        let rms = |input: &DeviceBuffer,
                   gain: &DeviceBuffer,
                   out: &DeviceBuffer,
                   w: u32,
                   n: u32|
         -> R<()> {
            kernels.rms.launch(
                [n, 1, 1],
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(input),
                    Arg::Ptr(gain),
                    Arg::Ptr(out),
                    Arg::U32(w),
                    f(eps),
                ],
                Some(cur.get()),
            )?;
            Ok(())
        };
        let add_rms = |input: &DeviceBuffer,
                       add: &DeviceBuffer,
                       gain: &DeviceBuffer,
                       out: &DeviceBuffer,
                       w: u32,
                       n: u32|
         -> R<()> {
            kernels.add_rms.launch(
                [n, 1, 1],
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(input),
                    Arg::Ptr(add),
                    Arg::Ptr(gain),
                    Arg::Ptr(out),
                    Arg::U32(w),
                    f(eps),
                ],
                Some(cur.get()),
            )?;
            Ok(())
        };
        // where a decoding quantiser stores the products' operands (sm_86 with MXFP4 activations)
        let decoded_into = || -> Option<(&DeviceBuffer, &DeviceBuffer)> {
            match &kernels.gemm {
                Gemm::Bf16Mma { xb, xsf, .. } if kernels.decoded.is_some() => Some((xb, xsf)),
                _ => None,
            }
        };
        // the BF16 `mma` operands of the quantised activations (sm_86) of `rows` rows from row `first` of the codes, once
        // for every product that reads them
        let decode_operands = |k: u32, first: u32, rows: u32| -> R<()> {
            if let Gemm::Bf16Mma {
                decode, xb, xsf, ..
            } = &kernels.gemm
            {
                let d = mxfp4_gemm_s8::decode_launch_config_pieces(k, rows, 1)
                    .map_err(|e| format!("{e:?}"))?;
                let (row_codes, row_scales) = ((k / 2) as usize, (k / 32) as usize);
                let (first, count) = (first as usize, rows as usize);
                decode.launch(
                    d.grid,
                    d.block,
                    0,
                    &[
                        Arg::View(&qd.view(first * row_codes, count * row_codes)?),
                        Arg::View(&qs.view(first * row_scales, count * row_scales)?),
                        Arg::Ptr(xb),
                        Arg::Ptr(xsf),
                        Arg::U32(k),
                        Arg::U32(rows),
                    ],
                    Some(cur.get()),
                )?;
            }
            Ok(())
        };
        // the Q8_0 activations of the Q8 products, and the K-quant activations of the K-quant products
        let quantise_q8 = |input: &DeviceBuffer, k: u32| -> R<()> {
            let q = q8_gemm::quantize_launch_config(k, m).ok_or("q8 quantise launch")?;
            kernels.q8_quant.launch(
                q.grid,
                q.block,
                0,
                &[
                    Arg::Ptr(input),
                    Arg::Ptr(&q8c),
                    Arg::Ptr(&q8s),
                    Arg::U32(k),
                    Arg::U32(m),
                ],
                Some(cur.get()),
            )?;
            Ok(())
        };
        let quantise_kq = |input: &DeviceBuffer, k: u32| -> R<()> {
            let q = kquant_gemm::quantize_launch_config(k, m).map_err(|e| format!("{e:?}"))?;
            kernels.kq_quant.launch(
                q.grid,
                q.block,
                0,
                &[
                    Arg::Ptr(input),
                    Arg::Ptr(&kqx),
                    Arg::Ptr(&kqd),
                    Arg::Ptr(&kqa),
                    Arg::U32(k),
                    Arg::U32(m),
                ],
                Some(cur.get()),
            )?;
            Ok(())
        };
        let quantise_fp8 = |input: &DeviceBuffer, k: u32| -> R<()> {
            let (quant, _) = kernels.fp8.as_ref().ok_or("no FP8 matrix unit")?;
            let q = q8_gemm::fp8_quantize_launch_config(k, m).ok_or("fp8 quantise launch")?;
            quant.launch(
                q.grid,
                q.block,
                0,
                &[
                    Arg::Ptr(input),
                    Arg::Ptr(&f8c),
                    Arg::Ptr(&f8s),
                    Arg::U32(k),
                    Arg::U32(m),
                ],
                Some(cur.get()),
            )?;
            Ok(())
        };
        let is_kq =
            |kind: WeightKind| matches!(kind, WeightKind::Q4K | WeightKind::Q5K | WeightKind::Q6K);
        // the quantisers the products of `kinds` read their activations from
        let quantise = |input: &DeviceBuffer, k: u32, kinds: &[WeightKind]| -> R<()> {
            if *has_q8 && kinds.contains(&WeightKind::Q8) {
                quantise_q8(input, k)?;
            }
            if *has_fp8 && kinds.contains(&WeightKind::Fp8) {
                quantise_fp8(input, k)?;
            }
            if kinds.contains(&WeightKind::Bf16) {
                let pairs = m * k / 2;
                if u64::from(m) * u64::from(k) * 2 > head_x.len() as u64 {
                    return Err("a BF16 product's input is wider than the rounding buffer".into());
                }
                let r = bf16_gemm::round_rows_launch_config(pairs).ok_or("round launch")?;
                kernels.round_bf16.launch(
                    r.grid,
                    r.block,
                    0,
                    &[Arg::Ptr(input), Arg::Ptr(head_x), Arg::U32(pairs)],
                    Some(cur.get()),
                )?;
            }
            if *has_kq && k.is_multiple_of(256) && kinds.iter().any(|&kind| is_kq(kind)) {
                quantise_kq(input, k)?;
            }
            if *has_fp4
                && kinds
                    .iter()
                    .any(|kind| matches!(kind, WeightKind::Mxfp4 | WeightKind::Nvfp4))
            {
                let q = mxfp4_quantize::launch_config(k, m).map_err(|e| format!("{e:?}"))?;
                if let Some(((xb, xsf), decoded)) = decoded_into().zip(kernels.decoded.as_ref()) {
                    decoded.quant.launch(
                        q.grid,
                        q.block,
                        0,
                        &[
                            Arg::Ptr(input),
                            Arg::Ptr(&qd),
                            Arg::Ptr(&qs),
                            Arg::Ptr(xb),
                            Arg::Ptr(xsf),
                            Arg::U32(k),
                            Arg::U32(m),
                        ],
                        Some(cur.get()),
                    )?;
                    return Ok(());
                }
                kernels.quant.launch(
                    q.grid,
                    q.block,
                    0,
                    &[
                        Arg::Ptr(input),
                        Arg::Ptr(&qd),
                        Arg::Ptr(&qs),
                        Arg::U32(k),
                        Arg::U32(m),
                    ],
                    Some(cur.get()),
                )?;
                decode_operands(k, 0, m)?;
            }
            Ok(())
        };
        // the norm (after the residual add, when there is one) and the MXFP4 quantiser in one pass over the row
        let rms_quantise = |input: &DeviceBuffer,
                            add: Option<&DeviceBuffer>,
                            gain: &DeviceBuffer,
                            w: u32,
                            n: u32|
         -> R<()> {
            let (_, plain, with_add) = kernels
                .rms_mx
                .as_ref()
                .ok_or("the fused norm is not loaded")?;
            match add {
                Some(add) => with_add.launch(
                    [n, 1, 1],
                    [256, 1, 1],
                    0,
                    &[
                        Arg::Ptr(input),
                        Arg::Ptr(add),
                        Arg::Ptr(gain),
                        Arg::Ptr(&qd),
                        Arg::Ptr(&qs),
                        Arg::U32(w),
                        f(eps),
                    ],
                    Some(cur.get()),
                )?,
                None => plain.launch(
                    [n, 1, 1],
                    [256, 1, 1],
                    0,
                    &[
                        Arg::Ptr(input),
                        Arg::Ptr(gain),
                        Arg::Ptr(&qd),
                        Arg::Ptr(&qs),
                        Arg::U32(w),
                        f(eps),
                    ],
                    Some(cur.get()),
                )?,
            }
            decode_operands(w, 0, m)
        };
        // the down product's activation codes and scales as the fused feed-forward product writes them, in `act_b`
        // (whose f32 values that path never forms)
        let silu_bytes = (m * shape.feed_forward / 2) as usize;
        let silu_codes = act_b.view(0, silu_bytes)?;
        // (a byte a 32-element block for MXFP4, a byte a 16-element block for NVFP4: the view holds either)
        let silu_scales = act_b.view(silu_bytes, silu_bytes / 8)?;
        // `from_silu`: a block-scaled product reads those codes instead of `qd`/`qs`
        let product_from = |w: &Mxfp4, out: &DeviceBuffer, from_silu: bool, rows: u32| -> R<()> {
            let m = rows;
            if matches!(w.kind, WeightKind::Q4K | WeightKind::Q5K | WeightKind::Q6K) {
                if kquant_chained(target_of(&self.card)?, w.kind, w.k, w.n, m) {
                    // too few tiles to fill the card: the warps of a block share a tile's stages, chained in stage order
                    let kernel = &kernels.kq_chain[match w.kind {
                        WeightKind::Q4K => 0,
                        WeightKind::Q5K => 1,
                        _ => 2,
                    }];
                    let g = kquant_gemm::chain_launch_config(w.k, w.n, m, KQ_CHAIN_WARPS)
                        .map_err(|e| format!("{e:?}"))?;
                    kernel.launch(
                        g.grid,
                        g.block,
                        0,
                        &[
                            Arg::Ptr(&w.data),
                            Arg::Ptr(&kqx),
                            Arg::Ptr(&kqd),
                            Arg::Ptr(&kqa),
                            Arg::Ptr(out),
                            Arg::U32(w.k),
                            Arg::U32(w.n),
                            Arg::U32(m),
                        ],
                        Some(cur.get()),
                    )?;
                    return Ok(());
                }
                let q4 = w.kind == WeightKind::Q4K;
                let prompt = kernels.kq_prompt.as_ref().filter(|tile| {
                    w.kind != WeightKind::Q5K && kquant_prompt_tile(w.n, m, tile.multiprocessors)
                });
                let (kernel, (row_tiles, groups), shared) = if let Some(tile) = prompt {
                    if q4 {
                        (&tile.q4k, KQ_PROMPT_TILING, 0)
                    } else {
                        (&tile.q6k, KQ_PROMPT_TILING, tile.q6k_shared)
                    }
                } else {
                    let tiling = kquant_gemm::product_tiling(target_of(&self.card)?, m);
                    let list = match w.kind {
                        WeightKind::Q4K => &kernels.kq_q4k,
                        WeightKind::Q5K => &kernels.kq_q5k,
                        _ => &kernels.kq_q6k,
                    };
                    let kernel = &list
                        .iter()
                        .find(|(loaded, _)| *loaded == tiling)
                        .ok_or("a K-quant tiling that was not loaded")?
                        .1;
                    (kernel, tiling, 0)
                };
                let g = kquant_gemm::product_launch_config(w.k, w.n, m, row_tiles, groups)
                    .map_err(|e| format!("{e:?}"))?;
                kernel.launch(
                    g.grid,
                    g.block,
                    shared,
                    &[
                        Arg::Ptr(&w.data),
                        Arg::Ptr(&kqx),
                        Arg::Ptr(&kqd),
                        Arg::Ptr(&kqa),
                        Arg::Ptr(out),
                        Arg::U32(w.k),
                        Arg::U32(w.n),
                        Arg::U32(m),
                    ],
                    Some(cur.get()),
                )?;
                return Ok(());
            }
            if w.kind == WeightKind::Bf16 {
                let g =
                    bf16_gemm::launch_config_split(w.k, w.n, m).map_err(|e| format!("{e:?}"))?;
                let count = m * w.n;
                if u64::from(count) * u64::from(bf16_gemm::SPLITS) * 4 > bf16_parts.len() as u64 {
                    return Err("a BF16 product is wider than its partial sums".into());
                }
                kernels.bf16_split.launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(&w.data),
                        Arg::Ptr(head_x),
                        Arg::Ptr(bf16_parts),
                        Arg::U32(w.k),
                        Arg::U32(w.n),
                        Arg::U32(m),
                    ],
                    Some(cur.get()),
                )?;
                kernels.bf16_sum.launch(
                    [count.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    &[Arg::Ptr(bf16_parts), Arg::Ptr(out), Arg::U32(count)],
                    Some(cur.get()),
                )?;
                return Ok(());
            }
            if w.kind == WeightKind::Fp8 {
                // the tensor-map tile where the pass takes a 128-token tile and its `k` has a map
                let mapped = kernels
                    .fp8_wide_map
                    .as_ref()
                    .filter(|_| fp8_wide_for(w.k, w.n, m).is_some())
                    .and_then(|kernel| {
                        f8c_maps
                            .iter()
                            .find(|(k, _)| *k == w.k)
                            .map(|(_, map)| (kernel, map))
                    });
                if let Some((kernel, map)) = mapped {
                    let g = q8_gemm::fp8_wide_tma_launch_config(w.k, w.n, m, FP8_MAP_STAGES)
                        .ok_or("fp8 gemm launch")?;
                    kernel.launch(
                        g.grid,
                        g.block,
                        g.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&w.data),
                            Arg::Ptr(&w.scale),
                            Arg::Ptr(map),
                            Arg::Ptr(&f8s),
                            Arg::Ptr(out),
                            Arg::U32(w.k),
                            Arg::U32(w.n),
                            Arg::U32(m),
                        ],
                        Some(cur.get()),
                    )?;
                    return Ok(());
                }
                let (_, plain) = kernels.fp8.as_ref().ok_or("no FP8 matrix unit")?;
                let (gemm, g) = match (kernels.fp8_wide.as_ref(), fp8_wide_for(w.k, w.n, m)) {
                    (Some(wide), Some(i)) => (
                        &wide[i],
                        q8_gemm::fp8_wide_launch_config(w.k, w.n, m, FP8_WIDE_STAGES[i])
                            .ok_or("fp8 gemm launch")?,
                    ),
                    _ => (
                        plain,
                        q8_gemm::fp8_tiled_stages_launch_config(
                            w.k,
                            w.n,
                            m,
                            q8_gemm::FP8_TILED_STAGES,
                        )
                        .ok_or("fp8 gemm launch")?,
                    ),
                };
                gemm.launch(
                    g.grid,
                    g.block,
                    g.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&w.data),
                        Arg::Ptr(&w.scale),
                        Arg::Ptr(&f8c),
                        Arg::Ptr(&f8s),
                        Arg::Ptr(out),
                        Arg::U32(w.k),
                        Arg::U32(w.n),
                        Arg::U32(m),
                    ],
                    Some(cur.get()),
                )?;
                return Ok(());
            }
            if let Some(g) = (w.kind == WeightKind::Q8 && m > 8)
                .then(|| q8_gemm::tiled_stages_launch_config(w.k, w.n, m, kernels.q8_tiled_stages))
                .flatten()
            {
                {
                    kernels.q8_tiled.launch(
                        g.grid,
                        g.block,
                        g.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&w.data),
                            Arg::Ptr(&w.scale),
                            Arg::Ptr(&q8c),
                            Arg::Ptr(&q8s),
                            Arg::Ptr(out),
                            Arg::U32(w.k),
                            Arg::U32(w.n),
                            Arg::U32(m),
                        ],
                        Some(cur.get()),
                    )?;
                    return Ok(());
                }
            }
            if w.kind == WeightKind::Q8 {
                let groups = q8_gemm::token_groups(m);
                let variant = match groups {
                    1 => 0,
                    2 => 1,
                    3 | 4 => 2,
                    _ => 3,
                };
                let used = [1, 2, 4, 8][variant];
                let g = q8_gemm::gemm_launch_config(w.k, w.n, m, used).ok_or("q8 gemm launch")?;
                kernels.q8_gemm[variant].launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(&w.data),
                        Arg::Ptr(&w.scale),
                        Arg::Ptr(&q8c),
                        Arg::Ptr(&q8s),
                        Arg::Ptr(out),
                        Arg::U32(w.k),
                        Arg::U32(w.n),
                        Arg::U32(m),
                    ],
                    Some(cur.get()),
                )?;
                return Ok(());
            }
            match &kernels.gemm {
                Gemm::BlockScaled {
                    decode,
                    tiled,
                    tiled_deep,
                    tiled_wide,
                    tiled_k256,
                    pipelined,
                    pipelined_silu: _,
                    nvfp4_pipelined,
                    nvfp4_pipelined_silu: _,
                } => {
                    let nvfp4_choice = nvfp4_pipelined
                        .as_ref()
                        .filter(|_| w.kind == WeightKind::Nvfp4 && nvfp4_pipelined_for(w.k, m));
                    let (gemm, g) = if let Some(function) = nvfp4_choice {
                        (
                            function,
                            mxfp4_gemm::launch_config_nvfp4_pipelined(
                                w.k,
                                w.n,
                                m,
                                NVFP4_PIPELINED.0,
                                NVFP4_PIPELINED.1,
                            )
                            .map_err(|e| format!("{e:?}"))?,
                        )
                    } else {
                        let kernel = block_scaled_kernel(
                            w.k,
                            m,
                            pipelined.is_some() && tiled_k256.is_some(),
                        );
                        let function = match kernel {
                            BlockScaledKernel::Pipelined(i) => {
                                &pipelined.as_ref().ok_or("a pipelined product not loaded")?[i]
                            }
                            BlockScaledKernel::Wide => tiled_wide,
                            BlockScaledKernel::K256 => tiled_k256
                                .as_ref()
                                .ok_or("a 256-element stage not loaded")?,
                            BlockScaledKernel::Deep => tiled_deep,
                            BlockScaledKernel::Tiled => tiled,
                            BlockScaledKernel::Decode(deep) => &decode[deep],
                        };
                        (
                            function,
                            block_scaled_launch(
                                kernel,
                                [w.k, w.n, m],
                                w.kind == WeightKind::Nvfp4,
                            )?,
                        )
                    };
                    let tensor_scale = f(w.scale2);
                    let (codes, scales) = if from_silu {
                        (Arg::View(&silu_codes), Arg::View(&silu_scales))
                    } else {
                        (Arg::Ptr(&qd), Arg::Ptr(&qs))
                    };
                    let mut arguments = vec![
                        Arg::Ptr(&w.data),
                        Arg::Ptr(&w.scale),
                        codes,
                        scales,
                        Arg::Ptr(out),
                        Arg::U32(w.k),
                        Arg::U32(w.n),
                        Arg::U32(m),
                    ];
                    if w.kind == WeightKind::Nvfp4 {
                        arguments.push(tensor_scale);
                    }
                    gemm.launch(
                        g.grid,
                        g.block,
                        g.dynamic_shared_bytes,
                        &arguments,
                        Some(cur.get()),
                    )?;
                }
                Gemm::Bf16Mma {
                    whole,
                    split,
                    multiprocessors,
                    xb,
                    xsf,
                    trees,
                    ..
                } => {
                    let products = if w.pieces == mxfp4_gemm_s8::CANONICAL_PIECES {
                        whole
                    } else {
                        split
                            .as_ref()
                            .ok_or("a split product on an engine without a split")?
                    };
                    let choice =
                        s8_product_cut(w.n, m, *multiprocessors, w.pieces, parts_width(shape));
                    // a product cut into parts writes them to `parts_out`, which its tree then sums into `out`
                    let (gemm, g, dst, tree) = match choice {
                        S8Product::Parts(cut) => {
                            let which = usize::from(cut == 8);
                            let parts = products.parts.as_ref().ok_or("a cut product of a rank")?;
                            (
                                &parts[which],
                                mxfp4_gemm_s8::tiled_parts_launch_config(
                                    w.k, w.n, m, 4, w.pieces, cut,
                                ),
                                parts_out,
                                Some(&trees[which]),
                            )
                        }
                        S8Product::PromptParts => {
                            let kernel = products
                                .prompt_parts
                                .as_ref()
                                .ok_or("a cut prompt product of a rank")?;
                            (
                                kernel,
                                mxfp4_gemm_s8::tiled_parts_launch_config(
                                    w.k,
                                    w.n,
                                    m,
                                    mxfp4_gemm_s8::TILED_S8_ROW_TILES,
                                    w.pieces,
                                    2,
                                ),
                                parts_out,
                                Some(&trees[2]),
                            )
                        }
                        S8Product::Tiled(rt) => {
                            let wide = rt == mxfp4_gemm_s8::TILED_S8_ROW_TILES
                                && m >= mxfp4_gemm_s8::TILED_S8_WIDE_FROM
                                && (*multiprocessors
                                    <= mxfp4_gemm_s8::TILED_S8_WIDE_MAX_MULTIPROCESSORS
                                    || m >= mxfp4_gemm_s8::TILED_S8_WIDE_FROM_MANY_MULTIPROCESSORS);
                            let (kernel, tokens) = if wide {
                                (&products.tiled_wide, mxfp4_gemm_s8::TILED_S8_WIDE_TOKENS)
                            } else if rt == 4 {
                                (&products.tiled_r4, mxfp4_gemm_s8::TILED_S8_TOKENS)
                            } else {
                                (&products.tiled_r8, mxfp4_gemm_s8::TILED_S8_TOKENS)
                            };
                            (
                                kernel,
                                mxfp4_gemm_s8::tiled_launch_config(
                                    w.k, w.n, m, rt, w.pieces, tokens,
                                ),
                                out,
                                None,
                            )
                        }
                        S8Product::Narrow(groups) => (
                            &products.narrow[groups - 1],
                            mxfp4_gemm_s8::launch_config_pieces(w.k, w.n, m, w.pieces),
                            out,
                            None,
                        ),
                    };
                    let g = g.map_err(|e| format!("{e:?}"))?;
                    gemm.launch(
                        g.grid,
                        g.block,
                        0,
                        &[
                            Arg::Ptr(&w.data),
                            Arg::Ptr(&w.scale),
                            Arg::Ptr(xb),
                            Arg::Ptr(xsf),
                            Arg::Ptr(dst),
                            Arg::U32(w.k),
                            Arg::U32(w.n),
                            Arg::U32(m),
                        ],
                        Some(cur.get()),
                    )?;
                    if let Some(tree) = tree {
                        let t = mxfp4_gemm_s8::tree_parts_launch_config(m * w.n)
                            .ok_or("tree launch")?;
                        tree.launch(
                            t.grid,
                            t.block,
                            0,
                            &[Arg::Ptr(parts_out), Arg::Ptr(out), Arg::U32(m * w.n)],
                            Some(cur.get()),
                        )?;
                    }
                }
            }
            Ok(())
        };
        let product_only =
            |w: &Mxfp4, out: &DeviceBuffer| -> R<()> { product_from(w, out, false, m) };
        // Products of one input: where every one is the narrow one-group product of a whole contraction (a decode step
        // of up to eight rows on sm_86) they run as one launch of their row tiles, each output the bits of its product
        // alone; otherwise one after another.
        let products_together = |list: &[(&Mxfp4, &DeviceBuffer)]| -> R<()> {
            if let Gemm::Bf16Mma {
                whole,
                multiprocessors,
                xb,
                xsf,
                ..
            } = &kernels.gemm
                && let Some(grouped) = whole.grouped.as_ref()
                && (2..=4).contains(&list.len())
                && list.iter().all(|(w, _)| {
                    w.kind == WeightKind::Mxfp4
                        && w.pieces == mxfp4_gemm_s8::CANONICAL_PIECES
                        && w.k == list[0].0.k
                        && s8_product_cut(w.n, m, *multiprocessors, w.pieces, parts_width(shape))
                            == S8Product::Narrow(1)
                })
            {
                let rows: Vec<u32> = list.iter().map(|(w, _)| w.n).collect();
                let g = mxfp4_gemm_s8::grouped_launch_config(list[0].0.k, &rows, m)
                    .map_err(|e| format!("{e:?}"))?;
                let mut arguments = Vec::with_capacity(3 * list.len() + 4 + list.len());
                for (w, out) in list {
                    arguments.extend([Arg::Ptr(&w.data), Arg::Ptr(&w.scale), Arg::Ptr(out)]);
                }
                arguments.extend([
                    Arg::Ptr(xb),
                    Arg::Ptr(xsf),
                    Arg::U32(list[0].0.k),
                    Arg::U32(m),
                ]);
                arguments.extend(rows.iter().map(|&n| Arg::U32(n)));
                grouped[list.len() - 2].launch(g.grid, g.block, 0, &arguments, Some(cur.get()))?;
                return Ok(());
            }
            for (w, out) in list {
                product_only(w, out)?;
            }
            Ok(())
        };
        let linear = |input: &DeviceBuffer, w: &Mxfp4, out: &DeviceBuffer| -> R<()> {
            quantise(input, w.k, &[w.kind])?;
            product_only(w, out)
        };
        // Runs `first` on the step's stream and `second` beside it on the lane's, the step's stream waiting for both;
        // without a lane, one after the other.
        let beside = |first: &dyn Fn() -> R<()>, second: &dyn Fn() -> R<()>| -> R<()> {
            let Some(lane) = lane else {
                first()?;
                return second();
            };
            lane.fork(stream)?;
            cur.set(lane.stream());
            let side = second();
            cur.set(stream);
            let main = first();
            lane.join(stream)?;
            side?;
            main
        };
        // The quantisers and products of one normed input of width `k`. Where every product is a Q8 or a K-quant one
        // and a lane is free, the two kinds of product (or, of one kind, the first and the rest) run side by side.
        let products_normed = |list: &[(&Mxfp4, &DeviceBuffer)],
                               input: &DeviceBuffer,
                               k: u32,
                               quantised: bool|
         -> R<()> {
            let kinds: Vec<WeightKind> = list.iter().map(|(w, _)| w.kind).collect();
            let plain = kinds
                .iter()
                .all(|&kind| kind == WeightKind::Q8 || is_kq(kind));
            if lane.is_none() || !plain || list.len() < 2 {
                if !quantised {
                    quantise(input, k, &kinds)?;
                }
                return products_together(list);
            }
            let (q8, kq): (Vec<_>, Vec<_>) = list
                .iter()
                .copied()
                .partition(|(w, _)| w.kind == WeightKind::Q8);
            let run = |group: &[(&Mxfp4, &DeviceBuffer)], quantiser: bool| -> R<()> {
                if quantiser {
                    if group[0].0.kind == WeightKind::Q8 {
                        if *has_q8 {
                            quantise_q8(input, k)?;
                        }
                    } else if *has_kq && k.is_multiple_of(256) {
                        quantise_kq(input, k)?;
                    }
                }
                for (w, out) in group {
                    product_only(w, out)?;
                }
                Ok(())
            };
            if !q8.is_empty() && !kq.is_empty() {
                beside(&|| run(&q8, !quantised), &|| run(&kq, !quantised))
            } else {
                let (head, rest) = list.split_at(1);
                if !quantised {
                    quantise(input, k, &kinds)?;
                }
                beside(&|| run(head, false), &|| run(rest, false))
            }
        };
        let add = |a: &DeviceBuffer, b: &DeviceBuffer, n: u32| -> R<()> {
            kernels.add.launch(
                l1(n),
                [256, 1, 1],
                0,
                &[Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(a), Arg::U32(n)],
                Some(cur.get()),
            )?;
            Ok(())
        };
        // the rows a segment keeps for the next one of its call
        let kept = |keep: bool| -> R<()> {
            let bytes = (m * hidden) as usize * 4;
            let kept = cut.kept.as_ref().ok_or("a segment without its kept rows")?;
            let (from, to) = if keep { (x, kept) } else { (kept, x) };
            let to = to.view(0, bytes).map_err(fail)?;
            let from = from.view(0, bytes).map_err(fail)?;
            from.copy_to_async(&to, stream).map_err(fail)
        };
        if span.start > 0 {
            kept(false)?;
        } else {
            let g = embedding_gather::launch_config(m, hidden).ok_or("gather launch")?;
            match embedding {
                Table::Bf16(table) => kernels.gather.launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(table),
                        Arg::Ptr(&ids_d),
                        Arg::Ptr(&x),
                        Arg::U32(hidden),
                        Arg::U32(vocabulary),
                    ],
                    Some(stream),
                )?,
                Table::Q4K(table) => {
                    let g = kquant_gemm::gather_launch_config(m, hidden)
                        .map_err(|e| format!("{e:?}"))?;
                    kernels.gather_q4k.launch(
                        g.grid,
                        g.block,
                        0,
                        &[
                            Arg::Ptr(table),
                            Arg::Ptr(&ids_d),
                            Arg::Ptr(&x),
                            Arg::U32(hidden),
                            Arg::U32(vocabulary),
                        ],
                        Some(stream),
                    )?
                }
                Table::Q6K(_) => return Err(EngineError("a Q6_K embedding is not read".into())),
                Table::Fp8 { .. } => {
                    return Err(EngineError("an FP8 embedding is not read".into()));
                }
                Table::Q5K(table) | Table::Q6KRows(table) => {
                    let g = kquant_gemm::gather_launch_config(m, hidden)
                        .map_err(|e| format!("{e:?}"))?;
                    let kernel = if matches!(embedding, Table::Q5K(_)) {
                        &kernels.gather_q5k
                    } else {
                        &kernels.gather_q6k
                    };
                    kernel.launch(
                        g.grid,
                        g.block,
                        0,
                        &[
                            Arg::Ptr(table),
                            Arg::Ptr(&ids_d),
                            Arg::Ptr(&x),
                            Arg::U32(hidden),
                            Arg::U32(vocabulary),
                        ],
                        Some(stream),
                    )?
                }
                Table::Q8 { codes, scales } => kernels.gather_q8.launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(codes),
                        Arg::Ptr(scales),
                        Arg::Ptr(&ids_d),
                        Arg::Ptr(&x),
                        Arg::U32(hidden),
                        Arg::U32(vocabulary),
                    ],
                    Some(stream),
                )?,
            }
        }
        if rope_mode == images::RopeMode::Image
            && let (Some(held), Some(substitute)) = (images.buffers.as_ref(), images.substitute())
        {
            let g = imrope::substitute_launch_config(m, hidden).ok_or("substitute launch")?;
            substitute.launch(
                g.grid,
                g.block,
                0,
                &[
                    Arg::Ptr(&x),
                    Arg::Ptr(&held.rows),
                    Arg::Ptr(&held.map),
                    Arg::U32(hidden),
                ],
                Some(stream),
            )?;
        }
        // A model whose every product reads the MXFP4 codes of one quantiser takes the norm, the residual
        // add and the quantiser as one kernel (the bits of the three one after another; on sm_86 the codes are then
        // decoded once for the products, as after the quantiser); the last add of a layer waits for the next layer's
        // norm.
        let fuse_post_norm = kernels.rms_mx.is_some() && !*drafter_pass && exchange.is_none();
        // the layer's first norm feeds every product of the mixer: fused only when all of them read these codes
        let fuse_norm = fuse_post_norm && !*has_q8 && !*has_fp8 && !*has_kq;
        let fused_kind = kernels.rms_mx.as_ref().map(|(kind, ..)| *kind);
        // A K-quant model whose norm feeds only Q8_0 and K-quant products takes the residual add, the norm and the
        // quantisers as one kernel (the bits of those one after another); the last add of a layer waits for the next
        // layer's norm.
        let kq_norm =
            (fuse_post_norm && *has_kq && !*has_fp8 && !*has_fp4 && hidden.is_multiple_of(256))
                .then_some(&kernels.rms_kq);
        let mixer_kinds_of = |mixer: &Mixer| -> Vec<WeightKind> {
            match mixer {
                Mixer::Delta {
                    qkv,
                    gate,
                    alpha,
                    beta,
                    ..
                } => vec![qkv.kind, gate.kind, alpha.kind, beta.kind],
                Mixer::Attention { q, k, v, .. } => vec![q.kind, k.kind, v.kind],
            }
        };
        let q8_norm_for = |kinds: &[WeightKind]| {
            fuse_post_norm
                && *has_q8
                && !*has_fp8
                && !*has_kq
                && hidden.is_multiple_of(32)
                && kinds.iter().all(|&kind| kind == WeightKind::Q8)
        };
        let fused_norm = |kq: &[Function; 4],
                          add: Option<&DeviceBuffer>,
                          gain: &DeviceBuffer,
                          with_q8: bool|
         -> R<()> {
            let mut arguments = vec![Arg::Ptr(&x)];
            if let Some(add) = add {
                arguments.push(Arg::Ptr(add));
            }
            arguments.extend([
                Arg::Ptr(gain),
                Arg::Ptr(&kqx),
                Arg::Ptr(&kqd),
                Arg::Ptr(&kqa),
            ]);
            if with_q8 {
                arguments.extend([Arg::Ptr(&q8c), Arg::Ptr(&q8s)]);
            }
            arguments.extend([Arg::U32(hidden), f(eps)]);
            kq[usize::from(add.is_some()) + 2 * usize::from(with_q8)].launch(
                [m, 1, 1],
                [256, 1, 1],
                0,
                &arguments,
                Some(cur.get()),
            )?;
            Ok(())
        };
        // A mixer or a feed-forward whose products all read E4M3 codes takes the residual add, the norm and the E4M3
        // quantiser as one kernel (the bits of those one after another, the normed row never stored).
        let fp8_norm_ok = kernels.rms_fp8.is_some()
            && !*drafter_pass
            && exchange.is_none()
            && hidden.is_multiple_of(4);
        let fp8_norm_for = |kinds: &[WeightKind]| {
            fp8_norm_ok && !kinds.is_empty() && kinds.iter().all(|&kind| kind == WeightKind::Fp8)
        };
        // A mixer whose products read E4M3 codes and, its BF16 ones, the normed row rounded to BF16 (the NVFP4
        // release's delta layers: `in_proj_a`/`in_proj_b` stay BF16) takes them as one kernel too, the BF16 row
        // written straight into the BF16 products' input: the bits of the add, the norm, the quantiser and the
        // rounding one after another, the normed `f32` row never stored.
        let fp8_bf16_for = |kinds: &[WeightKind]| {
            fp8_norm_ok
                && kernels.rms_fp8_bf16.is_some()
                && kinds.contains(&WeightKind::Fp8)
                && kinds.contains(&WeightKind::Bf16)
                && kinds
                    .iter()
                    .all(|&kind| matches!(kind, WeightKind::Fp8 | WeightKind::Bf16))
        };
        let fp8_norm = |add: Option<&DeviceBuffer>, gain: &DeviceBuffer, bf16: bool| -> R<()> {
            let fused = if bf16 {
                &kernels.rms_fp8_bf16
            } else {
                &kernels.rms_fp8
            }
            .as_ref()
            .ok_or("the fused FP8 norm is not loaded")?;
            let mut arguments = vec![Arg::Ptr(&x)];
            if let Some(add) = add {
                arguments.push(Arg::Ptr(add));
            }
            arguments.extend([Arg::Ptr(gain), Arg::Ptr(&f8c), Arg::Ptr(&f8s)]);
            if bf16 {
                if u64::from(m) * u64::from(hidden) * 2 > head_x.len() as u64 {
                    return Err("a BF16 product's input is wider than the rounding buffer".into());
                }
                arguments.push(Arg::Ptr(head_x));
            }
            arguments.extend([Arg::U32(hidden), f(eps)]);
            fused[usize::from(add.is_some())].launch(
                [m, 1, 1],
                [256, 1, 1],
                0,
                &arguments,
                Some(cur.get()),
            )?;
            Ok(())
        };
        let plain_kinds = |kinds: &[WeightKind]| {
            kinds
                .iter()
                .all(|&kind| kind == WeightKind::Q8 || is_kq(kind))
        };
        // `gate` and `up` with `silu(gate) * up` quantised in their epilogue (a tensor-parallel rank keeps the two
        // products: not measured)
        let fuse_silu = exchange.is_none();
        // the residual add rides in the next norm's kernel (a tensor-parallel rank: its norm is a kernel of its own)
        let fuse_add = exchange.is_some();
        // A rank whose pass runs its reductions by rows: each owns rows `[lo, hi)` of the residual stream, adds the
        // reduced projection into them, takes the norm and the quantiser there, and the group gathers the codes
        // (every consumer of the normed rows in such a model is an MXFP4 product); the last layer gathers the rows.
        let scatter = exchange
            .as_ref()
            .filter(|_| {
                !*has_q8
                    && !*has_fp8
                    && !*has_kq
                    && *has_fp4
                    && matches!(kernels.gemm, Gemm::Bf16Mma { .. })
            })
            .and_then(|group| group.owned_rows(m));
        // the owner's residual add of the reduced `partial` into its rows `[lo, hi)`, then, before `gain`'s product, its
        // norm and quantiser on them and the gather of the codes of the `rows` rows from row `from` (with `decode`, their
        // BF16 operands decoded behind it); without `gain` (after the last layer) the gather of those rows; all on `on`
        let by_rows = |group: &mut Box<dyn Exchange>,
                       (lo, hi): (u32, u32),
                       partial: &DeviceBuffer,
                       gain: Option<&DeviceBuffer>,
                       on: &crate::driver::Stream,
                       (from, rows): (u32, u32),
                       decode: bool|
         -> R<()> {
            let (first, count) = (lo as usize, (hi - lo) as usize);
            let width = hidden as usize;
            let (from, gathered) = (from as usize, rows as usize);
            if count > 0 {
                let own_x = rows_of(x, width, first, count)?;
                let own_sum = rows_of(partial, width, first, count)?;
                if let Some(gain) = gain {
                    let (_, _, with_add) = kernels
                        .rms_mx
                        .as_ref()
                        .ok_or("the fused norm is not loaded")?;
                    let own_codes = qd
                        .view(first * width / 2, count * width / 2)
                        .map_err(fail)?;
                    let own_scales = qs
                        .view(first * width / 32, count * width / 32)
                        .map_err(fail)?;
                    with_add.launch(
                        [hi - lo, 1, 1],
                        [256, 1, 1],
                        0,
                        &[
                            Arg::View(&own_x),
                            Arg::View(&own_sum),
                            Arg::Ptr(gain),
                            Arg::View(&own_codes),
                            Arg::View(&own_scales),
                            Arg::U32(hidden),
                            f(eps),
                        ],
                        Some(on),
                    )?;
                } else {
                    let n = (hi - lo) * hidden;
                    kernels.add.launch(
                        l1(n),
                        [256, 1, 1],
                        0,
                        &[
                            Arg::View(&own_x),
                            Arg::View(&own_sum),
                            Arg::View(&own_x),
                            Arg::U32(n),
                        ],
                        Some(on),
                    )?;
                }
            }
            match gain {
                Some(_) => {
                    let codes = qd.alias(from * width / 2, gathered * width / 2)?;
                    let scales = qs.alias(from * width / 32, gathered * width / 32)?;
                    group.gather(
                        &[(&codes, hidden / 2), (&scales, hidden / 32)],
                        rows,
                        Some(on),
                    )?;
                    if decode {
                        decode_operands(hidden, 0, m)?;
                    }
                    Ok(())
                }
                None => {
                    let own = x.alias(4 * from * width, 4 * gathered * width)?;
                    group.gather(&[(&own, 4 * hidden)], rows, Some(on))
                }
            }
        };
        // A pass in halves ([`halved_pass`]): the two halves' rows `(first, rows)`, the rows this rank owns of a half, and
        // the side stream. A pass of the widest prompt width by rows whose every product is a decoded MXFP4 one, neither a
        // verify pass nor a drafter's, the probe not timing it.
        let take_halves = halved.is_some()
            && scatter.is_some()
            && m == halved_pass::HALVED_PASS_ROWS
            && layer_list.iter().all(|layer| {
                let out = match &layer.mixer {
                    Mixer::Delta { out, .. } | Mixer::Attention { out, .. } => out,
                };
                [out.k, layer.ffn_down.k]
                    .into_iter()
                    .all(|k| halved_pass::half_codes_fit(k, m / 2, (q8c.len(), q8s.len())))
            })
            && verify_plan.is_none()
            && !*drafter_pass
            && overlap_probe.is_none()
            && decoded_into().is_some()
            && kernels.decoded.is_some()
            && matches!(kernels.silu_quant, Some((WeightKind::Mxfp4, _)))
            && layer_list.iter().all(|layer| {
                let out = match &layer.mixer {
                    Mixer::Delta { out, .. } | Mixer::Attention { out, .. } => out,
                };
                mixer_kinds_of(&layer.mixer)
                    .into_iter()
                    .chain([
                        out.kind,
                        layer.ffn_gate.kind,
                        layer.ffn_up.kind,
                        layer.ffn_down.kind,
                    ])
                    .all(|kind| kind == WeightKind::Mxfp4)
            });
        let owned_half = exchange
            .as_ref()
            .filter(|_| take_halves)
            .and_then(|group| group.owned_rows(m / 2));
        if owned_half.is_some()
            && let Some(halved) = halved.as_mut()
        {
            halved.passes += 1;
        }
        let halves = halved
            .as_ref()
            .zip(owned_half)
            .map(|(halved, owned)| ([(0, m / 2), (m / 2, m / 2)], owned, halved));
        // a half's products of `list` over its rows, after the decode of its gathered codes `k` wide (`decode`)
        let half_products = |list: &[(&Mxfp4, &DeviceBuffer)],
                             (first, rows): (u32, u32),
                             decode: Option<u32>|
         -> R<()> {
            if let Some(k) = decode {
                decode_operands(k, first, rows)?;
            }
            for (w, out) in list {
                let row = 4 * w.n as usize;
                let own = out.alias(first as usize * row, rows as usize * row)?;
                product_from(w, &own, false, rows)?;
            }
            Ok(())
        };
        // the areas a half's quantiser writes its (dead) MXFP4 codes and block scales to: `q8c` and `q8s`, sized by the
        // widest contraction; a view past them refuses (`take_halves` takes no pass whose codes do not fit)
        let half_codes =
            |k: u32,
             rows: u32|
             -> R<(crate::driver::DeviceView<'_>, crate::driver::DeviceView<'_>)> {
                let (codes, scales) = halved_pass::half_code_bytes(k, rows);
                Ok((
                    q8c.view(0, codes).map_err(fail)?,
                    q8s.view(0, scales).map_err(fail)?,
                ))
            };
        // a half's MXFP4 quantiser of its rows of `input` (`k` wide), the codes in `half_codes` and the BF16 operands
        // where `quantise` puts them
        let half_quantise = |input: &DeviceBuffer, k: u32, (first, rows): (u32, u32)| -> R<()> {
            let ((xb, xsf), decoded) = decoded_into()
                .zip(kernels.decoded.as_ref())
                .ok_or("a pass in halves without the decoding quantiser")?;
            let q = mxfp4_quantize::launch_config(k, rows).map_err(|e| format!("{e:?}"))?;
            let (codes, scales) = half_codes(k, rows)?;
            decoded.quant.launch(
                q.grid,
                q.block,
                0,
                &[
                    Arg::View(&rows_of(input, k as usize, first as usize, rows as usize)?),
                    Arg::View(&codes),
                    Arg::View(&scales),
                    Arg::Ptr(xb),
                    Arg::Ptr(xsf),
                    Arg::U32(k),
                    Arg::U32(rows),
                ],
                Some(stream),
            )?;
            Ok(())
        };
        // a half's `silu(gate) * up` quantised for the down product (`k` wide), its codes where `half_quantise` puts them
        let half_silu = |k: u32, (first, rows): (u32, u32)| -> R<()> {
            let ((xb, xsf), decoded) = decoded_into()
                .zip(kernels.decoded.as_ref())
                .ok_or("a pass in halves without the decoding quantiser")?;
            let q = mxfp4_quantize::launch_config(k, rows).map_err(|e| format!("{e:?}"))?;
            let (codes, scales) = half_codes(k, rows)?;
            let (first, count) = (first as usize, rows as usize);
            decoded.silu_quant.launch(
                q.grid,
                q.block,
                0,
                &[
                    Arg::View(&rows_of(gate_b, k as usize, first, count)?),
                    Arg::View(&rows_of(up_b, k as usize, first, count)?),
                    Arg::View(&codes),
                    Arg::View(&scales),
                    Arg::Ptr(xb),
                    Arg::Ptr(xsf),
                    Arg::U32(k),
                    Arg::U32(rows),
                ],
                Some(stream),
            )?;
            Ok(())
        };
        // a half's exchange on the side, behind its products: the reduce-scatter of its rows of `partial` and `by_rows`
        // over them (no decode: the pass's stream decodes a half's codes before its products)
        let half_exchange = |group: &mut Box<dyn Exchange>,
                             halved: &halved_pass::HalvedPass,
                             half: usize,
                             (first, rows): (u32, u32),
                             (lo, hi): (u32, u32),
                             partial: &DeviceBuffer,
                             gain: Option<&DeviceBuffer>|
         -> R<()> {
            halved.hand_to_side(stream, half)?;
            let side = halved.side();
            let row = 4 * hidden as usize;
            let own = partial.alias(first as usize * row, rows as usize * row)?;
            group.reduce_scatter(&own, rows, hidden, Some(side))?;
            by_rows(
                group,
                (first + lo, first + hi),
                partial,
                gain,
                side,
                (first, rows),
                false,
            )?;
            halved.side_done(half)
        };
        // A lone seat's wide prompt pass keeps the recurrent snapshot (a tensor-group rank its share of it) at each 256-row boundary inside it:
        // (staging, the seat, the pass's first position).
        let capture: Option<(&Interior, usize, u32)> = match (&*interior, *pass_seat) {
            (Some(staging), Some((slot, first)))
                if seat_count == 1
                    && tokens_per > INTERIOR_GRID
                    && first.is_multiple_of(INTERIOR_GRID)
                    && ((tokens_per - 1) / INTERIOR_GRID) as usize <= staging.boundaries
                    && verify_plan.is_none()
                    && runs_plan.is_none() =>
            {
                Some((staging, slot, first))
            }
            _ => None,
        };
        // (the segments before this one captured their layers)
        let mut captured = span.start > 0 && capture.is_some();
        if let Some(staging) = interior.as_ref() {
            // nothing of an earlier pass survives this one
            *staging
                .held
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
        let mut pending: Option<&DeviceBuffer> = None;
        let mut attention_seen = span.start - delta_index;
        // a prompt pass only: every rank launches it (a decode step by rows may replay one rank's graph and not
        // another's, and a shadow's exchanges on one rank alone would pair with its peers' next ones)
        // (and any other pass closes what a refused pass left open)
        if let Some(probe) = overlap_probe.as_mut() {
            if scatter.is_some() && per_seat > 1 && verify_plan.is_none() && runs_plan.is_none() {
                probe.begin(stream, m)?;
            } else {
                probe.close();
            }
        }
        for (layer_index, layer) in layer_list
            .iter()
            .enumerate()
            .take(span.end)
            .skip(span.start)
        {
            let probe_kind = if matches!(layer.mixer, Mixer::Attention { .. }) {
                overlap_probe::ProbedLayer::Attention
            } else {
                overlap_probe::ProbedLayer::Delta
            };
            // by rows, every layer past the first finds its codes gathered by the layer before
            let prepared = scatter.is_some() && layer_index > 0;
            // The residual after layer `layer_index - 1` is what the drafter captures after that layer.
            // a pass by rows holds the residual rows apart: every rank gathers them before it captures
            if scatter.is_some()
                && *drafter_pass
                && layer_index > 0
                && capture_gather.contains(&(layer_index - 1))
                && let Some(group) = exchange.as_mut()
            {
                group.gather(&[(x, 4 * hidden)], m, Some(stream))?;
            }
            if let Some(df) = dflash.as_ref().filter(|_| *drafter_pass)
                && layer_index > 0
                && let Some(index) = df.capture_index(layer_index - 1)
            {
                df.capture(index, x, m, stream)?;
            }
            let mixer_kinds: Vec<WeightKind> = mixer_kinds_of(&layer.mixer);
            let norm_fused = kq_norm.filter(|_| plain_kinds(&mixer_kinds));
            // a mixer that reads only Q8_0 codes of a block-scaled model takes the residual add, the norm and the Q8_0
            // quantiser as one kernel (the bits of those one after another)
            let q8_norm = q8_norm_for(&mixer_kinds);
            let fp8_norm_layer = !prepared && fp8_norm_for(&mixer_kinds);
            let fp8_bf16_layer = !prepared && fp8_bf16_for(&mixer_kinds);
            if fuse_norm {
                rms_quantise(&x, pending.take(), &layer.attn_norm, hidden, m)?;
            } else if let Some(kq) = norm_fused {
                let with_q8 = *has_q8 && mixer_kinds.contains(&WeightKind::Q8);
                fused_norm(kq, pending.take(), &layer.attn_norm, with_q8)?;
            } else if q8_norm {
                let sum = pending.take();
                let mut arguments = vec![Arg::Ptr(&x)];
                if let Some(sum) = sum {
                    arguments.push(Arg::Ptr(sum));
                }
                arguments.extend([
                    Arg::Ptr(&layer.attn_norm),
                    Arg::Ptr(&q8c),
                    Arg::Ptr(&q8s),
                    Arg::U32(hidden),
                    f(eps),
                ]);
                kernels.rms_q8[usize::from(sum.is_some())].launch(
                    [m, 1, 1],
                    [256, 1, 1],
                    0,
                    &arguments,
                    Some(cur.get()),
                )?;
            } else if fp8_norm_layer {
                fp8_norm(pending.take(), &layer.attn_norm, false)?;
            } else if fp8_bf16_layer {
                fp8_norm(pending.take(), &layer.attn_norm, true)?;
            } else if !prepared {
                match pending.take() {
                    Some(sum) => add_rms(&x, sum, &layer.attn_norm, &h, hidden, m)?,
                    None => rms(&x, &layer.attn_norm, &h, hidden, m)?,
                }
            }
            match &layer.mixer {
                Mixer::Delta {
                    qkv,
                    gate,
                    alpha: wa,
                    beta: wb,
                    out,
                    conv,
                    a,
                    dt_bias,
                    norm,
                    window,
                    state,
                } => {
                    // A verify pass has its products write the saved set's buffers, which a commit replays from.
                    let pass = verify.as_ref().zip(verify_plan.as_ref());
                    let saved = pass.map(|(v, p)| verify::pass_buffers(v, p, delta_index));
                    let (mixed_b, alpha_b, beta_b) = match &saved {
                        Some(s) => (s.mixed, s.alpha, s.beta),
                        None => (mixed, alpha, beta),
                    };
                    if let (true, Some((parts, _, halved))) = (prepared, halves) {
                        for (half, part) in parts.into_iter().enumerate() {
                            halved.wait_side(stream, half)?;
                            half_products(
                                &[(qkv, mixed_b), (gate, &z), (wa, alpha_b), (wb, beta_b)],
                                part,
                                Some(hidden),
                            )?;
                        }
                    } else if fuse_norm || prepared || fp8_bf16_layer {
                        // (under `fp8_bf16_layer` the norm wrote the codes and the BF16 row: nothing is left to
                        // quantise or round)
                        products_together(&[
                            (qkv, mixed_b),
                            (gate, &z),
                            (wa, alpha_b),
                            (wb, beta_b),
                        ])?;
                    } else {
                        products_normed(
                            &[(qkv, mixed_b), (gate, &z), (wa, alpha_b), (wb, beta_b)],
                            &h,
                            hidden,
                            norm_fused.is_some() || q8_norm || fp8_norm_layer,
                        )?;
                    }
                    if let Some((v, p)) = pass {
                        verify::launch_pass_runs(
                            kernels,
                            shape,
                            v,
                            p,
                            delta_index,
                            &verify::LayerInputs {
                                mixed: mixed_b,
                                alpha: alpha_b,
                                beta: beta_b,
                                z,
                                conv_out,
                                attended,
                                conv,
                                a,
                                dt_bias,
                                norm,
                            },
                            window,
                            state,
                            stream,
                        )?;
                    } else if let Some((run_state, plan)) = runs.as_ref().zip(runs_plan.as_ref()) {
                        // a mixed pass: every run folds in place; the decode rows token by token as an ordinary step does
                        if plan.runs > 0 {
                            verify::launch_runs(
                                kernels,
                                shape,
                                &run_state.arrays,
                                plan.runs,
                                &verify::LayerInputs {
                                    mixed,
                                    alpha,
                                    beta,
                                    z,
                                    conv_out,
                                    attended,
                                    conv,
                                    a,
                                    dt_bias,
                                    norm,
                                },
                                (window, window),
                                (state, state),
                                stream,
                            )?;
                        }
                        // the prompt runs on the prompt rule over their own rows, as a prompt pass of the run alone
                        let inner = (value_heads * width) as usize;
                        let coefficients = coefficient_rows(shape) as usize;
                        for &(first, count) in &plan.long {
                            let (first, count) = (first as usize, count as usize);
                            let v_mixed = rows_of(mixed, channels as usize, first, count)?;
                            let v_conv_out = rows_of(conv_out, channels as usize, first, count)?;
                            let v_z = rows_of(z, inner, first, count)?;
                            let v_alpha = rows_of(alpha, coefficients, first, count)?;
                            let v_beta = rows_of(beta, coefficients, first, count)?;
                            let v_attended = rows_of(attended, inner, first, count)?;
                            let v_slots = rows_of(slots_d, 1, first, count)?;
                            if count as u32 >= mixed_run_chunk_min() {
                                let c =
                                    recurrence::conv_chunk_launch_config(1, count as u32, channels)
                                        .ok_or("conv launch")?;
                                kernels.conv_chunk.launch(
                                    c.grid,
                                    c.block,
                                    0,
                                    &[
                                        Arg::View(&v_mixed),
                                        Arg::Ptr(window),
                                        Arg::View(&v_slots),
                                        Arg::Ptr(conv),
                                        Arg::View(&v_conv_out),
                                        Arg::U32(taps),
                                        Arg::U32(channels),
                                        Arg::U32(1),
                                        Arg::U32(count as u32),
                                    ],
                                    Some(stream),
                                )?;
                                let w = recurrence::conv_commit_launch_config(1, taps, channels)
                                    .ok_or("conv launch")?;
                                kernels.conv_commit.launch(
                                    w.grid,
                                    w.block,
                                    0,
                                    &[
                                        Arg::View(&v_mixed),
                                        Arg::Ptr(window),
                                        Arg::View(&v_slots),
                                        Arg::U32(taps),
                                        Arg::U32(channels),
                                        Arg::U32(1),
                                        Arg::U32(count as u32),
                                    ],
                                    Some(stream),
                                )?;
                            } else {
                                // a short prompt run (a tail): the token loop's convolution, as a plain pass of it takes
                                let c = recurrence::conv_launch_config(1, channels)
                                    .ok_or("conv launch")?;
                                kernels.conv.launch(
                                    c.grid,
                                    c.block,
                                    0,
                                    &[
                                        Arg::View(&v_mixed),
                                        Arg::Ptr(window),
                                        Arg::View(&v_slots),
                                        Arg::Ptr(conv),
                                        Arg::View(&v_conv_out),
                                        Arg::U32(taps),
                                        Arg::U32(channels),
                                        Arg::U32(1),
                                        Arg::U32(count as u32),
                                    ],
                                    Some(stream),
                                )?;
                            }
                            launch_delta_chunk(
                                kernels,
                                shape,
                                &DeltaChunkInputs {
                                    conv_out: Arg::View(&v_conv_out),
                                    z: Arg::View(&v_z),
                                    alpha: Arg::View(&v_alpha),
                                    beta: Arg::View(&v_beta),
                                    dt_bias: Arg::Ptr(dt_bias),
                                    a: Arg::Ptr(a),
                                    norm: Arg::Ptr(norm),
                                    state: Arg::Ptr(state),
                                    slots: Arg::View(&v_slots),
                                    attended: Arg::View(&v_attended),
                                    records: delta_records.as_ref(),
                                },
                                1,
                                count as u32,
                                stream,
                            )?;
                        }
                    } else {
                        // a chunk on the group road where the table fuses the convolution into the rule: the rule
                        // reads the raw rows and the window, and the window is written after it
                        let fused_conv = kernels
                            .delta_group
                            .as_ref()
                            .and_then(|group| group.conv.as_ref())
                            .filter(|_| {
                                kernels.delta_chunk.is_none()
                                    && tokens_per >= mixed_run_chunk_min()
                                    && taps == delta_group::CONV_TAPS
                            });
                        if fused_conv.is_none() && tokens_per >= mixed_run_chunk_min() {
                            // a chunk: parallel over its tokens, then the window write
                            let c = recurrence::conv_chunk_launch_config(
                                seat_count, tokens_per, channels,
                            )
                            .ok_or("conv launch")?;
                            kernels.conv_chunk.launch(
                                c.grid,
                                c.block,
                                0,
                                &[
                                    Arg::Ptr(&mixed),
                                    Arg::Ptr(window),
                                    Arg::Ptr(&slots_d),
                                    Arg::Ptr(conv),
                                    Arg::Ptr(&conv_out),
                                    Arg::U32(taps),
                                    Arg::U32(channels),
                                    Arg::U32(seat_count),
                                    Arg::U32(tokens_per),
                                ],
                                Some(stream),
                            )?;
                            let w =
                                recurrence::conv_commit_launch_config(seat_count, taps, channels)
                                    .ok_or("conv launch")?;
                            kernels.conv_commit.launch(
                                w.grid,
                                w.block,
                                0,
                                &[
                                    Arg::Ptr(&mixed),
                                    Arg::Ptr(window),
                                    Arg::Ptr(&slots_d),
                                    Arg::U32(taps),
                                    Arg::U32(channels),
                                    Arg::U32(seat_count),
                                    Arg::U32(tokens_per),
                                ],
                                Some(stream),
                            )?;
                        } else if tokens_per < mixed_run_chunk_min() {
                            let c = recurrence::conv_launch_config(seat_count, channels)
                                .ok_or("conv launch")?;
                            kernels.conv.launch(
                                c.grid,
                                c.block,
                                0,
                                &[
                                    Arg::Ptr(&mixed),
                                    Arg::Ptr(window),
                                    Arg::Ptr(&slots_d),
                                    Arg::Ptr(conv),
                                    Arg::Ptr(&conv_out),
                                    Arg::U32(taps),
                                    Arg::U32(channels),
                                    Arg::U32(seat_count),
                                    Arg::U32(tokens_per),
                                ],
                                Some(stream),
                            )?;
                        }
                        if let (true, Some((staging, _, _))) = (tokens_per > 1, capture) {
                            let window_bytes = (taps * channels) as usize * 4;
                            // one seat's state in this layer ([`state_page_bytes`]), never the arena's length over its pages
                            let state_bytes = state_page_bytes(shape, *state_format);
                            debug_assert!(
                                state.len() >= limits.pages() * state_bytes,
                                "a state arena short of its pages"
                            );
                            let layer_at = delta_index * (window_bytes + state_bytes);
                            let zero = staging
                                .buffer
                                .view(staging.boundaries * staging.page, 4)
                                .map_err(fail)?;
                            launch_delta_segments(
                                kernels,
                                shape,
                                &DeltaRows {
                                    conv_out: &conv_out,
                                    z: &z,
                                    alpha: &alpha,
                                    beta: &beta,
                                    attended: &attended,
                                    slots: &slots_d,
                                    dt_bias,
                                    a,
                                    norm,
                                    state,
                                    records: delta_records.as_ref(),
                                },
                                tokens_per,
                                INTERIOR_GRID,
                                fused_conv.map(|kernel| (kernel, mixed, window, conv)),
                                stream,
                                |rows| {
                                    // the boundary `rows` into the pass: the state the segment left, and the window
                                    // the last `taps` inputs before it make (the old window is not read: `rows >= taps`)
                                    let at = (rows / INTERIOR_GRID) as usize - 1;
                                    let page_at = at * staging.page + layer_at;
                                    state
                                        .view(*pass_page * state_bytes, state_bytes)
                                        .map_err(fail)?
                                        .copy_to_async(
                                            &staging
                                                .buffer
                                                .view(page_at + window_bytes, state_bytes)
                                                .map_err(fail)?,
                                            stream,
                                        )
                                        .map_err(fail)?;
                                    let window_view =
                                        staging.buffer.view(page_at, window_bytes).map_err(fail)?;
                                    let w =
                                        recurrence::conv_commit_launch_config(1, taps, channels)
                                            .ok_or("conv launch")?;
                                    kernels.conv_commit.launch(
                                        w.grid,
                                        w.block,
                                        0,
                                        &[
                                            Arg::Ptr(&mixed),
                                            Arg::View(&window_view),
                                            Arg::View(&zero),
                                            Arg::U32(taps),
                                            Arg::U32(channels),
                                            Arg::U32(1),
                                            Arg::U32(rows),
                                        ],
                                        Some(stream),
                                    )?;
                                    Ok(())
                                },
                            )?;
                            captured = true;
                        } else if let Some(kernel) = fused_conv {
                            launch_delta_group_conv(
                                kernel,
                                shape,
                                &DeltaChunkInputs {
                                    conv_out: Arg::Ptr(&mixed),
                                    z: Arg::Ptr(&z),
                                    alpha: Arg::Ptr(&alpha),
                                    beta: Arg::Ptr(&beta),
                                    dt_bias: Arg::Ptr(dt_bias),
                                    a: Arg::Ptr(a),
                                    norm: Arg::Ptr(norm),
                                    state: Arg::Ptr(state),
                                    slots: Arg::Ptr(&slots_d),
                                    attended: Arg::Ptr(&attended),
                                    records: None,
                                },
                                (Arg::Ptr(window), Arg::Ptr(conv), true),
                                seat_count,
                                tokens_per,
                                stream,
                            )?;
                        } else if tokens_per > 1 || *prompt_class {
                            // a prompt pass, one row a seat included: the prompt rule
                            launch_delta_chunk(
                                kernels,
                                shape,
                                &DeltaChunkInputs {
                                    conv_out: Arg::Ptr(&conv_out),
                                    z: Arg::Ptr(&z),
                                    alpha: Arg::Ptr(&alpha),
                                    beta: Arg::Ptr(&beta),
                                    dt_bias: Arg::Ptr(dt_bias),
                                    a: Arg::Ptr(a),
                                    norm: Arg::Ptr(norm),
                                    state: Arg::Ptr(state),
                                    slots: Arg::Ptr(&slots_d),
                                    attended: Arg::Ptr(&attended),
                                    records: delta_records.as_ref(),
                                },
                                seat_count,
                                tokens_per,
                                stream,
                            )?;
                        } else {
                            let d = recurrence::delta_launch_config(seat_count, value_heads, width)
                                .ok_or("delta launch")?;
                            kernels.delta.launch(
                                d.grid,
                                d.block,
                                0,
                                &[
                                    Arg::Ptr(&conv_out),
                                    Arg::Ptr(&z),
                                    Arg::Ptr(&alpha),
                                    Arg::Ptr(&beta),
                                    Arg::Ptr(dt_bias),
                                    Arg::Ptr(a),
                                    Arg::Ptr(norm),
                                    Arg::Ptr(state),
                                    Arg::Ptr(&slots_d),
                                    Arg::Ptr(&attended),
                                    Arg::U32(value_heads),
                                    Arg::U32(key_heads),
                                    Arg::U32(seat_count),
                                    Arg::U32(tokens_per),
                                    Arg::U32(coefficient_rows(shape)),
                                    f(eps),
                                    f(1.0 / (width as f32).sqrt()),
                                ],
                                Some(stream),
                            )?;
                        }
                        if fused_conv.is_some() {
                            // the window the chunk leaves, once the rule has read the one before it
                            let w =
                                recurrence::conv_commit_launch_config(seat_count, taps, channels)
                                    .ok_or("conv launch")?;
                            kernels.conv_commit.launch(
                                w.grid,
                                w.block,
                                0,
                                &[
                                    Arg::Ptr(&mixed),
                                    Arg::Ptr(window),
                                    Arg::Ptr(&slots_d),
                                    Arg::U32(taps),
                                    Arg::U32(channels),
                                    Arg::U32(seat_count),
                                    Arg::U32(tokens_per),
                                ],
                                Some(stream),
                            )?;
                        }
                    }
                    delta_index += 1;
                    if let (Some((parts, owned, halved)), Some(group)) = (halves, exchange.as_mut())
                    {
                        for (half, part) in parts.into_iter().enumerate() {
                            half_quantise(&attended, out.k, part)?;
                            half_products(&[(out, &proj)], part, None)?;
                            half_exchange(
                                group,
                                halved,
                                half,
                                part,
                                owned,
                                &proj,
                                Some(&layer.post_norm),
                            )?;
                        }
                    } else {
                        linear(&attended, out, &proj)?;
                        if let Some(group) = exchange.as_mut() {
                            if scatter.is_some() {
                                if let Some(probe) = overlap_probe.as_mut() {
                                    probe.mark(
                                        stream,
                                        overlap_probe::Boundary::MixerProducts,
                                        probe_kind,
                                    )?;
                                }
                                group.reduce_scatter(&proj, m, hidden, Some(stream))?;
                            } else {
                                group.all_reduce(&proj, m * hidden, Some(stream))?;
                            }
                        }
                    }
                }
                Mixer::Attention {
                    q,
                    k,
                    v,
                    out,
                    q_norm,
                    k_norm,
                    k_pool,
                    v_pool,
                    cache_scales,
                } => {
                    // an E4M3 pool's layer scales, every launch over it taking them last
                    let cache_scales = kernels.e4m3.as_ref().map(|_| *cache_scales);
                    let attention_ordinal = attention_seen;
                    attention_seen += 1;
                    let own = [k_pool, v_pool, table_d];
                    if let (true, Some((parts, _, halved))) = (prepared, halves) {
                        for (half, part) in parts.into_iter().enumerate() {
                            halved.wait_side(stream, half)?;
                            half_products(
                                &[(q, &qfull), (k, &kproj), (v, &vproj)],
                                part,
                                Some(hidden),
                            )?;
                        }
                    } else if fuse_norm || prepared || fp8_bf16_layer {
                        // (an attention mixer of E4M3 and BF16 products, which no file has, finds its codes and its
                        // BF16 row written by the norm above, as the delta arm does; `h` is not written then)
                        products_together(&[(q, &qfull), (k, &kproj), (v, &vproj)])?;
                    } else {
                        products_normed(
                            &[(q, &qfull), (k, &kproj), (v, &vproj)],
                            &h,
                            hidden,
                            norm_fused.is_some() || q8_norm || fp8_norm_layer,
                        )?;
                    }
                    let n = m * q_heads * head_dim;
                    let prep = kernels.prep.as_ref().filter(|_| {
                        kernels.e4m3.is_none()
                            && (exchange.is_some()
                                || per_seat == 1 && verify_plan.is_none() && runs_plan.is_none())
                            && rope_mode == images::RopeMode::Plain
                    });
                    let prepared_keys = prep.is_some();
                    // the fused prep of runs of rows (first, rows, whether they write to the ring)
                    let prep_runs = |prep: &Function,
                                     runs: &[(u32, u32, kv_stream::WriteTo)],
                                     ring: Option<&kv_stream::LayerRing<'_>>|
                     -> R<()> {
                        let half = (rotary_dim / 2) as u32;
                        let (q_width, kv_width) = (
                            (q_heads * head_dim) as usize,
                            (kv_heads * head_dim) as usize,
                        );
                        for &(first, rows, to) in runs {
                            let ([keys, values, table], table_blocks) =
                                write_target(ring, to, (own, max_blocks));
                            let (first, count) = (first as usize, rows as usize);
                            let pc = attention_prep::launch_config(rows, q_heads, kv_heads)
                                .ok_or("attention prep launch")?;
                            prep.launch(
                                pc.grid,
                                pc.block,
                                0,
                                &[
                                    Arg::View(&rows_of(&qfull, 2 * q_width, first, count)?),
                                    Arg::View(&rows_of(&qrow, q_width, first, count)?),
                                    Arg::View(&rows_of(&qgate, q_width, first, count)?),
                                    Arg::View(&rows_of(&kproj, kv_width, first, count)?),
                                    Arg::View(&rows_of(&vproj, kv_width, first, count)?),
                                    Arg::Ptr(q_norm),
                                    Arg::Ptr(k_norm),
                                    Arg::Ptr(&cos_d),
                                    Arg::Ptr(&sin_d),
                                    Arg::View(&rows_of(rope_d, 1, first, count)?),
                                    Arg::Ptr(keys),
                                    Arg::Ptr(values),
                                    Arg::View(&rows_of(
                                        table,
                                        table_blocks as usize,
                                        first,
                                        count,
                                    )?),
                                    Arg::U32(q_heads),
                                    Arg::U32(kv_heads),
                                    Arg::U32(half),
                                    Arg::U32(block_positions),
                                    Arg::U32(table_blocks),
                                    f(eps),
                                ],
                                Some(stream),
                            )?;
                        }
                        Ok(())
                    };
                    if !prepared_keys {
                        kernels.split.launch(
                            l1(n),
                            [256, 1, 1],
                            0,
                            &[
                                Arg::Ptr(&qfull),
                                Arg::Ptr(&qrow),
                                Arg::Ptr(&qgate),
                                Arg::U32(head_dim),
                                Arg::U32(n),
                            ],
                            Some(stream),
                        )?;
                        rms(&qrow, q_norm, &qrow, head_dim, m * q_heads)?;
                        rms(&kproj, k_norm, &kproj, head_dim, m * kv_heads)?;
                        let half = (rotary_dim / 2) as u32;
                        for (buf, heads) in [(&qrow, q_heads), (&kproj, kv_heads)] {
                            if rope_mode == images::RopeMode::Image
                                && let (Some(held), Some(imrope_rotary)) =
                                    (images.buffers.as_ref(), images.rotary())
                            {
                                let [s0, s1, s2] = images::IMROPE_PAIR_SECTIONS;
                                let r = imrope::rotary_launch_config(m, heads, half)
                                    .ok_or("rotary launch")?;
                                imrope_rotary.launch(
                                    r.grid,
                                    r.block,
                                    0,
                                    &[
                                        Arg::Ptr(buf),
                                        Arg::Ptr(&cos_d),
                                        Arg::Ptr(&sin_d),
                                        Arg::Ptr(&held.ids),
                                        Arg::U32(heads),
                                        Arg::U32(head_dim),
                                        Arg::U32(half),
                                        Arg::U32(m),
                                        Arg::U32(s0),
                                        Arg::U32(s1),
                                        Arg::U32(s2),
                                    ],
                                    Some(stream),
                                )?;
                                continue;
                            }
                            let r = rotary::launch_config(m, heads, half).ok_or("rotary launch")?;
                            kernels.rotary.launch(
                                r.grid,
                                r.block,
                                0,
                                &[
                                    Arg::Ptr(buf),
                                    Arg::Ptr(&cos_d),
                                    Arg::Ptr(&sin_d),
                                    Arg::Ptr(rope_d),
                                    Arg::U32(heads),
                                    Arg::U32(head_dim),
                                    Arg::U32(half),
                                    Arg::U32(m),
                                ],
                                Some(stream),
                            )?;
                        }
                    }
                    // without the one-row tensor-core attention, a prompt chunk with the half-probability attention on takes
                    // the prompt kernel (every row, a chunk of one too)
                    let flash = prompt_flash
                        .as_ref()
                        .map(|(function, _)| function)
                        .filter(|_| {
                            *prompt_step
                                && runs_plan.is_none()
                                && verify_plan.is_none()
                                && kernels.flash_decode.is_none()
                        });
                    let launch_flash =
                        |flash: &Function, k_pool: &DeviceBuffer, v_pool: &DeviceBuffer| -> R<()> {
                            if let Some(split) = flash_split.as_ref() {
                                let splits = paged_flash_split::split_count(
                                    *prompt_positions,
                                    paged_flash_split::PAGED_FLASH_SPLIT_POSITIONS,
                                )
                                .clamp(1, split.splits);
                                // a block a split: this kernel is built below heads of 512
                                // (`set_half_prompt_attention`), where no block walks
                                let fc = paged_flash_split::paged_flash_split_launch_config(
                                    m,
                                    tokens_per,
                                    q_heads,
                                    head_dim,
                                    paged_flash_split::PromptSplitSpan {
                                        first: 0,
                                        count: splits,
                                        splits,
                                        split: paged_flash_split::PAGED_FLASH_SPLIT_POSITIONS,
                                    },
                                    1,
                                )
                                .ok_or("paged flash split launch")?;
                                flash.launch(
                                    fc.config.grid,
                                    fc.config.block,
                                    fc.config.dynamic_shared_bytes,
                                    &[
                                        Arg::Ptr(&qrow),
                                        Arg::Ptr(k_pool),
                                        Arg::Ptr(v_pool),
                                        Arg::Ptr(&table_d),
                                        Arg::Ptr(&len_d),
                                        Arg::Ptr(&split.workspace),
                                        Arg::U32(q_heads),
                                        Arg::U32(kv_heads),
                                        Arg::U32(max_blocks),
                                        Arg::U32(tokens_per),
                                        Arg::U32(splits),
                                        Arg::U32(paged_flash_split::PAGED_FLASH_SPLIT_POSITIONS),
                                        Arg::U32(0),
                                        f(1.0 / (head_dim as f32).sqrt()),
                                        Arg::U32(0),
                                        Arg::U32(0),
                                        Arg::U32(q_heads),
                                        Arg::U32(0),
                                        Arg::U32(fc.walk),
                                        Arg::U32(fc.walkers),
                                    ],
                                    Some(stream),
                                )?;
                                let cc = paged_flash_split::paged_flash_combine_launch_config(
                                    m, q_heads, head_dim,
                                )
                                .ok_or("paged flash combine launch")?;
                                split.combine.launch(
                                    cc.grid,
                                    cc.block,
                                    cc.dynamic_shared_bytes,
                                    &[
                                        Arg::Ptr(&split.workspace),
                                        Arg::Ptr(&len_d),
                                        Arg::Ptr(&attn_out),
                                        Arg::U32(q_heads),
                                        Arg::U32(splits),
                                        Arg::U32(paged_flash_split::PAGED_FLASH_SPLIT_POSITIONS),
                                        Arg::U32(0),
                                        Arg::U32(0),
                                        Arg::U32(q_heads),
                                    ],
                                    Some(stream),
                                )?;
                                return Ok(());
                            }
                            let fc = paged_flash::paged_flash_launch_config(m, tokens_per, q_heads)
                                .ok_or("paged flash launch")?;
                            flash.launch(
                                fc.grid,
                                fc.block,
                                fc.dynamic_shared_bytes,
                                &[
                                    Arg::Ptr(&qrow),
                                    Arg::Ptr(k_pool),
                                    Arg::Ptr(v_pool),
                                    Arg::Ptr(&table_d),
                                    Arg::Ptr(&len_d),
                                    Arg::Ptr(&attn_out),
                                    Arg::U32(q_heads),
                                    Arg::U32(kv_heads),
                                    Arg::U32(max_blocks),
                                    Arg::U32(tokens_per),
                                    f(1.0 / (head_dim as f32).sqrt()),
                                ]
                                .into_iter()
                                .chain(cache_scales.into_iter().flat_map(|(k, v)| [f(k), f(v)]))
                                .collect::<Vec<_>>(),
                                Some(stream),
                            )?;
                            Ok(())
                        };
                    let gated_combine = flash.is_none()
                        && kernels
                            .flash_decode
                            .as_ref()
                            .is_some_and(|fd| fd.combine_gated.is_some());
                    // a streamed step's attention runs in rounds of rows whose ring blocks fit the ring, each staged
                    // in turn; every other step is one round of every row
                    pass_attention::layer_rounds(
                        kv,
                        (attention_ordinal, stream),
                        || attention_pools(layer_list),
                        |ring| {
                            let write_runs = pass_attention::write_runs(ring, m);
                            // a part of a seat's span past the ring writes the keys and values of the rows whose
                            // blocks it holds (the others' to the spare slot) and every row's queries, the same bits in
                            // every part
                            if let Some(prep) = prep {
                                prep_runs(prep, &write_runs, ring)?;
                            } else {
                                let append = match &kernels.e4m3 {
                                    Some(append) => pass_attention::KeyAppend::E4m3 {
                                        append,
                                        cos: cos_d,
                                        sin: sin_d,
                                        block_bytes: cache_block_bytes,
                                        scales: cache_scales.unwrap_or((1.0, 1.0)),
                                    },
                                    None => pass_attention::KeyAppend::F16 {
                                        append: &kernels.append,
                                    },
                                };
                                append.write(
                                    pass_attention::KeyRows {
                                        keys: kproj,
                                        values: vproj,
                                        positions: pos_d,
                                        kv_heads,
                                        head_dim,
                                        block_positions,
                                    },
                                    &write_runs,
                                    ring,
                                    (own, max_blocks),
                                    stream,
                                )?;
                            }
                            if let Some(flash) = flash {
                                launch_flash(flash, k_pool, v_pool)?;
                            } else if let Some(fd) = &kernels.flash_decode {
                                let attention = pass_attention::PassAttention {
                                    runs: None,
                                    stream,
                                    fd,
                                    target: target_of(&self.card)?,
                                    q: qrow,
                                    table: table_d,
                                    table_blocks: max_blocks,
                                    lens: len_d,
                                    work: flash_work,
                                    out: attn_out,
                                    gate: gated_combine.then_some((attn_gated, qgate)),
                                    q_heads,
                                    kv_heads,
                                    head_dim,
                                    m,
                                    tokens_per,
                                    pass_firsts,
                                    decode_grid,
                                    launched_grid,
                                    prompt_tiles: tokens_per > 1
                                        && runs_plan.is_none()
                                        && verify_plan.is_none(),
                                    quantized: None,
                                    scale: 1.0 / (head_dim as f32).sqrt(),
                                    cache_scales,
                                    place: None,
                                    select: None,
                                    store: None,
                                    slice: None,
                                };
                                match runs_plan.as_ref() {
                                    Some(plan) => {
                                        attention.pass_of_runs(k_pool, v_pool, ring, &plan.long)?;
                                    }
                                    None => {
                                        attention.pass(k_pool, v_pool, ring, None)?;
                                    }
                                }
                            } else {
                                return Err("an attention the engine does not hold".into());
                            }
                            Ok(())
                        },
                    )?;
                    if !gated_combine {
                        kernels.sigmoid.launch(
                            l1(n),
                            [256, 1, 1],
                            0,
                            &[
                                Arg::Ptr(&attn_out),
                                Arg::Ptr(&qgate),
                                Arg::Ptr(&attn_gated),
                                Arg::U32(n),
                            ],
                            Some(stream),
                        )?;
                    }
                    if let (Some((parts, owned, halved)), Some(group)) = (halves, exchange.as_mut())
                    {
                        for (half, part) in parts.into_iter().enumerate() {
                            half_quantise(&attn_gated, out.k, part)?;
                            half_products(&[(out, &proj)], part, None)?;
                            half_exchange(
                                group,
                                halved,
                                half,
                                part,
                                owned,
                                &proj,
                                Some(&layer.post_norm),
                            )?;
                        }
                    } else {
                        linear(&attn_gated, out, &proj)?;
                        if let Some(group) = exchange.as_mut() {
                            if scatter.is_some() {
                                if let Some(probe) = overlap_probe.as_mut() {
                                    probe.mark(
                                        stream,
                                        overlap_probe::Boundary::MixerProducts,
                                        probe_kind,
                                    )?;
                                }
                                group.reduce_scatter(&proj, m, hidden, Some(stream))?;
                            } else {
                                group.all_reduce(&proj, m * hidden, Some(stream))?;
                            }
                        }
                    }
                }
            }
            // whether the feed-forward's input is the plain norm `h`, its activations not yet quantised
            let mut normed = false;
            let mut quantised = false;
            if halves.is_some() {
                // each half's exchange ran behind its output product
            } else if let (Some(rows), Some(group)) = (scatter, exchange.as_mut()) {
                by_rows(
                    group,
                    rows,
                    &proj,
                    Some(&layer.post_norm),
                    stream,
                    (0, m),
                    true,
                )?;
                if let Some(probe) = overlap_probe.as_mut() {
                    probe.mark(stream, overlap_probe::Boundary::MixerExchange, probe_kind)?;
                }
            } else if fuse_post_norm
                && Some(layer.ffn_gate.kind) == fused_kind
                && Some(layer.ffn_up.kind) == fused_kind
            {
                rms_quantise(&x, Some(&proj), &layer.post_norm, hidden, m)?;
            } else if let Some(kq) =
                kq_norm.filter(|_| plain_kinds(&[layer.ffn_gate.kind, layer.ffn_up.kind]))
            {
                let with_q8 =
                    *has_q8 && [layer.ffn_gate.kind, layer.ffn_up.kind].contains(&WeightKind::Q8);
                fused_norm(kq, Some(&proj), &layer.post_norm, with_q8)?;
                normed = true;
                quantised = true;
            } else if fp8_norm_for(&[layer.ffn_gate.kind, layer.ffn_up.kind]) {
                fp8_norm(Some(&proj), &layer.post_norm, false)?;
                normed = true;
                quantised = true;
            } else {
                if fuse_add {
                    add_rms(&x, &proj, &layer.post_norm, &h, hidden, m)?;
                } else {
                    add(&x, &proj, m * hidden)?;
                    rms(&x, &layer.post_norm, &h, hidden, m)?;
                }
                normed = true;
            }
            if let (Some((parts, owned, halved)), Some(group)) = (halves, exchange.as_mut()) {
                let next = layer_list.get(layer_index + 1).map(|next| &next.attn_norm);
                for (half, part) in parts.into_iter().enumerate() {
                    halved.wait_side(stream, half)?;
                    half_products(
                        &[(&layer.ffn_gate, &gate_b), (&layer.ffn_up, &up_b)],
                        part,
                        Some(hidden),
                    )?;
                    half_silu(layer.ffn_down.k, part)?;
                    half_products(&[(&layer.ffn_down, &tmp)], part, None)?;
                    half_exchange(group, halved, half, part, owned, &tmp, next)?;
                }
                continue;
            }
            // `gate`, `up` and the down product's quantiser in one kernel: a block-scaled MXFP4 feed-forward over a
            // pipelined prompt pass (the bits of the products and `mxfp4_silu_quantize_f32`)
            let fused_ffn = match &kernels.gemm {
                Gemm::BlockScaled {
                    pipelined_silu: Some(fused),
                    ..
                } if fuse_silu
                    && [&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down]
                        .iter()
                        .all(|w| w.kind == WeightKind::Mxfp4)
                    && layer.ffn_up.k == layer.ffn_gate.k
                    && layer.ffn_up.n == layer.ffn_gate.n
                    && layer.ffn_down.k == layer.ffn_gate.n
                    && layer.ffn_gate.n <= shape.feed_forward =>
                {
                    pipelined_fused_for(layer.ffn_gate.k, layer.ffn_gate.n, m)
                        .map(|i| (&fused[i], i))
                }
                _ => None,
            };
            // the same for NVFP4 (`nvfp4_silu_quantize_f32`'s bits), over the passes its pipelined product takes
            let nvfp4_fused_ffn = match &kernels.gemm {
                Gemm::BlockScaled {
                    nvfp4_pipelined_silu: Some(fused),
                    ..
                } if fuse_silu
                    && [&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down]
                        .iter()
                        .all(|w| w.kind == WeightKind::Nvfp4)
                    && layer.ffn_up.k == layer.ffn_gate.k
                    && layer.ffn_up.n == layer.ffn_gate.n
                    && layer.ffn_down.k == layer.ffn_gate.n
                    && layer.ffn_gate.n <= shape.feed_forward
                    && layer.ffn_gate.n.is_multiple_of(64)
                    && nvfp4_pipelined_for(layer.ffn_gate.k, m) =>
                {
                    Some(fused)
                }
                _ => None,
            };
            if let Some(fused) = nvfp4_fused_ffn {
                let (gate, up) = (&layer.ffn_gate, &layer.ffn_up);
                if normed && !quantised {
                    quantise(&h, hidden, &[gate.kind, up.kind])?;
                }
                let g = mxfp4_gemm::launch_config_nvfp4_pipelined_silu(
                    gate.k,
                    gate.n,
                    m,
                    NVFP4_PIPELINED.0,
                    NVFP4_PIPELINED.1,
                )
                .map_err(|e| format!("{e:?}"))?;
                fused.launch(
                    g.grid,
                    g.block,
                    g.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&gate.data),
                        Arg::Ptr(&gate.scale),
                        Arg::Ptr(&up.data),
                        Arg::Ptr(&up.scale),
                        Arg::Ptr(&qd),
                        Arg::Ptr(&qs),
                        Arg::View(&silu_codes),
                        Arg::View(&silu_scales),
                        Arg::U32(gate.k),
                        Arg::U32(gate.n),
                        Arg::U32(m),
                        f(gate.scale2),
                        f(up.scale2),
                    ],
                    Some(stream),
                )?;
                product_from(&layer.ffn_down, &tmp, true, m)?;
            } else if let Some((fused, i)) = fused_ffn {
                let (gate, up) = (&layer.ffn_gate, &layer.ffn_up);
                if normed && !quantised {
                    quantise(&h, hidden, &[gate.kind, up.kind])?;
                }
                let (tokens, stages, ksteps) = PIPELINED_FUSED[i];
                let g = mxfp4_gemm::launch_config_pipelined_silu(
                    gate.k, gate.n, m, tokens, stages, ksteps,
                )
                .map_err(|e| format!("{e:?}"))?;
                fused.launch(
                    g.grid,
                    g.block,
                    g.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&gate.data),
                        Arg::Ptr(&gate.scale),
                        Arg::Ptr(&up.data),
                        Arg::Ptr(&up.scale),
                        Arg::Ptr(&qd),
                        Arg::Ptr(&qs),
                        Arg::View(&silu_codes),
                        Arg::View(&silu_scales),
                        Arg::U32(gate.k),
                        Arg::U32(gate.n),
                        Arg::U32(m),
                    ],
                    Some(stream),
                )?;
                product_from(&layer.ffn_down, &tmp, true, m)?;
            } else {
                if !normed {
                    products_together(&[(&layer.ffn_gate, &gate_b), (&layer.ffn_up, &up_b)])?;
                } else {
                    products_normed(
                        &[(&layer.ffn_gate, &gate_b), (&layer.ffn_up, &up_b)],
                        &h,
                        hidden,
                        quantised,
                    )?;
                }
                let n = m * layer.ffn_gate.n;
                match &kernels.silu_quant {
                    _ if matches!(
                        layer.ffn_down.kind,
                        WeightKind::Q4K | WeightKind::Q5K | WeightKind::Q6K
                    ) && layer.ffn_down.k.is_multiple_of(256) =>
                    {
                        // the down product reads only the K-quant blocks: quantise silu(gate) * up in one pass
                        let q = kquant_gemm::quantize_launch_config(layer.ffn_down.k, m)
                            .map_err(|e| format!("{e:?}"))?;
                        kernels.kq_silu_quant.launch(
                            q.grid,
                            q.block,
                            0,
                            &[
                                Arg::Ptr(&gate_b),
                                Arg::Ptr(&up_b),
                                Arg::Ptr(&kqx),
                                Arg::Ptr(&kqd),
                                Arg::Ptr(&kqa),
                                Arg::U32(layer.ffn_down.k),
                                Arg::U32(m),
                            ],
                            Some(stream),
                        )?;
                        product_only(&layer.ffn_down, &tmp)?;
                    }
                    Some((fused_kind, fused)) if layer.ffn_down.kind == *fused_kind => {
                        // the down product reads only the activation codes: quantise silu(gate) * up in one pass
                        let q = mxfp4_quantize::launch_config(layer.ffn_down.k, m)
                            .map_err(|e| format!("{e:?}"))?;
                        if let Some(((xb, xsf), decoded)) =
                            decoded_into().zip(kernels.decoded.as_ref())
                        {
                            decoded.silu_quant.launch(
                                q.grid,
                                q.block,
                                0,
                                &[
                                    Arg::Ptr(&gate_b),
                                    Arg::Ptr(&up_b),
                                    Arg::Ptr(&qd),
                                    Arg::Ptr(&qs),
                                    Arg::Ptr(xb),
                                    Arg::Ptr(xsf),
                                    Arg::U32(layer.ffn_down.k),
                                    Arg::U32(m),
                                ],
                                Some(stream),
                            )?;
                        } else {
                            fused.launch(
                                q.grid,
                                q.block,
                                0,
                                &[
                                    Arg::Ptr(&gate_b),
                                    Arg::Ptr(&up_b),
                                    Arg::Ptr(&qd),
                                    Arg::Ptr(&qs),
                                    Arg::U32(layer.ffn_down.k),
                                    Arg::U32(m),
                                ],
                                Some(stream),
                            )?;
                            decode_operands(layer.ffn_down.k, 0, m)?;
                        }
                        product_only(&layer.ffn_down, &tmp)?;
                    }
                    _ => {
                        kernels.silu.launch(
                            l1(n),
                            [256, 1, 1],
                            0,
                            &[
                                Arg::Ptr(&gate_b),
                                Arg::Ptr(&up_b),
                                Arg::Ptr(&act_b),
                                Arg::U32(n),
                            ],
                            Some(stream),
                        )?;
                        linear(&act_b, &layer.ffn_down, &tmp)?;
                    }
                }
            }
            if let (Some(rows), Some(group)) = (scatter, exchange.as_mut()) {
                // the owner adds `tmp` into its rows, and the next layer's codes (after the last, the rows) are gathered
                if let Some(probe) = overlap_probe.as_mut() {
                    probe.mark(stream, overlap_probe::Boundary::FfnProducts, probe_kind)?;
                }
                group.reduce_scatter(&tmp, m, hidden, Some(stream))?;
                let next = layer_list.get(layer_index + 1).map(|next| &next.attn_norm);
                by_rows(group, rows, &tmp, next, stream, (0, m), true)?;
                if let Some(probe) = overlap_probe.as_mut() {
                    probe.mark(stream, overlap_probe::Boundary::FfnExchange, probe_kind)?;
                    // the shadow writes `tmp`, `proj`, the cut products' parts and the exchange's inbox, all dead past
                    // the layer's exchanges, and gathers the next layer's codes again (the owners' rows, the same bytes)
                    if next.is_some() && probe.shadow_due(probe_kind) {
                        let product = || product_only(&layer.ffn_down, &tmp);
                        let mut again = |side: &crate::driver::Stream| -> R<()> {
                            group.reduce_scatter(&proj, m, hidden, Some(side))?;
                            group.gather(&[(qd, hidden / 2), (qs, hidden / 32)], m, Some(side))
                        };
                        probe.shadow(stream, probe_kind, &product, &mut again)?;
                    }
                }
                continue;
            }
            if let Some(group) = exchange.as_mut() {
                group.all_reduce(&tmp, m * hidden, Some(stream))?;
            }
            let next_q8_norm = layer_list
                .get(layer_index + 1)
                .is_some_and(|next| q8_norm_for(&mixer_kinds_of(&next.mixer)));
            // the next layer's fused E4M3 norm takes the add too (either of the two kernels has its add arm)
            let next_fp8_norm = layer_list.get(layer_index + 1).is_some_and(|next| {
                let kinds = mixer_kinds_of(&next.mixer);
                fp8_norm_for(&kinds) || fp8_bf16_for(&kinds)
            });
            if (fuse_norm
                || kq_norm.is_some()
                || fuse_add && !*drafter_pass
                || next_q8_norm
                || next_fp8_norm)
                && layer_index + 1 < span.end
            {
                pending = Some(&tmp);
            } else {
                add(&x, &tmp, m * hidden)?;
            }
        }
        if span.end < layer_list.len() {
            return kept(true);
        }
        if let Some((_, _, halved)) = halves {
            // the last layer's halves gathered the residual rows on the side (the head's gather on the legacy stream would
            // wait for them too: this keeps the pass's stream ordered where no head is read)
            for half in 0..2 {
                halved.wait_side(stream, half)?;
            }
        }
        if let Some(probe) = overlap_probe.as_mut() {
            probe.report();
        }
        if let (true, Some((staging, slot, first))) = (captured, capture) {
            *staging
                .held
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(InteriorHeld {
                slot,
                first,
                rows: tokens_per,
                drafter: None,
            });
        }
        // and after the last layer, if the drafter names it
        if let Some(df) = dflash.as_ref().filter(|_| *drafter_pass)
            && let Some(index) = df.capture_index(shape.layers - 1)
        {
            df.capture(index, x, m, stream)?;
        }
        if *skip_head || runs_plan.as_ref().is_some_and(|plan| plan.head == 0) {
            // a prompt chunk that decides nothing: the pass has written its seats' state and cache, no row is read
            return Ok(());
        }
        // A prompt pass needs the head of each seat's last row alone; a decode step (one row a seat) of every row.
        let head_m = if let Some((run_state, plan)) = runs.as_ref().zip(runs_plan.as_ref()) {
            // a mixed pass: the head of the named rows alone
            let n = plan.head * hidden;
            kernels.gather_rows.launch(
                l1(n),
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(&x),
                    Arg::Ptr(&run_state.head_rows),
                    Arg::Ptr(&h_last),
                    Arg::U32(hidden),
                    Arg::U32(n),
                ],
                None,
            )?;
            rms(&h_last, &output_norm, &h, hidden, plan.head)?;
            plan.head
        } else if per_seat > 1 {
            let n = seat_count * hidden;
            kernels.gather_last.launch(
                l1(n),
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(&x),
                    Arg::Ptr(&h_last),
                    Arg::U32(tokens_per),
                    Arg::U32(hidden),
                    Arg::U32(n),
                ],
                None,
            )?;
            rms(&h_last, &output_norm, &h, hidden, seat_count)?;
            seat_count
        } else {
            rms(&x, &output_norm, &h, hidden, m)?;
            m
        };
        match head {
            Table::Bf16(table) if head_m >= HEAD_GROUPED_ROWS => {
                let pairs = head_m * hidden / 2;
                let r = bf16_gemm::round_rows_launch_config(pairs).ok_or("round launch")?;
                kernels.round_bf16.launch(
                    r.grid,
                    r.block,
                    0,
                    &[Arg::Ptr(&h), Arg::Ptr(head_x), Arg::U32(pairs)],
                    Some(stream),
                )?;
                let g = bf16_gemm::launch_config_grouped(hidden, *head_rows, head_m)
                    .map_err(|e| format!("{e:?}"))?;
                kernels.bf16_grouped.launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(table),
                        Arg::Ptr(head_x),
                        Arg::Ptr(&logits),
                        Arg::U32(hidden),
                        Arg::U32(*head_rows),
                        Arg::U32(head_m),
                    ],
                    Some(stream),
                )?;
            }
            Table::Bf16(table) => {
                let g = bf16_gemm::launch_config(hidden, *head_rows, head_m)
                    .map_err(|e| format!("{e:?}"))?;
                kernels.bf16.launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(table),
                        Arg::Ptr(&h),
                        Arg::Ptr(&logits),
                        Arg::U32(hidden),
                        Arg::U32(*head_rows),
                        Arg::U32(head_m),
                    ],
                    Some(stream),
                )?;
            }
            Table::Q6K(tiles) => {
                let q = kquant_gemm::quantize_launch_config(hidden, head_m)
                    .map_err(|e| format!("{e:?}"))?;
                kernels.kq_quant.launch(
                    q.grid,
                    q.block,
                    0,
                    &[
                        Arg::Ptr(&h),
                        Arg::Ptr(&kqx),
                        Arg::Ptr(&kqd),
                        Arg::Ptr(&kqa),
                        Arg::U32(hidden),
                        Arg::U32(head_m),
                    ],
                    Some(stream),
                )?;
                let (row_tiles, groups) =
                    kquant_gemm::product_tiling(target_of(&self.card)?, head_m);
                let kernel = &kernels
                    .kq_q6k
                    .iter()
                    .find(|(tiling, _)| *tiling == (row_tiles, groups))
                    .ok_or("a K-quant tiling that was not loaded")?
                    .1;
                let g = kquant_gemm::product_launch_config(
                    hidden, *head_rows, head_m, row_tiles, groups,
                )
                .map_err(|e| format!("{e:?}"))?;
                kernel.launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(tiles),
                        Arg::Ptr(&kqx),
                        Arg::Ptr(&kqd),
                        Arg::Ptr(&kqa),
                        Arg::Ptr(&logits),
                        Arg::U32(hidden),
                        Arg::U32(*head_rows),
                        Arg::U32(head_m),
                    ],
                    Some(stream),
                )?;
            }
            Table::Fp8 { codes, scales } => {
                let (quant, gemm) = kernels.fp8.as_ref().ok_or("no FP8 matrix unit")?;
                let q = q8_gemm::fp8_quantize_launch_config(hidden, head_m)
                    .ok_or("fp8 head quantise")?;
                quant.launch(
                    q.grid,
                    q.block,
                    0,
                    &[
                        Arg::Ptr(&h),
                        Arg::Ptr(&f8c),
                        Arg::Ptr(&f8s),
                        Arg::U32(hidden),
                        Arg::U32(head_m),
                    ],
                    Some(stream),
                )?;
                let g = q8_gemm::fp8_tiled_stages_launch_config(
                    hidden,
                    *head_rows,
                    head_m,
                    q8_gemm::FP8_TILED_STAGES,
                )
                .ok_or("fp8 head launch")?;
                gemm.launch(
                    g.grid,
                    g.block,
                    g.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(codes),
                        Arg::Ptr(scales),
                        Arg::Ptr(&f8c),
                        Arg::Ptr(&f8s),
                        Arg::Ptr(&logits),
                        Arg::U32(hidden),
                        Arg::U32(*head_rows),
                        Arg::U32(head_m),
                    ],
                    Some(stream),
                )?;
            }
            Table::Q4K(_) => return Err(EngineError("a Q4_K head is not read".into())),
            Table::Q5K(_) | Table::Q6KRows(_) => {
                return Err(EngineError(
                    "a K-quant embedding table is not a head".into(),
                ));
            }
            Table::Q8 { codes, scales } => {
                // the head rows' activations in Q8_0, then the integer product (the same arithmetic at every width)
                let q =
                    q8_gemm::quantize_launch_config(hidden, head_m).ok_or("q8 head quantise")?;
                kernels.q8_quant.launch(
                    q.grid,
                    q.block,
                    0,
                    &[
                        Arg::Ptr(&h),
                        Arg::Ptr(&q8c),
                        Arg::Ptr(&q8s),
                        Arg::U32(hidden),
                        Arg::U32(head_m),
                    ],
                    Some(stream),
                )?;
                let variant = match q8_gemm::token_groups(head_m) {
                    1 => 0,
                    2 => 1,
                    3 | 4 => 2,
                    _ => 3,
                };
                let g =
                    q8_gemm::gemm_launch_config(hidden, *head_rows, head_m, [1, 2, 4, 8][variant])
                        .ok_or("q8 head launch")?;
                kernels.q8_gemm[variant].launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(codes),
                        Arg::Ptr(scales),
                        Arg::Ptr(&q8c),
                        Arg::Ptr(&q8s),
                        Arg::Ptr(&logits),
                        Arg::U32(hidden),
                        Arg::U32(*head_rows),
                        Arg::U32(head_m),
                    ],
                    Some(stream),
                )?;
            }
        }
        // the model's suppressed tokens out of every row the head answered, before any pick reads one (ABI 85)
        if let Some(mask) = suppressed.as_ref() {
            mask.apply(logits, head_m, stream)?;
        }
        Ok(())
    }
}

/// The shortest chunk the convolution takes parallel over its tokens (it needs at least `kernel` rows; the same bits).
const fn mixed_run_chunk_min() -> u32 {
    16
}

/// The rows `first..first + count` of a buffer of `floats` 4-byte values a row, as a launch argument.
#[track_caller]
pub(crate) fn rows_of(
    buffer: &DeviceBuffer,
    floats: usize,
    first: usize,
    count: usize,
) -> R<crate::driver::DeviceView<'_>> {
    buffer
        .view(first * floats * 4, count * floats * 4)
        .map_err(fail)
}

/// Channels of the recurrence's convolution (query, key and value streams).
pub(crate) const fn channels(shape: &EngineShape) -> u32 {
    2 * shape.key_heads * shape.width + shape.value_heads * shape.width
}

/// The buffers of a prompt chunk's recurrence ([`launch_delta_chunk`]).
pub(crate) struct DeltaChunkInputs<'a> {
    pub(crate) conv_out: Arg<'a>,
    pub(crate) z: Arg<'a>,
    pub(crate) alpha: Arg<'a>,
    pub(crate) beta: Arg<'a>,
    pub(crate) dt_bias: Arg<'a>,
    pub(crate) a: Arg<'a>,
    pub(crate) norm: Arg<'a>,
    pub(crate) state: Arg<'a>,
    pub(crate) slots: Arg<'a>,
    pub(crate) attended: Arg<'a>,
    /// The split launch's records, where the engine holds them ([`DeltaSplit`]).
    pub(crate) records: Option<&'a DeviceBuffer>,
}

/// **The prompt delta rule over one launch**: the group kernel ([`DeltaGroup`]) over `seats` seats of `tokens` rows each,
/// its groups 16 tokens from each seat's first row, the final rows written (or the raw rows, then `delta_finish_f32`
/// over the `seats * tokens` rows, where the table cuts the heads into parts). The arguments are those of today's fused
/// kernel, which reads the same buffers.
/// **Today's prompt kernels** (the per-token chain over a pass's rows): `delta_rule_chunk_f32` on sm_121a, the prepare,
/// chain and finish elsewhere; a BF16-stored state's prompt rule and the quality harness's comparison road.
fn prompt_chain_kernels(
    card: &Arc<Card>,
    t: Target,
    width: u32,
    format: recurrence::StateFormat,
    keep: &mut Vec<Arc<LoadedModule>>,
) -> R<DeltaChunk> {
    Ok(if t == Target::Sm121a {
        DeltaChunk::Fused(load_kernel(
            card,
            e(recurrence::delta_rule_chunk_f32_in(
                t,
                width,
                format,
                recurrence::OutputGate::Silu,
            ))?,
            keep,
        )?)
    } else {
        DeltaChunk::Split {
            prepare: load_kernel(card, e(recurrence::delta_prepare_f32(t, width))?, keep)?,
            chain: load_kernel(
                card,
                e(recurrence::delta_rule_chain_f32_in(t, width, format))?,
                keep,
            )?,
            finish: load_kernel(
                card,
                e(recurrence::delta_finish_f32(
                    t,
                    width,
                    recurrence::OutputGate::Silu,
                ))?,
                keep,
            )?,
        }
    })
}

pub(crate) fn launch_delta_group(
    group: &DeltaGroup,
    shape: &EngineShape,
    io: &DeltaChunkInputs<'_>,
    seats: u32,
    tokens: u32,
    stream: &Stream,
) -> R<()> {
    let EngineShape {
        eps,
        width,
        key_heads,
        value_heads,
        ..
    } = *shape;
    let values = [
        Arg::U32(value_heads),
        Arg::U32(key_heads),
        Arg::U32(seats),
        Arg::U32(tokens),
        Arg::U32(coefficient_rows(shape)),
        f(eps),
        f(1.0 / (width as f32).sqrt()),
    ];
    let buffers = [
        io.conv_out,
        io.z,
        io.alpha,
        io.beta,
        io.dt_bias,
        io.a,
        io.norm,
        io.state,
        io.slots,
        io.attended,
    ];
    // the split launch where the pass's records fit the buffer; the one kernel otherwise (the same bits)
    let groups = tokens.div_ceil(tenta_schedule::DELTA_GROUP_TOKENS as u32);
    let need = u64::from(seats)
        * u64::from(groups)
        * u64::from(value_heads)
        * u64::from(delta_group::delta_group_record_bytes(group.format));
    let split = group
        .split
        .as_ref()
        .zip(io.records.filter(|records| need <= records.len() as u64));
    if let Some((split, records)) = split {
        let args: Vec<Arg<'_>> = buffers
            .into_iter()
            .chain([Arg::Ptr(records)])
            .chain(values)
            .collect();
        let p = delta_group::delta_group_products_launch_config(
            group.format,
            seats,
            value_heads,
            groups,
            split.multiprocessors,
        )
        .ok_or("delta products launch")?;
        split
            .products
            .launch(p.grid, p.block, p.dynamic_shared_bytes, &args, Some(stream))?;
        let c = delta_group::delta_group_chain_launch_config(
            group.format,
            seats,
            value_heads,
            group.parts,
            group.output,
        )
        .ok_or("delta chain launch")?;
        split
            .chain
            .launch(c.grid, c.block, c.dynamic_shared_bytes, &args, Some(stream))?;
    } else {
        let d = delta_group::delta_group_launch_config(
            group.format,
            seats,
            value_heads,
            group.parts,
            group.output,
        )
        .ok_or("delta group launch")?;
        let args: Vec<Arg<'_>> = buffers.into_iter().chain(values).collect();
        group
            .kernel
            .launch(d.grid, d.block, d.dynamic_shared_bytes, &args, Some(stream))?;
    }
    if let Some(finish) = &group.finish {
        let c = recurrence::delta_finish_launch_config(seats * tokens, value_heads, width)
            .ok_or("delta launch")?;
        finish.launch(
            c.grid,
            c.block,
            0,
            &[io.z, io.norm, io.attended, Arg::U32(value_heads), f(eps)],
            Some(stream),
        )?;
    }
    Ok(())
}

/// **The prompt rule with its convolution fused** ([`DeltaGroup::conv`]): [`launch_delta_group`]'s one kernel over the
/// raw rows in `io.conv_out` (the inputs before the convolution, `mixed`), with `(window, weights, from_window)`: the
/// three inputs before a seat's first row are its window's where `from_window`, else the rows before the launch's in
/// `mixed` (a later launch of one seat's segments). The window is not written: the caller commits it after.
fn launch_delta_group_conv(
    kernel: &Function,
    shape: &EngineShape,
    io: &DeltaChunkInputs<'_>,
    (window, weights, from_window): (Arg<'_>, Arg<'_>, bool),
    seats: u32,
    tokens: u32,
    stream: &Stream,
) -> R<()> {
    let EngineShape {
        eps,
        width,
        key_heads,
        value_heads,
        ..
    } = *shape;
    let d = delta_group::delta_group_conv_launch_config(
        recurrence::StateFormat::F16,
        seats,
        tokens,
        value_heads,
    )
    .ok_or("delta group launch")?;
    kernel.launch(
        d.grid,
        d.block,
        d.dynamic_shared_bytes,
        &[
            io.conv_out,
            io.z,
            io.alpha,
            io.beta,
            io.dt_bias,
            io.a,
            io.norm,
            io.state,
            io.slots,
            io.attended,
            window,
            weights,
            Arg::U32(value_heads),
            Arg::U32(key_heads),
            Arg::U32(seats),
            Arg::U32(tokens),
            Arg::U32(coefficient_rows(shape)),
            Arg::U32(u32::from(from_window)),
            f(eps),
            f(1.0 / (width as f32).sqrt()),
        ],
        Some(stream),
    )?;
    Ok(())
}

/// The prompt recurrence of `seats` seats of `tokens` rows each: the group form ([`launch_delta_group`]), or under the
/// diagnostic [`Engine::set_prompt_delta_chain`] today's kernels, as the one-token kernel would run it row by row (the
/// parts that do not depend on the state, `conv_out` and `alpha`/`beta` replaced in place; the state's chain; the
/// output norm and gate).
fn launch_delta_chunk(
    kernels: &Kernels,
    shape: &EngineShape,
    io: &DeltaChunkInputs<'_>,
    seats: u32,
    tokens: u32,
    stream: &Stream,
) -> R<()> {
    let EngineShape {
        eps,
        width,
        key_heads,
        value_heads,
        ..
    } = *shape;
    let (prepare_k, chain_k, finish_k) = match &kernels.delta_chunk {
        None => {
            let group = kernels
                .delta_group
                .as_ref()
                .ok_or("a prompt delta rule: no group kernel and no chain")?;
            return launch_delta_group(group, shape, io, seats, tokens, stream);
        }
        Some(DeltaChunk::Split {
            prepare,
            chain,
            finish,
        }) => (prepare, chain, finish),
        Some(DeltaChunk::Fused(fused)) => {
            let d =
                recurrence::delta_launch_config(seats, value_heads, width).ok_or("delta launch")?;
            fused.launch(
                d.grid,
                d.block,
                0,
                &[
                    io.conv_out,
                    io.z,
                    io.alpha,
                    io.beta,
                    io.dt_bias,
                    io.a,
                    io.norm,
                    io.state,
                    io.slots,
                    io.attended,
                    Arg::U32(value_heads),
                    Arg::U32(key_heads),
                    Arg::U32(seats),
                    Arg::U32(tokens),
                    Arg::U32(coefficient_rows(shape)),
                    f(eps),
                    f(1.0 / (width as f32).sqrt()),
                ],
                Some(stream),
            )?;
            return Ok(());
        }
    };
    let rows = seats * tokens;
    let prepare =
        recurrence::delta_prepare_launch_config(rows, key_heads, width).ok_or("delta launch")?;
    prepare_k.launch(
        prepare.grid,
        prepare.block,
        0,
        &[
            io.conv_out,
            io.alpha,
            io.beta,
            io.dt_bias,
            io.a,
            Arg::U32(value_heads),
            Arg::U32(key_heads),
            Arg::U32(coefficient_rows(shape)),
            f(eps),
            f(1.0 / (width as f32).sqrt()),
        ],
        Some(stream),
    )?;
    let chain =
        recurrence::delta_chain_launch_config(seats, value_heads, width).ok_or("delta launch")?;
    chain_k.launch(
        chain.grid,
        chain.block,
        0,
        &[
            io.conv_out,
            io.alpha,
            io.beta,
            io.state,
            io.slots,
            io.attended,
            Arg::U32(value_heads),
            Arg::U32(key_heads),
            Arg::U32(tokens),
            Arg::U32(coefficient_rows(shape)),
        ],
        Some(stream),
    )?;
    let finish =
        recurrence::delta_finish_launch_config(rows, value_heads, width).ok_or("delta launch")?;
    finish_k.launch(
        finish.grid,
        finish.block,
        0,
        &[io.z, io.norm, io.attended, Arg::U32(value_heads), f(eps)],
        Some(stream),
    )?;
    Ok(())
}

/// The buffers of a lone seat's prompt pass whose recurrence [`launch_delta_segments`] runs.
struct DeltaRows<'a> {
    conv_out: &'a DeviceBuffer,
    z: &'a DeviceBuffer,
    alpha: &'a DeviceBuffer,
    beta: &'a DeviceBuffer,
    attended: &'a DeviceBuffer,
    slots: &'a DeviceBuffer,
    dt_bias: &'a DeviceBuffer,
    a: &'a DeviceBuffer,
    norm: &'a DeviceBuffer,
    state: &'a DeviceBuffer,
    records: Option<&'a DeviceBuffer>,
}

/// [`launch_delta_chunk`] for one seat's `tokens` rows with the state's chain cut into launches of `segment` rows
/// (the last launch holds what is left of `tokens`), the state carried between them in place: the arithmetic of consecutive passes of
/// `segment` rows, which is the whole pass's too (a chunk's bits do not depend on how its tokens are cut into
/// launches). Under the group form `segment` is a multiple of 16 (`INTERIOR_GRID`), so every launch starts on a group
/// origin, and the state between launches is the stored state the kernel rounds at every group's end anyway: the
/// launches give the one launch's bits. `between(rows)` is called after the launch that ends `rows` rows into the pass, for each but the last:
/// the state in the seat then is the state at that boundary. Under `fused` (the convolution's kernel, the raw rows, the
/// window and the weights) each launch reads its raw rows and the first takes its halo from the window, every later one
/// from the rows before it: the window is not written here.
#[allow(clippy::too_many_arguments)]
fn launch_delta_segments(
    kernels: &Kernels,
    shape: &EngineShape,
    io: &DeltaRows<'_>,
    tokens: u32,
    segment: u32,
    fused: Option<(&Function, &DeviceBuffer, &DeviceBuffer, &DeviceBuffer)>,
    stream: &Stream,
    mut between: impl FnMut(u32) -> R<()>,
) -> R<()> {
    let EngineShape {
        eps,
        width,
        key_heads,
        value_heads,
        ..
    } = *shape;
    let channels = channels(shape) as usize;
    let inner = (value_heads * width) as usize;
    let coefficients = coefficient_rows(shape) as usize;
    let scale = 1.0 / (width as f32).sqrt();
    let rows_at = |first: u32| -> R<[crate::driver::DeviceView<'_>; 5]> {
        let (first, count) = (first as usize, segment.min(tokens - first) as usize);
        Ok([
            rows_of(io.conv_out, channels, first, count)?,
            rows_of(io.z, inner, first, count)?,
            rows_of(io.alpha, coefficients, first, count)?,
            rows_of(io.beta, coefficients, first, count)?,
            rows_of(io.attended, inner, first, count)?,
        ])
    };
    match &kernels.delta_chunk {
        None => {
            if !segment.is_multiple_of(tenta_schedule::DELTA_GROUP_TOKENS as u32) {
                return Err(
                    "a segment off the delta rule's groups: its launches would answer other bits"
                        .into(),
                );
            }
            let mut first = 0;
            while first < tokens {
                let [conv_out, z, alpha, beta, attended] = rows_at(first)?;
                let count = segment.min(tokens - first);
                // the fused convolution reads the segment's raw rows
                let raw = fused
                    .map(|(_, mixed, _, _)| {
                        rows_of(mixed, channels, first as usize, count as usize)
                    })
                    .transpose()?;
                let inputs = DeltaChunkInputs {
                    conv_out: Arg::View(raw.as_ref().unwrap_or(&conv_out)),
                    z: Arg::View(&z),
                    alpha: Arg::View(&alpha),
                    beta: Arg::View(&beta),
                    dt_bias: Arg::Ptr(io.dt_bias),
                    a: Arg::Ptr(io.a),
                    norm: Arg::Ptr(io.norm),
                    state: Arg::Ptr(io.state),
                    slots: Arg::Ptr(io.slots),
                    attended: Arg::View(&attended),
                    records: io.records,
                };
                if let Some((kernel, _, window, weights)) = fused {
                    launch_delta_group_conv(
                        kernel,
                        shape,
                        &inputs,
                        (Arg::Ptr(window), Arg::Ptr(weights), first == 0),
                        1,
                        count,
                        stream,
                    )?;
                } else {
                    launch_delta_group(
                        kernels
                            .delta_group
                            .as_ref()
                            .ok_or("a prompt delta rule: no group kernel and no chain")?,
                        shape,
                        &inputs,
                        1,
                        count,
                        stream,
                    )?;
                }
                first += segment;
                if first < tokens {
                    between(first)?;
                }
            }
        }
        Some(DeltaChunk::Fused(fused)) => {
            let d = recurrence::delta_launch_config(1, value_heads, width).ok_or("delta launch")?;
            let mut first = 0;
            while first < tokens {
                let [conv_out, z, alpha, beta, attended] = rows_at(first)?;
                fused.launch(
                    d.grid,
                    d.block,
                    0,
                    &[
                        Arg::View(&conv_out),
                        Arg::View(&z),
                        Arg::View(&alpha),
                        Arg::View(&beta),
                        Arg::Ptr(io.dt_bias),
                        Arg::Ptr(io.a),
                        Arg::Ptr(io.norm),
                        Arg::Ptr(io.state),
                        Arg::Ptr(io.slots),
                        Arg::View(&attended),
                        Arg::U32(value_heads),
                        Arg::U32(key_heads),
                        Arg::U32(1),
                        Arg::U32(segment.min(tokens - first)),
                        Arg::U32(coefficient_rows(shape)),
                        f(eps),
                        f(scale),
                    ],
                    Some(stream),
                )?;
                first += segment;
                if first < tokens {
                    between(first)?;
                }
            }
        }
        Some(DeltaChunk::Split {
            prepare,
            chain,
            finish,
        }) => {
            // the parts that do not depend on the state run once over every row, the finish too
            let prepare_c = recurrence::delta_prepare_launch_config(tokens, key_heads, width)
                .ok_or("delta launch")?;
            prepare.launch(
                prepare_c.grid,
                prepare_c.block,
                0,
                &[
                    Arg::Ptr(io.conv_out),
                    Arg::Ptr(io.alpha),
                    Arg::Ptr(io.beta),
                    Arg::Ptr(io.dt_bias),
                    Arg::Ptr(io.a),
                    Arg::U32(value_heads),
                    Arg::U32(key_heads),
                    Arg::U32(coefficient_rows(shape)),
                    f(eps),
                    f(scale),
                ],
                Some(stream),
            )?;
            let chain_c = recurrence::delta_chain_launch_config(1, value_heads, width)
                .ok_or("delta launch")?;
            let mut first = 0;
            while first < tokens {
                let [conv_out, _, alpha, beta, attended] = rows_at(first)?;
                chain.launch(
                    chain_c.grid,
                    chain_c.block,
                    0,
                    &[
                        Arg::View(&conv_out),
                        Arg::View(&alpha),
                        Arg::View(&beta),
                        Arg::Ptr(io.state),
                        Arg::Ptr(io.slots),
                        Arg::View(&attended),
                        Arg::U32(value_heads),
                        Arg::U32(key_heads),
                        Arg::U32(segment.min(tokens - first)),
                        Arg::U32(coefficient_rows(shape)),
                    ],
                    Some(stream),
                )?;
                first += segment;
                if first < tokens {
                    between(first)?;
                }
            }
            let finish_c = recurrence::delta_finish_launch_config(tokens, value_heads, width)
                .ok_or("delta launch")?;
            finish.launch(
                finish_c.grid,
                finish_c.block,
                0,
                &[
                    Arg::Ptr(io.z),
                    Arg::Ptr(io.norm),
                    Arg::Ptr(io.attended),
                    Arg::U32(value_heads),
                    f(eps),
                ],
                Some(stream),
            )?;
        }
    }
    Ok(())
}

/// Rows of the recurrence's `ssm_alpha` and `ssm_beta` products: the value heads in whole 16-row tiles (the value
/// heads themselves on one card; a rank's share padded with zero rows).
pub(crate) const fn coefficient_rows(shape: &EngineShape) -> u32 {
    shape.value_heads.next_multiple_of(16)
}

/// **The contractions the FP8 activation codes get a tensor map for** (`Buffers::f8c_maps`, sm_121a): every distinct
/// product width that is a whole number of 128-code stages and no wider than the codes' buffer, one map each, uploaded
/// as a step buffer and priced among them ([`EngineShape::step_buffer_sizes`]).
fn fp8_map_widths(shape: &EngineShape) -> Vec<u32> {
    let widest = widest_k(shape);
    let mut widths = vec![
        shape.hidden,
        shape.q_heads * shape.head_dim,
        shape.value_heads * shape.width,
        shape.feed_forward,
    ];
    widths.retain(|k| *k > 0 && k.is_multiple_of(128) && *k <= widest);
    widths.sort_unstable();
    widths.dedup();
    widths
}

/// The widest contraction of any product, which the quantised and decoded activations are sized for: the
/// feed-forward on one card, the hidden width on a rank whose feed-forward share is narrower.
const fn widest_k(shape: &EngineShape) -> u32 {
    let attention = shape.q_heads * shape.head_dim;
    let inner = shape.value_heads * shape.width;
    let mut widest = shape.feed_forward;
    if shape.hidden > widest {
        widest = shape.hidden;
    }
    if attention > widest {
        widest = attention;
    }
    if inner > widest {
        widest = inner;
    }
    widest
}

impl EngineShape {
    /// Whether the shape is a plain attention-and-feed-forward model (the dense engine's, `amd-dense-native`): every layer
    /// caches keys and values and there is no recurrence.
    #[must_use]
    pub const fn is_dense(&self) -> bool {
        self.interval == 1
            && self.width == 0
            && self.key_heads == 0
            && self.value_heads == 0
            && self.taps == 0
    }

    /// The dense engine's shape of a [`Self::is_dense`] shape.
    #[must_use]
    pub const fn dense(&self) -> crate::dense::DenseShape {
        crate::dense::DenseShape {
            layers: self.layers,
            hidden: self.hidden,
            q_heads: self.q_heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            rope_base: self.rope_base,
            eps: self.eps,
            feed_forward: self.feed_forward,
            vocabulary: self.vocabulary,
        }
    }

    /// The shape of the dense engine's `shape` ([`Self::dense`]'s inverse).
    #[must_use]
    pub const fn of_dense(shape: &crate::dense::DenseShape) -> Self {
        Self {
            layers: shape.layers,
            hidden: shape.hidden,
            q_heads: shape.q_heads,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            rotary_dim: shape.head_dim as usize,
            rope_base: shape.rope_base,
            eps: shape.eps,
            width: 0,
            key_heads: 0,
            value_heads: 0,
            taps: 0,
            interval: 1,
            vocabulary: shape.vocabulary,
            feed_forward: shape.feed_forward,
        }
    }

    /// Layers that cache keys and values (one in every `interval`).
    #[must_use]
    pub const fn attention_layers(&self) -> usize {
        self.layers / self.interval
    }

    /// Bytes one pool block of one cached layer costs, keys and values together (f16).
    #[must_use]
    pub const fn kv_block_bytes_per_layer(&self) -> u64 {
        2 * (self.kv_heads * CUDA_POOL_BLOCK_POSITIONS * self.head_dim) as u64 * 2
    }

    /// Bytes of one seat's recurrent state and convolution window over all recurrent layers.
    #[must_use]
    pub const fn seat_state_bytes(&self) -> u64 {
        let per_layer =
            (self.value_heads * self.width * self.width + self.taps * channels(self)) as u64 * 4;
        per_layer * (self.layers - self.attention_layers()) as u64
    }

    /// Bytes of the step buffers one row of a step needs (activations and quantised copies; the logits are kept for
    /// [`EngineLimits::logit_rows`] rows only).
    #[must_use]
    pub const fn row_bytes(&self) -> u64 {
        let hidden = self.hidden as u64;
        let channels = channels(self) as u64;
        let inner = (self.value_heads * self.width) as u64;
        let qd = (self.q_heads * self.head_dim) as u64;
        let kv = (self.kv_heads * self.head_dim) as u64;
        let big = self.feed_forward as u64;
        let floats = 4 * hidden
            + 2 * channels
            + 2 * inner
            + 2 * coefficient_rows(self) as u64
            + 3 * big
            + 2 * qd
            + 2 * qd
            + 2 * kv
            + 2 * qd;
        let widest = widest_k(self) as u64;
        // the FP8 products' activation codes and token scales (`f8c`, `f8s`), the head's input rounded to BF16 (`head_x`)
        floats * 4
            + widest / 2
            + widest / 16
            + 3 * widest
            + widest / 4
            + 32
            + 2 * hidden
            + 32 * coefficient_rows(self) as u64
    }

    /// One seat's recurrent state with the matrices stored in `state_value_bytes` bytes a value (the convolution taps
    /// stay `f32`).
    #[must_use]
    pub fn seat_state_bytes_in(&self, state_value_bytes: u32) -> u64 {
        let per_layer = (self.value_heads * self.width * self.width) as u64
            * state_value_bytes as u64
            + (self.taps * channels(self)) as u64 * 4;
        per_layer * (self.layers - self.attention_layers()) as u64
    }

    /// [`Self::working_bytes_in`] under a pool mode (the memory plan of 2026-11-14, section 3.2 and the host's contract 3):
    /// [`PoolMode::Seats`] is the figure above, byte for byte (every state page and every verify lane of the asked seats
    /// priced); [`PoolMode::OneBudget`] leaves out a sequence's record, its state page (taken from the pool's one budget at
    /// `acquire_seat`), so what still grows with the asked seats is the block table an id holds, `seats x max_blocks x 4`
    /// bytes, priced at the asked id bound. The verify lanes stay priced: the seal allocates them whole beside the pool
    /// (1,107,296,256 B for 8 lanes of the 27B with DFlash 2 on the 3090; left out, the 4090's default start was refused
    /// after its load, 1.9 GB past its ceiling), their count the plan's `verify-lanes`, never the seats.
    #[must_use]
    pub(crate) fn working_bytes_in_mode(
        &self,
        limits: &EngineLimits,
        state_value_bytes: u32,
        (mode, target, weights): (PoolMode, Option<Target>, GraphWeights),
        integrated: bool,
    ) -> u64 {
        let parts = self.working_parts(
            limits,
            state_value_bytes,
            (mode, target, weights),
            integrated,
        );
        parts.pass_scratch.iter().chain(&parts.graphs).sum()
    }

    /// **The bytes of every step buffer the hybrid engine's build allocates** for `limits` on a card of `target` (`None`:
    /// the widest of every target's): the step rows' buffers, the attention's flash work, the logits rows, the BF16
    /// product's parts, the MXFP4 activations of an `mma` card, the rotary tables, the sampled pick's parameters and records
    /// and the interior staging, each as its
    /// build asks it ([`held`] prices them as the build lays them out).
    #[must_use]
    pub fn step_buffer_sizes(
        &self,
        limits: &EngineLimits,
        target: Option<Target>,
        state_value_bytes: u32,
    ) -> Vec<u64> {
        let rows = limits.max_rows as u64;
        let (hidden, big, widest) = (
            self.hidden as u64,
            self.feed_forward as u64,
            widest_k(self) as u64,
        );
        let (channels, coefficients) = (channels(self) as u64, coefficient_rows(self) as u64);
        let inner = (self.value_heads * self.width) as u64;
        let qd = (self.q_heads * self.head_dim) as u64;
        let kv = (self.kv_heads * self.head_dim) as u64;
        let floats = |n: u64| n * 4 * rows;
        let flash = target.map_or_else(
            || flash_decode_bytes(self.head_dim, self.q_heads, self.kv_heads, limits),
            |target| {
                flash_decode_allocation(target, self.head_dim, self.q_heads, self.kv_heads, limits)
            },
        );
        let table = limits.max_blocks as u64
            * CUDA_POOL_BLOCK_POSITIONS as u64
            * (self.rotary_dim as u64 / 2)
            * 4;
        let mut sizes = vec![
            floats(hidden),
            floats(hidden),
            floats(hidden),
            floats(hidden),
            floats(hidden),
            widest / 2 * rows,
            widest / 16 * rows,
            widest * rows,
            widest / 8 * rows,
            widest * rows,
            rows * 4,
            widest * rows,
            widest / 8 * rows,
            widest / 8 * rows,
            floats(channels),
            floats(inner),
            floats(coefficients),
            floats(coefficients),
            floats(channels),
            floats(inner),
            floats(big),
            floats(big),
            floats(big),
            floats(2 * qd),
            floats(qd),
            floats(qd),
            floats(kv),
            floats(kv),
            floats(qd),
            flash,
            floats(qd),
            limits.logit_rows() as u64 * self.vocabulary as u64 * 4,
            16 * rows,
            16 * rows,
            4 * rows,
            4 * rows,
            4 * rows,
            4 * rows,
            4 * rows,
            4 * rows * limits.max_blocks as u64,
            2 * hidden * rows,
            bf16_gemm::SPLITS as u64 * 4 * coefficients * rows,
            parts_capacity(self, limits) as u64 * 4,
            table,
            table,
            (crate::emitter::kernels::sampled_pick::PARAMS_BYTES * limits.logit_rows()) as u64,
            (crate::emitter::kernels::sampled_pick::SAMPLED_RECORD_BYTES * limits.logit_rows())
                as u64,
        ];
        if target.is_none_or(|target| matches!(target, Target::Sm86 | Target::Sm89)) {
            sizes.extend([widest * rows, widest / 8 * rows]);
        }
        if target == Some(Target::Sm121a) {
            sizes.extend(
                fp8_map_widths(self)
                    .iter()
                    .map(|_| crate::emitter::kernels::q8_gemm::FP8_TENSOR_MAP_BYTES as u64),
            );
        }
        let records = self.delta_records_bytes(limits, target, state_value_bytes);
        if records > 0 {
            sizes.push(records);
        }
        let interior = self.interior_bytes(limits, state_value_bytes);
        if interior > 0 {
            sizes.push(interior);
        }
        sizes
    }

    /// **The engine's card allocations beside its weights and the pool, by the part ABI 51 names each under** (the
    /// memory contract's C6, priced by the shared model, ADR-0069 step 7): the pass scratch is the widest pass's
    /// buffers (the step buffers as the build lays them out, [`held::held_allocations`], the verify lanes' one
    /// allocation, the image rows a tower's attach allocates) and, in a pool of seats, the scratch block past each
    /// cached layer's pool and every recurrent layer's state pages and window pages (two allocations a layer, every
    /// page of the pool in each; under one byte budget those are records of `P` and the pool's mapped granules hold the
    /// scratch block); the graphs are the decode graphs the seal records, one entry the set at its measured peak
    /// ([`Self::graph_bytes_on`]). The dense engine's buffers are one figure of its pass scratch until its build lists
    /// them.
    #[must_use]
    pub(crate) fn working_parts(
        &self,
        limits: &EngineLimits,
        state_value_bytes: u32,
        (mode, target, weights): (PoolMode, Option<Target>, GraphWeights),
        integrated: bool,
    ) -> tenta_pool_runtime::WorkingParts {
        if self.is_dense() {
            return tenta_pool_runtime::WorkingParts {
                pass_scratch: held::held_allocations(
                    self.dense().step_buffer_sizes(limits, target),
                    integrated,
                ),
                ..tenta_pool_runtime::WorkingParts::default()
            };
        }
        let mut sizes = self.step_buffer_sizes(limits, target, state_value_bytes);
        let kept = prompt_cut::kept_bytes(self, limits, mode == PoolMode::OneBudget);
        sizes.extend(Some(kept).filter(|bytes| *bytes > 0));
        let mut pass_scratch = held::held_allocations(sizes, integrated);
        // under one byte budget with the lanes records of `P` (ruling 3, `verify::VERIFY_LANES_ARE_RECORDS`, off) the
        // working set prices the saved sets and run arrays alone: every lane is a seat's record, priced by its seat
        let lanes = verify_working_bytes(
            self,
            limits.verify_lanes,
            limits.max_rows,
            state_value_bytes,
            VERIFY_LANES_ARE_RECORDS && mode == PoolMode::OneBudget,
        );
        let image = self.image_buffer_bytes(limits);
        pass_scratch.extend([lanes, image].into_iter().filter(|bytes| *bytes > 0));
        if mode == PoolMode::Seats {
            pass_scratch.push(self.kv_block_bytes_per_layer() * self.attention_layers() as u64);
            let pages = limits.pages() as u64;
            let window = pages * (self.taps * channels(self)) as u64 * 4;
            let state = pages
                * (self.value_heads * self.width * self.width) as u64
                * u64::from(state_value_bytes);
            for _ in 0..self.layers - self.attention_layers() {
                pass_scratch.extend([window, state].into_iter().filter(|bytes| *bytes > 0));
            }
        }
        tenta_pool_runtime::WorkingParts {
            pass_scratch,
            graphs: Some(self.graph_bytes_on(target, weights))
                .filter(|bytes| *bytes > 0)
                .into_iter()
                .collect(),
            ..tenta_pool_runtime::WorkingParts::default()
        }
    }

    /// **The page-locked host bytes a workspace's engine holds for `limits`** beside its block tables, every one a
    /// function of the pass's widths (no slope in the seats): the logits block the rows are read into (the hybrid engine's
    /// [`EngineLimits::logit_rows`] rows, the dense engine's every pass row, of the vocabulary's `f32`s: an upper bound
    /// where a trimmed head has fewer rows), the two pick staging buffers (16 bytes a pass row each) and the two row
    /// staging regions ([`crate::row_staging::region_bytes`], for a pool of `lanes` lanes) and the card transfer's two
    /// staging banks ([`tenta_pool_runtime::transfer::STREAM_BANKS`] of [`tenta_pool_runtime::transfer::STREAM_BANK_BYTES`]).
    /// Host memory, priced in the working set's `host_held_bytes`, never in its card bytes: the sum of
    /// [`Self::host_pinned_pieces`].
    #[must_use]
    pub fn host_pinned_bytes(&self, limits: &EngineLimits, lanes: usize) -> u64 {
        self.host_pinned_pieces(limits, lanes).iter().sum()
    }

    /// **The page-locked buffers of [`Self::host_pinned_bytes`], one entry a registration**: the logits block, the two pick
    /// staging buffers, the two row staging regions (a table row a lane of `lanes`) and each staging bank, in the whole
    /// host pages a registration takes ([`crate::driver::HOST_PAGE`]).
    #[must_use]
    pub fn host_pinned_pieces(&self, limits: &EngineLimits, lanes: usize) -> Vec<u64> {
        let logits = limits.logit_rows() as u64 * u64::from(self.vocabulary) * 4;
        let pick = 16 * limits.max_rows as u64;
        let staging =
            crate::row_staging::region_bytes(limits.max_rows, limits.max_blocks, lanes) as u64;
        let bank = tenta_pool_runtime::transfer::STREAM_BANK_BYTES as u64;
        [logits, pick, pick, staging, staging]
            .into_iter()
            .chain(std::iter::repeat_n(
                bank,
                tenta_pool_runtime::transfer::STREAM_BANKS,
            ))
            .map(|bytes| bytes.next_multiple_of(crate::driver::HOST_PAGE as u64))
            .collect()
    }

    /// **The block tables the ids hold**, `seats x max_blocks x 4` bytes of `u32` block ids: host memory (each step writes
    /// the rows it reads into the step's own card table, which is the pass scratch's); none for a dense engine.
    #[must_use]
    pub const fn id_table_bytes(&self, limits: &EngineLimits) -> u64 {
        if self.is_dense() {
            return 0;
        }
        limits.seats as u64 * limits.max_blocks as u64 * 4
    }

    /// Bytes the engine allocates outside the weights and the KV pool for `limits`, the recurrent state stored in
    /// `state_value_bytes` bytes a value: the step buffers, every state page and every verify lane in that width, the
    /// rotary table and the decode graphs the seal records ([`Self::graph_bytes`]).
    ///
    /// **Priced at a discrete card's allocation granule whatever the card**: its callers hold no card (a rank's
    /// placement, the pass-row choice, which takes a difference of two such figures) or print a figure beside the
    /// word's (the seat capacity's `working`, the out-of-memory sentence), so on a card that shares the host's memory
    /// it is past the word's price by under 2 MiB a step buffer (about 19 MB on the GB10's 27B), never under it.
    #[must_use]
    pub fn working_bytes_in(&self, limits: &EngineLimits, state_value_bytes: u32) -> u64 {
        self.working_bytes_in_mode(
            limits,
            state_value_bytes,
            (PoolMode::Seats, None, GraphWeights::KQuant),
            false,
        )
    }

    /// **The split prompt launch's records** ([`DeltaSplit`]): a widest pass's groups (`max_rows / 16`, one seat's)
    /// of the rank's value heads, a record each ([`delta_group::delta_group_record_bytes`]), where the table splits
    /// the launch for `target` (an `f32` state, four bytes a value); zero elsewhere. A pass of more groups takes the one
    /// kernel.
    #[must_use]
    pub fn delta_records_bytes(
        &self,
        limits: &EngineLimits,
        target: Option<Target>,
        state_value_bytes: u32,
    ) -> u64 {
        let format = recurrence::StateFormat::F32;
        // with no target named, the widest: sm_86's entry
        let split = state_value_bytes == 4
            && delta_group::delta_group_split(
                target.unwrap_or(Target::Sm86),
                format,
                self.value_heads,
            );
        if self.is_dense() || self.layers == self.attention_layers() || !split {
            return 0;
        }
        (limits.max_rows / tenta_schedule::DELTA_GROUP_TOKENS) as u64
            * u64::from(self.value_heads)
            * u64::from(delta_group::delta_group_record_bytes(format))
    }

    /// **The card memory of the staging of the snapshots inside a wide prompt pass** ([`Interior`]) for `limits`, the
    /// recurrent state stored in `state_value_bytes` bytes a value: a page for each boundary inside the widest pass and
    /// the slot-zero array; none for a dense engine or a pass narrower than 1,024 rows ([`INTERIOR_ROWS_FLOOR`]). A
    /// tensor-group rank allocates its
    /// share, which is this figure for the rank's shape.
    #[must_use]
    pub fn interior_bytes(&self, limits: &EngineLimits, state_value_bytes: u32) -> u64 {
        let boundaries = interior_boundaries(limits.max_rows) as u64;
        let deltas = (self.layers - self.attention_layers()) as u64;
        if self.is_dense() || boundaries == 0 || deltas == 0 {
            return 0;
        }
        let page = deltas
            * ((self.value_heads * self.width * self.width) as u64 * u64::from(state_value_bytes)
                + (self.taps * channels(self)) as u64 * 4);
        boundaries * page + INTERIOR_SLOT_BYTES as u64
    }

    /// Key splits of the half-probability prompt attention of a tensor-parallel rank over the longest window `limits` allows.
    #[must_use]
    pub fn split_count(&self, limits: &EngineLimits) -> u32 {
        paged_flash_split::split_count(
            (limits.max_blocks as u32).saturating_mul(CUDA_POOL_BLOCK_POSITIONS),
            paged_flash_split::PAGED_FLASH_SPLIT_POSITIONS,
        )
    }

    /// **Whether an engine of this shape holds the one-row tensor-core attention** (the heads [`flash_decode_plan`] is
    /// built for): its load refuses a shape without it, so every engine that serves holds it, and an engine that holds
    /// it never turns the half-probability prompt attention on ([`Engine::set_half_prompt_attention`] returns before it
    /// allocates anything; only the test-only `drop_one_row_attention` takes the attention away).
    #[must_use]
    pub const fn one_row_attention(&self) -> bool {
        paged_flash_decode::paged_flash_decode_supports(self.head_dim, self.q_heads, self.kv_heads)
    }

    /// **The split workspace a tensor-parallel rank of this shape allocates at `limits`**:
    /// [`Self::split_workspace_bytes`] for a rank without the one-row attention, which takes the key-split prompt
    /// attention, and none for one that holds it ([`Self::one_row_attention`], every rank that loads). The one figure a
    /// group's placement and its wide pass price, by the condition [`Engine::set_half_prompt_attention`] allocates by.
    #[must_use]
    pub fn split_workspace_held(&self, limits: &EngineLimits) -> usize {
        if self.one_row_attention() {
            0
        } else {
            self.split_workspace_bytes(limits)
        }
    }

    /// Bytes of the split workspace a tensor-parallel rank allocates when the half-probability prompt attention is on (its
    /// split kernel accumulates in single precision).
    #[must_use]
    pub fn split_workspace_bytes(&self, limits: &EngineLimits) -> usize {
        4 * paged_flash_split::split_workspace_floats(
            limits.max_rows,
            self.q_heads,
            self.head_dim,
            self.split_count(limits),
            paged_flash::AttentionAccumulate::F32,
        )
    }

    /// Bytes the engine allocates outside the weights and the KV pool for `limits`, the recurrent state stored as
    /// `f32`: [`Self::working_bytes_in`] for four-byte values (a tensor group's rank always stores it so).
    #[must_use]
    pub fn working_bytes(&self, limits: &EngineLimits) -> u64 {
        self.working_bytes_in(limits, 4)
    }

    /// **The card memory image input allocates when a tower is attached** (`Engine::prepare_images`): the image rows of one
    /// pass (half precision, `hidden` values a row), three position ids, the shifted rotary position and the substitution map
    /// a row. Charged by every hybrid engine whose rotary is the 64 channels the IMROPE sections cover (it is the attach that
    /// allocates, and a model cannot know whether a tower will attach, so it is counted whenever one can); zero for a dense
    /// engine. The decode graphs recorded for steps at shifted positions are not counted: they take what the graph margin
    /// leaves, as every graph does.
    #[must_use]
    pub fn image_buffer_bytes(&self, limits: &EngineLimits) -> u64 {
        if self.is_dense() || self.rotary_dim != 64 {
            return 0;
        }
        (2 * self.hidden as u64 + 20) * limits.max_rows as u64
    }

    /// **The card memory of the decode graphs the engine may hold** on one card: [`graph_budget_counts`] graphs of
    /// [`graph_bytes_of_nodes`] of this shape's measured node count in the drafter's pass ([`drafter_pass_graph_nodes`]:
    /// the one set holds the plain pass's padded counts or, with a drafter attached, as many of the drafter's pass's exact
    /// widths, so each graph is charged at the larger pass; none for a dense engine, which has no such charge). A rank of
    /// a tensor group holds more counts of more nodes; the difference is charged beside its exchange
    /// (`tp::exchange_bytes`). A fixed figure: it does not depend on the seats.
    #[must_use]
    pub fn graph_bytes(&self) -> u64 {
        self.warm_graph_bytes(1)
    }

    /// **[`Self::graph_bytes`] on a card of `target`**: the budget's graphs at their peak where the target's cards
    /// measured it ([`sm86_graph_bytes`] a graph on sm_86, whatever the weights; [`sm121a_graph_bytes`] on sm_121a, the
    /// row of the `weights` the graphs read), the estimate elsewhere.
    #[must_use]
    pub(crate) fn graph_bytes_on(&self, target: Option<Target>, weights: GraphWeights) -> u64 {
        if self.is_dense() {
            return 0;
        }
        match target {
            Some(Target::Sm86) => {
                let attention = self.attention_layers();
                graph_budget_counts(1) as u64
                    * sm86_graph_bytes(drafter_pass_graph_nodes(
                        self.layers - attention,
                        attention,
                        1,
                    ))
            }
            Some(Target::Sm121a) => {
                let attention = self.attention_layers();
                graph_budget_counts(1) as u64
                    * sm121a_graph_bytes(
                        drafter_pass_graph_nodes(self.layers - attention, attention, 1),
                        weights,
                    )
            }
            _ => self.graph_bytes(),
        }
    }

    /// [`Self::graph_bytes`] for a rank of a group of `ranks` (1: one card).
    #[must_use]
    pub fn warm_graph_bytes(&self, ranks: usize) -> u64 {
        if self.is_dense() {
            return 0;
        }
        let attention = self.attention_layers();
        let linear = self.layers - attention;
        let nodes = if ranks > 1 {
            decode_graph_nodes(linear, attention, ranks)
        } else {
            drafter_pass_graph_nodes(linear, attention, 1)
        };
        graph_budget_counts(ranks) as u64 * graph_bytes_of_nodes(nodes)
    }

    /// [`Self::warm_graph_bytes`] for a rank of a group of `ranks` stepping at `limits`: the counts the rank records
    /// (every count up to the seats, at most [`Self::warm_graph_bytes`]'s) and the spare ones, no more than the engine
    /// can hold.
    #[must_use]
    pub fn recorded_graph_bytes(&self, ranks: usize, limits: &EngineLimits) -> u64 {
        if ranks <= 1 || self.is_dense() || !graphs_enabled() {
            return self.warm_graph_bytes(ranks);
        }
        let attention = self.attention_layers();
        let nodes = decode_graph_nodes(self.layers - attention, attention, ranks);
        let counts =
            (group_warm_counts(limits).len() + GRAPH_SPARE_COUNTS).min(graph_budget_counts(ranks));
        counts as u64 * graph_bytes_of_nodes(nodes)
    }
}

#[cfg(test)]
mod tests {
    /// **The token buffer's dedupe is forgotten alone**: after the device is said to have written the token buffer the
    /// last token bytes equal nothing, so the same tokens are written again, while the positions, lengths, slots and
    /// block-table rows keep their copies.
    #[test]
    fn forgetting_the_device_written_ids_clears_the_token_copy_alone() {
        let mut last = LastRows {
            ids: vec![1, 0, 0, 0],
            pos: vec![2, 0, 0, 0],
            lens: vec![3, 0, 0, 0],
            slots: vec![4, 0, 0, 0],
            table: vec![5, 0, 0, 0],
            table_runs: None,
            next_table: Vec::new(),
        };
        let tokens = vec![1, 0, 0, 0];
        assert_eq!(last.ids, tokens, "the copy equals the tokens: no write");
        last.forget_ids();
        assert_ne!(last.ids, tokens, "the tokens are written again");
        assert_eq!(last.pos, [2, 0, 0, 0]);
        assert_eq!(last.lens, [3, 0, 0, 0]);
        assert_eq!(last.slots, [4, 0, 0, 0]);
        assert_eq!(last.table, [5, 0, 0, 0]);
    }

    /// **A block table is sent only when it changed, from buffers that are kept**: a first table is sent; the same bytes
    /// again are not; other bytes are, and then the same again are not; after a send that was refused even the bytes
    /// sent before it go again; and from the third table on every build reuses one of the two buffers of the writes
    /// before, so a pass of many rows allocates no table. **Mutation.** Keep the last bytes after a refused send, or leave the swap
    /// out (the last bytes never become the sent ones): this fails.
    #[test]
    fn a_block_table_is_sent_only_when_it_changed_from_kept_buffers() {
        let mut last = LastRows::default();
        let mut sent: Vec<Vec<u8>> = Vec::new();
        let runs = TableRuns::default();
        let mut write = |last: &mut LastRows, bytes: &[u8], refuse: bool| -> R<bool> {
            if !last.build_table(&runs, |table| table.extend_from_slice(bytes)) {
                return Ok(false);
            }
            last.send_table(runs.clone(), |table| {
                if refuse {
                    return Err(EngineError("refused".into()));
                }
                sent.push(table.to_vec());
                Ok(())
            })?;
            Ok(true)
        };
        let (a, b) = (vec![1u8; 4096], vec![2u8; 4096]);
        assert_eq!(
            write(&mut last, &a, false).ok(),
            Some(true),
            "the first table"
        );
        assert_eq!(write(&mut last, &a, false).ok(), Some(false), "unchanged");
        assert_eq!(write(&mut last, &b, false).ok(), Some(true), "changed");
        let buffers = [last.table.as_ptr(), last.next_table.as_ptr()];
        assert_eq!(
            write(&mut last, &b, false).ok(),
            Some(false),
            "unchanged again"
        );
        assert_eq!(
            write(&mut last, &a, false).ok(),
            Some(true),
            "changed again"
        );
        assert!(
            buffers.contains(&last.table.as_ptr()) && buffers.contains(&last.next_table.as_ptr()),
            "the table was built in a kept buffer"
        );
        assert!(write(&mut last, &b, true).is_err(), "a refused send");
        assert_eq!(
            write(&mut last, &a, false).ok(),
            Some(true),
            "after a refused send the card's table is unknown: the last bytes sent go again"
        );
        assert_eq!(sent, [a.clone(), b, a.clone(), a]);
    }

    #[test]
    fn narrow_decode_products_take_the_chained_kernel() {
        let chained = kquant_chained;
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            assert!(chained(target, WeightKind::Q4K, 2560, 1024, 1));
            assert!(chained(target, WeightKind::Q4K, 2560, 1024, 16));
            assert!(!chained(target, WeightKind::Q4K, 2560, 1024, 17));
            assert!(chained(target, WeightKind::Q4K, 2560, 2032, 16));
            assert!(!chained(target, WeightKind::Q4K, 2560, 2048, 16));
        }
        // a long contraction of at most 160 tiles for at most eight tokens, on sm_86 only
        assert!(chained(Target::Sm86, WeightKind::Q4K, 9216, 2560, 1));
        assert!(chained(Target::Sm86, WeightKind::Q6K, 9216, 2560, 8));
        assert!(chained(Target::Sm86, WeightKind::Q5K, 4096, 2560, 8));
        assert!(chained(Target::Sm86, WeightKind::Q4K, 6144, 2048, 8));
        assert!(!chained(Target::Sm86, WeightKind::Q4K, 4096, 2560, 1));
        assert!(!chained(Target::Sm86, WeightKind::Q4K, 9216, 2560, 9));
        assert!(!chained(Target::Sm86, WeightKind::Q4K, 17408, 5120, 1));
        assert!(!chained(Target::Sm86, WeightKind::Q4K, 2560, 4096, 1));
        assert!(!chained(Target::Sm89, WeightKind::Q4K, 9216, 2560, 1));
        assert!(!chained(Target::Sm121a, WeightKind::Q6K, 9216, 2560, 1));
    }

    use super::*;

    /// **A prompt pass's product of few blocks is cut in two on a card of many multiprocessors, and the 64-token tile
    /// is kept for the cards it was measured on** (RTX 4090, 128 multiprocessors, against the RTX 3090's 82): the
    /// down product of the 27B (5,120 rows, 320 blocks of 32 tokens) at 256 rows runs `PromptParts`, the 17,408-row
    /// gate and up products and the 6,144-row ones (more blocks) stay `Tiled`, a pass of 512 rows or a card of 82
    /// multiprocessors never cut.
    #[test]
    fn a_prompt_product_of_few_blocks_is_cut_in_two_on_a_card_of_many_multiprocessors() {
        let pieces = mxfp4_gemm_s8::CANONICAL_PIECES;
        let width = 6144;
        assert_eq!(
            s8_product_cut(5120, 256, 128, pieces, width),
            S8Product::PromptParts
        );
        assert_eq!(
            s8_product_cut(6144, 256, 128, pieces, width),
            S8Product::Tiled(8)
        );
        // wider than the cut buffers hold
        assert_eq!(
            s8_product_cut(17_408, 256, 128, pieces, width),
            S8Product::Tiled(8)
        );
        // a pass of 512 rows, and a card of 82 multiprocessors
        assert_eq!(
            s8_product_cut(5120, 512, 128, pieces, width),
            S8Product::Tiled(8)
        );
        assert_eq!(
            s8_product_cut(5120, 256, 82, pieces, width),
            S8Product::Tiled(8)
        );
        // a rank's slice of the contraction is never cut
        assert_eq!(
            s8_product_cut(5120, 256, 128, 4, width),
            S8Product::Tiled(8)
        );
    }

    /// **An embedding the host keeps is the file's rows, filled through the card**: Qwen3.5 0.8B cut with the host asked
    /// holds the embedding's raw rows in mapped host memory, byte for byte the file's, and its head
    /// (tied to those rows where the file has no `output.weight`) on the card.
    ///
    /// **Mutation.** Name the table on the card instead of the mapped pages: `mapped_host_bytes` is zero.
    #[test]
    #[ignore = "opens card 0 and reads Qwen3.5 0.8B"]
    fn an_embedding_the_host_keeps_is_the_files_rows() {
        let card = crate::driver::Driver::load().unwrap().open(0).unwrap();
        let path = tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf");
        let mut file = GgufFile::open(path).expect("the model file");
        let shape = Engine::shape_of(&file).expect("a hybrid shape");
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: 8,
            max_blocks: 8,
            max_rows: 8,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        keep_host_embedding_for_drafter(true);
        let engine =
            Engine::from_source(&card, &shape, &mut GgufSource(&mut file), limits, Some(1));
        keep_host_embedding_for_drafter(false);
        let engine = engine.expect("the engine");
        let raw = GgufSource(&mut file)
            .kquant("token_embd.weight")
            .expect("the rows")
            .raw;
        let (Table::Q6KRows(table) | Table::Q4K(table) | Table::Q5K(table)) = &engine.embedding
        else {
            panic!("a K-quant embedding");
        };
        assert!(
            table.mapped_host_bytes() >= raw.len(),
            "the table is mapped host pages"
        );
        let mut rows = vec![0_u8; raw.len()];
        table
            .alias(0, raw.len())
            .and_then(|whole| whole.read(&mut rows))
            .expect("the rows read back");
        assert!(rows == raw, "the host embedding is the file's rows");
    }

    /// The grid is the splits of the longest row at the effective split the kernels use: given another rule (the cap of
    /// another architecture) the grid follows it, so the rule keeps no copy of its own.
    #[test]
    fn the_flash_decode_grid_follows_the_effective_split_it_is_given() {
        let limits = EngineLimits {
            seats: 4,
            pool_blocks: 8_192,
            max_blocks: 8_192,
            max_rows: 8,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let plan = flash_decode_plan(Target::Sm86, 128, 32, 8, &limits).expect("a plan");
        let own = |kv_heads: u32, len: u32| {
            paged_flash_decode::paged_flash_decode_effective_split(Target::Sm86, kv_heads, len)
        };
        // the production rule is this function with the kernels' split
        for longest in [1, 300, 1_100, 4_096, 16_000, 100_000] {
            assert_eq!(
                flash_decode_grid(&plan, 8, longest),
                flash_decode_grid_by(&plan, 8, longest, own)
            );
        }
        // a rule of at most 8 splits a row (cap 8, base 256): the split doubles until the row fits
        let capped = |_kv: u32, len: u32| {
            let mut split = 256;
            while len.div_ceil(split) > 8 {
                split *= 2;
            }
            split
        };
        assert_eq!(flash_decode_grid_by(&plan, 8, 1_100, capped), 8);
        assert_eq!(flash_decode_grid_by(&plan, 8, 16_000, capped), 8);
        assert_eq!(flash_decode_grid_by(&plan, 8, 100, capped), 1);
        assert_ne!(
            flash_decode_grid_by(&plan, 8, 16_000, capped),
            flash_decode_grid_by(&plan, 8, 16_000, own),
            "the two rules differ at 16,000 positions"
        );
        // a constant 64-position split asks for a 256-split grid (capped by the plan's)
        let fine = |_kv: u32, _len: u32| 64;
        assert_eq!(
            flash_decode_grid_by(&plan, 8, 16_000, fine),
            256.min(plan.splits)
        );
    }

    /// The plan carries its architecture and the grid follows that architecture's own rule: on the GB10 (cap 8, base 256)
    /// a long row's grid is at most eight splits, where sm_86's rule asks for as many as the row has.
    #[test]
    fn the_flash_decode_grid_follows_the_plans_architecture() {
        let limits = EngineLimits {
            seats: 4,
            pool_blocks: 8_192,
            max_blocks: 8_192,
            max_rows: 8,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let gb10 = flash_decode_plan(Target::Sm121a, 128, 32, 8, &limits).expect("a plan");
        let ampere = flash_decode_plan(Target::Sm86, 128, 32, 8, &limits).expect("a plan");
        assert_eq!(gb10.target, Target::Sm121a);
        for longest in [1, 300, 1_100, 4_096, 16_000, 100_000] {
            assert!(flash_decode_grid(&gb10, 8, longest) <= 8, "{longest}");
        }
        assert_eq!(flash_decode_grid(&gb10, 8, 16_000), 8);
        assert!(flash_decode_grid(&ampere, 8, 16_000) > 8);
    }

    /// **No pass asks for more of the one-row attention's workspace than the load allocates, and the load allocates no more
    /// than it is priced at**: on every architecture, under either accumulation, for every pass width up to 1,024 rows, a
    /// mixed round's piece of 64, 128 and 256 prompt rows beside 0 to 32 decode rows among them. The pass and the load read
    /// the same figure a row ([`FlashDecodePlan::row_floats`]).
    ///
    /// **Mutation caught:** the GB10's allocation capped at the figure of sm_89's plan, whose splits fill less of the budget: a
    /// piece of 256 rows of Qwen3.8 27B asked 50,319,360 B of 50,069,760.
    #[test]
    fn every_pass_launches_within_the_workspace_the_load_is_priced_at() {
        let pieces = [64, 128, 256].map(|piece| [0, 1, 8, 31, 32].map(|riders| piece + riders));
        let mut failed_once = false;
        for target in Target::ALL {
            for (head_dim, q_heads, kv_heads) in [
                (128, 32, 8),
                (256, 8, 2),
                (256, 16, 2),
                (256, 16, 4),
                (256, 24, 4),
                (256, 24, 8),
                (128, 16, 2),
                (256, 6, 1),
            ] {
                for max_blocks in [128, 512, 2_048, 16_384, 65_536] {
                    for max_rows in [64, 256, 512, 1_024] {
                        for attention_accumulate in [
                            None,
                            Some(paged_flash::AttentionAccumulate::F16),
                            Some(paged_flash::AttentionAccumulate::F32),
                        ] {
                            let limits = EngineLimits {
                                seats: 32,
                                pool_blocks: max_blocks,
                                max_blocks,
                                max_rows,
                                verify_lanes: 0,
                                state_pages: 0,
                                attention_accumulate,
                            };
                            let model = (head_dim, q_heads, kv_heads);
                            let plan =
                                flash_decode_plan(target, head_dim, q_heads, kv_heads, &limits)
                                    .expect("a plan");
                            let held = flash_decode_allocation(
                                target, head_dim, q_heads, kv_heads, &limits,
                            );
                            let priced = flash_decode_bytes(head_dim, q_heads, kv_heads, &limits);
                            assert!(held <= priced, "{target:?} {model:?} {held} {priced}");
                            for rows in (1..=max_rows as u32).chain(pieces.into_iter().flatten()) {
                                let asked = plan.launch_floats(q_heads, head_dim, rows) as u64 * 4;
                                assert!(
                                    asked <= held,
                                    "{target:?} {model:?}, window {max_blocks} blocks, {rows} of {max_rows} rows: \
                                     {asked} B asked, {held} B held"
                                );
                                failed_once |= asked == 50_319_360;
                            }
                        }
                    }
                }
            }
        }
        assert!(failed_once, "the case that failed is among them");
    }

    /// The working set of the one-row attention is what it was with the old 48 MiB launch (the larger of the decode
    /// workspace and the prompt tile workspace in records of `f32` columns), whatever the window and the rows, while a
    /// launch of the widest plan carries eight rows or more; records of half columns carry the same rows a launch.
    #[test]
    fn a_launch_of_eight_rows_costs_the_working_set_nothing() {
        let old_bytes =
            |head_dim: u32, q_heads: u32, kv_heads: u32, limits: &EngineLimits| -> u64 {
                let plan = flash_decode_plan(Target::Sm89, head_dim, q_heads, kv_heads, limits)
                    .expect("a plan");
                let per_row = paged_flash_split::split_workspace_floats(
                    1,
                    q_heads,
                    head_dim,
                    plan.splits,
                    paged_flash::AttentionAccumulate::F32,
                ) as u64
                    * 4;
                let rows = (FLASH_DECODE_BUDGET_BYTES / per_row)
                    .max(1)
                    .min(limits.max_rows as u64);
                (rows * per_row).max(paged_flash_split::prompt_tile_all_heads_bytes(
                    q_heads,
                    head_dim,
                    plan.splits,
                    paged_flash::AttentionAccumulate::F32,
                ))
            };
        for (head_dim, q_heads, kv_heads) in [
            (128, 32, 8),
            (256, 16, 4),
            (256, 24, 4),
            (128, 16, 2),
            (256, 6, 1),
        ] {
            for max_blocks in [128, 512, 1_152, 2_048, 8_192, 16_384, 65_536] {
                for max_rows in [8, 64, 128, 256] {
                    let limits = EngineLimits {
                        seats: 4,
                        pool_blocks: max_blocks,
                        max_blocks,
                        max_rows,
                        verify_lanes: 0,
                        state_pages: 0,
                        attention_accumulate: None,
                    };
                    // sm_86 allocates the widest plan's figure, byte for byte,
                    assert_eq!(
                        flash_decode_allocation(Target::Sm86, head_dim, q_heads, kv_heads, &limits),
                        old_bytes(head_dim, q_heads, kv_heads, &limits),
                    );
                    // ... and a decode launch carries the same rows in records of half columns
                    let rows = |accumulate| {
                        let columns = EngineLimits {
                            attention_accumulate: Some(accumulate),
                            ..limits
                        };
                        flash_decode_plan(Target::Sm86, head_dim, q_heads, kv_heads, &columns)
                            .expect("a plan")
                            .rows
                    };
                    assert_eq!(
                        rows(paged_flash::AttentionAccumulate::F16),
                        rows(paged_flash::AttentionAccumulate::F32)
                    );
                }
            }
            let widest = EngineLimits {
                seats: 4,
                pool_blocks: 8_192,
                max_blocks: 8_192,
                max_rows: 256,
                verify_lanes: 0,
                state_pages: 0,
                attention_accumulate: None,
            };
            let plan = flash_decode_plan(Target::Sm86, head_dim, q_heads, kv_heads, &widest)
                .expect("a plan");
            assert!(
                plan.rows >= 8,
                "{q_heads}x{head_dim}: {} rows of {} splits",
                plan.rows,
                plan.splits
            );
        }
    }

    #[test]
    fn the_flash_decode_grid_is_the_longest_rows_and_never_the_windows() {
        let limits = |max_blocks: usize| EngineLimits {
            seats: 4,
            pool_blocks: 4 * max_blocks,
            max_blocks,
            max_rows: 8,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        for (head_dim, q_heads, kv_heads) in [(128, 32, 8), (128, 16, 4), (128, 16, 2), (256, 6, 1)]
        {
            let small =
                flash_decode_plan(Target::Sm86, head_dim, q_heads, kv_heads, &limits(2_048))
                    .expect("a plan");
            let large =
                flash_decode_plan(Target::Sm86, head_dim, q_heads, kv_heads, &limits(8_192))
                    .expect("a plan");
            let largest =
                flash_decode_plan(Target::Sm86, head_dim, q_heads, kv_heads, &limits(65_536))
                    .expect("a plan");
            assert!(small.splits <= large.splits);
            for longest in [
                1, 2, 63, 64, 65, 255, 256, 257, 1_000, 1_100, 4_096, 5_000, 20_000,
            ] {
                if longest > 2_048 * 16 {
                    continue;
                }
                let grid = flash_decode_grid(&small, kv_heads, longest);
                assert_eq!(
                    grid,
                    flash_decode_grid(&large, kv_heads, longest),
                    "{kv_heads} {longest}"
                );
                assert_eq!(
                    grid,
                    flash_decode_grid(&largest, kv_heads, longest),
                    "{kv_heads} {longest}"
                );
                let split = paged_flash_decode::paged_flash_decode_effective_split(
                    Target::Sm86,
                    kv_heads,
                    longest,
                );
                assert!(
                    grid >= longest.div_ceil(split),
                    "the grid holds the row's splits"
                );
                assert!(grid.is_power_of_two() || grid == small.splits);
                if longest <= 1_100 {
                    assert!(
                        grid < largest.splits,
                        "a short row launched the window's grid"
                    );
                }
            }
        }
    }

    /// **The one-row tensor-core attention splits a window into at most `paged_flash_decode_max_splits` splits** of the
    /// base split of the rank's key heads (a longer row doubles the split in the kernels) and carries as many rows a
    /// launch as its workspace budget holds.
    #[test]
    fn the_flash_decode_plan_follows_the_window() {
        let limits = |max_blocks: usize| EngineLimits {
            seats: 4,
            pool_blocks: max_blocks,
            max_blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        // a 2,048-position window: 8 splits of 256
        let plan = flash_decode_plan(Target::Sm86, 256, 24, 4, &limits(128)).expect("a plan");
        assert_eq!((plan.split, plan.splits), (256, 8));
        assert!(plan.rows >= 64);
        // 131,072 positions: 48 splits (192 blocks over 4 key heads); 262,144: still 48 (the kernels double the split of a
        // longer row)
        let plan = flash_decode_plan(Target::Sm86, 256, 24, 4, &limits(8192)).expect("a plan");
        assert_eq!((plan.split, plan.splits), (256, 48));
        let plan = flash_decode_plan(Target::Sm86, 256, 24, 4, &limits(16384)).expect("a plan");
        assert_eq!((plan.split, plan.splits), (256, 48));
        // eight rows of the widest plan are one launch
        assert!(plan.rows >= 8);
        let gb10 = flash_decode_plan(Target::Sm121a, 256, 24, 4, &limits(16384)).expect("a plan");
        assert_eq!(gb10.splits, 8);
        // a rank of one key head cuts finer, of two key heads in between, and its base does not move with the window
        let plan = flash_decode_plan(Target::Sm86, 256, 6, 1, &limits(128)).expect("a plan");
        assert_eq!((plan.split, plan.splits), (64, 32));
        let plan = flash_decode_plan(Target::Sm86, 256, 6, 1, &limits(8224)).expect("a plan");
        assert_eq!((plan.split, plan.splits), (64, 128));
        let plan = flash_decode_plan(Target::Sm86, 256, 12, 2, &limits(8224)).expect("a plan");
        assert_eq!((plan.split, plan.splits), (64, 64));
        // any row up to the window fits the grid of the plan at its own effective split, whatever the window
        for (q_heads, kv_heads) in [(6, 1), (12, 2), (24, 4)] {
            for max_blocks in [40, 2000, 8224, 16384] {
                let plan =
                    flash_decode_plan(Target::Sm86, 256, q_heads, kv_heads, &limits(max_blocks))
                        .expect("a plan");
                let window = max_blocks as u32 * CUDA_POOL_BLOCK_POSITIONS;
                for len in (1..=window).step_by(97).chain([window]) {
                    let split = paged_flash_decode::paged_flash_decode_effective_split(
                        Target::Sm86,
                        kv_heads,
                        len,
                    );
                    assert!(len.div_ceil(split) <= plan.splits, "{kv_heads} {len}");
                }
            }
        }
        // a model the kernel is not built for has no plan and no workspace
        assert!(flash_decode_plan(Target::Sm86, 72, 24, 4, &limits(128)).is_none());
        assert_eq!(flash_decode_bytes(72, 24, 4, &limits(128)), 0);
        assert!(flash_decode_bytes(256, 24, 4, &limits(128)) > 0);
    }

    /// **The host embedding is offered for a hybrid shape only.**
    #[test]
    fn the_host_embedding_offer_is_the_bf16_table_of_a_hybrid_shape() {
        assert_eq!(host_embedding_offer(248_320, 5120, false), 0);
        assert_eq!(
            host_embedding_offer(248_320, 5120, true),
            248_320 * 5120 * 2
        );
    }

    #[test]
    fn the_pipelined_fp4_products_take_the_prompt_passes_they_were_measured_on() {
        // whole 128-token tiles: the two-row-tile kernel; a long contraction only from 512 tokens (one row tile)
        assert_eq!(pipelined_for(5120, 256), Some(0));
        assert_eq!(pipelined_for(6144, 512), Some(0));
        assert_eq!(pipelined_for(17408, 512), Some(1));
        // 256 tokens of a long contraction, and passes of part-filled tiles: the 64-token K = 256 kernel
        assert_eq!(pipelined_for(17408, 256), Some(2));
        assert_eq!(pipelined_for(5120, 288), Some(2));
        assert_eq!(pipelined_for(5120, 129), Some(2));
        // a tail of more than 64 tokens takes the 128-token tile, a shorter one the 64-token tile
        assert_eq!(pipelined_for(5120, 630), Some(0));
        assert_eq!(pipelined_for(5120, 1000), Some(0));
        assert_eq!(pipelined_for(5120, 260), Some(2));
        assert_eq!(pipelined_for(5120, 400), Some(2));
        assert_eq!(pipelined_for(5120, 576), Some(2));
        assert_eq!(pipelined_for(17408, 630), Some(1));
        // short passes and contractions that are not a multiple of 256 keep the earlier kernels
        assert_eq!(pipelined_for(5120, 128), None);
        assert_eq!(pipelined_for(5120, 64), None);
        assert_eq!(pipelined_for(384, 200), None);
        for i in 0..PIPELINED.len() {
            assert!(pipelined_kernel(Target::Sm121a, i).is_ok());
        }
    }

    /// **The FP8 product's tile choice is the table of [`fp8_wide_for`]'s doc**, at its edges for the four kinds of
    /// product.
    #[test]
    fn the_fp8_wide_tile_is_chosen_by_its_table() {
        // (rows, attn_k, attn_gate, ssm_out, the down product): None the 64-token tile, else the stages' index
        let (two, three) = (Some(0), Some(1));
        for (m, narrow, short, long, down) in [
            (256, None, None, None, None),
            (384, None, None, None, None),
            (385, two, None, None, None),
            (448, two, None, None, None),
            (462, two, three, three, None),
            (512, two, three, three, None),
            (576, two, None, None, None),
            (640, two, three, three, None),
            (767, two, three, three, None),
            (768, two, two, two, two),
            (769, two, None, None, None),
            (1024, two, two, two, two),
        ] {
            assert_eq!(fp8_wide_for(5120, 1024, m), narrow, "{m} rows, attn_k");
            assert_eq!(fp8_wide_for(5120, 6144, m), short, "{m} rows, attn_gate");
            assert_eq!(fp8_wide_for(6144, 5120, m), long, "{m} rows, ssm_out");
            assert_eq!(fp8_wide_for(17408, 5120, m), down, "{m} rows, down");
        }
    }

    #[test]
    fn the_fused_feed_forward_takes_the_pipelined_passes_in_the_same_tile() {
        // the 27B's gate and up (5120 -> 17408): 128-token tiles where the products take them, else 64
        // (rows, gate and up, down)
        for (m, short, long) in [
            (8, false, false),
            (63, false, false),
            (64, true, true),
            (65, true, true),
            (127, true, true),
            (128, true, true),
            (129, false, false),
            (255, false, false),
            (256, false, false),
            (257, false, false),
            (320, false, false),
            (321, true, true),
            (384, false, false),
            (462, true, true),
            (511, true, true),
            (512, true, true),
            (513, true, true),
            (575, true, true),
            (576, true, true),
            (577, true, true),
            (1024, true, true),
        ] {
            assert_eq!(nvfp4_pipelined_for(5120, m), short, "{m} rows");
            assert_eq!(
                nvfp4_pipelined_for(17408, m),
                long,
                "{m} rows, the down product"
            );
        }
        assert!(!nvfp4_pipelined_for(5120 + 64, 1024));
        assert!(
            mxfp4_gemm::nvfp4_w4a4_gemm_pipelined(
                Target::Sm121a,
                NVFP4_PIPELINED.0,
                NVFP4_PIPELINED.1,
                NVFP4_PIPELINED.2
            )
            .is_ok()
        );
        assert_eq!(pipelined_fused_for(5120, 17408, 256), Some(0));
        assert_eq!(pipelined_fused_for(5120, 17408, 512), Some(0));
        assert_eq!(pipelined_fused_for(17408, 5120, 512), Some(0));
        assert_eq!(pipelined_fused_for(5120, 17408, 320), Some(1));
        assert_eq!(pipelined_fused_for(5120, 17408, 129), Some(1));
        // short passes keep the products and the quantiser, as do columns not a multiple of 64
        assert_eq!(pipelined_fused_for(5120, 17408, 128), None);
        assert_eq!(pipelined_fused_for(5120, 17408, 8), None);
        assert_eq!(pipelined_fused_for(5120, 17392, 256), None);
        for i in 0..PIPELINED_FUSED.len() {
            assert!(pipelined_fused_kernel(Target::Sm121a, i, false).is_ok());
        }
        assert!(mxfp4_gemm::launch_config_pipelined_silu(5120, 17392, 256, 128, 3, 2).is_err());
    }

    #[test]
    fn the_sm86_product_follows_the_rows_and_tokens() {
        // a 3090's 82 multiprocessors: prompt passes as before, decode steps by the rows and tokens
        assert_eq!(s8_product(17408, 33, 82), S8Product::Tiled(8));
        assert_eq!(s8_product(1024, 128, 82), S8Product::Narrow(4));
        assert_eq!(s8_product(17408, 1, 82), S8Product::Narrow(1));
        assert_eq!(s8_product(17408, 16, 82), S8Product::Narrow(2));
        assert_eq!(s8_product(17408, 17, 82), S8Product::Tiled(8));
        assert_eq!(s8_product(12288, 17, 82), S8Product::Narrow(3));
        assert_eq!(s8_product(12288, 20, 82), S8Product::Tiled(4));
        assert_eq!(s8_product(10240, 16, 82), S8Product::Tiled(8));
        assert_eq!(s8_product(5120, 24, 82), S8Product::Narrow(3));
        assert_eq!(s8_product(5120, 32, 82), S8Product::Tiled(4));
        assert_eq!(s8_product(2560, 32, 82), S8Product::Narrow(4));
        // the 27B's products cut into parts from 17 rows, one card's whole contractions no wider than 6144
        let cut = |n, m, pieces| s8_product_cut(n, m, 82, pieces, 6144);
        assert_eq!(cut(5120, 32, 8), S8Product::Parts(4));
        assert_eq!(cut(6144, 17, 8), S8Product::Parts(4));
        assert_eq!(cut(1024, 24, 8), S8Product::Parts(8));
        assert_eq!(cut(48, 32, 8), S8Product::Parts(8));
        assert_eq!(cut(5120, 16, 8), S8Product::Narrow(2));
        assert_eq!(cut(10240, 32, 8), s8_product(10240, 32, 82));
        assert_eq!(cut(5120, 33, 8), s8_product(5120, 33, 82));
        assert_eq!(
            cut(5120, 32, 4),
            S8Product::Tiled(4),
            "a rank's pieces are not cut"
        );
        assert_eq!(parts_width(&qwen38_27b()), 6144);
    }

    /// **A half's codes fit the areas sized by the widest contraction, where the down product's area of `act_b` would
    /// not hold them** (the review of `b644ff202`): a rank of a hybrid MXFP4 model with a feed-forward of 1,024 (512 a
    /// rank) and 96 query heads of 256 (12,288 attention columns a rank). At 1,024 rows `act_b` holds 2 MiB, one half's
    /// attention codes take 3 MiB; `q8c` and `q8s`, sized by `widest_k`, hold every contraction of the rank's at a half's
    /// rows (up to four times the widest, a byte an element over the whole pass, and not past it).
    #[test]
    fn a_halfs_codes_fit_the_widest_contraction_and_not_act_b() {
        use super::halved_pass::{HALVED_PASS_ROWS, half_code_bytes, half_codes_fit};
        let rank = EngineShape {
            feed_forward: 512,
            q_heads: 48,
            head_dim: 256,
            ..qwen38_27b()
        };
        let rows = HALVED_PASS_ROWS as usize;
        let half = HALVED_PASS_ROWS / 2;
        let attention = rank.q_heads * rank.head_dim;
        assert_eq!(attention, 12_288);
        let act_b = 4 * rank.feed_forward as usize * rows;
        assert_eq!(act_b, 2 << 20);
        assert_eq!(half_code_bytes(attention, half).0, 3 << 20);
        assert!(!half_codes_fit(attention, half, (act_b, act_b)));
        let widest = widest_k(&rank);
        assert_eq!(widest, attention);
        let areas = (widest as usize * rows, widest as usize / 8 * rows);
        for k in [
            rank.feed_forward,
            rank.hidden,
            attention,
            rank.value_heads * rank.width,
        ] {
            assert!(half_codes_fit(k, half, areas), "{k} columns");
        }
        // a byte an element over every row of the pass: a half holds codes of four times the widest, and no more
        assert!(half_codes_fit(4 * widest, half, areas));
        assert!(!half_codes_fit(4 * widest + 32, half, areas));
    }

    fn qwen38_27b() -> EngineShape {
        EngineShape {
            layers: 64,
            hidden: 5120,
            q_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            rotary_dim: 64,
            rope_base: 1.0e7,
            eps: 1.0e-6,
            width: 128,
            key_heads: 16,
            value_heads: 48,
            taps: 4,
            interval: 4,
            vocabulary: 248_320,
            feed_forward: 17_408,
        }
    }

    /// **The split prompt launch's records are pass scratch of an `f32` rank alone**: a 27B rank of four (12 value heads)
    /// at 256 rows holds 16 groups of 12 records of 39,696 bytes (7,621,632) among its step buffers on sm_86, sm_89 and
    /// the widest target; a rank of two (24 heads) twice that; one card's 48 heads, a two-byte state and sm_121a none.
    /// **Mutation caught:** a two-byte state priced as `f32`'s records (an `f16` or `bf16` state allocates none).
    #[test]
    fn the_split_launchs_records_are_priced_for_an_f32_rank_alone() {
        let limits = EngineLimits {
            seats: 10,
            pool_blocks: 1280,
            max_blocks: 128,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let rank = |value_heads| EngineShape {
            key_heads: value_heads / 3,
            value_heads,
            ..qwen38_27b()
        };
        for target in [Some(Target::Sm86), Some(Target::Sm89), None] {
            assert_eq!(rank(12).delta_records_bytes(&limits, target, 4), 7_621_632);
            assert_eq!(
                rank(24).delta_records_bytes(&limits, target, 4),
                2 * 7_621_632
            );
            assert_eq!(qwen38_27b().delta_records_bytes(&limits, target, 4), 0);
            for heads in [12, 24] {
                assert_eq!(rank(heads).delta_records_bytes(&limits, target, 2), 0);
            }
        }
        assert_eq!(
            rank(12).delta_records_bytes(&limits, Some(Target::Sm121a), 4),
            0
        );
        let sizes = |shape: &EngineShape, bytes| {
            shape.step_buffer_sizes(&limits, Some(Target::Sm86), bytes)
        };
        let (with, without) = (sizes(&rank(12), 4), sizes(&rank(12), 2));
        assert_eq!(with.len(), without.len() + 1, "one buffer more");
        assert!(with.contains(&7_621_632));
    }

    /// **The lanes as records of `P` are priced by their seats, the rest by the working set** (ruling 3, switched off:
    /// [`VERIFY_LANES_ARE_RECORDS`]): on the 27B one lane's record is the 158,859,264 bytes of a seat's state and window in
    /// whole granules (`f32` state), the working set's verify then its fixed part alone (the saved sets and run arrays,
    /// whatever the lanes), and that part with one lane's ranges is the whole allocation of one lane to a granule; the seat
    /// records answer the state and the lane only with the lanes in `P`, none today.
    #[test]
    fn the_lanes_in_p_are_priced_by_their_seats_and_the_working_set_keeps_the_fixed_part() {
        let shape = qwen38_27b();
        let granule = |bytes: u64| bytes.div_ceil(ALLOCATION_GRANULE) * ALLOCATION_GRANULE;
        assert_eq!(verify_lane_record_bytes(&shape, 4), granule(158_859_264));
        let fixed = verify_working_bytes(&shape, 8, 256, 4, true);
        assert_eq!(
            fixed,
            verify_working_bytes(&shape, 1, 256, 4, true),
            "no slope in the lanes"
        );
        assert_eq!(
            verify_working_bytes(&shape, 0, 256, 4, true),
            0,
            "no verify, no bytes"
        );
        assert_eq!(
            verify_working_bytes(&shape, 8, 256, 4, false),
            verify_bytes(&shape, 8, 256, 4),
            "today's figure"
        );
        let one = verify_bytes(&shape, 1, 256, 4);
        assert!(
            (fixed + 158_859_264).abs_diff(one) <= 2 * ALLOCATION_GRANULE,
            "{fixed} + one lane against {one}"
        );
    }

    /// **The verify lanes are charged as many as the limits name**: one lane is a seat's state and window over the 48
    /// delta layers (158,859,264 bytes on the 27B), the two saved sets of [`VERIFY_PASS_ROWS`] rows (127,008,768 bytes
    /// each, whatever the prompt pass's rows) are charged once beside any lane, and no lane is no byte at all; the
    /// default is every seat's lane, at most 32. **Mutation caught:** saved sets sized by the prompt pass's 256 rows
    /// (four times the bytes).
    #[test]
    fn the_verify_lanes_are_charged_as_many_as_the_limits_name() {
        let shape = qwen38_27b();
        let at = |verify_lanes| {
            shape.working_bytes(&EngineLimits {
                seats: 10,
                pool_blocks: 1280,
                max_blocks: 128,
                max_rows: 256,
                verify_lanes,
                state_pages: 0,
                attention_accumulate: None,
            })
        };
        let lane = 48 * (4 * 10_240 * 4 + 48 * 128 * 128 * 4);
        assert_eq!(lane, 158_859_264);
        let saved = 2 * 48 * 64 * (10_240 + 2 * 48) * 4;
        assert_eq!(saved, 2 * 127_008_768);
        assert_eq!(verify_pass_rows(256), VERIFY_PASS_ROWS);
        assert_eq!(verify_pass_rows(16), 16);
        assert_eq!(
            verify_bytes(&shape, 1, 1024, 4),
            verify_bytes(&shape, 1, 64, 4)
        );
        assert_eq!(
            verify_bytes(&shape, 1, 16, 4),
            (lane + 2 * 48 * 16 * (10_240 + 2 * 48) * 4_u64).div_ceil(ALLOCATION_GRANULE)
                * ALLOCATION_GRANULE
        );
        assert_eq!(verify_bytes(&shape, 0, 256, 4), 0);
        // one allocation, rounded to the driver's granule
        let granule = |bytes: u64| bytes.div_ceil(ALLOCATION_GRANULE) * ALLOCATION_GRANULE;
        assert_eq!(verify_bytes(&shape, 1, 256, 4), granule(lane + saved));
        assert_eq!(at(8) - at(0), granule(8 * lane + saved));
        assert_eq!(at(10) - at(0), verify_bytes(&shape, 10, 256, 4));
        assert_eq!(
            verify_bytes(&shape, 8, 256, 2),
            922_746_880,
            "the 3090's measured fall"
        );
        assert_eq!(honoured_verify_lanes(10, None), 10);
        assert_eq!(honoured_verify_lanes(40, None), VERIFY_LANES);
        assert_eq!(honoured_verify_lanes(10, Some(8)), 8);
        assert_eq!(honoured_verify_lanes(10, Some(0)), 0);
        assert_eq!(
            honoured_verify_lanes(10, Some(99)),
            10,
            "never more than the seats"
        );
        assert_eq!(honoured_verify_lanes(40, Some(40)), VERIFY_LANES);
    }

    /// **A verify lane and a state page are charged in the width the engine stores the recurrent state in**: on the 27B a
    /// lane is the window in `f32` over the 48 delta layers plus the matrices in two bytes (83,361,792 bytes), as the
    /// engine allocates them, not four-byte matrices; the saved sets do not depend on the width.
    /// **Mutation caught:** a lane charged in `f32` whatever the width (158,859,264 bytes).
    #[test]
    fn a_verify_lane_and_a_state_page_are_charged_in_the_stored_width() {
        let shape = qwen38_27b();
        let lane = |value_bytes: u64| 48 * (4 * 10_240 * 4 + 48 * 128 * 128 * value_bytes);
        assert_eq!(lane(2), 83_361_792);
        assert_eq!(shape.seat_state_bytes_in(2), lane(2));
        assert_eq!(shape.seat_state_bytes_in(4), lane(4));
        let saved = 2 * 48 * 64 * (10_240 + 2 * 48) * 4;
        for value_bytes in [2_u32, 4] {
            assert_eq!(
                verify_bytes(&shape, 3, 256, value_bytes),
                (3 * lane(u64::from(value_bytes)) + saved).div_ceil(ALLOCATION_GRANULE)
                    * ALLOCATION_GRANULE
            );
        }
        let limits = EngineLimits {
            seats: 10,
            pool_blocks: 1280,
            max_blocks: 128,
            max_rows: 256,
            verify_lanes: 10,
            state_pages: 0,
            attention_accumulate: None,
        };
        let narrow = shape.working_bytes_in(&limits, 2);
        let wide = shape.working_bytes_in(&limits, 4);
        assert_eq!(wide, shape.working_bytes(&limits));
        // ten pages lose the two bytes of every matrix value, the lanes' one allocation its rounded share, and so does
        // the interior staging
        let matrices = 48 * 48 * 128 * 128 * 2;
        let interior = shape.interior_bytes(&limits, 4) - shape.interior_bytes(&limits, 2);
        let lanes = verify_bytes(&shape, 10, 256, 4) - verify_bytes(&shape, 10, 256, 2);
        assert_eq!(wide - narrow, 10 * matrices + lanes + interior);
        assert!(lanes.abs_diff(10 * matrices) < ALLOCATION_GRANULE);
    }

    /// **The working set charges the decode graphs its one set may hold**: the padded list and the spare counts, each at
    /// the 27B's drafter's pass's 1,428 nodes (its measured plain pass's 1,236 and three a layer; 13,719,833 bytes with
    /// the margin), since a card alone holds as many of the drafter's pass's widths once a drafter attaches (TF-P02-104,
    /// 2026-11-16: the 27B NVFP4-FP8's drafter's pass measured 1,393 nodes, past the plain pass's margin); a rank of a
    /// group records every count of 1,683 nodes; a dense engine records none ahead and is charged none.
    #[test]
    fn the_working_set_charges_the_warm_decode_graphs() {
        let shape = qwen38_27b();
        let limits = |seats| EngineLimits {
            seats,
            pool_blocks: seats * 128,
            max_blocks: 128,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let graph = 13_719_833;
        assert_eq!(drafter_pass_graph_nodes(48, 16, 1), 1236 + 64 * 3);
        assert_eq!(graph_bytes_of_nodes(1236 + 64 * 3), graph);
        assert!(
            graph_bytes_of_nodes(1393) <= graph,
            "the measured drafter's pass"
        );
        // the padded list and the spare counts, whatever the seats
        let budget = (PADDED_COUNTS.len() + GRAPH_SPARE_COUNTS) as u64;
        assert_eq!(shape.graph_bytes(), budget * graph);
        // a rank holds every count up to 64 and the spare ones, of more nodes
        assert_eq!(
            shape.warm_graph_bytes(2),
            (64 + GRAPH_SPARE_COUNTS) as u64 * graph_bytes_of_nodes(1683)
        );
        assert_eq!(shape.warm_graph_bytes(4), shape.warm_graph_bytes(2));
        // the charge is in the working set beside the state, which grows by the seat and nothing else does on the card (the
        // ids' block tables are host memory)
        let per_seat = shape.seat_state_bytes();
        for seats in [10, 11, 12, 66, 67] {
            assert_eq!(
                shape.working_bytes(&limits(seats + 1)) - shape.working_bytes(&limits(seats)),
                per_seat,
                "{seats} seats"
            );
        }
        // a plan's two-byte state is charged the same graphs
        assert_eq!(
            shape.working_bytes(&limits(10)) - shape.working_bytes_in(&limits(10), 2),
            shape.working_bytes(&limits(9)) - shape.working_bytes_in(&limits(9), 2)
                + (shape.working_bytes(&limits(10)) - shape.working_bytes_in(&limits(10), 2)) / 10
        );
    }

    /// **A graph outside the padded list is dropped when more than the spare counts are held, the padded list is never
    /// dropped, and a dropped count's next step records it again with the same bits**: nine decode row counts outside a
    /// one-count list on an engine whose graphs hold two spares drop the least recently replayed ones (the first two
    /// record at their first use, the rest after [`GRAPH_RECORD_AFTER_STEPS`] steps); every logits row equals an engine
    /// that records none.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
    fn a_decode_graph_past_the_spare_counts_is_dropped_least_recently_used_with_the_same_bits() {
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let seats = 12;
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * 4,
            max_blocks: 4,
            max_rows: 64,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let open = |margin: u64| {
            let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
            let mut engine =
                Engine::from_gguf(&card, &mut file, limits, Some(8)).expect("the engine");
            engine.set_graph_margin(margin);
            engine.set_graph_counts(&[3]).expect("one padded count");
            for slot in 0..seats {
                let row: Vec<u32> = (0..4).map(|b| (slot * 4 + b) as u32).collect();
                engine.set_table_row(slot, &row).expect("a table row");
            }
            engine
        };
        let counts = [3_usize, 4, 5, 6, 7, 8, 9, 10, 11, 12, 4];
        let run = |engine: &mut Engine| {
            let mut answers: Vec<Vec<u32>> = Vec::new();
            for slot in 0..seats {
                let prompt: Vec<StepRow> = (0..5)
                    .map(|p| StepRow {
                        slot: slot as u32,
                        token: 1000 + (slot as u32 * 131 + p * 17) % 4000,
                        position: p,
                    })
                    .collect();
                engine.step(&prompt, prompt.len()).expect("a prompt");
            }
            let steps = counts
                .iter()
                .flat_map(|&rows| std::iter::repeat_n(rows, GRAPH_RECORD_AFTER_STEPS as usize + 1));
            for (position, rows) in (5_u32..).zip(steps) {
                let step: Vec<StepRow> = (0..rows)
                    .map(|slot| StepRow {
                        slot: slot as u32,
                        token: 200 + (slot as u32 * 7 + position * 13) % 3000,
                        position,
                    })
                    .collect();
                engine.step(&step, 1).expect("a decode step");
                for row in 0..rows {
                    let logits = engine.logits(row).expect("logits");
                    answers.push(logits.iter().map(|v| v.to_bits()).collect());
                }
            }
            answers
        };
        let mut graphed = open(0);
        let with_graphs = run(&mut graphed);
        // counts 4 to 12 are nine graphs beside the padded 3, and the second step of 4 rows records its graph again:
        // ten recordings, of which the spare counts are kept
        assert_eq!(
            graphed.evicted_graphs(),
            (10 - GRAPH_SPARE_COUNTS) as u64,
            "the least recently replayed graph is dropped for each recording past the spare counts"
        );
        assert_eq!(graphed.recorded_graphs(), 1 + GRAPH_SPARE_COUNTS);
        // the first two (4 and 5 rows) record at their first use, while a spare count is free; each later one, whose
        // graph drops another, follows the steps its count ran without a graph
        assert_eq!(
            graphed.eager_decode_steps(),
            (10 - GRAPH_SPARE_COUNTS as u64) * u64::from(GRAPH_RECORD_AFTER_STEPS),
            "a recording that drops another follows the steps its count ran without a graph"
        );
        drop(graphed);
        let mut eager = open(u64::MAX / 2);
        let without = run(&mut eager);
        assert_eq!(eager.recorded_graphs(), 0);
        assert_eq!(
            with_graphs, without,
            "dropping and re-recording a graph changed a bit"
        );
    }

    /// **A prompt pass uploads its rows' tables at its own width and answers the bits of the whole window's stride**:
    /// two engines of the first eight layers of the 27B, one with its tables at `max_blocks` (the test's knob), step the
    /// same prompt passes (one seat's 496 positions, then 96 more of it beside another seat's first 96: every pass starts on
    /// a group origin of the prompt delta rule), decode rows of both seats, then a short pass of the second seat and a mixed
    /// pass of both whose first seat (a decode row) reads past that pass's width; the passes' stride is `table_blocks_for` of their longest row, under a quarter of the window's 512 blocks, a decode
    /// step's and the mixed pass's `max_blocks` (a decode step's graphs are recorded over it), and every logits row is
    /// equal bit for bit. **Mutations.** Keep the narrow stride in `write_rows` but launch with `max_blocks`: the rows
    /// differ. Drop the mixed pass's own choice in `runs.rs`: it takes the short pass's stride, and this fails.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
    fn a_prompt_pass_uploads_its_tables_at_its_own_width_with_the_same_bits() {
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let (seats, max_blocks) = (2_usize, 512_usize);
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * max_blocks,
            max_blocks,
            max_rows: 512,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let open = |wide: bool| {
            let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
            let mut engine =
                Engine::from_gguf(&card, &mut file, limits, Some(8)).expect("the engine");
            engine.wide_tables = wide;
            for slot in 0..seats {
                let row: Vec<u32> = (0..max_blocks)
                    .map(|b| (slot * max_blocks + b) as u32)
                    .collect();
                engine.set_table_row(slot, &row).expect("a table row");
            }
            engine
        };
        let prompt = |slot: u32, from: u32, to: u32| -> Vec<StepRow> {
            (from..to)
                .map(|p| StepRow {
                    slot,
                    token: 1000 + (slot * 131 + p * 17) % 4000,
                    position: p,
                })
                .collect()
        };
        let run = |engine: &mut Engine| -> (Vec<Vec<u32>>, Vec<usize>) {
            let (mut answers, mut strides) = (Vec::new(), Vec::new());
            // the logits of each seat's last row of the step (`per` rows a seat)
            let keep =
                |engine: &Engine, (seats, per): (usize, usize), answers: &mut Vec<Vec<u32>>| {
                    for row in (0..seats).map(|seat| seat * per + per - 1) {
                        let logits = engine.logits(row).expect("logits");
                        answers.push(logits.iter().map(|v| v.to_bits()).collect());
                    }
                };
            // one seat a pass, then both seats in one pass
            let first = prompt(0, 0, 496);
            engine.step(&first, first.len()).expect("a prompt");
            strides.push(engine.table_stride);
            keep(engine, (1, 496), &mut answers);
            let mut both = prompt(0, 496, 592);
            both.extend(prompt(1, 0, 96));
            engine.step(&both, 96).expect("two prompts in one pass");
            strides.push(engine.table_stride);
            keep(engine, (2, 96), &mut answers);
            for position in 0..4_u32 {
                let step = [
                    StepRow {
                        slot: 0,
                        token: 2000 + position,
                        position: 592 + position,
                    },
                    StepRow {
                        slot: 1,
                        token: 3000 + position,
                        position: 96 + position,
                    },
                ];
                engine.step(&step, 1).expect("a decode step");
                strides.push(engine.table_stride);
                keep(engine, (2, 1), &mut answers);
            }
            // a narrow pass of the short seat, then a mixed pass whose long seat reads past that pass's width: the
            // mixed pass chooses its own stride, never the last pass's
            let short = prompt(1, 112, 160);
            engine.step(&short, short.len()).expect("a short prompt");
            strides.push(engine.table_stride);
            keep(engine, (1, 48), &mut answers);
            let (long_token, chunk) = ([2100_u32], prompt(1, 160, 176));
            let chunk_tokens: Vec<u32> = chunk.iter().map(|row| row.token).collect();
            let runs = [
                MixedRun {
                    slot: 0,
                    first: 596,
                    tokens: &long_token,
                    decode: true,
                },
                MixedRun {
                    slot: 1,
                    first: 160,
                    tokens: &chunk_tokens,
                    decode: false,
                },
            ];
            engine.step_runs(&runs, &[0, 16]).expect("a mixed pass");
            strides.push(engine.table_stride);
            for row in 0..2 {
                let logits = engine.logits(row).expect("logits");
                answers.push(logits.iter().map(|v| v.to_bits()).collect());
            }
            (answers, strides)
        };
        let mut narrow = open(false);
        let (narrow_rows, narrow_strides) = run(&mut narrow);
        let expected = [
            narrow.stream_attention().table_blocks_for(496),
            narrow.stream_attention().table_blocks_for(592),
        ];
        assert_eq!(
            narrow_strides[..2],
            expected,
            "a prompt pass's stride is its own width"
        );
        assert!(
            expected.iter().all(|&stride| stride < max_blocks / 4),
            "{expected:?}"
        );
        assert!(
            narrow_strides[2..6]
                .iter()
                .all(|&stride| stride == max_blocks),
            "a decode step keeps max_blocks"
        );
        assert_eq!(
            narrow_strides[6],
            narrow.stream_attention().table_blocks_for(160),
            "the short pass is narrow"
        );
        assert!(
            narrow.stream_attention().table_blocks_for(160) * 16 < 597,
            "the long seat reads past the short pass's width"
        );
        assert_eq!(
            narrow_strides[7], max_blocks,
            "a mixed pass keeps max_blocks"
        );
        drop(narrow);
        let mut wide = open(true);
        let (wide_rows, wide_strides) = run(&mut wide);
        assert!(wide_strides.iter().all(|&stride| stride == max_blocks));
        assert_eq!(
            narrow_rows, wide_rows,
            "the pass's table width changed a bit"
        );
    }

    /// **A hybrid engine whose captures are skipped answers the bits of one that replays its graphs** (a capture
    /// that does not get the card's gate in time is skipped, at the seal's recording ahead, at a width's first lazy
    /// recording and at a retarget, and the step's kernels are launched directly: the same kernels in the same
    /// order). Two engines of the first `TENTA_NVIDIA_VERIFY_LAYERS` (8) layers of `TENTA_NVIDIA_TP_MODEL` step the
    /// same prompts and decode rows of 1, 3 and 6 seats; one records a graph of every count, the other has every
    /// capture skipped by the test's switch and records none; every logits row is equal bit for bit.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
    fn a_hybrid_step_whose_capture_is_skipped_answers_the_replays_bits() {
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let layers = std::env::var("TENTA_NVIDIA_VERIFY_LAYERS")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(8);
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let seats = 6;
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * 4,
            max_blocks: 4,
            max_rows: 64,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let run = |skipped: bool| {
            crate::driver::ffi::SKIP_CAPTURES.with(|skip| skip.set(skipped));
            let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
            let mut engine =
                Engine::from_gguf(&card, &mut file, limits, Some(layers)).expect("the engine");
            engine.set_graph_margin(0);
            engine
                .set_graph_counts(&[1, 2, 3, 4, 5, 6])
                .expect("every count");
            for slot in 0..seats {
                let row: Vec<u32> = (0..4).map(|b| (slot * 4 + b) as u32).collect();
                engine.set_table_row(slot, &row).expect("a table row");
            }
            let recorded_ahead = engine.record_decode_graphs(2).expect("recorded ahead");
            let mut answers: Vec<Vec<u32>> = Vec::new();
            for slot in 0..seats {
                let prompt: Vec<StepRow> = (0..5)
                    .map(|p| StepRow {
                        slot: slot as u32,
                        token: 1000 + (slot as u32 * 131 + p * 17) % 4000,
                        position: p,
                    })
                    .collect();
                engine.step(&prompt, prompt.len()).expect("a prompt");
            }
            for (position, rows) in (5_u32..).zip([1_usize, 3, 6, 3, 1]) {
                let step: Vec<StepRow> = (0..rows)
                    .map(|slot| StepRow {
                        slot: slot as u32,
                        token: 200 + (slot as u32 * 7 + position * 13) % 3000,
                        position,
                    })
                    .collect();
                engine.step(&step, 1).expect("a decode step");
                for row in 0..rows {
                    let logits = engine.logits(row).expect("logits");
                    answers.push(logits.iter().map(|v| v.to_bits()).collect());
                }
            }
            let recorded = engine.recorded_graphs();
            crate::driver::ffi::SKIP_CAPTURES.with(|skip| skip.set(false));
            (answers, recorded_ahead, recorded)
        };
        let (replayed, ahead, graphs) = run(false);
        let (plain, plain_ahead, plain_graphs) = run(true);
        eprintln!(
            "graphs recorded: {graphs} ({ahead} ahead) with captures, {plain_graphs} ({plain_ahead} ahead) with \
             every capture skipped; {} logits rows compared",
            replayed.len()
        );
        assert!(
            graphs > 0 && ahead > 0,
            "the first engine records and replays"
        );
        assert_eq!(
            (plain_ahead, plain_graphs),
            (0, 0),
            "the second engine's captures were skipped"
        );
        assert_eq!(replayed, plain, "a skipped capture moved a bit");
    }

    /// **A decode step whose graph does not fit the card launches eagerly, and a padded step answers its rows, with
    /// the same bits**: three engines of the first `TENTA_NVIDIA_VERIFY_LAYERS` (8) layers of `TENTA_NVIDIA_TP_MODEL`
    /// (the bench's Qwen 3.8 27B MXFP4) on card 0 of the process (pin it with `CUDA_VISIBLE_DEVICES`) step the same
    /// prompts and decode rows of 1, 3 and 6 seats: one with a graph of every count, one with the graph of six rows
    /// alone (every step padded to it) and one with a margin no card holds (it records none, the seal's recording
    /// ahead included, and steps every decode eagerly, padded to three or six rows); every logits row is equal bit
    /// for bit.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
    fn a_decode_step_without_room_for_its_graph_steps_eagerly_with_the_same_bits() {
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let layers = std::env::var("TENTA_NVIDIA_VERIFY_LAYERS")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(8);
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let seats = 6;
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * 4,
            max_blocks: 4,
            max_rows: 64,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let open = |margin: u64| {
            let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
            let mut engine =
                Engine::from_gguf(&card, &mut file, limits, Some(layers)).expect("the engine");
            engine.set_graph_margin(margin);
            for slot in 0..seats {
                let row: Vec<u32> = (0..4).map(|b| (slot * 4 + b) as u32).collect();
                engine.set_table_row(slot, &row).expect("a table row");
            }
            engine
        };
        let run = |engine: &mut Engine| {
            let mut answers: Vec<Vec<u32>> = Vec::new();
            for slot in 0..seats {
                let prompt: Vec<StepRow> = (0..5)
                    .map(|p| StepRow {
                        slot: slot as u32,
                        token: 1000 + (slot as u32 * 131 + p * 17) % 4000,
                        position: p,
                    })
                    .collect();
                engine.step(&prompt, prompt.len()).expect("a prompt");
            }
            for (position, rows) in (5_u32..).zip([1_usize, 3, 6, 3, 1]) {
                let step: Vec<StepRow> = (0..rows)
                    .map(|slot| StepRow {
                        slot: slot as u32,
                        token: 200 + (slot as u32 * 7 + position * 13) % 3000,
                        position,
                    })
                    .collect();
                engine.step(&step, 1).expect("a decode step");
                for row in 0..rows {
                    let logits = engine.logits(row).expect("logits");
                    answers.push(logits.iter().map(|v| v.to_bits()).collect());
                }
            }
            answers
        };
        let mut graphed = open(0);
        graphed
            .set_graph_counts(&[1, 2, 3, 4, 5, 6])
            .expect("every count");
        let recorded_ahead = graphed.record_decode_graphs(2).expect("recorded ahead");
        assert_eq!(recorded_ahead, 2, "a card with room records ahead");
        let with_graphs = run(&mut graphed);
        assert_eq!(
            graphed.recorded_graphs(),
            4,
            "1 and 2 ahead, 3 and 6 on first use"
        );
        assert_eq!(graphed.eager_decode_steps(), 0);
        drop(graphed);

        // every step padded to six rows, two of no seat at least
        let mut padded = open(0);
        padded.set_graph_counts(&[6]).expect("one count");
        let padded_rows = run(&mut padded);
        assert_eq!(padded.recorded_graphs(), 1, "one graph serves every step");
        drop(padded);

        let mut eager = open(u64::MAX / 2);
        eager.set_graph_counts(&[3, 6]).expect("two counts");
        assert_eq!(
            eager.record_decode_graphs(6).expect("no recording"),
            0,
            "nothing is recorded ahead without room"
        );
        let without = run(&mut eager);
        assert_eq!(eager.recorded_graphs(), 0);
        assert_eq!(
            eager.eager_decode_steps(),
            5,
            "every decode step ran eagerly, padded"
        );
        assert_eq!(eager.declined_graph_counts(), 2, "each count is named once");
        assert_eq!(with_graphs.len(), without.len());
        assert_eq!(with_graphs.len(), padded_rows.len());
        for (i, ((a, b), c)) in with_graphs
            .iter()
            .zip(&without)
            .zip(&padded_rows)
            .enumerate()
        {
            assert!(
                a == b,
                "logits row {i} differs between the graph and the padded eager step"
            );
            assert!(
                a == c,
                "logits row {i} differs between the exact and the padded graph"
            );
        }
    }

    /// A seat's recurrent state is 150 MB on the 27B model, so forty seats cannot share a 24 GiB card with the
    /// weights; the refusal names the declared figures a host sizes the batch from.
    #[test]
    fn an_engine_that_does_not_fit_is_refused_with_the_declared_figures() {
        let shape = qwen38_27b();
        let limits = EngineLimits {
            seats: 40,
            pool_blocks: 100,
            max_blocks: 10,
            max_rows: 40,
            verify_lanes: 32,
            state_pages: 0,
            attention_accumulate: None,
        };
        let message = out_of_memory(&shape, &limits, 25_000_000_000, 4);
        let state = 40 * shape.seat_state_bytes();
        assert!(state > 6_000_000_000, "{state}");
        assert!(message.contains(&format!("{state} of recurrent state for 40 seats")));
        assert!(message.contains(&format!(
            "{} bytes beside the weights",
            shape.working_bytes(&limits)
        )));
        assert!(message.contains("for 100 blocks"));
        assert!(message.contains("holds 25000000000 bytes in all"));
        // a 16-bit state names its own, smaller figure
        let half = out_of_memory(&shape, &limits, 25_000_000_000, 2);
        let state = 40 * shape.seat_state_bytes_in(2);
        assert!(state < 40 * shape.seat_state_bytes());
        assert!(half.contains(&format!("{state} of recurrent state for 40 seats")));
        assert!(half.contains(&format!(
            "{} bytes beside the weights",
            shape.working_bytes_in(&limits, 2)
        )));
    }
}

/// **A streamed step's rows refused where one names a deep slot** (`deep`, the disk tier below the host store): the
/// blocks a row attends, from its first through the one its position lies in, by name with the row, the block and the
/// slot's id. The rows of the seat the pool stages from the tier (`staged`) are the one exception: its tier blocks are
/// read into the ring through the staging sets. What `Engine::begin_streamed_step` holds before any dispatch.
fn refuse_deep_rows<T: AsRef<[u32]>>(
    rows: &[StepRow],
    tables: &[T],
    deep: &tenta_pool_runtime::KvDiskGeometry,
    staged: Option<u32>,
) -> R<()> {
    for (index, (row, table)) in rows.iter().zip(tables).enumerate() {
        if staged == Some(row.slot) {
            continue;
        }
        let blocks = (row.position / CUDA_POOL_BLOCK_POSITIONS) as usize + 1;
        if let Some((block, id)) = table
            .as_ref()
            .iter()
            .take(blocks)
            .enumerate()
            .find(|(_, id)| deep.slot_of(**id).is_some())
        {
            return Err(EngineError(format!(
                "row {index} of the streamed step (seat {}, position {}) names block {block} at id {id}, a deep slot \
                 of the key/value disk tier below the host store: no pass maps a row naming one (its rise comes first)",
                row.slot, row.position
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod deep_row_tests {
    use super::{StepRow, refuse_deep_rows};
    use tenta_pool_runtime::KvDiskGeometry;

    /// **A row naming a deep slot among the blocks it attends is refused by name, and no other** (decision 3's last
    /// line): a card or store id passes, a deep id inside the row's reach is named with its row and block, and a deep id
    /// past the block the row's position lies in (a table's padding) is not read.
    ///
    /// **Mutation.** Read the whole table, or none of it: this fails.
    #[test]
    fn a_row_naming_a_deep_slot_it_attends_is_refused_by_name() {
        let deep = KvDiskGeometry {
            first: 100,
            slots: 8,
            block_bytes: vec![64; 2],
        };
        let row = |slot, position| StepRow {
            slot,
            token: 0,
            position,
        };
        let tables = [vec![3, 99, 101, 7], vec![3, 50, 7, 104]];
        // seat 1's row attends blocks 0..=2 (position 40): its deep id at block 3 is past its reach
        assert!(refuse_deep_rows(&[row(1, 40)], &tables[1..], &deep, None).is_ok());
        assert!(refuse_deep_rows(&[row(0, 31)], &tables[..1], &deep, None).is_ok());
        let refused = refuse_deep_rows(
            &[row(1, 40), row(0, 32)],
            &[tables[1].clone(), tables[0].clone()],
            &deep,
            None,
        )
        .unwrap_err();
        assert!(
            refused.0.contains(
                "row 1 of the streamed step (seat 0, position 32) names block 2 at id 101"
            ),
            "{}",
            refused.0
        );
        // the staged seat's rows read its tier blocks through the staging sets; another seat's still may not
        let both = [tables[0].clone(), tables[1].clone()];
        assert!(refuse_deep_rows(&[row(0, 32)], &both[..1], &deep, Some(0)).is_ok());
        let other = refuse_deep_rows(&[row(0, 32), row(2, 32)], &both, &deep, Some(2))
            .expect_err("seat 0 is not the staged seat");
        assert!(other.0.contains("(seat 0, position 32)"), "{}", other.0);
    }
}
