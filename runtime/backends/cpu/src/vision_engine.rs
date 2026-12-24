// =============================================================================
// File: vision_engine.rs
// Description: The CPU's Qwen3-VL vision tower (ADR-0065, profile kind 10): patch vectors in merge-group order through the patch convolution, the interpolated learned position table, the blocks of full attention with the two-section vision rotary and a GELU MLP, the post LayerNorm and the 2 x 2 merger, into image rows kept as `f32` (the CPU text engines' activation type) in one pool shared by every seat (a seat's region a first-fit range of it, several windows appended), computed in one shared working window.
// Example: let mut store = model.store(patches)?; let plan = store.plan(model.shape(), &mut seat, &window)?; let written = model.run(store.shared(), slot, plan, &window); store.settle(&mut seat, plan, grid, written);
// =============================================================================

//! **The graph** is the oracle's (`tenta_vision_tower::VisionTower::forward`, llama.cpp's
//! `qwen3vl.cpp`), written again here — the backend shares no code with the reference (ADR-0002):
//!
//! 1. the patch embedding: both temporal taps of the convolution (`v.patch_embd.weight` and
//!    `.weight.1`) applied to the same patch vector, summed, plus the bias, plus the learned
//!    `side x side` position table bilinearly interpolated to the patch grid with aligned corners
//!    (ggml's binary32 source coordinates), every patch at its merge-group grid cell;
//! 2. per block: LayerNorm, the fused QKV product, the vision rotary (pair `j` is channels `j` and
//!    `j + head/2`; the first half of the pairs turns by the patch's grid row, the second by its
//!    column, each half restarting its frequencies), full non-causal attention over the window with
//!    scale `1/sqrt(head)`, the output product and the residual; LayerNorm, up, tanh-GELU, down and
//!    the residual;
//! 3. `v.post_ln`, then four consecutive patches (one merge group) read as one `4 x hidden` row,
//!    `mm.0`, GELU, `mm.2` to the projection width.
//!
//! **Numerics.** Every value is `f32`; a `BF16` plane is widened exactly. In a matrix product each
//! (row, token) dot product accumulates sixteen lanes in ascending column order and sums them by
//! [`crate::dense_kernels::reduce`]'s fixed tree, so a token's answer does not depend on how many
//! tokens the call carries, how the work is cut or how many threads run it. **The tower's products
//! multiply and add separately at every level** (two roundings a step: AVX-512, AVX2 and the scalar body take the same lane-wise steps in
//! the same order, [`tenta_cpu_simd::SimdKernel`]), so every CPU answers the same bits (owner rule of 2026-11-03: one path, one summation order). The
//! tower's oracle is the reference tower and libmtmd, compared by cosine, and no text engine's arithmetic is touched. The bias, the activation and the residual
//! are applied once after a product. LayerNorm takes its mean and variance in `f64` and rounds each
//! output once; the rotary's angles are `f64`, each rotated value one `f32` rounding; an attention
//! score is the scaled query's dot with a key, accumulated in ascending channel order; the
//! softmax subtracts the row's maximum, takes [`softmax_exp`] (a degree-six polynomial after a
//! power-of-two reduction, relative error below `2e-7`), and divides the weighted values, summed
//! in ascending key order, once by the sum. GELU's hyperbolic tangent is taken through the
//! same exponential. **A window's rows are a function of its patches alone**
//! (never of the other windows of a seat, nor of the seat, nor of the threads or the cut). No bit
//! identity with another engine is claimed; the oracle is the reference tower, compared by cosine.
//!
//! **Threads.** A window leases every L3 domain's idle workers (`WorkerPool::lease_spanning`)
//! afresh for each block, so two windows at once share the machine block by block instead of the
//! first holding every worker for the whole tower.
//!
//! **Where things live.** The planes are read in place from the sealed weights arena; the vectors,
//! the position table and the two convolution taps are copied out of the constants span once, at
//! the seal (the model's charge says so). **Nothing is a seat's** (the encoder cache of vLLM: one
//! fixed budget, none a slot): a load has one [`VisionStore`] — one pool of `2 x max_rows` rows of
//! the projection width, a seat's region a contiguous range of it carved first-fit
//! ([`RowAllocator`]), and one working window (the working buffers and the staged rows of the
//! largest window the load admits) that one window at a time runs in. Both are allocated at the
//! seal, so `encode_features` allocates nothing large and a load's charge does not grow with its
//! seats.
//!
//! **The host's flow** (the AMD and NVIDIA towers' too): `drop_cross` then `reserve_seat(rows)`
//! carves the request's range now (or answers the shortfall, and the host waits), the windows are
//! written in order into it, and `drop_cross` with `reserve_seat(0)` gives it back. A window on a
//! seat without the room carves (or extends) a range of its own, its held rows moved with it, and
//! answers `BUSY` (`tower-region-exhausted`, retryable, the seat unchanged) when no range fits.
//!
//! **Readers and the writer.** The pool is behind a reader-writer lock: a text pass reads its seats'
//! rows under the read side for the length of the pass; a window runs its tower into the working
//! window's staged rows without the pool and takes the write side only to copy them into its range
//! (and to zero ranges given back while a reader held the pool). The working window's lock
//! serialises two windows at once (the second waits); no window ever reads another's buffers, and a
//! window's rows are a function of its patches alone, so the staging costs no bit.

use crate::dense_kernels::{LANES, reduce};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::Duration;
use tenta_cpu_simd::{Isa, Lease, SimdKernel, WorkerPool};
use tenta_device::plugin::repr::FeatureWindowInput;
use tenta_execution_artifact::{ResidentMetadata, VISION_PLANE_ENCODING, VisionMetadata};
use tenta_schedule::tower_walk::TowerWalk;

#[cfg(target_arch = "aarch64")]
use tenta_cpu_simd::Neon;
#[cfg(target_arch = "x86_64")]
use tenta_cpu_simd::{Avx2, Avx512};

/// The widest grid side an image window may have (128 patches, 2,048 pixels: the oracle's bound).
pub(crate) const VISION_MAX_GRID_SIDE: usize = 128;
/// The spatial merge of `qwen3vl_merger`: one row is a 2 x 2 group of patches.
const MERGE: usize = 2;
/// The most rows of a plane one product task takes; a product of few tasks takes a half or a
/// quarter of it ([`band_rows`]).
pub(crate) const BAND_ROWS: usize = 64;
/// The fewest tasks a product is cut into before its bands are narrowed (four or more a
/// participant of a 16-core machine).
const PRODUCT_TASKS: usize = 64;
/// The activation bytes one product task keeps in a core's second-level cache: its token block is
/// as many whole token tiles as fit.
const TOKEN_BLOCK_BYTES: usize = 512 * 1024;
/// Tokens a product's token block is a whole number of.
const TOKEN_TILE: usize = 6;
/// Queries one attention task takes (of one head): the keys and values of the head are read once
/// for all of them.
const QUERY_BLOCK: usize = 8;
/// Rows one elementwise task (a LayerNorm, the attention's gather, the rotary) takes.
const ROW_BLOCK: usize = 16;
/// The most participants a window leases: every physical core of a 32-core machine; the pool
/// grants fewer where the machine has fewer or is loaded.
const PARTICIPANTS: usize = 32;

/// **Why a word on a tower seat was refused**, before any work: the seat's state (`BUSY`) or the
/// call (`INVALID`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum VisionRefusal {
    Busy(String),
    Invalid(String),
    /// **The pass stopped at a block's end within the window's cut budget** (ABI 91): the seat as it was, and the same
    /// window goes on.
    Stopped,
    /// **An image whose rows the seat's region cannot hold**: the caller's input, `INVALID`, and never a shortage of
    /// room, whatever its sentence says ("exceed"); its record's code is `OTHER` by rule.
    RowsPastTheRegion(String),
}

fn invalid(reason: impl Into<String>) -> VisionRefusal {
    VisionRefusal::Invalid(reason.into())
}

/// **A tower's geometry**, from the vision block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VisionShape {
    pub hidden: usize,
    pub heads: usize,
    pub ffn: usize,
    pub blocks: usize,
    pub patch_values: usize,
    pub position_side: usize,
    /// The width of one image row: the projection's, the text model's hidden width.
    pub output: usize,
    /// The most rows a seat's region holds (one request's images).
    pub max_rows: usize,
    pub epsilon: f32,
    pub rope_theta: f64,
}

impl VisionShape {
    /// **The geometry of a vision block this engine computes**: a merge of two, every width a whole
    /// number of sixteen-lane chunks (the products read whole chunks), a head of whole rotary pairs
    /// in two sections (a multiple of four channels). Anything else is refused by name.
    pub(crate) fn of(vision: &VisionMetadata) -> Result<Self, VisionRefusal> {
        vision
            .admit()
            .map_err(|error| invalid(format!("the vision block: {error}")))?;
        let width = |value: u32| value as usize;
        let shape = Self {
            hidden: width(vision.hidden),
            heads: width(vision.heads),
            ffn: width(vision.feed_forward),
            blocks: width(vision.blocks),
            patch_values: width(vision.patch_values()),
            position_side: width(vision.position_side),
            output: width(vision.projection),
            max_rows: width(vision.max_rows),
            epsilon: f32::from_bits(vision.epsilon_bits),
            rope_theta: f64::from(f32::from_bits(vision.rope_theta_bits)),
        };
        let lanes = |value: usize| value > 0 && value.is_multiple_of(LANES);
        if vision.spatial_merge as usize != MERGE {
            return Err(invalid(
                "a spatial merge other than two is not qwen3vl_merger's",
            ));
        }
        if !lanes(shape.hidden)
            || !lanes(shape.ffn)
            || !lanes(shape.patch_values)
            || shape.output == 0
            || shape.heads == 0
            || !shape.hidden.is_multiple_of(shape.heads)
            || !shape.head_dim().is_multiple_of(4)
        {
            return Err(invalid(format!(
                "a tower of hidden {}, {} heads, feed-forward {} and patch vector {}: the CPU \
                 products read whole sixteen-value chunks and the rotary whole pairs in two \
                 sections",
                shape.hidden, shape.heads, shape.ffn, shape.patch_values
            )));
        }
        Ok(shape)
    }

    /// Channels of one attention head.
    pub(crate) const fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    /// The width of one merge group's row before `mm.0`.
    pub(crate) const fn merged(&self) -> usize {
        MERGE * MERGE * self.hidden
    }

    /// A head's channels padded to whole sixteen-value chunks: the stride of the values.
    pub(crate) const fn head_padded(&self) -> usize {
        self.head_dim().div_ceil(LANES) * LANES
    }

    /// The widest per-patch product: the fused QKV or the feed-forward.
    const fn wide(&self) -> usize {
        let qkv = 3 * self.hidden;
        let widest = if qkv > self.ffn { qkv } else { self.ffn };
        // `mm.2`'s output is a quarter of the patches wide: it fits whenever it is below four times
        // the widest product, which the products' own widths ensure for every admitted block.
        let merged_out = self.output.div_ceil(MERGE * MERGE);
        if merged_out > widest {
            merged_out
        } else {
            widest
        }
    }

    /// The most patches one image of the block holds.
    pub(crate) const fn max_patches(&self) -> usize {
        self.max_rows * MERGE * MERGE
    }

    /// **The values of the products' band-major output for windows of up to `patches` patches**:
    /// the widest product a patch (padded to whole bands), the two convolution taps side by side,
    /// and the merger's two products a merge group.
    const fn banded_len(&self, patches: usize) -> usize {
        let per_patch = max(banded(self.wide()), 2 * banded(self.hidden));
        let per_group = max(banded(self.merged()), banded(self.output));
        max(patches * per_patch, patches / (MERGE * MERGE) * per_group)
    }

    /// **The bytes of the working buffers for windows of up to `patches` patches**: the residual
    /// stream, the normalised (and attended) rows, the keys transposed a head (each channel's
    /// patches padded to whole chunks), the values a head padded to whole chunks, the wide products
    /// and the products' band-major output.
    pub(crate) const fn working_bytes(&self, patches: usize) -> u64 {
        let floats = patches * (2 * self.hidden + self.heads * self.head_padded() + self.wide())
            + self.hidden * padded_keys(patches)
            + self.banded_len(patches);
        (floats * 4) as u64
    }

    /// **The bytes of the one working window for windows of up to `patches` patches**: the working
    /// buffers and the staged rows of the largest such window (`patches / 4` rows of `f32`).
    pub(crate) const fn window_bytes(&self, patches: usize) -> u64 {
        self.working_bytes(patches) + (patches / (MERGE * MERGE) * self.output * 4) as u64
    }

    /// **The bytes one seat's region holds at most**: `max_rows` rows of `f32`, the CPU text
    /// engines' activation type (ADR-0065 Amendment A: rows are kept in the text model's activation
    /// type). `get_cross_region`'s figure; no seat holds it apart from the pool.
    pub(crate) const fn region_bytes(&self) -> u64 {
        (self.max_rows * self.output * 4) as u64
    }

    /// **The rows of the one pool**: two maximal images, shared by every seat.
    pub(crate) const fn pool_rows(&self) -> usize {
        2 * self.max_rows
    }

    /// The bytes of the one pool: [`Self::pool_rows`] rows of `f32`.
    pub(crate) const fn pool_bytes(&self) -> u64 {
        (self.pool_rows() * self.output * 4) as u64
    }
}

const fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

/// A product of `rows` outputs a token as its band-major output holds it: whole bands (of the
/// widest band; a narrower band is a divisor of it, so it never needs more).
const fn banded(rows: usize) -> usize {
    rows.div_ceil(BAND_ROWS) * BAND_ROWS
}

/// A window's patches as a head's transposed keys hold them: whole sixteen-key chunks.
const fn padded_keys(patches: usize) -> usize {
    patches.div_ceil(LANES) * LANES
}

/// **The rows of one band of a product of `rows` rows cut into `blocks` token blocks**: the widest
/// band, halved (to a quarter at most) while the product would have fewer than
/// [`PRODUCT_TASKS`] tasks, so a few-token window still keeps every participant busy. It depends on
/// the shape alone, and no answer depends on it (every output is one whole dot product).
const fn band_rows(rows: usize, blocks: usize) -> usize {
    let mut band = BAND_ROWS;
    while band > BAND_ROWS / 4 && rows.div_ceil(band) * blocks < PRODUCT_TASKS {
        band /= 2;
    }
    band
}

/// A `BF16` plane of the weights arena: `rows` outputs of `columns` inputs, row-major.
#[derive(Clone, Debug)]
struct Plane {
    start: usize,
    rows: usize,
    columns: usize,
}

struct Block {
    ln1_weight: Vec<f32>,
    ln1_bias: Vec<f32>,
    qkv: Plane,
    qkv_bias: Vec<f32>,
    out: Plane,
    out_bias: Vec<f32>,
    ln2_weight: Vec<f32>,
    ln2_bias: Vec<f32>,
    up: Plane,
    up_bias: Vec<f32>,
    down: Plane,
    down_bias: Vec<f32>,
}

/// **A loaded vision tower**: its shape, the arena its planes are read from in place, and the
/// vectors and tables copied out of the constants span.
pub(crate) struct VisionModel {
    shape: VisionShape,
    weights: Arc<Vec<u8>>,
    /// The two convolution taps as `f32` bytes, `hidden` rows of `patch_values` (the product reads
    /// bytes).
    patch_taps: [Vec<u8>; 2],
    patch_bias: Vec<f32>,
    /// `side x side` rows of `hidden`, row `y * side + x`.
    position_table: Vec<f32>,
    blocks: Vec<Block>,
    post_weight: Vec<f32>,
    post_bias: Vec<f32>,
    merger_up: Plane,
    merger_up_bias: Vec<f32>,
    merger_down: Plane,
    merger_down_bias: Vec<f32>,
    /// The bytes copied out of the constants span: what the model holds beyond the arena.
    copied_bytes: u64,
    isa: Isa,
}

/// Reads the image's sources by name, each held to its span, encoding and size.
struct Sources<'a> {
    metadata: &'a ResidentMetadata,
    weights: &'a [u8],
    constants: &'a [u8],
    copied: u64,
}

impl Sources<'_> {
    fn find(
        &self,
        name: &str,
        span: u32,
        encoding: u32,
        elements: usize,
    ) -> Result<(usize, usize), VisionRefusal> {
        let source = self
            .metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .ok_or_else(|| invalid(format!("the vision image has no `{name}`")))?;
        let width = if encoding == VISION_PLANE_ENCODING {
            2
        } else {
            4
        };
        let start = usize::try_from(source.destination_offset)
            .map_err(|_| invalid(format!("`{name}` lies past this host's addresses")))?;
        if source.destination_span != span
            || source.destination_encoding != encoding
            || source.destination_length != (elements * width) as u64
        {
            return Err(invalid(format!(
                "`{name}` is not {elements} values of encoding {encoding} in span {span}"
            )));
        }
        let end = start + elements * width;
        let within = if span == 0 {
            self.weights.len()
        } else {
            self.constants.len()
        };
        if end > within {
            return Err(invalid(format!("`{name}` lies past its span")));
        }
        Ok((start, end))
    }

    /// An `F32` constant of `count` values, copied out.
    fn vector(&mut self, name: &str, count: usize) -> Result<Vec<f32>, VisionRefusal> {
        let (start, end) = self.find(name, 1, 0, count)?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| VisionRefusal::Busy(format!("`{name}` could not be copied")))?;
        out.extend(
            self.constants[start..end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word)),
        );
        self.copied += (count * 4) as u64;
        Ok(out)
    }

    /// An `F32` constant's bytes, copied out (the product reads bytes).
    fn bytes(&mut self, name: &str, count: usize) -> Result<Vec<u8>, VisionRefusal> {
        let (start, end) = self.find(name, 1, 0, count)?;
        let mut out = Vec::new();
        out.try_reserve_exact(end - start)
            .map_err(|_| VisionRefusal::Busy(format!("`{name}` could not be copied")))?;
        out.extend_from_slice(&self.constants[start..end]);
        self.copied += (end - start) as u64;
        Ok(out)
    }

    /// A `BF16` plane of `rows` outputs over `columns` inputs, read in place.
    fn plane(&self, name: &str, rows: usize, columns: usize) -> Result<Plane, VisionRefusal> {
        let (start, _) = self.find(name, 0, VISION_PLANE_ENCODING, rows * columns)?;
        Ok(Plane {
            start,
            rows,
            columns,
        })
    }
}

/// **A contiguous range of the pool's rows**: `len` rows from row `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowRange {
    pub start: usize,
    pub len: usize,
}

impl RowRange {
    /// The range's values in a pool of rows `width` wide.
    const fn values(self, width: usize) -> std::ops::Range<usize> {
        self.start * width..(self.start + self.len) * width
    }
}

/// **The pool's rows, carved first-fit**: every live range by its first row. A pure bookkeeping
/// of rows, so every rule is reached without a tower.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RowAllocator {
    rows: usize,
    used: BTreeMap<usize, usize>,
}

impl RowAllocator {
    pub(crate) const fn new(rows: usize) -> Self {
        Self {
            rows,
            used: BTreeMap::new(),
        }
    }

    /// The pool's rows.
    pub(crate) const fn rows(&self) -> usize {
        self.rows
    }

    /// Every free gap `(start, len)`, in row order.
    fn gaps(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let mut cursor = 0;
        self.used
            .iter()
            .map(|(start, len)| (*start, *len))
            .chain(std::iter::once((self.rows, 0)))
            .filter_map(move |(start, len)| {
                let gap = (cursor, start - cursor);
                cursor = start + len;
                (gap.1 > 0).then_some(gap)
            })
    }

    /// The longest run of free rows: the most one range carved now may hold.
    pub(crate) fn largest_free(&self) -> usize {
        self.gaps().map(|(_, len)| len).max().unwrap_or(0)
    }

    /// The rows no range holds.
    #[cfg(test)]
    pub(crate) fn free_rows(&self) -> usize {
        self.rows - self.used.values().sum::<usize>()
    }

    /// **A range of exactly `len` rows** at the first gap that holds it, or `None`.
    pub(crate) fn carve(&mut self, len: usize) -> Option<RowRange> {
        if len == 0 {
            return None;
        }
        let (start, _) = self.gaps().find(|(_, gap)| *gap >= len)?;
        self.used.insert(start, len);
        Some(RowRange { start, len })
    }

    /// **`range` grown to `len` rows where it stands**, when the rows after it are free.
    pub(crate) fn extend(&mut self, range: RowRange, len: usize) -> Option<RowRange> {
        if self.used.get(&range.start) != Some(&range.len) || len < range.len {
            return None;
        }
        let next = self
            .used
            .range(range.start + 1..)
            .next()
            .map_or(self.rows, |(start, _)| *start);
        if range.start + len > next {
            return None;
        }
        self.used.insert(range.start, len);
        Some(RowRange {
            start: range.start,
            len,
        })
    }

    /// `range` cut back to `len` rows where it stands (`len` at most its own).
    fn shrink(&mut self, range: RowRange, len: usize) {
        if let Some(held) = self.used.get_mut(&range.start)
            && len <= *held
        {
            *held = len;
            if len == 0 {
                self.used.remove(&range.start);
            }
        }
    }

    /// `range` given back.
    pub(crate) fn free(&mut self, range: RowRange) {
        if self.used.get(&range.start) == Some(&range.len) {
            self.used.remove(&range.start);
        }
    }
}

/// **What one seat holds**: its range of the pool (the promise), the rows written into it and each
/// window's patch grid in call order. No buffer is the seat's.
#[derive(Debug, Default)]
pub(crate) struct CpuVisionSeat {
    range: Option<RowRange>,
    rows: usize,
    windows: Vec<(u16, u16)>,
}

impl CpuVisionSeat {
    /// Every window's patch grid, in call order: what a paired text seat's image runs follow.
    pub(crate) fn windows(&self) -> &[(u16, u16)] {
        &self.windows
    }

    /// The rows the seat holds, `rows x width` values in window order, read out of the pool's
    /// values: what a paired text seat's pads take (ABI 38).
    pub(crate) fn held_rows<'a>(&self, pool: &'a [f32], width: usize) -> &'a [f32] {
        self.range
            .and_then(|range| pool.get(range.start * width..(range.start + self.rows) * width))
            .unwrap_or_default()
    }

    /// The rows the seat holds.
    pub(crate) const fn rows_held(&self) -> usize {
        self.rows
    }

    /// The seat's range of the pool, if it holds one.
    #[cfg(test)]
    pub(crate) const fn range(&self) -> Option<RowRange> {
        self.range
    }
}

/// The working buffers, sized at the seal for windows of up to `patches` patches.
struct Working {
    /// The residual stream, `patches x hidden`.
    x: Vec<f32>,
    /// The normalised rows, then the attended rows, then the merger's hidden rows.
    h: Vec<f32>,
    /// The fused QKV rows (then rotated), the feed-forward's hidden rows.
    wide: Vec<f32>,
    /// The products' output, band-major: band `b`'s rows of token `t` at
    /// `(b x tokens + t) x band`; between the products, the attention's output
    /// `[head][query][channel]`.
    banded: Vec<f32>,
    /// The rotated keys transposed a head: `[head][channel][patch]`, each channel's patches padded
    /// to whole chunks.
    keys: Vec<f32>,
    /// The values a head, each row padded with zeros to whole chunks: `[head][patch][padded]`.
    values: Vec<f32>,
}

fn zeroed(len: usize) -> Result<Vec<f32>, VisionRefusal> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| {
        VisionRefusal::Busy("a vision tower's buffers could not be allocated".to_owned())
    })?;
    out.resize(len, 0.0);
    Ok(out)
}

impl Working {
    fn new(shape: &VisionShape, patches: usize) -> Result<Self, VisionRefusal> {
        let (h, w) = (patches * shape.hidden, patches * shape.wide());
        Ok(Self {
            x: zeroed(h)?,
            h: zeroed(h)?,
            wide: zeroed(w)?,
            banded: zeroed(shape.banded_len(patches))?,
            keys: zeroed(shape.hidden * padded_keys(patches))?,
            values: zeroed(patches * shape.heads * shape.head_padded())?,
        })
    }
}

/// **The one working window**: the working buffers and the staged rows of the largest window.
struct Window {
    work: Working,
    staged: Vec<f32>,
}

/// **What every claim of a load shares**, beside the backend's lock: the pool's values, the working
/// window, and the ranges given back while a reader held the pool (zeroed by the next writer).
pub(crate) struct VisionShared {
    pool: RwLock<Vec<f32>>,
    window: Mutex<Window>,
    /// **The window the working window stopped in at a block's end** (ABI 91), and what a block takes. Moved on only by
    /// the window's holder; its own lock is never held while a block runs, so a seat given back waits for none.
    walk: Mutex<TowerWalk>,
    scrub: Mutex<Vec<RowRange>>,
    width: usize,
    patches: usize,
}

impl std::fmt::Debug for VisionShared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionShared")
            .field("width", &self.width)
            .field("patches", &self.patches)
            .finish_non_exhaustive()
    }
}

impl VisionShared {
    /// **The pool's values, read**: held for a text pass's length; a window's copy waits for it.
    pub(crate) fn read(&self) -> std::sync::RwLockReadGuard<'_, Vec<f32>> {
        self.pool.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn walk(&self) -> std::sync::MutexGuard<'_, TowerWalk> {
        self.walk.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The window seat `slot` stopped in, if any, given up: its rows are not wanted.
    pub(crate) fn give_up(&self, slot: u32) {
        self.walk().give_up(slot);
    }

    /// `range`'s values zeroed now when no reader holds the pool, else by the next writer.
    fn scrub(&self, range: RowRange) {
        if range.len == 0 {
            return;
        }
        if let Ok(mut pool) = self.pool.try_write() {
            if let Some(values) = pool.get_mut(range.values(self.width)) {
                values.fill(0.0);
            }
        } else {
            self.scrub
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(range);
        }
    }
}

/// **A load's one pool and working window, and the bookkeeping of its rows** (kept under the
/// backend's lock; the values behind [`VisionShared`]).
#[derive(Debug)]
pub(crate) struct VisionStore {
    allocator: RowAllocator,
    shared: Arc<VisionShared>,
}

/// **Where one window's rows go**, decided under the backend's lock before the tower runs: the
/// rows it adds after the seat's `first`, the range they land in, and the range the held rows move
/// out of (`moved`) or the length the seat's range grew from (`grown`), undone if the window fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WindowPlan {
    pub added: usize,
    pub first: usize,
    pub destination: RowRange,
    moved: Option<RowRange>,
    grown: Option<usize>,
    carved: bool,
}

impl VisionStore {
    /// **The pool and the working window of a load whose windows hold up to `patches` patches**,
    /// both allocated here.
    pub(crate) fn new(shape: &VisionShape, patches: usize) -> Result<Self, VisionRefusal> {
        if patches < MERGE * MERGE || patches > shape.max_patches() {
            return Err(invalid(format!(
                "a working window for {patches} patches; a window holds 4 to {}",
                shape.max_patches()
            )));
        }
        let rows = shape.pool_rows();
        Ok(Self {
            allocator: RowAllocator::new(rows),
            shared: Arc::new(VisionShared {
                pool: RwLock::new(zeroed(rows * shape.output)?),
                window: Mutex::new(Window {
                    work: Working::new(shape, patches)?,
                    staged: zeroed(patches / (MERGE * MERGE) * shape.output)?,
                }),
                walk: Mutex::new(TowerWalk::of(shape.blocks)),
                scrub: Mutex::new(Vec::new()),
                width: shape.output,
                patches,
            }),
        })
    }

    pub(crate) const fn shared(&self) -> &Arc<VisionShared> {
        &self.shared
    }

    #[cfg(test)]
    pub(crate) const fn allocator(&self) -> &RowAllocator {
        &self.allocator
    }

    /// **`reserve_seat(rows)`**: the seat's range is exactly `rows` rows from now (the promise its
    /// windows are written into), or `Some((wanted, room))` when no range of the pool holds it —
    /// `room` the longest free run, the pool's rows for a request larger than the pool. Zero gives
    /// an empty seat's range back. A seat holding rows keeps them: its range only grows where it
    /// stands, never moves here.
    pub(crate) fn reserve(
        &mut self,
        seat: &mut CpuVisionSeat,
        rows: usize,
    ) -> Option<(usize, usize)> {
        let wanted = rows.max(seat.rows);
        if wanted > self.allocator.rows() {
            return Some((wanted, self.allocator.rows()));
        }
        match seat.range {
            Some(range) if range.len == wanted => return None,
            Some(range) if seat.rows > 0 => {
                if range.len > wanted {
                    self.allocator.shrink(range, wanted);
                    self.shared.scrub(RowRange {
                        start: range.start + wanted,
                        len: range.len - wanted,
                    });
                    seat.range = Some(RowRange {
                        start: range.start,
                        len: wanted,
                    });
                    return None;
                }
                return match self.allocator.extend(range, wanted) {
                    Some(grown) => {
                        seat.range = Some(grown);
                        None
                    }
                    None => Some((wanted, self.allocator.largest_free())),
                };
            }
            Some(range) => {
                self.allocator.free(range);
                seat.range = None;
            }
            None => {}
        }
        if wanted == 0 {
            return None;
        }
        match self.allocator.carve(wanted) {
            Some(range) => {
                seat.range = Some(range);
                None
            }
            None => Some((wanted, self.allocator.largest_free())),
        }
    }

    /// **`drop_cross`**: the seat's rows and windows released and its range given back (the rows
    /// it held zeroed).
    pub(crate) fn release(&mut self, seat: &mut CpuVisionSeat) {
        if let Some(range) = seat.range.take() {
            self.allocator.free(range);
            self.shared.scrub(RowRange {
                start: range.start,
                len: seat.rows.min(range.len),
            });
        }
        seat.rows = 0;
        seat.windows.clear();
    }

    /// **Where a window's rows go**: the window admitted (every rule before any work, so a refusal
    /// leaves the seat as it was), then the seat's range if it holds them, else the range grown
    /// where it stands, else a new range carved first-fit (the held rows move with it), else `BUSY`
    /// `tower-region-exhausted` with nothing moved.
    pub(crate) fn plan(
        &mut self,
        shape: &VisionShape,
        seat: &mut CpuVisionSeat,
        window: &FeatureWindowInput<'_>,
    ) -> Result<WindowPlan, VisionRefusal> {
        if seat.rows > shape.max_rows || seat.range.is_some_and(|r| r.len < seat.rows) {
            return Err(invalid("a seat of another vision model"));
        }
        let added = admit_window(window, shape, self.shared.patches, seat.rows)?;
        if window.values.iter().any(|value| !value.is_finite()) {
            return Err(invalid("a patch value is not finite"));
        }
        seat.windows
            .try_reserve(1)
            .map_err(|_| VisionRefusal::Busy("the seat's window list could not grow".to_owned()))?;
        let need = seat.rows + added;
        let first = seat.rows;
        let fixed = |destination, moved, grown, carved| WindowPlan {
            added,
            first,
            destination,
            moved,
            grown,
            carved,
        };
        if let Some(range) = seat.range {
            if range.len >= need {
                return Ok(fixed(range, None, None, false));
            }
            if let Some(grown) = self.allocator.extend(range, need) {
                return Ok(fixed(grown, None, Some(range.len), false));
            }
        }
        match self.allocator.carve(need) {
            Some(range) => Ok(fixed(range, seat.range, None, true)),
            None => Err(VisionRefusal::Busy(format!(
                "tower-region-exhausted: a window of {added} rows on a seat holding {first} needs \
                 {need} contiguous rows of the tower's pool; the longest free run is {} of {}",
                self.allocator.largest_free(),
                self.allocator.rows()
            ))),
        }
    }

    /// **The window's end, under the backend's lock**: written, the seat stands in its destination
    /// with the rows and the window added and a range it moved out of is given back; not written
    /// (a pass that stopped, or a panic), every range is as it was before the plan.
    pub(crate) fn settle(
        &mut self,
        seat: &mut CpuVisionSeat,
        plan: WindowPlan,
        grid: (u16, u16),
        written: bool,
    ) {
        if written {
            if let Some(old) = plan.moved {
                self.allocator.free(old);
                self.shared.scrub(RowRange {
                    start: old.start,
                    len: plan.first.min(old.len),
                });
            }
            seat.range = Some(plan.destination);
            seat.rows = plan.first + plan.added;
            seat.windows.push(grid);
        } else if plan.carved {
            self.allocator.free(plan.destination);
            self.shared.scrub(plan.destination);
        } else if let Some(len) = plan.grown {
            self.allocator.shrink(plan.destination, len);
        }
    }
}

/// **`get_cross_region`'s facts for a tower**: rows of the projection's width, several windows to
/// a region, image windows of the model's patch vector up to the patches the load admits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VisionRegionFacts {
    pub bins: u32,
    pub frames: u32,
    pub cross_positions: u32,
    pub bytes: u64,
    pub row_width: u32,
}

/// **Whether a window may be appended to a seat that holds `rows` rows**, and the rows it adds: an
/// image window of the model's patch vector, on an even grid of at most
/// [`VISION_MAX_GRID_SIDE`] a side whose product is its patches and its values, within the patches
/// the load's working buffers hold, that stays within `max_rows`. A pure decision, so every refusal
/// is reached without a model.
pub(crate) fn admit_window(
    window: &FeatureWindowInput<'_>,
    shape: &VisionShape,
    patches_bound: usize,
    rows: usize,
) -> Result<usize, VisionRefusal> {
    if !window.is_image() {
        return Err(invalid(
            "a vision tower takes image windows only (FLAG_IMAGE_PATCHES): a mel window is refused",
        ));
    }
    if window.bins as usize != shape.patch_values {
        return Err(invalid(format!(
            "a patch of {} values; this tower's patch vector is {}",
            window.bins, shape.patch_values
        )));
    }
    let (w, h) = (
        usize::from(window.grid_width),
        usize::from(window.grid_height),
    );
    if w == 0
        || h == 0
        || !w.is_multiple_of(MERGE)
        || !h.is_multiple_of(MERGE)
        || w > VISION_MAX_GRID_SIDE
        || h > VISION_MAX_GRID_SIDE
        || w * h != window.frames as usize
        || window.values.len() != w * h * shape.patch_values
    {
        return Err(invalid(format!(
            "a {w} x {h} grid of {} patches: the sides are even, at most {VISION_MAX_GRID_SIDE}, \
             and their product is the patches and the values",
            window.frames
        )));
    }
    if w * h > patches_bound {
        return Err(invalid(format!(
            "image-window-past-the-working-set: {} patches; this load's seats work on at most {}",
            w * h,
            patches_bound
        )));
    }
    let added = w * h / (MERGE * MERGE);
    if rows + added > shape.max_rows {
        return Err(VisionRefusal::RowsPastTheRegion(format!(
            "image-rows-past-the-region: {rows} rows held and {added} more exceed the {} a seat \
             holds",
            shape.max_rows
        )));
    }
    Ok(added)
}

impl VisionModel {
    /// **The model of a `qwen3vl-vision-tower` resident image** (ADR-0016 amendment of
    /// 2026-11-01): the shape from the vision block, every tensor by its source name — the `BF16`
    /// planes at their destination in the weights span (code 1, read in place), the `F32` tensors
    /// in the constants span (code 0, copied).
    pub(crate) fn from_resident(
        metadata: &ResidentMetadata,
        weights: &Arc<Vec<u8>>,
        constants: &[u8],
    ) -> Result<Self, VisionRefusal> {
        let vision = metadata
            .vision
            .as_ref()
            .ok_or_else(|| invalid("a vision tower image carries the vision block"))?;
        let shape = VisionShape::of(vision)?;
        let (h, f, m) = (shape.hidden, shape.ffn, shape.merged());
        let mut sources = Sources {
            metadata,
            weights,
            constants,
            copied: 0,
        };
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(shape.blocks)
            .map_err(|_| VisionRefusal::Busy("the vision blocks".to_owned()))?;
        for block in 0..shape.blocks {
            let name = |suffix: &str| format!("v.blk.{block}.{suffix}");
            blocks.push(Block {
                ln1_weight: sources.vector(&name("ln1.weight"), h)?,
                ln1_bias: sources.vector(&name("ln1.bias"), h)?,
                qkv: sources.plane(&name("attn_qkv.weight"), 3 * h, h)?,
                qkv_bias: sources.vector(&name("attn_qkv.bias"), 3 * h)?,
                out: sources.plane(&name("attn_out.weight"), h, h)?,
                out_bias: sources.vector(&name("attn_out.bias"), h)?,
                ln2_weight: sources.vector(&name("ln2.weight"), h)?,
                ln2_bias: sources.vector(&name("ln2.bias"), h)?,
                up: sources.plane(&name("ffn_up.weight"), f, h)?,
                up_bias: sources.vector(&name("ffn_up.bias"), f)?,
                down: sources.plane(&name("ffn_down.weight"), h, f)?,
                down_bias: sources.vector(&name("ffn_down.bias"), h)?,
            });
        }
        let taps = h * shape.patch_values;
        let side = shape.position_side;
        let patch_taps = [
            sources.bytes("v.patch_embd.weight", taps)?,
            sources.bytes("v.patch_embd.weight.1", taps)?,
        ];
        let patch_bias = sources.vector("v.patch_embd.bias", h)?;
        let position_table = sources.vector("v.position_embd.weight", side * side * h)?;
        let post_weight = sources.vector("v.post_ln.weight", h)?;
        let post_bias = sources.vector("v.post_ln.bias", h)?;
        let merger_up = sources.plane("mm.0.weight", m, m)?;
        let merger_up_bias = sources.vector("mm.0.bias", m)?;
        let merger_down = sources.plane("mm.2.weight", shape.output, m)?;
        let merger_down_bias = sources.vector("mm.2.bias", shape.output)?;
        Ok(Self {
            shape,
            weights: Arc::clone(weights),
            patch_taps,
            patch_bias,
            position_table,
            blocks,
            post_weight,
            post_bias,
            merger_up,
            merger_up_bias,
            merger_down,
            merger_down_bias,
            copied_bytes: sources.copied,
            isa: Isa::configured(),
        })
    }

    pub(crate) const fn shape(&self) -> &VisionShape {
        &self.shape
    }

    /// The bytes the model copied out of the constants span at the seal.
    pub(crate) const fn copied_bytes(&self) -> u64 {
        self.copied_bytes
    }

    /// `get_cross_region`'s facts for seats that work on windows of up to `patches` patches.
    pub(crate) fn cross_region(&self, patches: usize) -> VisionRegionFacts {
        VisionRegionFacts {
            bins: self.shape.patch_values as u32,
            frames: patches as u32,
            cross_positions: self.shape.max_rows as u32,
            bytes: self.shape.region_bytes(),
            row_width: self.shape.output as u32,
        }
    }

    /// **The pool and working window of a load** whose windows hold up to `patches` patches.
    pub(crate) fn store(&self, patches: usize) -> Result<VisionStore, VisionRefusal> {
        VisionStore::new(&self.shape, patches)
    }

    /// **`encode_features`** on a seat of `store` (the plan, the run and the settlement in one call;
    /// a refusal leaves the seat as it was, and so does a pass that stopped), leasing at most `participants` participants
    /// (the caller included) and dispatching at `isa`'s level: the rows are the same bits at every participant
    /// count. Answers the rows added.
    #[cfg(test)]
    pub(crate) fn encode_with(
        &self,
        store: &mut VisionStore,
        seat: &mut CpuVisionSeat,
        window: &FeatureWindowInput<'_>,
        participants: usize,
        isa: Isa,
    ) -> Result<usize, VisionRefusal> {
        let plan = store.plan(&self.shape, seat, window)?;
        let shared = Arc::clone(store.shared());
        let written = self.run_with(&shared, 0, plan, window, participants, isa);
        store.settle(seat, plan, (window.grid_width, window.grid_height), written);
        written.then_some(plan.added).ok_or(VisionRefusal::Stopped)
    }

    /// **Runs one planned window** (without the backend's lock): the tower in the one working
    /// window (a second window waits for it), then, under the pool's write side, ranges given back
    /// meanwhile zeroed, the held rows moved when the plan moves them, and the staged rows copied
    /// into the destination after them. **A window with a cut budget** (ABI 91) may stop at a block's end: it answers
    /// `false` with nothing in the pool, and the same window of the same seat (`slot`) goes on from there.
    pub(crate) fn run(
        &self,
        shared: &VisionShared,
        slot: u32,
        plan: WindowPlan,
        window: &FeatureWindowInput<'_>,
    ) -> bool {
        self.run_with(shared, slot, plan, window, PARTICIPANTS, self.isa)
    }

    fn run_with(
        &self,
        shared: &VisionShared,
        slot: u32,
        plan: WindowPlan,
        window: &FeatureWindowInput<'_>,
        participants: usize,
        isa: Isa,
    ) -> bool {
        let width = self.shape.output;
        let mut held = shared.window.lock().unwrap_or_else(PoisonError::into_inner);
        let Window { work, staged } = &mut *held;
        let staged = &mut staged[..plan.added * width];
        let grid = [
            usize::from(window.grid_width),
            usize::from(window.grid_height),
        ];
        let walked = (slot, grid);
        let budget =
            (window.cut_ms() > 0).then(|| Duration::from_millis(u64::from(window.cut_ms())));
        let segment = {
            let mut walk = shared.walk();
            let stood = walk.stands(walked, window.values);
            walk.segment(stood, grid[0] * grid[1], budget)
        };
        self.forward(
            Run { isa, participants },
            grid,
            window.values,
            segment.from..segment.to,
            work,
            staged,
        );
        if !shared.walk().ran(segment, walked, window.values) {
            return false;
        }
        let mut pool = shared.pool.write().unwrap_or_else(PoisonError::into_inner);
        for range in shared
            .scrub
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain(..)
        {
            if let Some(values) = pool.get_mut(range.values(width)) {
                values.fill(0.0);
            }
        }
        let destination = plan.destination.start * width;
        if let Some(old) = plan.moved {
            let from = old.start * width;
            pool.copy_within(from..from + plan.first * width, destination);
        }
        let at = destination + plan.first * width;
        pool[at..at + plan.added * width].copy_from_slice(staged);
        true
    }

    fn plane_bytes(&self, plane: &Plane) -> &[u8] {
        let end = plane.start + plane.rows * plane.columns * 2;
        self.weights.get(plane.start..end).unwrap_or_default()
    }

    /// **`parts` of the tower over one window of `grid_w x grid_h` patches** (in merge-group order): the patches' way in,
    /// the blocks, and the rows' way out into `out`, `grid_w * grid_h / 4` rows of the projection width. What a part reads
    /// of the ones before it is the working window's residual stream.
    fn forward(
        &self,
        run: Run,
        [grid_w, grid_h]: [usize; 2],
        patches: &[f32],
        parts: Range<usize>,
        work: &mut Working,
        out: &mut [f32],
    ) {
        let s = self.shape;
        let isa = run.isa;
        let (n, hid) = (grid_w * grid_h, s.hidden);
        let coords: Vec<(usize, usize)> = (0..n).map(|t| merge_position(t, grid_w)).collect();
        let Working {
            x,
            h,
            wide,
            banded: out_banded,
            keys,
            values,
        } = work;
        let x = &mut x[..n * hid];
        let h = &mut h[..n * hid];
        let wide = &mut wide[..n * s.wide()];
        let n_pad = padded_keys(n);
        let keys = &mut keys[..hid * n_pad];
        let values = &mut values[..n * s.heads * s.head_padded()];

        // 1. the patch embedding: both taps, the bias and the interpolated position row
        if parts.start == 0 {
            let mut lease = run.lease();
            let (first, second) = out_banded.split_at_mut(n * banded(hid));
            let mut band = BAND_ROWS;
            for (tap, into) in self.patch_taps.iter().zip([&mut *first, &mut *second]) {
                band = product(
                    &mut lease,
                    isa,
                    Product {
                        stored: Stored::F32,
                        plane: tap,
                        rows: hid,
                        columns: s.patch_values,
                        bias: &[],
                        gelu: false,
                    },
                    patches,
                    n,
                    into,
                    None,
                );
            }
            let (first, second): (&[f32], &[f32]) = (first, second);
            let positions = PositionGrid::new(s.position_side, grid_w, grid_h);
            rows_mut(&mut lease, x, hid, &|row, chunk| {
                for (offset, to) in chunk.chunks_exact_mut(hid).enumerate() {
                    let t = row + offset;
                    let (gy, gx) = coords[t];
                    positions.row(&self.position_table, hid, gx, gy, to);
                    for (b, to) in to.chunks_mut(band).enumerate() {
                        let at = (b * n + t) * band;
                        let (a, c) = (&first[at..at + to.len()], &second[at..at + to.len()]);
                        let bias = &self.patch_bias[b * band..b * band + to.len()];
                        for (((value, a), c), bias) in to.iter_mut().zip(a).zip(c).zip(bias) {
                            *value += (a + c) + bias;
                        }
                    }
                }
            });
        }

        // 2. the blocks, each under a lease of its own
        let rotary = Rotary::new(s, grid_w, grid_h);
        let (hd, hdp) = (s.head_dim(), s.head_padded());
        let query_blocks = n.div_ceil(QUERY_BLOCK);
        let last = self.blocks.len() + 1;
        let blocks = parts.start.max(1) - 1..parts.end.min(last) - 1;
        for block in self.blocks.get(blocks).unwrap_or_default() {
            let mut lease = run.lease();
            layer_norm(
                &mut lease,
                x,
                &block.ln1_weight,
                &block.ln1_bias,
                s.epsilon,
                h,
            );
            self.linear(
                &mut lease,
                isa,
                &block.qkv,
                h,
                n,
                &block.qkv_bias,
                Finish::Store,
                out_banded,
                wide,
            );
            // the rotary on the queries and the keys in place; then the keys transposed a head
            // (each channel's patches padded with zeros to whole chunks) and the values a head,
            // padded
            rows_mut(
                &mut lease,
                &mut wide[..n * 3 * hid],
                3 * hid,
                &|row, chunk| {
                    for (offset, token) in chunk.chunks_exact_mut(3 * hid).enumerate() {
                        let (gy, gx) = coords[row + offset];
                        for head in token[..2 * hid].chunks_exact_mut(hd) {
                            rotary.turn(head, gy, gx);
                        }
                    }
                },
            );
            let wide_read: &[f32] = &*wide;
            chunks_mut(&mut lease, keys, hd * n_pad, &|head, plane| {
                for (t, from) in wide_read.chunks_exact(3 * hid).take(n).enumerate() {
                    let at = hid + head * hd;
                    for (d, value) in from[at..at + hd].iter().enumerate() {
                        plane[d * n_pad + t] = *value;
                    }
                }
                for row in plane.chunks_exact_mut(n_pad) {
                    row[n..].fill(0.0);
                }
            });
            chunks_mut(&mut lease, values, n * hdp, &|head, plane| {
                for (to, from) in plane
                    .chunks_exact_mut(hdp)
                    .zip(wide_read.chunks_exact(3 * hid))
                {
                    let at = 2 * hid + head * hd;
                    to[..hd].copy_from_slice(&from[at..at + hd]);
                }
            });
            // attention, a task a head and a block of queries, into the band-major buffer laid out
            // `[head][query][channel]`; then gathered into the attended rows
            let (keys_read, values_read): (&[f32], &[f32]) = (&*keys, &*values);
            let attended = &mut out_banded[..n * hid];
            let parts: Vec<Mutex<&mut [f32]>> = attended
                .chunks_mut(n * hd)
                .flat_map(|head| head.chunks_mut(QUERY_BLOCK * hd))
                .map(Mutex::new)
                .collect();
            lease.run(parts.len(), &|task| {
                let (head, block) = (task / query_blocks, task % query_blocks);
                let mut part = parts[task].lock().unwrap_or_else(PoisonError::into_inner);
                isa.dispatch(Attend {
                    qkv: wide_read,
                    keys: &keys_read[head * hd * n_pad..(head + 1) * hd * n_pad],
                    values: &values_read[head * n * hdp..(head + 1) * n * hdp],
                    shape: s,
                    head,
                    tokens: n,
                    first: block * QUERY_BLOCK,
                    out: &mut part,
                });
            });
            drop(parts);
            let attended: &[f32] = &out_banded[..n * hid];
            rows_mut(&mut lease, h, hid, &|row, chunk| {
                for (offset, to) in chunk.chunks_exact_mut(hid).enumerate() {
                    let t = row + offset;
                    for (head, to) in to.chunks_exact_mut(hd).enumerate() {
                        let at = (head * n + t) * hd;
                        to.copy_from_slice(&attended[at..at + hd]);
                    }
                }
            });
            self.linear(
                &mut lease,
                isa,
                &block.out,
                h,
                n,
                &block.out_bias,
                Finish::Residual,
                out_banded,
                x,
            );
            layer_norm(
                &mut lease,
                x,
                &block.ln2_weight,
                &block.ln2_bias,
                s.epsilon,
                h,
            );
            self.linear(
                &mut lease,
                isa,
                &block.up,
                h,
                n,
                &block.up_bias,
                Finish::Gelu,
                out_banded,
                &mut wide[..n * s.ffn],
            );
            self.linear(
                &mut lease,
                isa,
                &block.down,
                &wide[..n * s.ffn],
                n,
                &block.down_bias,
                Finish::Residual,
                out_banded,
                x,
            );
        }

        if parts.end <= last {
            return;
        }

        // 3. the post LayerNorm and the merger: a merge group's four patches are consecutive, so
        // the normalised rows read `4 x hidden` wide are the merged rows
        let mut lease = run.lease();
        layer_norm(
            &mut lease,
            x,
            &self.post_weight,
            &self.post_bias,
            s.epsilon,
            h,
        );
        let groups = n / (MERGE * MERGE);
        let merged = &mut wide[..n * hid];
        self.linear(
            &mut lease,
            isa,
            &self.merger_up,
            h,
            groups,
            &self.merger_up_bias,
            Finish::Gelu,
            out_banded,
            merged,
        );
        self.linear(
            &mut lease,
            isa,
            &self.merger_down,
            merged,
            groups,
            &self.merger_down_bias,
            Finish::Store,
            out_banded,
            out,
        );
    }

    /// `y = finish(W x + b)` for `tokens` rows of `x` into `into` (`tokens x plane.rows`), through
    /// the band-major output.
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        lease: &mut Lease<'_>,
        isa: Isa,
        plane: &Plane,
        x: &[f32],
        tokens: usize,
        bias: &[f32],
        finish: Finish,
        out_banded: &mut [f32],
        into: &mut [f32],
    ) {
        let rows = plane.rows;
        product(
            lease,
            isa,
            Product {
                stored: Stored::Bf16,
                plane: self.plane_bytes(plane),
                rows,
                columns: plane.columns,
                bias,
                gelu: matches!(finish, Finish::Gelu),
            },
            &x[..tokens * plane.columns],
            tokens,
            out_banded,
            Some(Rows {
                into: &mut into[..tokens * rows],
                residual: matches!(finish, Finish::Residual),
            }),
        );
    }
}

/// How one window runs: the dispatch level and the most participants a lease takes.
#[derive(Clone, Copy)]
struct Run {
    isa: Isa,
    participants: usize,
}

impl Run {
    /// A spanning lease of up to the run's participants: every L3 domain's idle workers.
    fn lease(self) -> Lease<'static> {
        WorkerPool::global().lease_spanning(self.participants.max(1))
    }
}

/// What a linear layer does with `W x + b`.
#[derive(Clone, Copy)]
enum Finish {
    Store,
    Gelu,
    /// Added to what the destination holds (the residual stream).
    Residual,
}

/// The tanh form of GELU, `0.5 x (1 + tanh(u))` with `u = sqrt(2/pi) (x + 0.044715 x^3)`, written
/// `x / (1 + exp(-2u))` and taken with `e = exp(-2 |u|)` from [`softmax_exp`] as `x / (1 + e)` for
/// `u >= 0` and `x e / (1 + e)` below, so no exponential exceeds one and the compiler vectorizes
/// it; the error is a few `f32` ulps.
#[inline(always)]
pub(crate) fn gelu(x: f32) -> f32 {
    // `sqrt(2 / pi)` and the cubic coefficient, the same as the CPU encoders' `gelu_tanh`
    let u = 0.797_884_6 * (x + 0.044_715 * x * x * x);
    let e = softmax_exp(-2.0 * u.abs());
    let numerator = if u >= 0.0 { x } else { x * e };
    numerator / (1.0 + e)
}

/// The grid `(row, col)` of the patch at `index` in merge-group order (each merged cell in
/// row-major order, its 2 x 2 patches row-major within it), for a grid `grid_w` patches wide.
pub(crate) const fn merge_position(index: usize, grid_w: usize) -> (usize, usize) {
    let cells_per_row = if grid_w / MERGE == 0 {
        1
    } else {
        grid_w / MERGE
    };
    let (cell, within) = (index / (MERGE * MERGE), index % (MERGE * MERGE));
    (
        (cell / cells_per_row) * MERGE + within / MERGE,
        (cell % cells_per_row) * MERGE + within % MERGE,
    )
}

/// **The learned position table bilinearly interpolated to a patch grid with aligned corners**,
/// ggml's upscale: `sf = (grid - 1) / (side - 1)` in binary32, source coordinate `i / sf`, its floor
/// and the next index clamped to the table, the fraction clamped to `[0, 1]`; the blend in `f64`,
/// rounded once. At the table's own size it is the table.
struct PositionGrid {
    side: usize,
    columns: Vec<(usize, usize, f64)>,
    rows: Vec<(usize, usize, f64)>,
}

fn source_coordinate(i: usize, destination: usize, source: usize) -> (usize, usize, f64) {
    let scale = if destination > 1 && source > 1 {
        (destination - 1) as f32 / (source - 1) as f32
    } else {
        destination as f32 / source as f32
    };
    let x = i as f32 / scale;
    let last = source.saturating_sub(1);
    let floor = x.floor();
    let x0 = if floor <= 0.0 {
        0
    } else {
        (floor as usize).min(last)
    };
    let x1 = (x0 + 1).min(last);
    (x0, x1, f64::from((x - x0 as f32).clamp(0.0, 1.0)))
}

impl PositionGrid {
    fn new(side: usize, grid_w: usize, grid_h: usize) -> Self {
        Self {
            side,
            columns: (0..grid_w)
                .map(|i| source_coordinate(i, grid_w, side))
                .collect(),
            rows: (0..grid_h)
                .map(|i| source_coordinate(i, grid_h, side))
                .collect(),
        }
    }

    /// The interpolated row of grid cell `(gx, gy)` into `out` (`hidden` values).
    fn row(&self, table: &[f32], hidden: usize, gx: usize, gy: usize, out: &mut [f32]) {
        let side = self.side;
        let identity = self.columns.len() == side && self.rows.len() == side;
        let at = |index: usize| &table[index * hidden..(index + 1) * hidden];
        if identity {
            out.copy_from_slice(at(gy * side + gx));
            return;
        }
        let (x0, x1, dx) = self.columns[gx];
        let (y0, y1, dy) = self.rows[gy];
        let (a, b, c, d) = (
            at(y0 * side + x0),
            at(y0 * side + x1),
            at(y1 * side + x0),
            at(y1 * side + x1),
        );
        for (index, to) in out.iter_mut().enumerate() {
            let value = f64::from(a[index]) * (1.0 - dx) * (1.0 - dy)
                + f64::from(b[index]) * dx * (1.0 - dy)
                + f64::from(c[index]) * (1.0 - dx) * dy
                + f64::from(d[index]) * dx * dy;
            *to = value as f32;
        }
    }
}

/// **The vision rotary's cosines and sines** for the grid's rows and columns: `head/4` frequencies
/// `theta^(-2k / (head/2))` a section, the first section turned by the patch row, the second by its
/// column.
struct Rotary {
    section: usize,
    row_cos: Vec<f32>,
    row_sin: Vec<f32>,
    col_cos: Vec<f32>,
    col_sin: Vec<f32>,
}

impl Rotary {
    fn new(shape: VisionShape, grid_w: usize, grid_h: usize) -> Self {
        let pairs = shape.head_dim() / 2;
        let section = pairs / 2;
        let table = |positions: usize| {
            let mut cos = Vec::with_capacity(positions * section);
            let mut sin = Vec::with_capacity(positions * section);
            for position in 0..positions {
                for k in 0..section {
                    let angle =
                        position as f64 * shape.rope_theta.powf(-2.0 * k as f64 / pairs as f64);
                    let (s, c) = angle.sin_cos();
                    cos.push(c);
                    sin.push(s);
                }
            }
            (cos, sin)
        };
        let ((row_cos, row_sin), (col_cos, col_sin)) = (table(grid_h), table(grid_w));
        // the angles and their cosines and sines are binary64, each rounded once to binary32
        let narrow = |values: Vec<f64>| values.into_iter().map(|v| v as f32).collect();
        Self {
            section,
            row_cos: narrow(row_cos),
            row_sin: narrow(row_sin),
            col_cos: narrow(col_cos),
            col_sin: narrow(col_sin),
        }
    }

    /// Turns one head of `4 x section` channels at grid `(row, col)`.
    fn turn(&self, head: &mut [f32], row: usize, col: usize) {
        let pairs = 2 * self.section;
        let (first, second) = head.split_at_mut(pairs);
        let rows = row * self.section..(row + 1) * self.section;
        let cols = col * self.section..(col + 1) * self.section;
        let turns = self.row_cos[rows.clone()]
            .iter()
            .zip(&self.row_sin[rows])
            .chain(self.col_cos[cols.clone()].iter().zip(&self.col_sin[cols]));
        for ((a, b), (cos, sin)) in first.iter_mut().zip(second.iter_mut()).zip(turns) {
            let (x0, x1) = (*a, *b);
            *a = x0 * cos - x1 * sin;
            *b = x0 * sin + x1 * cos;
        }
    }
}

/// How a product's weights are stored: `BF16` planes in the arena, the `f32` convolution taps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stored {
    Bf16,
    F32,
}

/// One row of `columns` stored weights widened to `f32`, exactly.
#[inline(always)]
fn widen(stored: Stored, row: &[u8], out: &mut [[f32; LANES]]) {
    match stored {
        Stored::Bf16 => {
            for (bits, value) in row
                .as_chunks::<2>()
                .0
                .iter()
                .zip(out.as_flattened_mut().iter_mut())
            {
                *value = f32::from_bits(u32::from(u16::from_le_bytes(*bits)) << 16);
            }
        }
        Stored::F32 => {
            for (bytes, value) in row
                .as_chunks::<4>()
                .0
                .iter()
                .zip(out.as_flattened_mut().iter_mut())
            {
                *value = f32::from_le_bytes(*bytes);
            }
        }
    }
}

/// **A product's weights and what its tasks do after the dot products**: `rows x columns` stored
/// weights, the bias each output adds (none when empty) and whether GELU follows.
#[derive(Clone, Copy)]
struct Product<'a> {
    stored: Stored,
    plane: &'a [u8],
    rows: usize,
    columns: usize,
    bias: &'a [f32],
    gelu: bool,
}

/// **Where a product's token rows go** besides its band-major output: `tokens x rows` values,
/// stored or added to what they hold (the residual stream).
struct Rows<'a> {
    into: &'a mut [f32],
    residual: bool,
}

/// `gelu?(plane (rows x columns, stored) . x (tokens x columns) + bias)` into the band-major
/// `out`, over the lease: tasks of a band of rows and a block of tokens, band-major, so the
/// participants share a band's weights while a block's activations stay in a core's cache. With
/// `rows`, each task also writes its outputs into the token rows (stored or added) while they are
/// still in its cache, each row under its own lock. Answers the band's rows ([`band_rows`]): band
/// `b`'s rows of token `t` are at `(b * tokens + t) * band`.
fn product(
    lease: &mut Lease<'_>,
    isa: Isa,
    weights: Product<'_>,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
    rows_into: Option<Rows<'_>>,
) -> usize {
    let Product {
        stored,
        plane,
        rows,
        columns,
        bias,
        gelu,
    } = weights;
    let block = (TOKEN_BLOCK_BYTES / (columns * 4) / TOKEN_TILE).max(1) * TOKEN_TILE;
    let band = band_rows(rows, tokens.div_ceil(block));
    let bands = rows.div_ceil(band);
    let width = match stored {
        Stored::Bf16 => 2,
        Stored::F32 => 4,
    };
    // a task's output is one contiguous run, handed out under its own lock
    let mut parts = Vec::new();
    let mut rest = &mut out[..bands * tokens * band];
    for b in 0..bands {
        for first in (0..tokens).step_by(block) {
            let count = block.min(tokens - first);
            let (part, tail) = rest.split_at_mut(count * band);
            parts.push((b, first, count, Mutex::new(part)));
            rest = tail;
        }
    }
    let destination: Option<(Vec<Mutex<&mut [f32]>>, bool)> = rows_into.map(|to| {
        (
            to.into.chunks_mut(rows).map(Mutex::new).collect(),
            to.residual,
        )
    });
    lease.run(parts.len(), &|task| {
        let (b, first, count, part) = &parts[task];
        let mut part = part.lock().unwrap_or_else(PoisonError::into_inner);
        let first_row = b * band;
        let band_rows = band.min(rows - first_row);
        isa.dispatch(Tile {
            stored,
            plane: &plane[first_row * columns * width..(first_row + band_rows) * columns * width],
            columns,
            rows: band_rows,
            x: &x[first * columns..(first + count) * columns],
            tokens: *count,
            band,
            bias: bias
                .get(first_row..first_row + band_rows)
                .unwrap_or_default(),
            gelu,
            out: &mut part,
        });
        if let Some((token_rows, residual)) = &destination {
            for (j, from) in part.chunks(band).take(*count).enumerate() {
                let Some(row) = token_rows.get(first + j) else {
                    continue;
                };
                let mut row = row.lock().unwrap_or_else(PoisonError::into_inner);
                let to = &mut row[first_row..first_row + band_rows];
                if *residual {
                    for (to, value) in to.iter_mut().zip(from) {
                        *to += value;
                    }
                } else {
                    to.copy_from_slice(&from[..band_rows]);
                }
            }
        }
    });
    band
}

/// **`plane (rows x columns, F32) . x (tokens x columns) + bias` into token rows** (`out[token * rows + row]`, stored, or
/// added to what it holds where `residual`), for an engine of `F32` planes beside the tower (the post-norm encoder,
/// ADR-0043 amendment of 2026-12-01). It is the tower's own product: every output one whole dot product through sixteen
/// lanes in ascending column order and the fixed tree, so a token's outputs are the same bits however many tokens a
/// call carries and at every SIMD level. `columns` is a multiple of sixteen.
#[allow(clippy::too_many_arguments)]
pub(crate) fn f32_product_rows(
    isa: Isa,
    participants: usize,
    plane: &[u8],
    rows: usize,
    columns: usize,
    bias: &[f32],
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
    residual: bool,
) {
    debug_assert!(columns.is_multiple_of(LANES) && plane.len() == rows * columns * 4);
    let mut banded = vec![0.0_f32; rows.next_multiple_of(BAND_ROWS) * tokens];
    let mut lease = WorkerPool::global().lease_spanning(participants.max(1));
    product(
        &mut lease,
        isa,
        Product {
            stored: Stored::F32,
            plane,
            rows,
            columns,
            bias,
            gelu: false,
        },
        &x[..tokens * columns],
        tokens,
        &mut banded,
        Some(Rows {
            into: &mut out[..tokens * rows],
            residual,
        }),
    );
}

/// **Sixteen `f32` lanes a tower kernel accumulates in**, at a level: one `zmm` (AVX-512), two
/// `ymm` (AVX2 with FMA3), four `q` (NEON) or a plain array (the scalar fallback). `add_product` is
/// `acc + a b`, the multiply and the add rounded apart on every level (no lane operator fuses), so
/// every level answers the scalar fallback's bits.
trait Lanes16: Copy {
    type V: Copy;
    fn zero(self) -> Self::V;
    fn load(self, values: &[f32; LANES]) -> Self::V;
    fn splat(self, value: f32) -> Self::V;
    fn add_product(self, acc: Self::V, a: Self::V, b: Self::V) -> Self::V;
    fn store(self, value: Self::V) -> [f32; LANES];
}

/// The scalar fallback: a plain array, a separate multiply and add.
#[derive(Clone, Copy)]
struct Portable;

impl Lanes16 for Portable {
    type V = [f32; LANES];
    #[inline(always)]
    fn zero(self) -> Self::V {
        [0.0; LANES]
    }
    #[inline(always)]
    fn load(self, values: &[f32; LANES]) -> Self::V {
        *values
    }
    #[inline(always)]
    fn splat(self, value: f32) -> Self::V {
        [value; LANES]
    }
    #[inline(always)]
    fn add_product(self, mut acc: Self::V, a: Self::V, b: Self::V) -> Self::V {
        for l in 0..LANES {
            acc[l] += a[l] * b[l];
        }
        acc
    }
    #[inline(always)]
    fn store(self, value: Self::V) -> [f32; LANES] {
        value
    }
}

#[cfg(target_arch = "x86_64")]
impl Lanes16 for Avx512 {
    type V = tenta_cpu_simd::x86::F32x16;
    #[inline(always)]
    fn zero(self) -> Self::V {
        self.f32x16_splat(0.0)
    }
    #[inline(always)]
    fn load(self, values: &[f32; LANES]) -> Self::V {
        self.f32x16_load(values)
    }
    #[inline(always)]
    fn splat(self, value: f32) -> Self::V {
        self.f32x16_splat(value)
    }
    #[inline(always)]
    fn add_product(self, acc: Self::V, a: Self::V, b: Self::V) -> Self::V {
        acc + a * b
    }
    #[inline(always)]
    fn store(self, value: Self::V) -> [f32; LANES] {
        value.to_array()
    }
}

#[cfg(target_arch = "x86_64")]
impl Lanes16 for Avx2 {
    type V = (tenta_cpu_simd::x86::F32x8, tenta_cpu_simd::x86::F32x8);
    #[inline(always)]
    fn zero(self) -> Self::V {
        let zero = self.f32x8_splat(0.0);
        (zero, zero)
    }
    #[inline(always)]
    fn load(self, values: &[f32; LANES]) -> Self::V {
        let (low, high) = values.split_at(8);
        let low: &[f32; 8] = low.try_into().unwrap_or(&[0.0; 8]);
        let high: &[f32; 8] = high.try_into().unwrap_or(&[0.0; 8]);
        (self.f32x8_load(low), self.f32x8_load(high))
    }
    #[inline(always)]
    fn splat(self, value: f32) -> Self::V {
        let value = self.f32x8_splat(value);
        (value, value)
    }
    #[inline(always)]
    fn add_product(self, acc: Self::V, a: Self::V, b: Self::V) -> Self::V {
        (acc.0 + a.0 * b.0, acc.1 + a.1 * b.1)
    }
    #[inline(always)]
    fn store(self, value: Self::V) -> [f32; LANES] {
        let mut out = [0.0; LANES];
        out[..8].copy_from_slice(&value.0.to_array());
        out[8..].copy_from_slice(&value.1.to_array());
        out
    }
}

/// NEON: four `q` registers, each lane's multiply and add rounded apart as the scalar fallback's.
#[cfg(target_arch = "aarch64")]
impl Lanes16 for Neon {
    type V = [tenta_cpu_simd::neon::F32x4; 4];
    #[inline(always)]
    fn zero(self) -> Self::V {
        [self.f32x4_splat(0.0); 4]
    }
    #[inline(always)]
    fn load(self, values: &[f32; LANES]) -> Self::V {
        let (quarters, _) = values.as_chunks::<4>();
        std::array::from_fn(|q| self.f32x4_load(&quarters[q]))
    }
    #[inline(always)]
    fn splat(self, value: f32) -> Self::V {
        [self.f32x4_splat(value); 4]
    }
    #[inline(always)]
    fn add_product(self, acc: Self::V, a: Self::V, b: Self::V) -> Self::V {
        std::array::from_fn(|q| acc[q] + a[q] * b[q])
    }
    #[inline(always)]
    fn store(self, value: Self::V) -> [f32; LANES] {
        let mut out = [0.0; LANES];
        for (quarter, register) in out.as_chunks_mut::<4>().0.iter_mut().zip(value) {
            register.store(quarter);
        }
        out
    }
}

/// **One task of a product**: a band of rows over a block of tokens, the weights of `R` rows
/// widened once and every token of the block run over them in register tiles of `R` rows by `T`
/// tokens (a level's own shape; no answer depends on it).
struct Tile<'a> {
    stored: Stored,
    /// The band's rows of stored weights.
    plane: &'a [u8],
    columns: usize,
    rows: usize,
    /// `tokens` activation rows of `columns` values.
    x: &'a [f32],
    tokens: usize,
    /// The product's band: the distance between two tokens' outputs.
    band: usize,
    /// The band's rows of the bias (none when empty).
    bias: &'a [f32],
    gelu: bool,
    /// The block's outputs, `out[token * band + row]`.
    out: &'a mut [f32],
}

impl Tile<'_> {
    #[inline(always)]
    fn run<L: Lanes16, const R: usize, const T: usize>(self, lane: L) {
        let chunks = self.columns / LANES;
        let row_bytes = self.plane.len() / self.rows.max(1);
        let mut weights = vec![[0.0_f32; LANES]; R * chunks];
        let x = self.x.as_chunks::<LANES>().0;
        let mut done = 0;
        while done < self.rows {
            let tile = if self.rows - done >= R { R } else { 1 };
            for (i, row) in weights.chunks_exact_mut(chunks).take(tile).enumerate() {
                let start = (done + i) * row_bytes;
                widen(self.stored, &self.plane[start..start + row_bytes], row);
            }
            let mut token = 0;
            if tile == R {
                while token + T <= self.tokens {
                    dots::<L, R, T>(lane, &weights, chunks, x, token, self.out, self.band, done);
                    token += T;
                }
                while token < self.tokens {
                    dots::<L, R, 1>(lane, &weights, chunks, x, token, self.out, self.band, done);
                    token += 1;
                }
            } else {
                while token < self.tokens {
                    dots::<L, 1, 1>(lane, &weights, chunks, x, token, self.out, self.band, done);
                    token += 1;
                }
            }
            done += tile;
        }
        // the bias and the activation, once a value
        for token in self.out.chunks_mut(self.band).take(self.tokens) {
            let token = &mut token[..self.rows];
            if !self.bias.is_empty() {
                for (value, bias) in token.iter_mut().zip(self.bias) {
                    *value += bias;
                }
            }
            if self.gelu {
                for value in token.iter_mut() {
                    *value = gelu(*value);
                }
            }
        }
    }
}

/// **The dot products of `R` widened rows with `T` tokens**, each (row, token) pair through its
/// own sixteen lanes over the column chunks in ascending order and the fixed tree, written to
/// `out[token * band + first_row + row]`. The column loop is the outer one and the `R x T`
/// accumulators live across it in registers; each token chunk is loaded once for the `R` rows.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[inline(always)]
fn dots<L: Lanes16, const R: usize, const T: usize>(
    lane: L,
    weights: &[[f32; LANES]],
    chunks: usize,
    x: &[[f32; LANES]],
    first_token: usize,
    out: &mut [f32],
    band: usize,
    first_row: usize,
) {
    if weights.len() < R * chunks || x.len() < (first_token + T) * chunks {
        return;
    }
    let w: [&[[f32; LANES]]; R] = std::array::from_fn(|i| &weights[i * chunks..(i + 1) * chunks]);
    let xs: [&[[f32; LANES]]; T] = std::array::from_fn(|j| {
        let token = first_token + j;
        &x[token * chunks..(token + 1) * chunks]
    });
    let mut acc = [[lane.zero(); T]; R];
    for c in 0..chunks {
        let xv: [L::V; T] = std::array::from_fn(|j| lane.load(&xs[j][c]));
        for i in 0..R {
            let wv = lane.load(&w[i][c]);
            for j in 0..T {
                acc[i][j] = lane.add_product(acc[i][j], wv, xv[j]);
            }
        }
    }
    for (i, row) in acc.iter().enumerate() {
        for (j, lanes) in row.iter().enumerate() {
            if let Some(cell) = out.get_mut((first_token + j) * band + first_row + i) {
                *cell = reduce(&lane.store(*lanes));
            }
        }
    }
}

impl SimdKernel for Tile<'_> {
    type Output = ();

    fn scalar(self) {
        self.run::<Portable, 4, 6>(Portable);
    }

    // twenty-four accumulators, six token chunks and a row chunk: thirty-one of the thirty-two
    // `zmm` registers
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) {
        self.run::<Avx512, 4, 6>(token);
    }

    // eight accumulators of two `ymm` each, two token chunks and a row chunk: fourteen of sixteen
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) {
        self.run::<Avx2, 2, 2>(token);
    }

    // four accumulators of four `q`, two token chunks and a row chunk: twenty-eight of thirty-two
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) {
        self.run::<Neon, 2, 2>(token);
    }
}

/// Runs `work(first_row, chunk)` over `data` cut into chunks of rows of `width`: [`ROW_BLOCK`]
/// rows a task, fewer when that would leave fewer than [`PRODUCT_TASKS`] tasks (a few-token window).
fn rows_mut(
    lease: &mut Lease<'_>,
    data: &mut [f32],
    width: usize,
    work: &(dyn Fn(usize, &mut [f32]) + Sync),
) {
    let rows = data.len() / width.max(1);
    let per_task = (rows / PRODUCT_TASKS).clamp(1, ROW_BLOCK);
    chunks_mut(lease, data, per_task * width, &|task, chunk| {
        work(task * per_task, chunk);
    });
}

/// Runs `work(index, chunk)` over `data` cut into chunks of `len` values, each chunk one task. A
/// chunk is handed out under its own lock, which only its one task takes.
fn chunks_mut(
    lease: &mut Lease<'_>,
    data: &mut [f32],
    len: usize,
    work: &(dyn Fn(usize, &mut [f32]) + Sync),
) {
    if len == 0 || data.is_empty() {
        return;
    }
    let chunks: Vec<Mutex<&mut [f32]>> = data.chunks_mut(len).map(Mutex::new).collect();
    lease.run(chunks.len(), &|task| {
        let mut chunk = chunks[task].lock().unwrap_or_else(PoisonError::into_inner);
        work(task, &mut chunk);
    });
}

/// LayerNorm of every row of `x` into `out`: the mean and the (biased) variance in `f64`,
/// `(x - mean) / sqrt(var + eps) * weight + bias` rounded once.
fn layer_norm(
    lease: &mut Lease<'_>,
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    epsilon: f32,
    out: &mut [f32],
) {
    let width = weight.len();
    let out = &mut out[..x.len()];
    rows_mut(lease, out, width, &|row, chunk| {
        for (offset, to) in chunk.chunks_exact_mut(width).enumerate() {
            let from = &x[(row + offset) * width..(row + offset + 1) * width];
            let n = width as f64;
            let mean = from.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
            let variance = from
                .iter()
                .map(|v| {
                    let d = f64::from(*v) - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            let inverse = 1.0 / (variance + f64::from(epsilon)).sqrt();
            for (((to, v), w), b) in to.iter_mut().zip(from).zip(weight).zip(bias) {
                *to = ((f64::from(*v) - mean) * inverse * f64::from(*w) + f64::from(*b)) as f32;
            }
        }
    });
}

/// **Full attention of up to [`QUERY_BLOCK`] queries of one head over every patch of the
/// window**: the scores of the scaled queries against the head's transposed keys (sixteen keys a
/// lane vector, the channels in ascending order), the softmax, and the weighted values summed in
/// ascending key order, written as `count x head` values. The block's queries share every load
/// of a key chunk and of a value row.
struct Attend<'a> {
    /// The fused rows: the rotated queries at the start of each.
    qkv: &'a [f32],
    /// The head's keys, `[channel][padded patch]`.
    keys: &'a [f32],
    /// The head's values, `[patch][padded channel]`.
    values: &'a [f32],
    shape: VisionShape,
    head: usize,
    tokens: usize,
    first: usize,
    /// `count x head` values: the block's queries' attended channels.
    out: &'a mut [f32],
}

impl Attend<'_> {
    /// The scores tile `QS` queries by `KS` key chunks at a time, the weighted values `QP` queries
    /// by `CP` channel chunks; no answer depends on them.
    #[inline(always)]
    fn run<L: Lanes16, const QS: usize, const KS: usize, const QP: usize, const CP: usize>(
        self,
        lane: L,
    ) {
        let s = self.shape;
        let (hid, hd, hdp, n) = (s.hidden, s.head_dim(), s.head_padded(), self.tokens);
        let n_pad = padded_keys(n);
        let (key_chunks, chunks) = (n_pad / LANES, hdp / LANES);
        let count = (self.out.len() / hd).min(QUERY_BLOCK);
        let scale = (hd as f32).sqrt().recip();
        // the scaled queries transposed, channel `d` of every query of the block (zero for a
        // missing one)
        let mut queries = vec![[0.0_f32; QUERY_BLOCK]; hd];
        for (q, query) in self
            .qkv
            .chunks_exact(3 * hid)
            .skip(self.first)
            .take(count)
            .enumerate()
        {
            for (to, from) in queries
                .iter_mut()
                .zip(&query[self.head * hd..(self.head + 1) * hd])
            {
                to[q] = from * scale;
            }
        }
        // the block's scores, one row of `n_pad` a query
        let mut scores = vec![0.0_f32; QUERY_BLOCK * n_pad];
        let keys = self.keys.as_chunks::<LANES>().0;
        if keys.len() < hd * key_chunks {
            return;
        }
        let mut q0 = 0;
        while q0 + QS <= QUERY_BLOCK {
            let mut k0 = 0;
            while k0 < key_chunks {
                if k0 + KS <= key_chunks {
                    score_tile::<L, QS, KS>(
                        lane,
                        &queries,
                        keys,
                        key_chunks,
                        q0,
                        k0,
                        n_pad,
                        &mut scores,
                    );
                    k0 += KS;
                } else {
                    score_tile::<L, QS, 1>(
                        lane,
                        &queries,
                        keys,
                        key_chunks,
                        q0,
                        k0,
                        n_pad,
                        &mut scores,
                    );
                    k0 += 1;
                }
            }
            q0 += QS;
        }
        // the softmax numerators and the inverse denominators of every query of the block
        let mut inverses = [0.0_f32; QUERY_BLOCK];
        for (row, inverse) in scores
            .chunks_exact_mut(n_pad)
            .zip(&mut inverses)
            .take(count)
        {
            let row = &mut row[..n];
            let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut lanes = [0.0_f32; LANES];
            let (body, tail) = row.as_chunks_mut::<LANES>();
            for chunk in body {
                for l in 0..LANES {
                    chunk[l] = softmax_exp(chunk[l] - maximum);
                    lanes[l] += chunk[l];
                }
            }
            let mut denominator = reduce(&lanes);
            for score in tail {
                *score = softmax_exp(*score - maximum);
                denominator += *score;
            }
            *inverse = denominator.recip();
        }
        // the weighted values
        let values = self.values.as_chunks::<LANES>().0;
        if values.len() < n * chunks {
            return;
        }
        let mut q0 = 0;
        while q0 < count {
            let mut c0 = 0;
            while c0 < chunks {
                let take = if c0 + CP <= chunks { CP } else { 1 };
                match (count - q0 >= QP, take == CP) {
                    (true, true) => value_tile::<L, QP, CP>(
                        lane,
                        &scores,
                        values,
                        &inverses,
                        &mut *self.out,
                        n,
                        n_pad,
                        chunks,
                        hd,
                        q0,
                        c0,
                    ),
                    (true, false) => value_tile::<L, QP, 1>(
                        lane,
                        &scores,
                        values,
                        &inverses,
                        &mut *self.out,
                        n,
                        n_pad,
                        chunks,
                        hd,
                        q0,
                        c0,
                    ),
                    (false, true) => value_tile::<L, 1, CP>(
                        lane,
                        &scores,
                        values,
                        &inverses,
                        &mut *self.out,
                        n,
                        n_pad,
                        chunks,
                        hd,
                        q0,
                        c0,
                    ),
                    (false, false) => value_tile::<L, 1, 1>(
                        lane,
                        &scores,
                        values,
                        &inverses,
                        &mut *self.out,
                        n,
                        n_pad,
                        chunks,
                        hd,
                        q0,
                        c0,
                    ),
                }
                c0 += take;
            }
            q0 += if count - q0 >= QP { QP } else { 1 };
        }
    }
}

/// The scores of queries `q0..q0 + Q` against key chunks `k0..k0 + K`: each lane a key, the
/// channels in ascending order.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[inline(always)]
fn score_tile<L: Lanes16, const Q: usize, const K: usize>(
    lane: L,
    queries: &[[f32; QUERY_BLOCK]],
    keys: &[[f32; LANES]],
    key_chunks: usize,
    q0: usize,
    k0: usize,
    n_pad: usize,
    scores: &mut [f32],
) {
    let mut acc = [[lane.zero(); K]; Q];
    for (d, query) in queries.iter().enumerate() {
        let row = &keys[d * key_chunks + k0..d * key_chunks + k0 + K];
        let k: [L::V; K] = std::array::from_fn(|s| lane.load(&row[s]));
        for i in 0..Q {
            let q = lane.splat(query[q0 + i]);
            for s in 0..K {
                acc[i][s] = lane.add_product(acc[i][s], q, k[s]);
            }
        }
    }
    for (i, row) in acc.iter().enumerate() {
        for (s, lanes) in row.iter().enumerate() {
            let at = (q0 + i) * n_pad + (k0 + s) * LANES;
            scores[at..at + LANES].copy_from_slice(&lane.store(*lanes));
        }
    }
}

/// The weighted values of queries `q0..q0 + Q` on channel chunks `c0..c0 + C`: each lane a
/// channel, the keys in ascending order, each sum scaled once by its query's inverse denominator
/// into `out`.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[inline(always)]
fn value_tile<L: Lanes16, const Q: usize, const C: usize>(
    lane: L,
    scores: &[f32],
    values: &[[f32; LANES]],
    inverses: &[f32; QUERY_BLOCK],
    out: &mut [f32],
    n: usize,
    n_pad: usize,
    chunks: usize,
    hd: usize,
    q0: usize,
    c0: usize,
) {
    let p: [&[f32]; Q] = std::array::from_fn(|i| &scores[(q0 + i) * n_pad..(q0 + i) * n_pad + n]);
    let mut acc = [[lane.zero(); C]; Q];
    for (k, row) in values.chunks_exact(chunks).take(n).enumerate() {
        let v: [L::V; C] = std::array::from_fn(|c| lane.load(&row[c0 + c]));
        for i in 0..Q {
            let weight = lane.splat(p[i][k]);
            for c in 0..C {
                acc[i][c] = lane.add_product(acc[i][c], weight, v[c]);
            }
        }
    }
    for (i, row) in acc.iter().enumerate() {
        let q = q0 + i;
        for (c, lanes) in row.iter().enumerate() {
            let first = (c0 + c) * LANES;
            let last = (first + LANES).min(hd);
            if first >= last {
                continue;
            }
            for (to, value) in out[q * hd + first..q * hd + last]
                .iter_mut()
                .zip(lane.store(*lanes))
            {
                *to = value * inverses[q];
            }
        }
    }
}

impl SimdKernel for Attend<'_> {
    type Output = ();

    fn scalar(self) {
        self.run::<Portable, 8, 2, 4, 5>(Portable);
    }

    // scores: sixteen accumulators, two key chunks and a query; values: twenty accumulators, five
    // value chunks and a weight
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) {
        self.run::<Avx512, 8, 3, 4, 5>(token);
    }

    // scores: four accumulators of two `ymm`, a key chunk and a query; values: two by two
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) {
        self.run::<Avx2, 4, 1, 2, 2>(token);
    }

    // AVX-512's tiles: thirty-two `q` hold fewer of them than its `zmm` do, and the tiles the
    // registers hold (four by one, two by two) re-read the keys and values more than the spills
    // cost (served, `evidence/TF-P02-104/cpu-neon-vision-arms-gb10-20261125.md`)
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) {
        self.run::<Neon, 8, 3, 4, 5>(token);
    }
}

/// **`exp(x)` for a softmax argument** (`x <= 0`, the score less the row's maximum), in a form the
/// compiler vectorizes: `x` split as `n ln 2 + r` (Cody-Waite, `|r| <= ln 2 / 2`), `exp(r)` by its
/// Taylor polynomial of degree six (relative error below `2e-7`), scaled by `2^n` through the
/// exponent bits. Arguments below `-87` (where `exp` is under `f32`'s normal range) answer zero.
#[inline(always)]
fn softmax_exp(x: f32) -> f32 {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN2_HIGH: f32 = 0.693_145_75;
    const LN2_LOW: f32 = 1.428_606_8e-6;
    let clamped = x.max(-87.0);
    let n = (clamped * LOG2_E).round_ties_even();
    let r = (clamped - n * LN2_HIGH) - n * LN2_LOW;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
    if x < -87.0 { 0.0 } else { p * scale }
}

#[cfg(test)]
#[path = "vision_engine_tests.rs"]
pub(crate) mod tests;
