// =============================================================================
// File: kernels.rs
// Description: The compiled kernel set and one checked dispatch constructor per kernel.
// Example: let kernels = KernelSet::compile(&device)?; device.run(&[kernels.fill_u32(&mut out, 7)?])?
// =============================================================================
//! Each constructor knows what its kernel reads and writes, checks every buffer against the shape,
//! and binds written buffers exclusively. That is what makes [`MetalDispatch::checked`] sound.
//!
//! **A kernel's compiled size can cost a process 1.2 GB the backend never sees** (TF-P02-104, 2026-11-20,
//! `evidence/TF-P02-104/apple-unmapped-graphics-pool-20261120.md`). A fully unrolled wide loop in a Metal compute
//! kernel can make the driver back the kernel's frame with a fixed pool of about 1.2 GB of unmapped graphics memory
//! a process (150 regions of 8 MiB under "Owned physical footprint (unmapped) (graphics)" in `footprint -p`), taken
//! at the kernel's first dispatch, trimmed only when the process idles, and outside
//! `MTLDevice.currentAllocatedSize`, so outside every figure placement prices. The decode attention's score loop did
//! it until its unroll was given a count of four in the decode partials (`chunk_scores_within` in
//! `kernels_mpp.metal`, under `KeysAhead`; four of eight ops at width 256, the counted form of the whole loop at
//! width 128): the same ops in the same order, no bit moved. The prompt attention and the DSpine block
//! attention share the loop, never took the pool, and keep it unrolled whole, written as a count past its trips (a
//! count equal to them compiled the prompt attention 20 to 40 % slower: how a loop is unrolled is worth a timing
//! too). After adding or reshaping a kernel, run it alone and read `footprint`; the card test
//! `the_chunk_kernels_take_no_driver_pool` does that for the decode partials and the prompt attention and is where a
//! new variant is listed. The branch of `chunk_scores_within` for a unit without wide steps (the M4 class) keeps its whole unroll:
//! it cannot be run on the M5 and only an M4 can say whether it takes the pool.

use crate::device::{
    KernelInput, KernelOutput, MetalBinding, MetalBuffer, MetalDevice, MetalDispatch,
    MetalPipeline, MetalViewMut, SIMD_WIDTH,
};
use crate::error::MetalError;
use crate::nano_price::WAITING_ROWS;
use crate::shape::{
    AppendShape, AttentionShape, BlockFormat, ConvShape, DeltaShape, ElementwiseShape, GateShape,
    GatherShape, GemmShape, GemvShape, KvCacheFormat, KvPaging, KvPlane, L2NormShape,
    PagedAppendShape, PreworkShape, RmsNormShape, RotaryPairing, RotaryShape, ValueHeadOrder,
    fill_elements,
};
use crate::shape::{
    ENCODER_TILE_ROWS, EncoderAttentionShape, GEMMA4_ATTENTION_WIDTHS, Gemma4AttentionShape,
};

/// **How many entries past a row's last mapped block the Apple GPU's attention reads in a block table** (the bound
/// `tenta_cache::BlockTable::SLACK_ENTRIES` holds every backend to): none. `attention_decode` (kernels.metal) walks
/// `position < positions` exactly; `attention_prefill` and `encoder_attention_paged_f16` (kernels.metal) clamp a position
/// to the last before its entry; the matrix-unit prompt, chunk and decode walks (kernels_mpp.metal: the FP8 stage,
/// `chunk_scores_within`, `chunk_value_refs`, the decode partials, Gemma 4's sliding and full) clamp every position to
/// `total_positions - 1` (`positions - 1`) before `cache.row()`, and the encoder's read ahead takes
/// `table[min(.., last_block)]`. The drafters read their own rings, never the table.
pub const TABLE_ENTRIES_READ_PAST: usize = 0;

// **Held to the shared table's bound in every build** (ADR-0069's one table): a kernel that reads further past a row
// than the table's slack fails to compile here, not on a card.
const _: () = assert!(
    tenta_cache::capacity::BlockTable::SLACK_ENTRIES
        .checked_sub(TABLE_ENTRIES_READ_PAST)
        .is_some(),
    "the Apple GPU's attention reads past a row further than the block table's slack"
);

/// The source every kernel compiles from, at run time: [`PICK_SOURCE`], whose order of a pick others read, then the rest.
pub const KERNEL_SOURCE: &str = concat!(
    include_str!("picks.metal"),
    "\n",
    include_str!("kernels.metal")
);

/// The matrix units' operation the sources below share, compiled after [`KERNEL_SOURCE`].
pub(crate) const MATRIX_OPERATION_SOURCE: &str = include_str!("matrix_operation.metal");

/// The matrix-unit kernels (Metal Performance Primitives), compiled after [`MATRIX_OPERATION_SOURCE`] and
/// used only where the compiler accepts them (TF-P02-096).
pub const MPP_SOURCE: &str = include_str!("kernels_mpp.metal");

/// The probe of the cooperative tensors' layout, compiled and run alone before the sources above.
const PROBE_SOURCE: &str = include_str!("matrix_probe.metal");
const WIDE_STEPS_SOURCE: &str = include_str!("wide_steps_probe.metal");
const NARROW_TILE_SOURCE: &str = include_str!("narrow_tile_probe.metal");
const SHORT_TILE_SOURCE: &str = include_str!("short_tile_probe.metal");

// The token-int8 products (Muse Glimmer's int8 activations against one-run `Q4_K` planes), compiled after [`MPP_SOURCE`].
mod picks;
mod token_int8;
pub(crate) use picks::{PICK_THREADS, PickKernels, merged_candidates};
pub use token_int8::{TOKEN_INT8_SOURCE, TokenInt8Kernel};

/// **The weight rows a SIMD group of the lone-row `Q4_0` product answers** (`LONE_ROW_WEIGHT_ROWS` of
/// `kernels_mpp.metal`): four, the fastest of 1, 2, 4 and 8 on the M5 Max (2026-12-05). It moves no bit: each row's sum
/// is its own lanes' alone.
pub(crate) const LONE_ROW_WEIGHT_ROWS: u32 = 4;

/// **The SIMD groups of the lone-row affine product's threadgroup** (`LONE_AFFINE_SPLIT` of `kernels_mpp.metal`): they
/// take a row's 128-wide steps in turn, and their sums meet in group order.
pub(crate) const LONE_AFFINE_SPLIT: u32 = 8;

/// **The partial sums of a lone row's affine product by its plane's shape** (`(rows, columns, partials)`): 8 (a
/// threadgroup a 32-row group, a lane a row), 16 (16 rows, two lanes a row) or 32 (8 rows, four lanes a row); a shape
/// the table does not name takes 8. Step `b` goes to sum `b % partials`, the sums meet in order: a function of the
/// plane's shape alone, its definition `lone_row_affine_oracle` at that count. The rows are the 31B's planes, measured
/// on the M5 Max serially over 4-bit weights rotated past the cache (8 / 16 / 32 sums, ms a product): down 5,376 x
/// 21,504 0.1364 / 0.1222 / 0.1165 (MLX's `qmv_fast` 0.1295); q 8,192 x 5,376 0.0505 / 0.0473 / 0.0473 (`qmv` 0.0470);
/// o 5,376 x 8,192 0.0546 / 0.0492 / 0.0483 (0.0526); a full layer's q 16,384 x 5,376 0.0898 / 0.0887 / 0.0888 and o
/// 5,376 x 16,384 0.1049 / 0.0944 / 0.0905; k and v 4,096 x 5,376 0.0284 / 0.0280 / 0.0269; gate and up 21,504 x 5,376
/// 0.1149 / 0.1143 / 0.1146. A full layer's k, 2,048 x 5,376, keeps 8 (0.0155 / 0.0170 / 0.0174): too few rows to cut
/// (`evidence/TF-P02-104/apple-gemma4-decode-1k-split-20261216.md`).
const LONE_AFFINE_PARTIALS_BY_SHAPE: [(u32, u32, u32); 7] = [
    (5_376, 21_504, 32),
    (8_192, 5_376, 16),
    (5_376, 8_192, 32),
    (16_384, 5_376, 16),
    (5_376, 16_384, 32),
    (4_096, 5_376, 32),
    (21_504, 5_376, 16),
];

/// The partial sums [`LONE_AFFINE_PARTIALS_BY_SHAPE`] names for a plane of `rows × columns`.
pub(crate) fn lone_affine_partials(rows: u32, columns: u32) -> u32 {
    LONE_AFFINE_PARTIALS_BY_SHAPE
        .iter()
        .find(|(r, c, _)| *r == rows && *c == columns)
        .map_or(LONE_AFFINE_SPLIT, |(_, _, partials)| *partials)
}

/// `MPP_TILE_N`, `MPP_TILE_M` and `MPP_SIMDGROUPS` in the MPP source: a threadgroup covers 64
/// weight rows by 128 tokens with eight SIMD groups.
const MPP_ROWS_TILE: usize = 64;
/// The wide and the narrow token tile of the prompt product (`nax_gemm_h<Format, BM>`): a SIMD
/// group owns 32 tokens by half the weight rows, so a tile has `BM / 32 * 2` of them.
const MPP_TOKENS_TILE: usize = 128;
pub(crate) const MPP_TOKENS_TILE_NARROW: usize = 64;
/// The narrow tile serves above the tie cores where its modelled time is under 100/105 (95.2 %) of the wide tile's,
/// except for the products [`short_cheap_product`] names, which take it wherever it is modelled no slower.
const MPP_NARROW_GAIN_PERCENT: usize = 5;
/// Fewer tokens than this run the simdgroup kernel: a tile of 128 tokens would be mostly padding.
pub const MPP_MIN_TOKENS: u32 = 32;

/// **The tokens of one channel a causal convolution thread answers** (`CONV_TOKEN_BLOCK`): at least the widest kernel's
/// `MAX_CONV_KERNEL - 1` rows of history, so only a channel's first block reaches before the pass.
pub(crate) const CONV_TOKEN_BLOCK: usize = 8;
const _: () = assert!(CONV_TOKEN_BLOCK + 1 >= crate::shape::MAX_CONV_KERNEL as usize);

/// The head width the prompt's selected-blocks attention is compiled for (`attention_prompt_selected_paged_f16_*`): the
/// QSA layers' heads of Qwen4-35B-A3B.
pub const SELECTED_ATTENTION_WIDTH: u32 = 256;
/// The most query heads a key head serves in the prompt's selected-blocks attention: one fragment's sixteen rows.
pub const SELECTED_GROUP_MOST: u32 = 16;
/// **The first position whose prompt row walks its own list of selected blocks** (`attention_prompt_selected`): a row
/// before it sees no more complete blocks than the budget, so the shared rule gives it every block it attends
/// (`tenta_schedule::qsa::selects`) and it runs as plain causal attention, its mask unread (oMLX's cut, the budget and a
/// block less one: 2,051). Chosen by a row's position alone, so a row's bits stay its own.
pub const SELECTED_LIST_FROM: u32 = tenta_schedule::qsa::DENSE_LAST_POSITION as u32 + 1;
const _: () = assert!(!tenta_schedule::qsa::selects(
    SELECTED_LIST_FROM as usize - 1
));
const _: () = assert!(tenta_schedule::qsa::selects(SELECTED_LIST_FROM as usize));

/// **The rows of a prompt run from `history` that run as causal attention** (`KernelSet::attention_prompt_selected`):
/// those before [`SELECTED_LIST_FROM`], at most `tokens`. A run is launched as these rows, then the rest.
#[must_use]
pub(crate) const fn causal_prompt_rows(history: u32, tokens: u32) -> u32 {
    let causal = SELECTED_LIST_FROM.saturating_sub(history);
    if causal < tokens { causal } else { tokens }
}

/// The most query heads one threadgroup of the DFlash drafter's attention answers (`dflash_attention_f16`), a key head's
/// others in the next.
const DFLASH_GROUP_MOST: u32 = 4;
/// The widest head the DFlash drafter's attention reads.
pub const DFLASH_WIDTH_MOST: u32 = 128;

/// The step order's K groups (`STEP_ORDER_GROUPS` in `kernels_mpp.metal`; owner decisions of 2026-11-14 and
/// 2026-11-15): group g of a Q4_K or Q6_K row is the two 32-wide steps of every block whose codes share their bytes
/// (Q4_K 2g and 2g + 1; Q6_K s and s + 2, s = 4 (g / 2) + g % 2).
pub(crate) const STEP_ORDER_GROUPS: usize = 4;
/// The SIMD groups of a threadgroup of the step-order vector product (`vec_decode_*_steps`).
const VECTOR_STEP_SIMD_GROUPS: usize = 2;
/// The token rows a threadgroup of the step-order vector product holds (`vec_decode_*_steps_r*`), by format; a word of
/// at most the last runs on it, a wider one on the unit's decode tile (measured on the M4, 2026-11-15: at 8 rows the
/// vector product is no faster than the tile for Q4_K and 19 % slower for Q6_K, `step_order_small_product_speed`).
const VECTOR_STEP_ROWS_Q4K: [u32; 3] = [1, 2, 4];
const VECTOR_STEP_ROWS_Q6K: [u32; 3] = [1, 2, 4];

const ELEMENTWISE_THREADS: usize = 256;
/// `DSPINE_ROW_THREADS` in the source: one threadgroup a row of the DSpine bridge's row scale.
const DSPINE_ROW_THREADS: usize = 256;
/// `DSPINE_TOP_THREADS` in the source: one threadgroup a (slice, row) of the DSpine candidates.
const DSPINE_TOP_THREADS: usize = 128;
/// The split and the slices are the platform-free charge's too (`crate::dspine`), so they are defined there.
pub use crate::dspine::{DSPINE_SPLIT_POSITIONS, DSPINE_TOP_SLICES};
/// The candidates a slice answers, `DSPINE_TOP` in the source.
pub const DSPINE_TOP: usize = 16;
/// `NAX_SIMD_GROUPS` in the MPP source: the most query heads of one key head a DSpine attention
/// threadgroup carries (a SIMD group each).
const DSPINE_MOST_HEADS_A_KEY_HEAD: u32 = 4;

/// **The geometry of one DSpine block attention dispatch**: `seats` blocks of `block` rows, each of
/// `heads` query heads over `kv_heads` key heads of `width`, within `window` positions, over rings
/// of `ring` positions a seat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DspineAttentionShape {
    pub heads: u32,
    pub kv_heads: u32,
    pub width: u32,
    pub block: u32,
    pub window: u32,
    pub seats: u32,
    pub ring: u32,
}

impl DspineAttentionShape {
    fn refuse(&self, reason: String) -> MetalError {
        MetalError::InvalidShape {
            kernel: "dspine_attention_partials_f16",
            reason: format!("{self:?}: {reason}"),
        }
    }

    /// Records a (row, head): the splits a block of `block` rows within `window` can reach.
    #[must_use]
    pub fn splits(&self) -> usize {
        (self.window as usize + self.block as usize - 1).div_ceil(DSPINE_SPLIT_POSITIONS) + 1
    }

    /// Bytes of the query rows and of the attended rows.
    #[must_use]
    pub fn query_bytes(&self) -> usize {
        self.seats as usize * self.block as usize * self.heads as usize * self.width as usize * 4
    }

    /// Bytes of the split records.
    #[must_use]
    pub fn partial_bytes(&self) -> usize {
        self.seats as usize
            * self.block as usize
            * self.heads as usize
            * self.splits()
            * (self.width as usize + 2)
            * 4
    }

    fn words(&self) -> Vec<u8> {
        words(&[
            self.heads,
            self.kv_heads,
            self.block,
            self.window,
            self.splits() as u32,
            (self.width as f32).sqrt().recip().to_bits(),
        ])
    }

    /// **Admits the geometry and every seat record** against rings of `ring_bytes` bytes: a seat's
    /// block lies at or after its ring's base and within the ring, and the ring within the buffer.
    fn admit(&self, seats: &[u8], ring_bytes: usize) -> Result<(), MetalError> {
        if self.kv_heads == 0
            || !self.heads.is_multiple_of(self.kv_heads)
            || self.heads / self.kv_heads > DSPINE_MOST_HEADS_A_KEY_HEAD
            || self.width != 128
            || self.block == 0
            || self.block > 16
            || self.window == 0
            || self.seats == 0
            || self.ring < self.block
        {
            return Err(self.refuse("not a geometry the kernel is compiled for".to_owned()));
        }
        let records = self.seats as usize;
        if seats.len() < records * 16 {
            return Err(self.refuse(format!("{} bytes of seat records", seats.len())));
        }
        let rows = ring_bytes / (self.kv_heads as usize * self.width as usize * 2);
        for record in seats[..records * 16].as_chunks::<16>().0 {
            let word = |index: usize| {
                u32::from_le_bytes([
                    record[4 * index],
                    record[4 * index + 1],
                    record[4 * index + 2],
                    record[4 * index + 3],
                ]) as usize
            };
            let (origin, first, base) = (word(0), word(1), word(2));
            if first < base
                || first + self.block as usize - base > self.ring as usize
                || origin + self.ring as usize > rows
            {
                return Err(self.refuse(format!(
                    "a seat at {first} from {base} at ring row {origin} of {rows}"
                )));
            }
        }
        Ok(())
    }
}
pub(crate) const RMS_NORM_THREADS: usize = 256;

/// **The threadgroup width of Gemma 4's post norm by its row's width** (`gemma4_post_norm_f32`): a row of more than
/// `.0` columns runs `.1` threads, the widest row that applies; a narrower one runs `RMS_NORM_THREADS`. The width sets
/// the order of the squares' sum, so the bits are this table's on every road (prompt, decode, verify, alone and in a
/// batch): a function of the row's width alone. The 31B's 5,376 columns at 512 threads hold 10.5 a thread in the
/// narrow form, 9.9 to 10.1 us a norm in place on the M5 Max where 256 threads took 15.6
/// (`evidence/TF-P02-104/apple-gemma4-decode-1k-split-20261216.md`); 1,024 threads were no faster. The test holds each
/// width to `rms_norm_f32` run at that width (`gemma4_post_norm_answers_the_kernels_it_replaces`).
const GEMMA4_POST_NORM_THREADS_BY_WIDTH: [(u32, usize); 1] = [(4_096, 512)];

/// The threadgroup width [`GEMMA4_POST_NORM_THREADS_BY_WIDTH`] names for a row of `columns`.
pub(crate) fn gemma4_post_norm_threads(columns: u32) -> usize {
    GEMMA4_POST_NORM_THREADS_BY_WIDTH
        .iter()
        .filter(|(past, _)| columns > *past)
        .map(|(_, threads)| *threads)
        .max()
        .unwrap_or(RMS_NORM_THREADS)
}

/// The columns a thread of `gemma4_post_norm_f32`'s narrow form holds in registers (`GEMMA4_POST_NORM_HELD` of
/// `kernels.metal`): a row past this many a thread takes the wide form.
const GEMMA4_POST_NORM_HELD: usize = 16;
/// A chained row's source that names no record: the token the host gave stays (`chain_tokens_u32`).
pub const CHAIN_SOURCE_GIVEN: u32 = u32::MAX;

/// **Whether the matrix-unit prompt product reads `format` at `columns`**, the device's units aside
/// ([`KernelSet::mpp_gemm_serves`] on a set that compiled them): a K-quant, a Q8 or affine step, a BF16/FP4 resident or a
/// file's `Q4_0` or `F16` plane, its width whole K chunks (256 columns; an affine step's 128).
#[must_use]
pub(crate) const fn mpp_format_serves(format: BlockFormat, columns: u32) -> bool {
    match format {
        BlockFormat::Q4K
        | BlockFormat::Q5K
        | BlockFormat::Q6K
        | BlockFormat::Q8Step
        | BlockFormat::Bf16
        | BlockFormat::Mxfp4
        | BlockFormat::Nvfp4
        | BlockFormat::Q40
        | BlockFormat::F16 => columns.is_multiple_of(256),
        // A 128-wide step is the K chunk.
        BlockFormat::Affine(_) => columns.is_multiple_of(128),
        _ => false,
    }
}

/// **The fold's own conditions on a read** at a product split of `split` (the product's rows the read's
/// `branches · hidden`, four branches of whole 16-column tiles, an affine matrix whose split is not one accumulator).
#[must_use]
pub(crate) fn mix_read_folds_at(
    shape: GemmShape,
    read: crate::stream_shape::StreamReadShape,
    split: usize,
) -> bool {
    let matrix = shape.matrix();
    matches!(matrix.format(), BlockFormat::Affine(_))
        && split != 1
        && read.branches() == 4
        && read.hidden().is_multiple_of(16)
        && matrix.rows() as usize == read.branches() * read.hidden()
        && shape.tokens() as usize == read.rows()
}

/// **Whether the bf16 road's folded `up` product serves `shape` and `read` on any device with matrix units**
/// ([`KernelSet::mix_read_product_serves_bf16`] at the matrix's own split, [`product_split`]): the metadata's half of
/// the rule, which the load decides the road and its `f32` recurrent state by
/// (`crate::hybrid::stream::bf16_road_serves`).
#[must_use]
pub(crate) fn bf16_mix_read_serves(
    shape: GemmShape,
    read: crate::stream_shape::StreamReadShape,
) -> bool {
    shape.tokens() >= 1
        && mpp_format_serves(shape.matrix().format(), shape.matrix().columns())
        && mix_read_folds_at(shape, read, product_split(shape.matrix()))
}

/// The gather kernels write one element of every block per thread.
const GATHER_THREADS: usize = 256;
/// `ATTENTION_MAX_SIMD_GROUPS` in the source.
const ATTENTION_MAX_SIMD_GROUPS: usize = 8;
/// `PREFILL_ROWS` in the source: query rows per prefill attention threadgroup.
const PREFILL_ROWS: usize = 8;
/// One SIMD group per row, four rows per threadgroup.
const L2_NORM_ROWS_PER_THREADGROUP: usize = 4;
/// The SIMD groups (one a head and block of tokens) of a `gdn_prework_f32` threadgroup.
pub(crate) const PREWORK_HEADS_PER_THREADGROUP: usize = 4;
/// `DELTA_SPLIT` in the source: threads per value column of `gated_delta_f32` (heads other than 128 wide).
const DELTA_SPLIT: usize = 4;
/// The most rows a pass of the width-128 delta rule runs on its parts kernel (`gated_delta_w128_h16_parts`,
/// `gated_delta_w128_f32_parts`: a column's eight parts on SIMD groups, two barriers a row; the pipelined kernel's bytes): a
/// decode row and a verify. Measured on the M5 Max (Qwen4-35B-A3B's 16 key and 32 value heads, diagnostic,
/// `delta_rule_column_cut_speed`, 2026-12-13): one row 5.5 us (half) and 6.5 us (`f32`), 16 rows 24 us on either, so a
/// longer pass takes the pipelined kernel.
pub(crate) const DELTA_PARTS_MOST_TOKENS: u32 = 16;
/// `DELTA_LANES` and `DELTA_LANE_COLUMNS` in the source: the width-128 delta rule's lanes a value column and the
/// columns of its pipelined threadgroup (eight threadgroups a head).
pub(crate) const DELTA_LANES: usize = 8;
const DELTA_LANE_COLUMNS: usize = 16;
/// The virtual K groups of the matrix-unit product of a matrix: the SIMD groups of its decode tile
/// (4 for a large matrix, more for a small one, one for an affine matrix of [`AFFINE_ONE_ACCUMULATOR`]), which the
/// prompt product reproduces group by group. A property of the format and the matrix's shape alone, never of a row
/// count, a batch or a caller, so every row of every pass sums in one order. Gemma 4's affine prompt rows are the one
/// exception, by kind: they take one chain ([`KernelSet::gemm_affine_prompt_chain`]) and its decode rows this split
/// (ADR-0050 amendment of 2026-12-15).
pub(crate) fn product_split(shape: GemvShape) -> usize {
    let format = shape.format();
    // an affine matrix is measured at its `f32`-header bytes, so the header width a release keeps its pairs in (the
    // native-format rule) moves no row's order
    let weight_bytes = match format {
        BlockFormat::Affine(setting) => {
            let wide = setting.with_header(tenta_execution_artifact::AffineScaleEncoding::F32);
            shape.weight_bytes() / setting.step_bytes() * wide.step_bytes()
        }
        _ => shape.weight_bytes(),
    };
    if let BlockFormat::Affine(setting) = format
        && AFFINE_ONE_ACCUMULATOR
            .iter()
            .any(|(bits, class)| *bits == setting.bits() && class.holds(shape, weight_bytes))
    {
        return 1;
    }
    if weight_bytes > NAXD_SMALL_BYTES {
        NAXD_SPLIT
    } else if matches!(
        format,
        BlockFormat::Mxfp4
            | BlockFormat::Nvfp4
            | BlockFormat::Q4K
            | BlockFormat::Q5K
            | BlockFormat::Q6K
    ) {
        NAXD_SPLIT_SMALL_FP4
    } else if matches!(format, BlockFormat::Affine(_)) {
        NAXD_SPLIT_SMALL_AFFINE
    } else {
        NAXD_SPLIT_SMALL
    }
}

/// The shapes of an affine matrix [`product_split`] reads, each at the `f32`-header bytes it is measured at.
#[derive(Clone, Copy, Debug)]
pub(crate) enum AffineShapeClass {
    /// A matrix past [`NAXD_SMALL_BYTES`] whose columns (K) are at least this many times its rows (N): a model's down
    /// projection, which few row tiles cover and whose K is long.
    ReducingBy(u32),
    /// A matrix of at most [`NAXD_SMALL_BYTES`] whose rows (N) are at least `times` its columns (K) and whose K is at
    /// least `columns`: a projection that widens a short hidden row (Qwen4-35B-A3B's Gated DeltaNet `qkv` and `z` and
    /// its attention's query, 8192 and 4096 by 2048).
    Widening { times: u32, columns: u32 },
}

impl AffineShapeClass {
    fn holds(self, shape: GemvShape, weight_bytes: usize) -> bool {
        match self {
            Self::ReducingBy(times) => {
                weight_bytes > NAXD_SMALL_BYTES && shape.columns() >= times * shape.rows()
            }
            Self::Widening { times, columns } => {
                weight_bytes <= NAXD_SMALL_BYTES
                    && shape.columns() >= columns
                    && shape.rows() >= times * shape.columns()
            }
        }
    }
}

/// **The affine matrices summed with one accumulator over K** (split 1: the prompt product `nax_affine_gemm_one_*`, the
/// decode tile `nax_decode_affine_one_*`, MLX's own order), each a width and a shape class; every other matrix keeps
/// its split (eight at most [`NAXD_SMALL_BYTES`], four above). The prompt product is faster under one accumulator for
/// every matrix measured (it folds no K groups' sums); the decode tile, one chain a 32-row tile, is slower than the
/// split tile except where K is long over few rows, so a row holds where the prompt product gains more than the decode
/// tile loses.
///
/// Past [`NAXD_SMALL_BYTES`], measured on the M5 Max, 2026-12-09, every Gemma 4 31B matrix the engine runs, group 64,
/// the production pipelines sustained and alternated in one process (diagnostic; decode at 2, 4, 8, 16 tokens in us,
/// split four then one; the prompt product at 512 rows in us):
/// - 8 bits, down 5376 x 21504: 292.3, 294.4, 301.0, 308.0 against 268.1, 266.7, 270.8, 278.3; 2762.6 against 2529.1.
/// - 8 bits, full attention's output 5376 x 16384: 219.1, 223.1, 224.9, 231.8 against 200.1, 199.7, 203.1, 206.5;
///   2096.7 against 1907.9.
/// - 4 bits, down 5376 x 21504: 186.6, 195.8, 216.2, 221.7 against 185.9, 187.8, 190.0, 196.5; 2516.5 against 2488.2.
///
/// Left at four: 8 bits, sliding attention's output 5376 x 8192 (78.3 against 84.8 at 2 tokens), its query 8192 x 5376
/// (61.6 against 94.4), full attention's query 16384 x 5376 (186.4 against 209.6), the gate and the up 21504 x 5376
/// (242.9 against 277.2), the head 262144 x 5376 (2665.8 against 2754.5); 4 bits, full attention's output 5376 x 16384
/// (129.4 against 140.5), and the gate and the up, whose prompt product the probe had at 51.8 against 50.6 TFLOPS and
/// whose decode tile at 7 to 9 % slower.
///
/// At most [`NAXD_SMALL_BYTES`], measured on the M5 Max, 2026-12-13, Qwen4-35B-A3B's 8-bit matrices, their pairs in
/// the release's bf16 header (`diagnostic_qwen4_affine_products`; the prompt product at 2,048 rows on the `f32` road,
/// then the bf16 road's, and the decode tile at 2 and 16 tokens, split eight against one, in us, best of nine,
/// alternated): `qkv` and the query 8192 x 2048 1232.0 against 1138.8, 1271.1 against 1151.0, 29.4 and 33.5 against
/// 37.3 and 38.7; `z` 4096 x 2048 625.8 against 578.0, 644.5 against 585.4, 16.0 and 17.0 against 22.2 and 22.6. An
/// 8,192-token prompt's 160 query products and 120 `z` products save about 21 ms on the `f32` road and 26 ms on the
/// bf16 road; a decode step of 2 to 16 rows pays about 0.42 ms. Left at eight: the output 2048 x 4096 (644.7 against
/// 598.6 at 2,048 rows, but 14.9 against 33.7 us at 2 tokens: the tile's chain of K / 16 operations bounds it, and its
/// 160 products would save about 7 ms of an 8,192-token prompt for 0.76 ms a decode step), the key and value 512 x 2048,
/// the index 640 x 2048, the gates 32 x 2048 and the shared expert's (each 6.0 to 8.1 against 8.9 to 20.7 us in the
/// tile), the stream's `[down | inject]` 260 x 8192 (17.5 against 60.6) and `up` 8192 x 256 (its read folds the block
/// input into the split product, `KernelSet::mix_read_product_serves`).
pub(crate) const AFFINE_ONE_ACCUMULATOR: [(u32, AffineShapeClass); 3] = [
    (8, AffineShapeClass::ReducingBy(3)),
    (4, AffineShapeClass::ReducingBy(4)),
    (
        8,
        AffineShapeClass::Widening {
            times: 2,
            columns: 2_048,
        },
    ),
];

/// **An affine kernel's pipelines, each built for the header width it reads** (function constant 0 of
/// `kernels.metal`, [`affine_header`]'s code): the width is a constant of the code, so no step of a product reads it at
/// run time (a runtime word cost Qwen4-35B-A3B's decode 1.2 ms a step). One entry a setting of the family, in its own
/// order; the `f32` header at every group, the half widths only at the groups of at most 64 that keep one
/// ([`tenta_schedule::stream::StreamAffineHeaders`]).
pub(crate) struct ByHeader(Vec<[Option<MetalPipeline>; 3]>);

impl ByHeader {
    /// The family's pipelines: `names` each a function and the group its setting reads (`None` a function that reads
    /// the group from its words, built for every header).
    pub(crate) fn build(
        device: &MetalDevice,
        library: &crate::device::MetalLibrary,
        names: impl IntoIterator<Item = (String, Option<usize>)>,
    ) -> Result<Self, MetalError> {
        let mut entries = Vec::new();
        for (name, group) in names {
            let mut entry: [Option<MetalPipeline>; 3] = [None, None, None];
            for (code, slot) in entry.iter_mut().enumerate() {
                if code == 0 || group.is_none_or(|group| group <= 64) {
                    *slot = Some(device.pipeline_with(library, &name, &[code as u32])?);
                }
            }
            entries.push(entry);
        }
        Ok(Self(entries))
    }

    /// The family with each pipeline kept only where it runs `threads` threads a threadgroup.
    pub(crate) fn written_for(mut self, threads: usize) -> Self {
        for slot in self.0.iter_mut().flatten() {
            if slot
                .as_ref()
                .is_some_and(|pipeline| pipeline.max_threads_per_threadgroup() < threads)
            {
                *slot = None;
            }
        }
        self
    }

    /// The pipeline of entry `index` built for `setting`'s header.
    pub(crate) fn of(
        &self,
        index: usize,
        setting: tenta_execution_artifact::AffineResident,
    ) -> Option<&MetalPipeline> {
        self.0
            .get(index)?
            .get(affine_header(setting) as usize)?
            .as_ref()
    }

    /// [`Self::of`], refused by name where no pipeline reads the setting.
    pub(crate) fn at(
        &self,
        kernel: &'static str,
        index: usize,
        setting: tenta_execution_artifact::AffineResident,
    ) -> Result<&MetalPipeline, MetalError> {
        self.of(index, setting)
            .ok_or_else(|| MetalError::InvalidShape {
                kernel,
                reason: format!("no pipeline reads {setting:?}"),
            })
    }
}

/// **The entry of an affine prompt family** (`nax_affine_gemm_b*`, `nax_affine_mix_read_b*`): the setting, and its
/// width's and group's places in [`tenta_execution_artifact::AFFINE_BITS`] and
/// [`tenta_execution_artifact::AFFINE_GROUPS`].
fn affine_gemm_entry(
    format: BlockFormat,
    kernel: &'static str,
) -> Result<(tenta_execution_artifact::AffineResident, usize, usize), MetalError> {
    let [bits, group, _] = affine_setting(format);
    let BlockFormat::Affine(setting) = format else {
        return Err(MetalError::InvalidShape {
            kernel,
            reason: format!("{format:?} is no affine format"),
        });
    };
    let width = tenta_execution_artifact::AFFINE_BITS
        .iter()
        .position(|known| *known == bits)
        .ok_or_else(|| MetalError::InvalidShape {
            kernel,
            reason: format!("an affine width of {bits} bits has no prompt product"),
        })?;
    let grouping = tenta_execution_artifact::AFFINE_GROUPS
        .iter()
        .position(|known| *known == group as usize)
        .ok_or_else(|| MetalError::InvalidShape {
            kernel,
            reason: format!("an affine group of {group} columns has no prompt product"),
        })?;
    Ok((setting, width, grouping))
}

/// The widths with a one-accumulator prompt product and decode tile (`nax_affine_gemm_one_b*`,
/// `nax_decode_affine_one_b*`), in their order: the widths of [`AFFINE_ONE_ACCUMULATOR`].
const AFFINE_ONE_BITS: [u32; 2] = [4, 8];
/// The widths `nax_decode_affine_short_t` is built for.
const AFFINE_SHORT_BITS: [u32; 3] = [4, 6, 8];
/// **The most threadgroups an affine decode launch runs in tiles of 16 weight rows** (`nax_decode_affine_short_t`, by 16
/// tokens); one that would need more runs the 32-row tile, the same bits either way. A launch of few tiles lasts as long
/// as one K group's chain, which the narrower operations shorten; past two a core the tiles queue and the second
/// threadgroup is paid for. Measured on the M5 Max (40 cores), 2026-12-26, one launch behind another, best of twelve
/// alternated, us, the 32-row tile then this one (diagnostic):
/// - 8 bits, 260 x 8192 (17 tiles) 15.13 and 11.77 at 6 tokens, 18.88 and 14.63 at 64 (68 tiles); 32 x 2048 4.88 and
///   3.89; 640 x 2048 (40) 6.58 and 5.04, 5.90 and 5.32 at 32 tokens (80), 7.81 and 8.13 at 64 (160); 512 x 2048 5.35
///   and 4.64; 1024 x 4096 (64) 11.65 and 10.86, 12.91 and 14.69 at 32 tokens (128); 2048 x 4096 (128) 18.94 and 20.23.
/// - 6 bits, 640 x 2048 9.78 and 5.95. 4 bits, 1024 x 4096 9.07 and 7.73, 64 x 1024 3.36 and 2.96, 2048 x 6144 (128)
///   17.77 and 19.79.
const AFFINE_SHORT_TILES: usize = 80;

/// The SIMD groups of the one-accumulator affine decode tile (`NAXO_SIMD_GROUPS` in the source).
const NAXO_SIMD_GROUPS: usize = 2;

/// The SIMD groups sharing a decode tile's K range: 4 for a large matrix, 16 (more loads in flight)
/// for one of at most [`NAXD_SMALL_BYTES`], which four groups leave latency-bound. The choice
/// depends on the matrix alone, so every row of every pass of a matrix runs the same kernel.
const NAXD_SPLIT: usize = 4;
const NAXD_SPLIT_SMALL: usize = 16;
/// An affine matrix of at most [`NAXD_SMALL_BYTES`] splits K eight ways, in the prompt product and the decode tile alike
/// (one order for both). Its 128-wide steps are half a K-quant super-block, and its dequantisation (unpacking and a
/// fused multiply-add a weight) is dearer than Q8's, so eight groups: on the M5 Max, Jina v5 MLX 4-bit, one 20-token
/// input 22 ms at one group, 10 at four, 8 to 9 at eight and sixteen
/// (`evidence/TF-P02-079/affine-decode-tile-m5-20261106.md`).
const NAXD_SPLIT_SMALL_AFFINE: usize = 8;
/// The K-quant and FP4 decode kernels read their weights as words and hold more bytes in flight per
/// group, so their small matrices split K eight ways (measured on 5,120 x 6,144: Q4_K 435 GB/s
/// against 382 at sixteen, Q6_K 458 against 387; MXFP4 417 against 333).
const NAXD_SPLIT_SMALL_FP4: usize = 8;
const NAXD_SMALL_BYTES: usize = 36_000_000;

/// The least threadgroups (32-row tiles by 16-row token tiles) a word gives a Q8 step matrix split sixteen ways for
/// its decode tile to run eight SIMD groups of two K groups each ([`KernelSet::decode_simd_groups`]). On the M5 Max,
/// 2026-12-18, dispatches one after another in one command buffer over 800 MB of weight copies
/// (`q8_step_spread_speed`, diagnostic), sixteen groups against eight in us: VoxCPM2's local words of eight streams
/// 12288x2048 62.5 against 56.8, 2048x6144 30.3 against 28.9, 2560x2048 17.7 against 15.8, 2048x2048 11.5 against 11.2;
/// its guided local words of 176 rows 1024x4096 52.0 against 47.9, 1024x2048 32.7 against 24.7, of 22 rows 1024x4096
/// 14.6 against 13.8; one row 4096x4096 42.6 against 40.4, 8192x2048 44.1 against 37.7, 1536x4096 18.9 against 17.3;
/// 64 threadgroups 1024x4096 at 17 rows 14.7 against 13.7. Below the bound eight lose: 1024x4096 at 8 rows (32
/// threadgroups) 11.2 against 13.0, 1024x3072 9.1 against 11.3; a K of 1,024 (four blocks of sixteen groups) is level
/// either way (8192x1024 at 22 rows 27.9 against 28.2).
const Q8_STEP_SPREAD_THREADGROUPS: usize = 48;

/// The least weight bytes of a `Q4_0` matrix whose decode tile runs half its split's SIMD groups
/// ([`KernelSet::decode_simd_groups`]).
const Q40_SPREAD_BYTES: usize = 4_000_000;

/// The rows a multi-row matrix-vector dispatch takes at most.
pub const GEMV_ROWS_MAX: u32 = 8;

/// The pipelines that append to the narrow paged cache (`KvCacheFormat::Fp8`): E4M3 codes under a
/// scale a position and key head.
struct CacheKernels {
    kv_append: MetalPipeline,
}

/// The chunked attention pipelines of one cache format and head width.
struct ChunkPipelines {
    suffix: &'static str,
    width: u32,
    prefill: MetalPipeline,
    partials: MetalPipeline,
    verify: MetalPipeline,
}

/// Gemma 4's attention pipelines of one head width (`GEMMA4_ATTENTION_INSTANCES`).
struct Gemma4AttentionPipelines {
    width: u32,
    /// The prompt walk of one row group a threadgroup, and the one that also writes the half copy of its output.
    prompt: [MetalPipeline; 2],
    /// [`Self::prompt`] at two row groups a threadgroup: the hand layout's alone.
    prompt_two_row_groups: Option<[MetalPipeline; 2]>,
    partials: MetalPipeline,
    /// The decode partials of a pass of at most [`GEMMA4_SPREAD_ROWS_MOST`] rows: a threadgroup a KV head, its SIMD
    /// groups the chunk's value columns (the same bits as [`Self::partials`]).
    partials_spread: MetalPipeline,
}

/// **The most rows of a seat's decode run whose Gemma 4 partials spread a chunk's value columns over a threadgroup**: a
/// one-row run (every seat's decode step, whatever the pass's seat count) leaves three of a threadgroup's four SIMD groups
/// idle on a lone KV head; spread, SIMD group 0 scores the chunk and the four answer its columns
/// (`evidence/TF-P02-104/apple-gemma4-attention-columns-20261204.md`). A verify's run of several rows keeps the kernel
/// that takes a chunk's KV heads a SIMD group each: it is not measured spread. The choice is the run's own length, and
/// either kernel answers every column's bits (`the_gemma4_attention_answers_the_reference_alone_and_in_a_batch` holds a
/// row alone, spread, to the same row in a run and in a prompt).
pub(crate) const GEMMA4_SPREAD_ROWS_MOST: u32 = 1;

/// **The Gemma 4 head layouts whose prompt walk runs two row groups of sixteen rows a threadgroup** (32 rows, eight SIMD
/// groups; `gemma4_attention_prompt`'s `ROW_GROUPS`), each `(query heads, key heads, head width)`; every other layout,
/// and every layout outside the hand layout, runs one. A property of the model's heads alone, never of a row count, a
/// batch or a caller, and either form answers every row the same bits
/// (`a_pass_of_any_row_count_answers_each_row_its_own_bits` runs both). A row holds where two row groups are faster at
/// both the 8K and the 32K end. Measured on the M5 Max, 2026-12-15, `gemma4_prompt_walk_speed` under the score loop's
/// unroll of two (`GEMMA4_PROMPT_SCORE_UNROLL`; diagnostic: a piece of 256 rows, the engine's, over one seat of 32,768
/// positions; the two forms alternated run by run, sustained; the median of three processes' best of six, ms at the 8K
/// end and at the 32K end, one row group then two; both read the query's half copy):
/// - E2B full, 8 over 1 of 512: 1.131 against 1.010, 4.652 against 4.035.
/// - E4B full, 8 over 2 of 512: 1.165 against 1.026, 4.802 against 4.106.
/// - 31B full, 32 over 4 of 512: 4.172 against 3.866, 17.701 against 15.844 (one row group lost nothing under the whole
///   unroll, 4.317 against 4.334 and 17.992 against 18.101 on 2026-12-09; the unroll of two lets the second row group's
///   loads overlap).
/// - 31B sliding, 32 over 16 of 256: 0.309 against 0.306, 0.307 against 0.310: level within 1 % under the unroll of two,
///   kept as 2026-12-09 measured it (0.331 against 0.316, 0.330 against 0.316).
///
/// Left at one: E2B and E4B sliding, 8 over 1 and over 2 of 256 (0.048 to 0.049 against 0.049 to 0.050 at both ends, and
/// 0.085 to 0.087 against 0.089 to 0.090 at a piece of 512); the 12B sliding, 16 over 8 of 256 (0.157 against 0.163,
/// 0.156 against 0.164; at a piece of 512 0.306 against 0.304 and 0.306 against 0.310); the 12B full, 16 over 1 of 512,
/// since its served passes are of 256 rows (it is not in `APPLE_512_PASS_TESTED`), where two were level to slower (2.036
/// against 2.042, 8.177 against 8.314). At a piece of 512 two would be faster there (2026-12-16, one process's best:
/// 4.051 against 3.744 at the 8K end, 17.556 against 15.705 at the 32K end): a row for the release that takes the
/// 512-row pass.
pub(crate) const GEMMA4_PROMPT_TWO_ROW_GROUPS: [(u32, u32, u32); 4] =
    [(8, 1, 512), (8, 2, 512), (32, 4, 512), (32, 16, 256)];

/// **The row groups a threadgroup of Gemma 4's prompt walk runs for `shape`'s head layout**: two where
/// [`GEMMA4_PROMPT_TWO_ROW_GROUPS`] lists it and the device takes the hand layout (`hand_layout`), else one.
pub(crate) fn gemma4_prompt_row_groups(shape: Gemma4AttentionShape, hand_layout: bool) -> usize {
    let layout = (shape.query_heads(), shape.kv_heads(), shape.width());
    if hand_layout && GEMMA4_PROMPT_TWO_ROW_GROUPS.contains(&layout) {
        2
    } else {
        1
    }
}

/// `CHUNK_POSITIONS` in the source: the positions of one attention chunk, cut from position 0.
pub const ATTENTION_CHUNK_POSITIONS: usize = 64;

/// `CHUNK_GROUP_SIMDS` in the source: the SIMD groups of a threadgroup of the chunk partials. The shared partials take
/// the KV heads of one decode chunk, one a SIMD group, so a threadgroup reads the chunk's whole cache rows; Gemma 4's
/// one-row runs take one KV head of the chunk, SIMD group 0 scoring it for all, and spread its value columns over them.
/// Each (chunk, head) and each column is computed alone, so the count moves no bit.
const ATTENTION_CHUNK_GROUP: usize = 4;

/// `CHUNK_ROW_GROUP` in the source: the decode rows of one chunk a threadgroup of the verify partials takes, so the
/// rows of a verify run read each key and value tile once for all of them. A fragment row's bits depend on its own query
/// row and the chunk alone, so the count moves no bit.
const ATTENTION_CHUNK_ROWS: usize = 8;

/// A prompt product's two token tiles: 128 tokens a threadgroup, and 64 for the passes whose last
/// wave the wide tile would leave mostly empty. Every row's sum is the same in both.
struct GemmTiles {
    wide: MetalPipeline,
    narrow: MetalPipeline,
}

impl MppKernels {
    /// **The token tile a product of `format`, `rows` weight rows, `columns` and `tokens` token rows
    /// runs in**, from the waves: a threadgroup of the wide tile is `MPP_ROWS_TILE` rows by 128
    /// tokens, the device runs them a core at a time, so a pass finishes when its busiest core does and
    /// the time is `ceil(tiles / cores)` tiles of the tile's size. Above [`MPP_TIE_NARROW_MAX_CORES`]
    /// the narrow tile is chosen where that model has it under 100/(100 + `MPP_NARROW_GAIN_PERCENT`)
    /// of the wide time (strict), which is where the wide tiles would leave the last wave nearly
    /// empty, and, for a [`short_cheap_product`], wherever the model has it no slower; at or below
    /// those cores wherever it is no slower (4 token tiles to 5 on the 10 cores of an M4). Before the waves are
    /// asked, above those cores, a [`long_pass`] takes the narrow tile. It depends
    /// on the product's shape and the device. The encoder passes the token count
    /// of the packed pass, so the tile follows the pack's composition (seats and batch); that is
    /// safe because both tiles write the same bits, which
    /// `the_narrow_token_tile_writes_the_bits_of_the_wide_one` and
    /// `the_two_token_tiles_write_the_same_bits_in_every_format` assert.
    fn token_tile(&self, format: BlockFormat, rows: usize, columns: usize, tokens: usize) -> usize {
        let Some(cores) = self.gpu_cores.map(|cores| cores as usize) else {
            // Core count unknown: the wide tile, the pre-model default.
            return MPP_TOKENS_TILE;
        };
        token_tile_for(cores, format, rows, columns, tokens)
    }
}

/// The GPU core count up to which a tie of the wave model goes to the narrow tile. Measured
/// (forced tiles, `gemm_token_scan`, TF-P02-104): the M4 (10 cores) runs the narrow tile 6-10 % sooner
/// where the model ties (2,048 x 512 at 510-512 and 640 tokens, 512 x 512 at 513-640) and never later
/// above 256 tokens; the M5 Max (40 cores) runs the wide tile as fast or faster at the ties of the Q8
/// step (5,120 x 5,120 at 640 tokens: wide 637 us, narrow 672) and of small Q4_K products (2,048 x 512
/// and 512 x 2,048 at 513-640 tokens, `m5-token-tile-scan-20261105.txt`), and the narrow tile at the
/// short cheap products [`short_cheap_product`] names. Devices in between (M4 Pro and Max, the base
/// M5) are unmeasured and take this rule as their default.
const MPP_TIE_NARROW_MAX_CORES: usize = 16;

/// **The columns of a short cheap product** ([`short_cheap_product`]), measured on the M5 Max (40
/// cores, forced tiles at 256 tokens, TF-P02-104, 2026-11-13,
/// `evidence/TF-P02-104/apple-27b-prefill-stages-against-mlx-20261113.md`): every Q4_K product of
/// 5,120 columns of the Qwen 3.8 27B ran 7-12 % sooner in the narrow tile at the wave model's tie
/// (17,408 rows 905 -> 844 us, 12,288 678 -> 610, 10,240 546 -> 494, 6,144 337 -> 314, 1,024 118 ->
/// 104), as did Q4_K at 4,096 and 2,560 columns (14,336 x 4,096 627 -> 564 and 9,216 x 2,560 285 ->
/// 237, both a modelled gain under the 5 % margin), Q5_K (14,336 x 4,096 676 -> 643) and MXFP4
/// (17,408 x 5,120 931 -> 876). At 6,144 columns and more the wide tile was as fast or faster (Q4_K
/// 5,120 x 6,144 315 against 323, 5,120 x 17,408 896 against 953), and below 2,560 columns too (Q4_K
/// 2,048 x 512 and 512 x 2,048 at 513-640 tokens, 33 against 35-37 us and 50 against 51, the scan of
/// 2026-11-05).
const MPP_SHORT_PRODUCT_COLUMNS: std::ops::RangeInclusive<usize> = 2_560..=5_120;

/// **Whether a product takes the narrow tile wherever the wave model has it no slower** on a device
/// of more cores than [`MPP_TIE_NARROW_MAX_CORES`]: a format whose weights decode cheaply (the
/// measured Q4_K, Q5_K and MXFP4) over [`MPP_SHORT_PRODUCT_COLUMNS`]. Q6_K and BF16 ran the wide tile
/// faster at every measured shape (Q6_K 17,408 x 5,120 977 against 1,072 us, BF16 1,062 against
/// 1,200); the Q8 step's ties were wide at 5,120 x 5,120 and 640 tokens (637 against 672), and the
/// other formats are unmeasured, so they keep the 5 % margin.
fn short_cheap_product(format: BlockFormat, columns: usize) -> bool {
    matches!(
        format,
        BlockFormat::Q4K | BlockFormat::Q5K | BlockFormat::Mxfp4
    ) && MPP_SHORT_PRODUCT_COLUMNS.contains(&columns)
}

/// **The columns from which a long pass takes the narrow tile** on a device of more cores than
/// [`MPP_TIE_NARROW_MAX_CORES`] ([`long_pass`]). Measured on the M5 Max (40 cores, both tiles forced and alternated,
/// `token_tiles_at_long_passes`): before the product took its threadgroups in bands (`NAX_TILE_BAND` in the source),
/// the narrow tile ran 0.64 to 1.00 of the wide tile's time at 4,096 columns and more and 4,096 token rows and more in
/// the Q8 step, BF16 and Q4_K (`evidence/TF-P02-104/apple-long-pass-token-tile-20261202.md`). The band shares the
/// activation slabs in the cache, and in two scans with it the narrow tile at those cells ran 0.99 to 1.07 of the
/// wide tile's time in BF16, 0.99 to 1.03 in the Q8 step and 1.10 to 1.17 in Q6_K, so they keep the wave model; Q4_K
/// still ran 0.93 to 0.96 at 17,408 columns, 0.96 to 1.00 at 9,728 and 0.99 to 1.01 at 4,096
/// (`evidence/TF-P02-104/apple-long-pass-after-the-band-20261203.md`). The formats no scan measured keep the model.
const MPP_LONG_PASS_COLUMNS: usize = 4_096;

/// **Whether a product is a long pass** ([`MPP_LONG_PASS_COLUMNS`]): a Q4_K product of at least that many columns and
/// at least 4,096 token rows. A token tile's activation rows are a slab of `tile x columns` halves that every row tile
/// of the product reads again; the narrow tile halves the slab.
fn long_pass(format: BlockFormat, columns: usize, tokens: usize) -> bool {
    format == BlockFormat::Q4K && columns >= MPP_LONG_PASS_COLUMNS && tokens >= 4_096
}

/// **The weight rows from which a `Q4_0` product of a pass takes the narrow tile** on a device of more cores than
/// [`MPP_TIE_NARROW_MAX_CORES`] ([`tall_q4_0_pass`]). Measured on the M5 Max (40 cores, both tiles forced and alternated,
/// `token_tiles_at_gemma4_products` over Gemma 4 E2B's products at 256, 512 and 1,024 token rows, 2026-12-04,
/// `evidence/TF-P02-104/apple-gemma4-q4-0-tiles-20261204.md`): from 1,536 weight rows the narrow tile ran 0.741 to 0.990
/// of the wide tile's time at every shape and pass, where the wave model gave the wide one at its ties (the gate and up
/// at 6,144 and 12,288 rows, 0.920 to 0.976; the output and down at 1,536 rows and 1,024 token rows, 0.953 to 0.981; the
/// 2,048-row query at 256 token rows, 0.741). At 256 and 512 rows it ran 1.019 to 1.042 where the model gave the wide one,
/// so those keep the model.
const MPP_TALL_Q4_0_ROWS: usize = 1_536;

/// **The token rows a tall `Q4_0` pass was measured over** ([`tall_q4_0_pass`]); a longer pass keeps the wave model.
const MPP_TALL_Q4_0_TOKENS: std::ops::RangeInclusive<usize> = 256..=1_024;

/// **Whether a product is a tall `Q4_0` pass**: `Q4_0` weights of at least [`MPP_TALL_Q4_0_ROWS`] rows over
/// [`MPP_TALL_Q4_0_TOKENS`] token rows.
fn tall_q4_0_pass(format: BlockFormat, rows: usize, tokens: usize) -> bool {
    format == BlockFormat::Q40
        && rows >= MPP_TALL_Q4_0_ROWS
        && MPP_TALL_Q4_0_TOKENS.contains(&tokens)
}

/// [`MppKernels::token_tile`] for a device of `cores` GPU cores: a function of the product's own
/// format, rows, columns and tokens and the core count; the bits are the same either way (see
/// `token_tile`). Devices of 16 cores or fewer other than the 10-core M4, and of 17-39 cores, are
/// unmeasured defaults.
fn token_tile_for(
    cores: usize,
    format: BlockFormat,
    rows: usize,
    columns: usize,
    tokens: usize,
) -> usize {
    if cores > MPP_TIE_NARROW_MAX_CORES
        && (long_pass(format, columns, tokens) || tall_q4_0_pass(format, rows, tokens))
    {
        return MPP_TOKENS_TILE_NARROW;
    }
    let row_tiles = rows.div_ceil(MPP_ROWS_TILE);
    let cost = |tile: usize| (row_tiles * tokens.div_ceil(tile)).div_ceil(cores) * tile;
    let (narrow, wide) = (cost(MPP_TOKENS_TILE_NARROW), cost(MPP_TOKENS_TILE));
    let narrow_wins = if cores <= MPP_TIE_NARROW_MAX_CORES || short_cheap_product(format, columns) {
        narrow <= wide
    } else {
        narrow * (100 + MPP_NARROW_GAIN_PERCENT) < wide * 100
    };
    if narrow_wins {
        MPP_TOKENS_TILE_NARROW
    } else {
        MPP_TOKENS_TILE
    }
}

/// **The operands of a prompt chunk's expert products** (the Stream program's routed block): bf16 on the matrix units,
/// as MLX (`nax_expert_*_affine_prompt_bf16`, the activated rows in bf16; the default, ADR-0050 amendment of
/// 2026-12-10) or `f32` on the SIMD groups' 8 × 8 products
/// (`simd_expert_*_affine_prompt`, the activated rows in `f32`; `--prompt-precision exact`). Both run the same tiles in
/// the same schedule, one accumulator over K a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpertOperands {
    Bf16,
    Exact,
}

impl ExpertOperands {
    /// The bytes of one activated value between the gate and up product and the down product.
    pub(crate) const fn activated_bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::Exact => 4,
        }
    }
}

/// **The matrix-unit source for `device`** with `defines` put in front: the device's cooperative tensors' layout, wide
/// steps, narrow tile and short tile baked in (`MATRIX_*`, answered beside it), then [`KERNEL_SOURCE`], [`MPP_SOURCE`] and
/// [`TOKEN_INT8_SOURCE`].
fn mpp_source(device: &MetalDevice, defines: &str) -> Result<(String, [bool; 4]), MetalError> {
    let hand_layout = hand_layout_of(device)?;
    let wide_steps = hand_layout && wide_steps_of(device)?;
    let narrow_tile = narrow_tile_of(device, hand_layout)?;
    let short_tile = wide_steps && short_tile_of(device)?;
    Ok((
        format!(
            "{defines}#define MATRIX_HAND_LAYOUT {}\n#define MATRIX_WIDE_STEPS {}\n#define MATRIX_NARROW_TILE {}\n#define MATRIX_SHORT_TILE {}\n#define NAXE_TILE_BM {}\n#define NAXE_TILE_RF {}\n#define NAXE_TILE_WN {}\n#define NAXE_TILE_GX {}\n{KERNEL_SOURCE}\n{MATRIX_OPERATION_SOURCE}\n{MPP_SOURCE}\n{TOKEN_INT8_SOURCE}",
            u32::from(hand_layout),
            u32::from(wide_steps),
            u32::from(narrow_tile),
            u32::from(short_tile),
            crate::stream_shape::ExpertTile::MATRIX.height,
            crate::stream_shape::ExpertTile::MATRIX.fragments,
            crate::stream_shape::ExpertTile::MATRIX.column_groups,
            crate::stream_shape::ExpertTile::MATRIX.across,
        ),
        [hand_layout, wide_steps, narrow_tile, short_tile],
    ))
}

/// [`KernelSet::expert_gate_up_prompt`]'s launch on `pipeline`, its `input` of `input_bytes` bytes a value.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expert_gate_up_prompt_on<'a>(
    pipeline: &'a MetalPipeline,
    shape: crate::stream_shape::RoutedShape,
    (gate, up): (
        crate::stream_shape::ExpertStack,
        crate::stream_shape::ExpertStack,
    ),
    (gate_planes, up_planes): (impl KernelInput<'a>, impl KernelInput<'a>),
    (input, input_bytes): (impl KernelInput<'a>, usize),
    (order, offsets): (impl KernelInput<'a>, impl KernelInput<'a>),
    activated: impl KernelOutput<'a>,
    (operands, tile): (ExpertOperands, crate::stream_shape::ExpertTile),
) -> Result<MetalDispatch<'a>, MetalError> {
    let block = gate.prompt_words(
        shape.width(),
        shape.hidden(),
        up,
        shape.top_k(),
        shape.experts(),
    )?;
    at_least(
        "gate_planes",
        gate_planes.byte_len(),
        gate.stack_bytes(shape.experts()),
    )?;
    at_least(
        "up_planes",
        up_planes.byte_len(),
        up.stack_bytes(shape.experts()),
    )?;
    at_least(
        "input",
        input.byte_len(),
        shape.rows() * shape.hidden() * input_bytes,
    )?;
    at_least("order", order.byte_len(), shape.slot_bytes())?;
    at_least("offsets", offsets.byte_len(), shape.offset_bytes())?;
    at_least(
        "activated",
        activated.byte_len(),
        shape.slots() * shape.width() * operands.activated_bytes(),
    )?;
    Ok(MetalDispatch::checked(
        pipeline,
        vec![
            gate_planes.bind(),
            up_planes.bind(),
            input.bind(),
            order.bind(),
            offsets.bind(),
            activated.bind(),
            MetalBinding::Inline(block),
        ],
        tile.grid(
            shape,
            shape.width() / (crate::stream_shape::PROMPT_EXPERT_TILE / 2),
        ),
        [tile.threads, 1, 1],
    ))
}

/// [`KernelSet::expert_down_prompt`]'s launch on `pipeline` in `tile`.
pub(crate) fn expert_down_prompt_on<'a>(
    pipeline: &'a MetalPipeline,
    shape: crate::stream_shape::RoutedShape,
    down: crate::stream_shape::ExpertStack,
    (planes, activated, offsets): (
        impl KernelInput<'a>,
        impl KernelInput<'a>,
        impl KernelInput<'a>,
    ),
    outputs: impl KernelOutput<'a>,
    (operands, tile, bf16_out): (ExpertOperands, crate::stream_shape::ExpertTile, bool),
) -> Result<MetalDispatch<'a>, MetalError> {
    let block = down.prompt_words(
        shape.hidden(),
        shape.width(),
        down,
        shape.top_k(),
        shape.experts(),
    )?;
    at_least(
        "planes",
        planes.byte_len(),
        down.stack_bytes(shape.experts()),
    )?;
    at_least(
        "activated",
        activated.byte_len(),
        shape.slots() * shape.width() * operands.activated_bytes(),
    )?;
    at_least("offsets", offsets.byte_len(), shape.offset_bytes())?;
    at_least(
        "outputs",
        outputs.byte_len(),
        shape.output_bytes() / if bf16_out { 2 } else { 1 },
    )?;
    Ok(MetalDispatch::checked(
        pipeline,
        vec![
            planes.bind(),
            activated.bind(),
            offsets.bind(),
            outputs.bind(),
            MetalBinding::Inline(block),
        ],
        tile.grid(
            shape,
            shape.hidden() / crate::stream_shape::PROMPT_EXPERT_TILE,
        ),
        [tile.threads, 1, 1],
    ))
}

/// **The pipeline of a prompt chunk's expert product over `stack`**: an MLX affine width and group's, refused for any
/// other encoding.
fn expert_prompt_pipeline<'a>(
    pipelines: &'a ByHeader,
    stack: crate::stream_shape::ExpertStack,
    kernel: &'static str,
) -> Result<&'a MetalPipeline, MetalError> {
    match stack.format {
        BlockFormat::Affine(setting) => {
            crate::stream_shape::affine_expert_index(setting.bits(), setting.group())
                .and_then(|index| pipelines.of(index, setting))
        }
        _ => None,
    }
    .ok_or_else(|| MetalError::InvalidShape {
        kernel,
        reason: format!("no prompt expert product reads {:?}", stack.format),
    })
}

/// The matrix-unit pipelines of [`MPP_SOURCE`].
/// [`KernelSet`]'s bf16 activation road (its `bf16` field).
struct Bf16Pipelines {
    rms_norm_f32: MetalPipeline,
    gated_silu: MetalPipeline,
    sigmoid_gate: MetalPipeline,
    gdn_prework: MetalPipeline,
    gated_delta_w128: MetalPipeline,
    kv_append_paged_f16: MetalPipeline,
    affine_rows: MetalPipeline,
    widen_f32: MetalPipeline,
}

struct MppKernels {
    chunk: Vec<ChunkPipelines>,
    chunk_combine: MetalPipeline,
    /// The prompt's attention of a QSA layer, heads of [`SELECTED_ATTENTION_WIDTH`] over a half cache
    /// ([`KernelSet::attention_prompt_selected`]): the causal rows' tiles and the selected rows' lists.
    attention_prompt_causal: MetalPipeline,
    attention_prompt_selected: MetalPipeline,
    gemma4_attention: Vec<Gemma4AttentionPipelines>,
    gemma4_attention_combine: MetalPipeline,
    /// Whether the cooperative tensors have the layout the hand-mapped kernels (the decode tile,
    /// the chunk attention) are written for: asked of the device once at open.
    hand_layout: bool,
    /// Whether the attention's scores run 32 dimensions an op (`wide_steps_of` agreed at open; the kernels
    /// take it as a function constant, and the standing-cut promise and the tests read it here).
    wide_steps: bool,
    /// The GPU cores the registry publishes for the device (`None`: the wide tile always).
    gpu_cores: Option<u32>,
    q4_k_gemm_h: GemmTiles,
    q5_k_gemm_h: GemmTiles,
    q6_k_gemm_h: GemmTiles,
    q8_step_gemm_h: GemmTiles,
    q4_0_gemm_h: GemmTiles,
    f16_gemm_h: GemmTiles,
    bf16_gemm_h: GemmTiles,
    mxfp4_gemm_h: GemmTiles,
    nvfp4_gemm_h: GemmTiles,
    f32_to_f16: MetalPipeline,
    gated_silu_f16: MetalPipeline,
    mxfp4_qdq_f16: MetalPipeline,
    encoder_nax_64: MetalPipeline,
    encoder_nax_128: MetalPipeline,
    encoder_nax_256: MetalPipeline,
    encoder_nax_512: MetalPipeline,
    nax_decode_q4k: MetalPipeline,
    nax_decode_q4k_s8: MetalPipeline,
    nax_decode_q5k: MetalPipeline,
    nax_decode_q5k_s8: MetalPipeline,
    nax_decode_q6k: MetalPipeline,
    nax_decode_q6k_s8: MetalPipeline,
    /// The step order's products (`STEP_ORDER_GROUPS`, a device whose unit is ordered): the few-row vector product
    /// (one pipeline a row count of `VECTOR_STEP_ROWS_*`), the decode tile and the prompt product of Q4_K and Q6_K.
    vec_decode_q4k_steps: [MetalPipeline; VECTOR_STEP_ROWS_Q4K.len()],
    vec_decode_q6k_steps: [MetalPipeline; VECTOR_STEP_ROWS_Q6K.len()],
    nax_decode_q4k_steps: MetalPipeline,
    nax_decode_q6k_steps: MetalPipeline,
    /// The step order's decode tiles of 8 tokens, where the device takes the 8-token op ([`narrow_tile_of`]): a word of
    /// at most 8 rows past the vector product pays half the 16-token tile's products.
    nax_decode_q4k_steps_t8: Option<MetalPipeline>,
    nax_decode_q6k_steps_t8: Option<MetalPipeline>,
    q4_k_gemm_steps: GemmTiles,
    q6_k_gemm_steps: GemmTiles,
    /// The matrix-vector Q4_K product for 1, 2, 4, 8 and 16 token rows a threadgroup.
    vec_mv_q4k: [MetalPipeline; 5],
    /// Whether the matrix unit adds a tile's products one after another in float (asked of the
    /// device once at open): then the Q4_K and Q6_K products sum in the step order.
    ordered: bool,
    /// The most token rows the step order's vector product serves where a diagnostic set names them (to price it
    /// against the tile); `None` is the format's table (`VECTOR_STEP_ROWS_*`).
    vector_rows_most: Option<u32>,
    /// The K groups every affine matrix sums in where a diagnostic names them (zero: [`product_split`]'s table), to
    /// price one order against another on one device.
    #[cfg(test)]
    affine_split: std::sync::atomic::AtomicUsize,
    nax_decode_q8step: MetalPipeline,
    nax_decode_q8step_s16: MetalPipeline,
    nax_decode_q40: MetalPipeline,
    nax_decode_q40_s16: MetalPipeline,
    nax_decode_q40_f32: MetalPipeline,
    nax_decode_q40_s16_f32: MetalPipeline,
    /// A lone decode row's `Q4_0` product in its own order ([`KernelSet::gemv_lone_row`]).
    vec_decode_q40_lone_row: MetalPipeline,
    /// A lone decode row's affine product in its own order, one pipeline a setting: the widths of
    /// [`tenta_execution_artifact::AFFINE_BITS`] in their order, each at the groups of
    /// [`tenta_execution_artifact::AFFINE_GROUPS`] in theirs ([`KernelSet::gemv_lone_row`]).
    vec_decode_affine_lone_row: ByHeader,
    nax_decode_f16: MetalPipeline,
    nax_decode_f16_s16: MetalPipeline,
    /// The affine decode tile, one pipeline a width of [`tenta_execution_artifact::AFFINE_BITS`] in their order: split
    /// four ways and (`_s8`) eight.
    nax_decode_affine: ByHeader,
    nax_decode_affine_s8: ByHeader,
    /// The eight-way tile over 16 weight rows, a width of [`AFFINE_SHORT_BITS`] each, where the device takes it
    /// ([`short_tile_of`]).
    nax_decode_affine_short: Option<ByHeader>,
    /// A few decode rows' read of the gated residual, its two launches, laid out as
    /// [`Self::nax_decode_affine_short`] ([`KernelSet::short_read_serves`]).
    nax_short_read_down: Option<ByHeader>,
    nax_short_read_up: Option<ByHeader>,
    /// The one-accumulator affine decode tile (`nax_decode_affine_one_t`), one pipeline a width of
    /// [`AFFINE_ONE_BITS`] and group of `AFFINE_GROUPS`, the groups of a width side by side.
    nax_decode_affine_one: ByHeader,
    /// The affine prompt product (`nax_affine_gemm_t`), one pipeline a width and group: `AFFINE_BITS` by
    /// `AFFINE_GROUPS`, the groups of a width side by side.
    nax_affine_gemm: ByHeader,
    /// The one-accumulator affine prompt product, laid out as [`Self::nax_decode_affine_one`].
    nax_affine_gemm_one: ByHeader,
    /// The gated residual's `up` product with the block input in its epilogue (`nax_affine_mix_read_t`), laid out as
    /// [`Self::nax_affine_gemm`] ([`KernelSet::gemm_affine_mix_read`]).
    nax_affine_mix_read: ByHeader,
    /// The same over the stream, its norm's gain and inverses (`nax_affine_mix_read_stream_t`,
    /// [`KernelSet::gemm_affine_mix_read_stream`]).
    nax_affine_mix_read_stream: ByHeader,
    /// The bf16 activation road's prompt product (`nax_affine_gemm_bf16_*`, `nax_affine_gemm_one_bf16_*`: bf16
    /// operand, bf16 output, [`KernelSet::gemm_affine_bf16`]) and its fused read (`nax_affine_mix_read_bf16_*`,
    /// [`KernelSet::gemm_affine_mix_read_bf16`]), laid out as their exact twins.
    nax_affine_gemm_bf16: ByHeader,
    nax_affine_gemm_one_bf16: ByHeader,
    nax_affine_mix_read_bf16: ByHeader,
    /// A prompt chunk's grouped MLX affine expert products of the Stream program (`nax_expert_*_affine_prompt_*`), one
    /// pipeline a width and group in `crate::stream_shape::affine_expert_index`'s order.
    nax_expert_gate_up_prompt: ByHeader,
    nax_expert_down_prompt: ByHeader,
    /// The bf16 activation road's router logits (`nax_route_logits_bf16`, [`KernelSet::route_logits_prompt_bf16`]).
    nax_route_logits_bf16: MetalPipeline,
    /// The same over a router the release stores as `bf16` (`nax_route_logits_bf16_bf16r`).
    nax_route_logits_bf16_bf16r: MetalPipeline,
    /// The bf16 activation road's down product, its outputs bf16 (`nax_expert_down_affine_prompt_bf16_out_*`).
    nax_expert_down_prompt_bf16_out: ByHeader,
    simd_expert_gate_up_prompt: ByHeader,
    simd_expert_down_prompt: ByHeader,
    nax_decode_bf16: MetalPipeline,
    nax_decode_bf16_s16: MetalPipeline,
    nax_decode_mxfp4: MetalPipeline,
    nax_decode_mxfp4_s8: MetalPipeline,
    nax_decode_nvfp4: MetalPipeline,
    nax_decode_nvfp4_s8: MetalPipeline,
    quantize_act_q8_blocks: MetalPipeline,
    /// `i8_block_gemm_<format>_<tile>`: `Q4_0`, `Q4_K`, `Q6_K`, affine, each at 64 and 128 tokens.
    i8_block_gemm: [[MetalPipeline; 2]; 4],
    /// The token-int8 products and their quantiser (`token_int8.metal`, [`KernelSet::token_int8_product`]).
    token_int8: token_int8::TokenInt8Pipelines,
}

/// What [`KernelSet::norm_add_norm_f32`] writes after the sum: nothing, the next norm (with its half
/// copy) or the half copy of the sum itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NormChain {
    /// Only the sum.
    Sum = 0,
    /// The next norm over the sum and its half copy.
    Next = 1,
    /// The half copy of the sum.
    SumHalf = 2,
}

/// Every pipeline of [`KERNEL_SOURCE`].
pub struct KernelSet {
    copy_f32: MetalPipeline,
    substitute_rows_f32: MetalPipeline,
    dflash_conv_f32: MetalPipeline,
    dflash_attention_f16: MetalPipeline,
    dflash_append_f16: MetalPipeline,
    dspine_row_scale_f32: MetalPipeline,
    dspine_message_f32: MetalPipeline,
    dspine_finish_f32: MetalPipeline,
    dspine_append_f16: MetalPipeline,
    dspine_top16_f32: MetalPipeline,
    dspine_attention_partials_f16: MetalPipeline,
    dspine_attention_combine_f32: MetalPipeline,
    concat_rows_f32: MetalPipeline,
    mpp: Option<MppKernels>,
    fill_u32: MetalPipeline,
    rms_norm_f32: MetalPipeline,
    /// The bf16 activation road's kernels (ADR-0050 amendment of 2026-12-13; the Stream program's prompt pass): each the
    /// `f32` kernel of its stem over bf16 rows, every sum `f32`.
    bf16: Bf16Pipelines,
    residual_rms_norm_f32: MetalPipeline,
    /// `gemma4_post_norm_f32`'s sixteen variants, at `wide * 8 + half * 4 + scaled * 2 + next`: plain, `NEXT`,
    /// `SCALED`, both, then the same four writing the half copy; the narrow form (16 columns a thread held) first, then
    /// the wide one (24).
    gemma4_post_norm: [MetalPipeline; 16],
    /// `gemma4_head_norm_f32`: the rotary into rows, the rotary into the pool, the pool alone, the rotary with the half
    /// copy, no rotary (a NoPE layer's), no rotary with the half copy.
    gemma4_head_norm: [MetalPipeline; 7],
    residual_rms_norm_f16_f32: MetalPipeline,
    rms_norm_f16_f32: MetalPipeline,
    norm_add_norm_f32: MetalPipeline,
    encoder_geglu_f16: MetalPipeline,
    gated_silu_f32: MetalPipeline,
    residual_add_f32: MetalPipeline,
    rotary_f32: MetalPipeline,
    pub(crate) picks: PickKernels,
    chain_tokens_u32: MetalPipeline,
    q4_k_rows_f32: MetalPipeline,
    q5_k_rows_f32: MetalPipeline,
    q6_k_rows_f32: MetalPipeline,
    q8_step_rows_f32: MetalPipeline,
    attention_f32: MetalPipeline,
    attention_prefill_f32: MetalPipeline,
    kv_append_paged_f16: MetalPipeline,
    /// The narrow cache's twins of the half-precision cache kernels above (ADR-0050).
    fp8: CacheKernels,
    sigmoid_gate_f32: MetalPipeline,
    sigmoid_gate_f16: MetalPipeline,
    kv_append_f32: MetalPipeline,
    l2_norm_f32: MetalPipeline,
    causal_conv_silu_f32: MetalPipeline,
    gdn_prework_f32: MetalPipeline,
    gated_delta_f32: MetalPipeline,
    gated_delta_w128_f32: MetalPipeline,
    gated_delta_w128_h16: MetalPipeline,
    gated_delta_w128_h16_parts: MetalPipeline,
    gated_delta_w128_f32_parts: MetalPipeline,
    state_f16: bool,
    encoder_attention_paged_f16: MetalPipeline,
    encoder_rotary_f32: MetalPipeline,
    kv_append_rows_f16: MetalPipeline,
    encoder_elementwise_f32: MetalPipeline,
    gemma4_gate_f32: [MetalPipeline; 4],
    #[cfg(test)]
    gemma4_rotary_f32: MetalPipeline,
    #[cfg(test)]
    gemma4_kv_append_f16: MetalPipeline,
    encoder_mean_f32: MetalPipeline,
    affine_rows_f32: MetalPipeline,
    scale_in_place_f32: MetalPipeline,
    mxfp4_qdq_f32: MetalPipeline,
    bf16_rows_f32: MetalPipeline,
    mxfp4_rows_f32: MetalPipeline,
    nvfp4_rows_f32: MetalPipeline,
}

/// **Whether this device's matrix unit adds a tile's products one after another in float** (the M4)
/// rather than keeping the small terms of a tile whatever their position (the M5-class NAX): a row
/// of 2048 and 255 × 2⁻¹³ (each a tie against 2048's float ulp) answers 2048 when the big term
/// comes first and more when it comes last if the sum is ordered, and the same either way if not.
/// The probe is `examples/matrix-accumulation-probe.rs`; exact-bit pins are per answer of this one.
pub(crate) fn accumulation_is_ordered(
    device: &MetalDevice,
    kernels: &KernelSet,
) -> Result<bool, MetalError> {
    const COLUMNS: usize = 256;
    const ROWS: usize = 32;
    let shape = GemvShape::new(BlockFormat::Bf16, ROWS as u32, COLUMNS as u32)?;
    let mut weights = device.allocate(shape.weight_bytes())?;
    for pair in weights.as_bytes_mut().as_chunks_mut::<2>().0 {
        pair.copy_from_slice(&0x3f80_u16.to_le_bytes());
    }
    let answer = |big_at: usize| -> Result<f32, MetalError> {
        let mut half = device.allocate(COLUMNS * 2)?;
        for (column, pair) in half
            .as_bytes_mut()
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            let bits: u16 = if column == big_at { 0x6800 } else { 0x0800 };
            pair.copy_from_slice(&bits.to_le_bytes());
        }
        let mut output = device.allocate(ROWS * 4)?;
        device.run(&[kernels.gemv_nax_decode(shape, 1, &weights, &half, &mut output)?])?;
        Ok(f32::from_le_bytes(
            output
                .as_bytes()
                .first_chunk::<4>()
                .copied()
                .unwrap_or_default(),
        ))
    };
    Ok(answer(0)?.to_bits() != answer(COLUMNS - 1)?.to_bits())
}

/// The values of an open-time probe's trials: uniform in [-1, 1) from `state` on.
fn trial_values(mut state: u64) -> impl FnMut() -> f32 {
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 23) as f32 * 2.0 - 1.0
    }
}

/// The operands of `trials` products of a 16 x 32 block of halves by a 32 x 32 one, the left one in mix 0 uniform, in 1
/// of magnitudes from 1e-3 to 64 interleaved, in 2 one term of 900 a row among terms of 1e-2.
fn trial_halves(
    device: &MetalDevice,
    trials: usize,
    mix: usize,
    unit: &mut impl FnMut() -> f32,
) -> Result<[MetalBuffer; 2], MetalError> {
    let mut a = device.allocate(trials * 16 * 32 * 2)?;
    let mut b = device.allocate(trials * 32 * 32 * 2)?;
    for (index, pair) in a
        .as_bytes_mut()
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
    {
        let value = unit();
        let value = match mix {
            0 => value,
            1 => value * [1.0e-3, 1.0, 64.0, 2.0e-2][index % 4],
            _ if index % 32 == (index / 32) % 32 => value * 900.0,
            _ => value * 1.0e-2,
        };
        pair.copy_from_slice(&tenta_quant::f32_to_fp16(value).to_le_bytes());
    }
    for pair in b.as_bytes_mut().as_chunks_mut::<2>().0 {
        pair.copy_from_slice(&tenta_quant::f32_to_fp16(unit()).to_le_bytes());
    }
    Ok([a, b])
}

/// **Asks the device whether one 32-wide matrix op sums as two 16-wide ones in order** (`wide_steps_probe.metal`): 1,536
/// products of halves in three mixes (uniform; magnitudes from 1e-3 to 64 interleaved; one term of 900 a row among terms
/// of 1e-2), both ways, every output compared bit for bit. Only a device that agrees everywhere runs the attention's
/// scores 32 dimensions an op (`MATRIX_WIDE_STEPS`); one whose probe does not compile, or differs anywhere, keeps the
/// 16-wide steps. On the M5 Max all agree (`one_k32_op_against_two_k16_ops`, 2,097,152 outputs).
pub(crate) fn wide_steps_of(device: &MetalDevice) -> Result<bool, MetalError> {
    const TRIALS: usize = 512;
    let Ok(library) = device.compile(WIDE_STEPS_SOURCE) else {
        return Ok(false);
    };
    let Ok(probe) = device.pipeline(&library, "wide_steps_probe") else {
        return Ok(false);
    };
    let mut unit = trial_values(0x9e37_79b9_7f4a_7c15);
    for mix in 0..3_usize {
        let [a, b] = trial_halves(device, TRIALS, mix, &mut unit)?;
        let mut wide = device.allocate(TRIALS * 16 * 32 * 4)?;
        let mut steps = device.allocate(TRIALS * 16 * 32 * 4)?;
        device.run(&[MetalDispatch::checked(
            &probe,
            vec![
                (&a).bind(),
                (&b).bind(),
                (&mut wide).bind(),
                (&mut steps).bind(),
            ],
            [TRIALS, 1, 1],
            [fixed_threads(&probe, SIMD_WIDTH)?, 1, 1],
        )])?;
        if wide.as_bytes() != steps.as_bytes() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Where the hand layout keeps a lane's elements of the 8-token op (`narrow_tile_probe.metal`'s words, 48 a lane: the
/// valid bit, the second coordinate from bit 12, the first; `u32::MAX` past the capacity): the right operand's 32 as the
/// 16-token op's, the result's 8 at (16 * (e / 4) + fn + e % 4, fm). The left operand is threadgroup memory.
pub(crate) fn narrow_layout_word(lane: u32, slot: u32) -> u32 {
    let qid = lane >> 2;
    let fm = (qid & 4) | ((lane >> 1) & 3);
    let fn_ = ((qid & 2) | (lane & 1)) * 4;
    let word = |first: u32, second: u32| 0x8000_0000 | (second << 12) | first;
    match slot {
        0..32 => {
            let (j, ri, top) = (slot & 3, (slot >> 2) & 1, slot >> 3);
            word(16 * (top >> 1) + fn_ + j, 16 * (top & 1) + fm + 8 * ri)
        }
        32..40 => {
            let e = slot - 32;
            word(16 * (e >> 2) + fn_ + (e & 3), fm)
        }
        _ => u32::MAX,
    }
}

/// **Asks the device whether its 8-token decode tile gives the 16-token tile's bits** (`narrow_tile_probe.metal`): two
/// 8 x 32 x 32 ops (the left operand from threadgroup memory) against one 16 x 32 x 32 op on the same halves, each
/// adding a second product into its sums as a tile's K steps do, 512 trials in each of three mixes (uniform;
/// magnitudes from 1e-3 to 64 interleaved; one term of 900 a row among terms of 1e-2), every output compared bit for
/// bit, and, where the kernels are hand-laid, every lane's elements of the 8-token op where [`narrow_layout_word`] puts
/// them. A device whose probe does not compile, or differs anywhere, runs every decode tile at 16 tokens.
pub(crate) fn narrow_tile_of(device: &MetalDevice, hand_layout: bool) -> Result<bool, MetalError> {
    Ok(narrow_tile_probe(device)?.is_some_and(|probe| {
        probe.order_agrees && (!hand_layout || narrow_layout_misses(&probe.layout) == 0)
    }))
}

/// What [`narrow_tile_probe`] found: whether the two ops agreed with the one everywhere, and the layout words (48 a
/// lane).
pub(crate) struct NarrowProbe {
    pub(crate) order_agrees: bool,
    pub(crate) layout: Vec<u32>,
}

/// Runs `narrow_tile_probe.metal` ([`narrow_tile_of`]); `None` where it does not compile.
pub(crate) fn narrow_tile_probe(device: &MetalDevice) -> Result<Option<NarrowProbe>, MetalError> {
    const TRIALS: usize = 512;
    let Ok(library) = device.compile(NARROW_TILE_SOURCE) else {
        return Ok(None);
    };
    let Ok(probe) = device.pipeline(&library, "narrow_tile_probe") else {
        return Ok(None);
    };
    let mut layout_words = Vec::new();
    let mut order_agrees = true;
    let mut unit = trial_values(0x2545_f491_4f6c_dd1d);
    for mix in 0..3_usize {
        let [a, b] = trial_halves(device, TRIALS, mix, &mut unit)?;
        let mut whole = device.allocate(TRIALS * 16 * 32 * 4)?;
        let mut halves = device.allocate(TRIALS * 16 * 32 * 4)?;
        let mut layout = device.allocate(SIMD_WIDTH * 48 * 4)?;
        device.run(&[MetalDispatch::checked(
            &probe,
            vec![
                (&a).bind(),
                (&b).bind(),
                (&mut whole).bind(),
                (&mut halves).bind(),
                (&mut layout).bind(),
            ],
            [TRIALS, 1, 1],
            [fixed_threads(&probe, SIMD_WIDTH)?, 1, 1],
        )])?;
        order_agrees &= whole.as_bytes() == halves.as_bytes();
        layout_words = layout
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
    }
    Ok(Some(NarrowProbe {
        order_agrees,
        layout: layout_words,
    }))
}

/// The lane elements of `narrow_tile_probe.metal`'s layout words (48 a lane) that are not where
/// [`narrow_layout_word`] puts them.
pub(crate) fn narrow_layout_misses(words: &[u32]) -> usize {
    words
        .iter()
        .enumerate()
        .filter(|&(at, &word)| word != narrow_layout_word(at as u32 / 48, at as u32 % 48))
        .count()
}

/// Where the hand layout keeps a lane's elements of the 16-row op (`short_tile_probe.metal`'s words, 48 a lane, as
/// [`narrow_layout_word`] reads them): each operand's 16 at (16 * (e / 8) + fn + e % 4, fm + 8 * (e / 4 % 2)), the
/// result's 8 at (fn + e % 4, fm + 8 * (e / 4)).
pub(crate) fn short_layout_word(lane: u32, slot: u32) -> u32 {
    let qid = lane >> 2;
    let fm = (qid & 4) | ((lane >> 1) & 3);
    let fn_ = ((qid & 2) | (lane & 1)) * 4;
    let e = slot % 16;
    if slot >= 40 {
        return u32::MAX;
    }
    0x8000_0000 | ((fm + 8 * ((e >> 2) & 1)) << 12) | (16 * (e >> 3) + fn_ + (e & 3))
}

/// **Asks a hand-laid device whether an affine decode tile of 16 weight rows gives the 32-row tile's bits**
/// (`short_tile_probe.metal`): two 16 x 16 x 32 ops against one 16 x 32 x 32 op over [`trial_halves`], 512 trials in each
/// mix, every output compared bit for bit, and every lane's elements where [`short_layout_word`] puts them. A device whose
/// probe does not compile, or differs anywhere, runs every affine decode tile at 32 rows.
pub(crate) fn short_tile_of(device: &MetalDevice) -> Result<bool, MetalError> {
    const TRIALS: usize = 512;
    let Ok(library) = device.compile(SHORT_TILE_SOURCE) else {
        return Ok(false);
    };
    let Ok(probe) = device.pipeline(&library, "short_tile_probe") else {
        return Ok(false);
    };
    let mut unit = trial_values(0x6a09_e667_f3bc_c909);
    for mix in 0..3_usize {
        let [a, b] = trial_halves(device, TRIALS, mix, &mut unit)?;
        let mut whole = device.allocate(TRIALS * 16 * 32 * 4)?;
        let mut halves = device.allocate(TRIALS * 16 * 32 * 4)?;
        let mut layout = device.allocate(SIMD_WIDTH * 48 * 4)?;
        device.run(&[MetalDispatch::checked(
            &probe,
            vec![
                (&a).bind(),
                (&b).bind(),
                (&mut whole).bind(),
                (&mut halves).bind(),
                (&mut layout).bind(),
            ],
            [TRIALS, 1, 1],
            [fixed_threads(&probe, SIMD_WIDTH)?, 1, 1],
        )])?;
        let laid = layout.as_bytes().as_chunks::<4>().0.iter().enumerate();
        if whole.as_bytes() != halves.as_bytes()
            || !laid.into_iter().all(|(at, word)| {
                u32::from_le_bytes(*word) == short_layout_word(at as u32 / 48, at as u32 % 48)
            })
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// **Asks the device whether its cooperative tensors have the layout the hand-mapped kernels are
/// written for** (`matrix_probe.metal`): the answer of every lane, element by element.
pub(crate) fn hand_layout_of(device: &MetalDevice) -> Result<bool, MetalError> {
    let probe_library = device.compile(PROBE_SOURCE)?;
    let probe = device.pipeline(&probe_library, "matrix_layout_probe")?;
    let mut answer = device.allocate(SIMD_WIDTH * 4)?;
    device.run(&[MetalDispatch::checked(
        &probe,
        vec![(&mut answer).bind()],
        [1, 1, 1],
        [fixed_threads(&probe, SIMD_WIDTH)?, 1, 1],
    )])?;
    Ok(answer
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .all(|word| u32::from_le_bytes(*word) == 1))
}

/// What [`KernelSet::gemma4_gate_f32`] writes: the float values, or only their half copy.
pub(crate) enum GateOutput<O> {
    Float(O),
    Half(O),
}

/// **The head norm's pairing word** (`Gemma4HeadNormParams::adjacent`): 1 where the rotary turns adjacent elements.
fn adjacent(rotary: RotaryShape) -> u32 {
    u32::from(rotary.pairing() == RotaryPairing::Adjacent)
}

/// **The activation of [`KernelSet::gemma4_gate_f32`]'s gate**: Gemma 4's GELU-tanh or Muse Glimmer's SiLU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GateActivation {
    GeluTanh,
    Silu,
}

impl KernelSet {
    pub fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        Self::compile_probing(device, None)
    }

    /// [`Self::compile`] with `probe` defines put in front of the source and the self-tests skipped: a library whose
    /// kernels take a part of their work away (the attention probes' `ATTENTION_PROBE_*`), for a diagnostic that prices
    /// the parts. Its answers are not products. No engine compiles one.
    pub(crate) fn compile_probing(
        device: &MetalDevice,
        probe: Option<&str>,
    ) -> Result<Self, MetalError> {
        // The matrix-unit kernels need a compiler and an operating system that know Metal
        // Performance Primitives, and a device whose matrix units they run on: a source that does
        // not compile is an error carrying the compiler's text, never a quieter set of kernels.
        // The device is asked first how its cooperative tensors are laid out; the answer is baked
        // into the source as `MATRIX_HAND_LAYOUT`, so the library (and any cache keyed by its
        // source) is the one for that layout.
        let (combined, [hand_layout, wide_steps, narrow_tile, short_tile]) =
            mpp_source(device, probe.unwrap_or(""))?;
        let library = device.compile(&combined)?;
        let pipeline = |name: &str| device.pipeline(&library, name);
        // a family `<stem>_b<bits>_g<group>` over `widths` by `AFFINE_GROUPS`, the groups of a width side by side
        let by_header = |widths: &[u32], stem: &str| {
            ByHeader::build(
                device,
                &library,
                widths.iter().flat_map(|bits| {
                    tenta_execution_artifact::AFFINE_GROUPS
                        .iter()
                        .map(move |group| (format!("{stem}_b{bits}_g{group}"), Some(*group)))
                }),
            )
        };
        // the tiles of 16 weight rows, a width of `AFFINE_SHORT_BITS` each, where the device takes them
        let short_tiles = |stem: &str| {
            short_tile
                .then(|| {
                    ByHeader::build(
                        device,
                        &library,
                        AFFINE_SHORT_BITS
                            .iter()
                            .map(|bits| (format!("{stem}_b{bits}"), None)),
                    )
                })
                .transpose()
        };
        let mpp = {
            (|| -> Result<MppKernels, MetalError> {
                let mut chunk = Vec::new();
                for suffix in ["f16", "fp8"] {
                    for width in [64_u32, 128, 256] {
                        chunk.push(ChunkPipelines {
                            suffix,
                            width,
                            prefill: pipeline(&format!(
                                "attention_prefill_paged_{suffix}_{width}"
                            ))?,
                            partials: pipeline(&format!(
                                "attention_chunk_partials_paged_{suffix}_{width}"
                            ))?,
                            verify: pipeline(&format!(
                                "attention_verify_partials_paged_{suffix}_{width}"
                            ))?,
                        });
                    }
                }
                Ok(MppKernels {
                    chunk,
                    chunk_combine: pipeline("attention_chunk_combine_f32")?,
                    attention_prompt_causal: pipeline(&format!(
                        "attention_prompt_causal_paged_f16_{SELECTED_ATTENTION_WIDTH}"
                    ))?,
                    attention_prompt_selected: pipeline(&format!(
                        "attention_prompt_selected_paged_f16_{SELECTED_ATTENTION_WIDTH}"
                    ))?,
                    gemma4_attention: GEMMA4_ATTENTION_WIDTHS
                        .iter()
                        .map(|&width| {
                            Ok(Gemma4AttentionPipelines {
                                width,
                                prompt: [
                                    pipeline(&format!("gemma4_attention_prompt_{width}"))?,
                                    pipeline(&format!("gemma4_attention_prompt_f16_{width}"))?,
                                ],
                                prompt_two_row_groups: if hand_layout {
                                    Some([
                                        pipeline(&format!("gemma4_attention_prompt_32_{width}"))?,
                                        pipeline(&format!(
                                            "gemma4_attention_prompt_32_f16_{width}"
                                        ))?,
                                    ])
                                } else {
                                    None
                                },
                                partials: pipeline(&format!("gemma4_attention_partials_{width}"))?,
                                partials_spread: pipeline(&format!(
                                    "gemma4_attention_partials_spread_{width}"
                                ))?,
                            })
                        })
                        .collect::<Result<Vec<_>, MetalError>>()?,
                    gemma4_attention_combine: pipeline("gemma4_attention_combine")?,
                    hand_layout,
                    wide_steps,
                    gpu_cores: device.identity().gpu_cores,
                    q4_k_gemm_h: GemmTiles {
                        wide: pipeline("nax_q4_k_gemm_h")?,
                        narrow: pipeline("nax_q4_k_gemm_h_64")?,
                    },
                    q5_k_gemm_h: GemmTiles {
                        wide: pipeline("nax_q5_k_gemm_h")?,
                        narrow: pipeline("nax_q5_k_gemm_h_64")?,
                    },
                    q6_k_gemm_h: GemmTiles {
                        wide: pipeline("nax_q6_k_gemm_h")?,
                        narrow: pipeline("nax_q6_k_gemm_h_64")?,
                    },
                    q8_step_gemm_h: GemmTiles {
                        wide: pipeline("nax_q8_step_gemm_h")?,
                        narrow: pipeline("nax_q8_step_gemm_h_64")?,
                    },
                    q4_0_gemm_h: GemmTiles {
                        wide: pipeline("nax_q4_0_gemm_h")?,
                        narrow: pipeline("nax_q4_0_gemm_h_64")?,
                    },
                    f16_gemm_h: GemmTiles {
                        wide: pipeline("nax_f16_gemm_h")?,
                        narrow: pipeline("nax_f16_gemm_h_64")?,
                    },
                    bf16_gemm_h: GemmTiles {
                        wide: pipeline("nax_bf16_gemm_h")?,
                        narrow: pipeline("nax_bf16_gemm_h_64")?,
                    },
                    mxfp4_gemm_h: GemmTiles {
                        wide: pipeline("nax_mxfp4_gemm_h")?,
                        narrow: pipeline("nax_mxfp4_gemm_h_64")?,
                    },
                    nvfp4_gemm_h: GemmTiles {
                        wide: pipeline("nax_nvfp4_gemm_h")?,
                        narrow: pipeline("nax_nvfp4_gemm_h_64")?,
                    },
                    f32_to_f16: pipeline("f32_to_f16")?,
                    gated_silu_f16: pipeline("gated_silu_f16")?,
                    mxfp4_qdq_f16: pipeline("mxfp4_qdq_f16")?,
                    encoder_nax_64: pipeline("encoder_attention_nax_f16_64")?,
                    encoder_nax_128: pipeline("encoder_attention_nax_f16_128")?,
                    encoder_nax_256: pipeline("encoder_attention_nax_f16_256")?,
                    encoder_nax_512: pipeline("encoder_attention_nax_f16_512")?,
                    nax_decode_q4k: pipeline("nax_decode_q4k")?,
                    nax_decode_q4k_s8: pipeline("nax_decode_q4k_s8")?,
                    nax_decode_q5k: pipeline("nax_decode_q5k")?,
                    nax_decode_q5k_s8: pipeline("nax_decode_q5k_s8")?,
                    nax_decode_q6k: pipeline("nax_decode_q6k")?,
                    nax_decode_q6k_s8: pipeline("nax_decode_q6k_s8")?,
                    vec_decode_q4k_steps: [
                        pipeline("vec_decode_q4k_steps")?,
                        pipeline("vec_decode_q4k_steps_r2")?,
                        pipeline("vec_decode_q4k_steps_r4")?,
                    ],
                    vec_decode_q6k_steps: [
                        pipeline("vec_decode_q6k_steps")?,
                        pipeline("vec_decode_q6k_steps_r2")?,
                        pipeline("vec_decode_q6k_steps_r4")?,
                    ],
                    nax_decode_q4k_steps: pipeline("nax_decode_q4k_steps")?,
                    nax_decode_q6k_steps: pipeline("nax_decode_q6k_steps")?,
                    nax_decode_q4k_steps_t8: narrow_tile
                        .then(|| pipeline("nax_decode_q4k_steps_t8"))
                        .transpose()?,
                    nax_decode_q6k_steps_t8: narrow_tile
                        .then(|| pipeline("nax_decode_q6k_steps_t8"))
                        .transpose()?,
                    q4_k_gemm_steps: GemmTiles {
                        wide: pipeline("nax_q4_k_gemm_steps")?,
                        narrow: pipeline("nax_q4_k_gemm_steps_64")?,
                    },
                    q6_k_gemm_steps: GemmTiles {
                        wide: pipeline("nax_q6_k_gemm_steps")?,
                        narrow: pipeline("nax_q6_k_gemm_steps_64")?,
                    },
                    vec_mv_q4k: [
                        pipeline("vec_mv_q4k_t1")?,
                        pipeline("vec_mv_q4k_t2")?,
                        pipeline("vec_mv_q4k_t4")?,
                        pipeline("vec_mv_q4k_t8")?,
                        pipeline("vec_mv_q4k_t16")?,
                    ],
                    ordered: false,
                    vector_rows_most: None,
                    #[cfg(test)]
                    affine_split: std::sync::atomic::AtomicUsize::new(0),
                    nax_decode_q8step: pipeline("nax_decode_q8step")?,
                    nax_decode_q8step_s16: pipeline("nax_decode_q8step_s16")?,
                    nax_decode_q40: pipeline("nax_decode_q40")?,
                    nax_decode_q40_s16: pipeline("nax_decode_q40_s16")?,
                    nax_decode_q40_f32: pipeline("nax_decode_q40_f32")?,
                    vec_decode_q40_lone_row: pipeline("vec_decode_q40_lone_row")?,
                    vec_decode_affine_lone_row: by_header(
                        &tenta_execution_artifact::AFFINE_BITS,
                        "vec_decode_affine_lone_row",
                    )?,
                    nax_decode_q40_s16_f32: pipeline("nax_decode_q40_s16_f32")?,
                    nax_decode_f16: pipeline("nax_decode_f16")?,
                    nax_decode_f16_s16: pipeline("nax_decode_f16_s16")?,
                    nax_decode_affine: ByHeader::build(
                        device,
                        &library,
                        tenta_execution_artifact::AFFINE_BITS
                            .iter()
                            .map(|bits| (format!("nax_decode_affine_b{bits}"), None)),
                    )?,
                    nax_decode_affine_s8: ByHeader::build(
                        device,
                        &library,
                        tenta_execution_artifact::AFFINE_BITS
                            .iter()
                            .map(|bits| (format!("nax_decode_affine_s8_b{bits}"), None)),
                    )?,
                    nax_decode_affine_short: short_tiles("nax_decode_affine_short")?,
                    nax_short_read_down: short_tiles("nax_short_read_down")?,
                    nax_short_read_up: short_tiles("nax_short_read_up")?,
                    nax_affine_gemm: by_header(
                        &tenta_execution_artifact::AFFINE_BITS,
                        "nax_affine_gemm",
                    )?,
                    nax_affine_gemm_one: by_header(&AFFINE_ONE_BITS, "nax_affine_gemm_one")?,
                    nax_affine_mix_read: by_header(
                        &tenta_execution_artifact::AFFINE_BITS,
                        "nax_affine_mix_read",
                    )?,
                    nax_affine_mix_read_stream: by_header(
                        &tenta_execution_artifact::AFFINE_BITS,
                        "nax_affine_mix_read_stream",
                    )?,
                    nax_affine_gemm_bf16: by_header(
                        &tenta_execution_artifact::AFFINE_BITS,
                        "nax_affine_gemm_bf16",
                    )?,
                    nax_affine_gemm_one_bf16: by_header(
                        &AFFINE_ONE_BITS,
                        "nax_affine_gemm_one_bf16",
                    )?,
                    nax_affine_mix_read_bf16: by_header(
                        &tenta_execution_artifact::AFFINE_BITS,
                        "nax_affine_mix_read_bf16",
                    )?,
                    nax_expert_gate_up_prompt: by_header(
                        &tenta_execution_artifact::AFFINE_BITS,
                        "nax_expert_gate_up_affine_prompt_bf16",
                    )?,
                    nax_expert_down_prompt: by_header(
                        &tenta_execution_artifact::AFFINE_BITS,
                        "nax_expert_down_affine_prompt_bf16",
                    )?,
                    nax_route_logits_bf16: pipeline("nax_route_logits_bf16")?,
                    nax_route_logits_bf16_bf16r: pipeline("nax_route_logits_bf16_bf16r")?,
                    nax_expert_down_prompt_bf16_out: by_header(
                        &tenta_execution_artifact::AFFINE_BITS,
                        "nax_expert_down_affine_prompt_bf16_out",
                    )?,
                    simd_expert_gate_up_prompt: by_header(
                        &tenta_execution_artifact::AFFINE_BITS,
                        "simd_expert_gate_up_affine_prompt",
                    )?,
                    simd_expert_down_prompt: by_header(
                        &tenta_execution_artifact::AFFINE_BITS,
                        "simd_expert_down_affine_prompt",
                    )?,
                    nax_decode_affine_one: by_header(&AFFINE_ONE_BITS, "nax_decode_affine_one")?,
                    nax_decode_bf16: pipeline("nax_decode_bf16")?,
                    nax_decode_bf16_s16: pipeline("nax_decode_bf16_s16")?,
                    nax_decode_mxfp4: pipeline("nax_decode_mxfp4")?,
                    nax_decode_mxfp4_s8: pipeline("nax_decode_mxfp4_s8")?,
                    nax_decode_nvfp4: pipeline("nax_decode_nvfp4")?,
                    nax_decode_nvfp4_s8: pipeline("nax_decode_nvfp4_s8")?,
                    quantize_act_q8_blocks: pipeline("quantize_act_q8_blocks")?,
                    i8_block_gemm: {
                        let pair = |format: &str| -> Result<[MetalPipeline; 2], MetalError> {
                            Ok([
                                pipeline(&format!("i8_block_gemm_{format}_64"))?,
                                pipeline(&format!("i8_block_gemm_{format}_128"))?,
                            ])
                        };
                        [pair("q40")?, pair("q4k")?, pair("q6k")?, pair("affine")?]
                    },
                    token_int8: token_int8::TokenInt8Pipelines::build(pipeline)?,
                })
            })()?
        };
        let mut set = Self {
            copy_f32: pipeline("copy_f32")?,
            substitute_rows_f32: pipeline("substitute_rows_f32")?,
            dflash_conv_f32: pipeline("dflash_conv_f32")?,
            dflash_attention_f16: pipeline("dflash_attention_f16")?,
            dflash_append_f16: pipeline("dflash_append_f16")?,
            dspine_row_scale_f32: pipeline("dspine_row_scale_f32")?,
            dspine_message_f32: pipeline("dspine_message_f32")?,
            dspine_finish_f32: pipeline("dspine_finish_f32")?,
            dspine_append_f16: pipeline("dspine_append_f16")?,
            dspine_top16_f32: pipeline("dspine_top16_f32")?,
            dspine_attention_partials_f16: pipeline("dspine_attention_partials_f16_128")?,
            dspine_attention_combine_f32: pipeline("dspine_attention_combine_f32")?,
            concat_rows_f32: pipeline("concat_rows_f32")?,
            mpp: Some(mpp),
            fill_u32: pipeline("fill_u32")?,
            rms_norm_f32: pipeline("rms_norm_f32")?,
            bf16: Bf16Pipelines {
                rms_norm_f32: pipeline("rms_norm_bf16_f32")?,
                gated_silu: pipeline("gated_silu_bf16")?,
                sigmoid_gate: pipeline("sigmoid_gate_bf16")?,
                gdn_prework: pipeline("gdn_prework_bf16")?,
                gated_delta_w128: pipeline("gated_delta_w128_bf16")?,
                kv_append_paged_f16: pipeline("kv_append_paged_bf16_f16")?,
                affine_rows: pipeline("affine_rows_bf16")?,
                widen_f32: pipeline("widen_bf16_f32")?,
            },
            residual_rms_norm_f32: pipeline("residual_rms_norm_f32")?,
            gemma4_head_norm: [
                pipeline("gemma4_head_norm_rotary_f32")?,
                pipeline("gemma4_head_norm_rotary_pool_f32")?,
                pipeline("gemma4_head_norm_pool_f32")?,
                pipeline("gemma4_head_norm_rotary_half_f32")?,
                pipeline("gemma4_head_norm_nope_f32")?,
                pipeline("gemma4_head_norm_nope_half_f32")?,
                pipeline("gemma4_pool_append_f32")?,
            ],
            gemma4_post_norm: [
                pipeline("gemma4_post_norm_f32")?,
                pipeline("gemma4_post_norm_next_f32")?,
                pipeline("gemma4_post_norm_scaled_f32")?,
                pipeline("gemma4_post_norm_scaled_next_f32")?,
                pipeline("gemma4_post_norm_f16_f32")?,
                pipeline("gemma4_post_norm_next_f16_f32")?,
                pipeline("gemma4_post_norm_scaled_f16_f32")?,
                pipeline("gemma4_post_norm_scaled_next_f16_f32")?,
                pipeline("gemma4_post_norm_wide_f32")?,
                pipeline("gemma4_post_norm_wide_next_f32")?,
                pipeline("gemma4_post_norm_wide_scaled_f32")?,
                pipeline("gemma4_post_norm_wide_scaled_next_f32")?,
                pipeline("gemma4_post_norm_wide_f16_f32")?,
                pipeline("gemma4_post_norm_wide_next_f16_f32")?,
                pipeline("gemma4_post_norm_wide_scaled_f16_f32")?,
                pipeline("gemma4_post_norm_wide_scaled_next_f16_f32")?,
            ],
            residual_rms_norm_f16_f32: pipeline("residual_rms_norm_f16_f32")?,
            rms_norm_f16_f32: pipeline("rms_norm_f16_f32")?,
            norm_add_norm_f32: pipeline("norm_add_norm_f32")?,
            encoder_geglu_f16: pipeline("encoder_geglu_f16")?,
            gated_silu_f32: pipeline("gated_silu_f32")?,
            residual_add_f32: pipeline("residual_add_f32")?,
            rotary_f32: pipeline("rotary_f32")?,
            picks: PickKernels::of(pipeline)?,
            chain_tokens_u32: pipeline("chain_tokens_u32")?,
            q4_k_rows_f32: pipeline("q4_k_rows_f32")?,
            q5_k_rows_f32: pipeline("q5_k_rows_f32")?,
            q6_k_rows_f32: pipeline("q6_k_rows_f32")?,
            q8_step_rows_f32: pipeline("q8_step_rows_f32")?,
            attention_f32: pipeline("attention_f32")?,
            attention_prefill_f32: pipeline("attention_prefill_f32")?,
            kv_append_paged_f16: pipeline("kv_append_paged_f16")?,
            fp8: CacheKernels {
                kv_append: pipeline("kv_append_paged_fp8")?,
            },
            sigmoid_gate_f32: pipeline("sigmoid_gate_f32")?,
            sigmoid_gate_f16: pipeline("sigmoid_gate_f16")?,
            kv_append_f32: pipeline("kv_append_f32")?,
            l2_norm_f32: pipeline("l2_norm_f32")?,
            causal_conv_silu_f32: pipeline("causal_conv_silu_f32")?,
            gdn_prework_f32: pipeline("gdn_prework_f32")?,
            gated_delta_f32: pipeline("gated_delta_f32")?,
            gated_delta_w128_f32: pipeline("gated_delta_w128_f32")?,
            gated_delta_w128_h16: pipeline("gated_delta_w128_h16")?,
            gated_delta_w128_h16_parts: pipeline("gated_delta_w128_h16_parts")?,
            gated_delta_w128_f32_parts: pipeline("gated_delta_w128_f32_parts")?,
            state_f16: true,
            encoder_attention_paged_f16: pipeline("encoder_attention_paged_f16")?,
            encoder_rotary_f32: pipeline("encoder_rotary_f32")?,
            kv_append_rows_f16: pipeline("kv_append_rows_f16")?,
            encoder_elementwise_f32: pipeline("encoder_elementwise_f32")?,
            gemma4_gate_f32: [
                pipeline("gemma4_gelu_gate_f32")?,
                pipeline("gemma4_gelu_gate_f16")?,
                pipeline("gemma4_silu_gate_f32")?,
                pipeline("gemma4_silu_gate_f16")?,
            ],
            #[cfg(test)]
            gemma4_rotary_f32: pipeline("gemma4_rotary_f32")?,
            #[cfg(test)]
            gemma4_kv_append_f16: pipeline("gemma4_kv_append_f16")?,
            encoder_mean_f32: pipeline("encoder_mean_f32")?,
            affine_rows_f32: pipeline("affine_rows_f32")?,
            scale_in_place_f32: pipeline("scale_in_place_f32")?,
            mxfp4_qdq_f32: pipeline("mxfp4_qdq_f32")?,
            bf16_rows_f32: pipeline("bf16_rows_f32")?,
            mxfp4_rows_f32: pipeline("mxfp4_rows_f32")?,
            nvfp4_rows_f32: pipeline("nvfp4_rows_f32")?,
        };
        // A device that cannot run the greedy pick every generating engine answers with, or whose
        // pick answers a known question wrong, is refused here, by name.
        if probe.is_some() {
            return Ok(set);
        }
        crate::selftest::picks(device, &set.picks)?;
        // A device whose matrix units answer a known question wrong is refused here, by name.
        if set.mpp.is_some() {
            crate::selftest::run(device, &set)?;
        }
        // The unit's accumulation is asked once, through the unit's own decode product (the vector
        // product is not selected yet), and decides which product the decode words of the K-quants
        // run: the same sum without the unit's 16-row padding where the unit adds one product after
        // another, the unit's tile otherwise.
        let ordered = accumulation_is_ordered(device, &set)?;
        if let Some(mpp) = set.mpp.as_mut() {
            mpp.ordered = ordered;
            crate::capability::note_opened_probe(
                mpp.hand_layout,
                ordered,
                device.identity().recommended_working_set_bytes,
            );
        }
        Ok(set)
    }

    /// Whole-input bidirectional/sliding attention over the seat's checked fp16 block table.
    #[allow(clippy::too_many_arguments)]
    pub fn encoder_attention_paged_f16<'a>(
        &'a self,
        shape: EncoderAttentionShape,
        paging: KvPaging,
        query: impl KernelInput<'a>,
        tiles: impl KernelInput<'a>,
        table: impl KernelInput<'a>,
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if paging.row_elements() != shape.kv_heads * shape.width {
            return Err(MetalError::InvalidShape {
                kernel: "encoder_attention_paged_f16",
                reason: "cache row differs from attention geometry".to_owned(),
            });
        }
        paging.admit_table(table.host_bytes(), shape.reach)?;
        at_least("query", query.byte_len(), shape.query_bytes())?;
        at_least("tiles", tiles.byte_len(), shape.tile_bytes())?;
        at_least("keys", keys.byte_len(), paging.key_cache_bytes())?;
        at_least("values", values.byte_len(), paging.value_cache_bytes())?;
        at_least("output", output.byte_len(), shape.query_bytes())?;
        // On the matrix units, sixteen query rows to a SIMD group and four groups a threadgroup,
        // whatever the pass's size: a width the kernel is instantiated for.
        let nax = self.mpp.as_ref().and_then(|mpp| match shape.width {
            64 => Some(&mpp.encoder_nax_64),
            128 => Some(&mpp.encoder_nax_128),
            256 => Some(&mpp.encoder_nax_256),
            512 => Some(&mpp.encoder_nax_512),
            _ => None,
        });
        // A tile is `ENCODER_TILE_ROWS` query rows: four SIMD groups of sixteen on the matrix
        // units (the grid's third dimension is the groups of sixteen rows for a head wider than
        // 256, whose four groups share the same rows and split its columns), eight groups of eight
        // rows (the third dimension) on the generic kernel.
        let wide = shape.width > 256 && nax.is_some();
        let (pipeline, threads, depth) = match nax {
            Some(pipeline) => (
                pipeline,
                fixed_threads(pipeline, 4 * SIMD_WIDTH)?,
                if wide {
                    ENCODER_TILE_ROWS as usize / 16
                } else {
                    1
                },
            ),
            _ => (
                &self.encoder_attention_paged_f16,
                fixed_threads(&self.encoder_attention_paged_f16, PREFILL_ROWS * SIMD_WIDTH)?,
                ENCODER_TILE_ROWS as usize / PREFILL_ROWS,
            ),
        };
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                query.bind(),
                keys.bind(),
                values.bind(),
                output.bind(),
                table.bind(),
                MetalBinding::Inline(words(&[
                    shape.query_heads,
                    shape.kv_heads,
                    shape.width,
                    // The input's length and the tile's rows come from the tile table.
                    0,
                    0,
                    0,
                    shape.radius,
                    shape.scale.to_bits(),
                    paging.block_positions(),
                    u32::from(shape.causal),
                ])),
                tiles.bind(),
            ],
            [shape.query_heads as usize, shape.tiles as usize, depth],
            [threads, 1, 1],
        ))
    }

    /// Row `r` of `source` into the fp16 paged cache at position `positions[r]` of the table: the
    /// rows of every input of an encoder pass in one dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_rows_f16<'a>(
        &'a self,
        paging: KvPaging,
        rows: u32,
        reach: u32,
        plane: KvPlane,
        source: impl KernelInput<'a>,
        positions: impl KernelInput<'a>,
        table: impl KernelInput<'a>,
        cache: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let refuse = |reason: &str| MetalError::InvalidShape {
            kernel: "kv_append_rows_f16",
            reason: reason.to_owned(),
        };
        if rows == 0 || !matches!(paging.format(), KvCacheFormat::Half) {
            return Err(refuse("no rows, or a cache that is not fp16"));
        }
        // The bound the decoders' append keeps (`PagedAppendShape`): a padded thread's first element, at most 2,047 past
        // the count with eight a thread, stays below the wrap.
        let count = rows
            .checked_mul(paging.row_elements())
            .filter(|count| *count <= crate::shape::MAX_INDEXED_ELEMENTS)
            .ok_or_else(|| refuse("element count past the indexed bound"))?;
        paging.admit_table(table.host_bytes(), reach)?;
        at_least("source", source.byte_len(), count as usize * 4)?;
        at_least("positions", positions.byte_len(), rows as usize * 4)?;
        at_least(
            "cache",
            cache.byte_len(),
            match plane {
                KvPlane::Key => paging.key_cache_bytes(),
                KvPlane::Value => paging.value_cache_bytes(),
            },
        )?;
        let threads =
            ELEMENTWISE_THREADS.min(self.kv_append_rows_f16.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.kv_append_rows_f16,
            vec![
                source.bind(),
                table.bind(),
                cache.bind(),
                positions.bind(),
                MetalBinding::Inline(words(&[
                    count,
                    paging.row_elements(),
                    0,
                    paging.block_positions(),
                ])),
            ],
            [(count as usize).div_ceil(8).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// Rotary from compensated high/low rates in turns per position, at the input's own positions.
    pub fn encoder_rotary_f32<'a>(
        &'a self,
        shape: RotaryShape,
        positions: impl KernelInput<'a>,
        values: impl KernelOutput<'a>,
        rates: impl KernelInput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("positions", positions.byte_len(), shape.rows() as usize * 4)?;
        at_least("values", values.byte_len(), shape.values_bytes())?;
        at_least("rates", rates.byte_len(), shape.pairs() as usize * 8)?;
        let count = shape.rows() as usize * shape.heads() as usize * shape.pairs() as usize;
        let threads =
            ELEMENTWISE_THREADS.min(self.encoder_rotary_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.encoder_rotary_f32,
            vec![
                values.bind(),
                rates.bind(),
                positions.bind(),
                MetalBinding::Inline(words(&[
                    shape.rows(),
                    shape.heads(),
                    shape.head_width(),
                    shape.pairs(),
                    u32::from(shape.pairing() == RotaryPairing::Adjacent),
                ])),
            ],
            [count.div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// Scale, product or tanh-GELU product over complete checked activation rows.
    pub fn encoder_elementwise_f32<'a>(
        &'a self,
        shape: ElementwiseShape,
        mode: u32,
        scale: f32,
        left: impl KernelInput<'a>,
        right: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if mode > 2 || !scale.is_finite() {
            return Err(MetalError::InvalidShape {
                kernel: "encoder_elementwise_f32",
                reason: "invalid operation or gain".to_owned(),
            });
        }
        at_least("left", left.byte_len(), shape.bytes())?;
        at_least("right", right.byte_len(), shape.bytes())?;
        at_least("output", output.byte_len(), shape.bytes())?;
        let threads =
            ELEMENTWISE_THREADS.min(self.encoder_elementwise_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.encoder_elementwise_f32,
            vec![
                left.bind(),
                right.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[shape.count(), mode, scale.to_bits()])),
            ],
            [(shape.count() as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **Gemma 4's GELU-tanh gate** (Muse Glimmer's SiLU under [`GateActivation::Silu`], `x / (1 + e^(-x))` in the same
    /// form, the exponent's argument `-2 · (x / 2)`, exact): `output[i] = act(gate[i]) · other[j]` over `shape`'s values, `j = i`, or
    /// with `other_rows` `(width, stride)` element `i % width` of row `i / width` of an operand whose rows are `stride`
    /// values apart (one layer's rows of the per-layer input). Every value is its own, so a value's bits are the same
    /// in any count. [`GateOutput::Half`] writes each value only as its half copy (`f32_to_f16`'s rounding of the float
    /// [`GateOutput::Float`] writes), the copy the next matrix-unit product reads in place of a conversion, for a value
    /// whose float nothing reads.
    pub(crate) fn gemma4_gate_f32<'a, O: KernelOutput<'a>>(
        &'a self,
        activation: GateActivation,
        shape: ElementwiseShape,
        other_rows: Option<(u32, u32)>,
        gate: impl KernelInput<'a>,
        other: impl KernelInput<'a>,
        output: GateOutput<O>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (width, stride) = other_rows.unwrap_or((0, 0));
        let other_bytes = match other_rows {
            None => shape.bytes(),
            Some((width, stride)) => {
                if width == 0 || stride < width || !shape.count().is_multiple_of(width) {
                    return Err(MetalError::InvalidShape {
                        kernel: "gemma4_gate_f32",
                        reason: format!(
                            "{} values in rows of {width} read {stride} apart",
                            shape.count()
                        ),
                    });
                }
                let rows = (shape.count() / width) as usize;
                ((rows - 1) * stride as usize + width as usize) * 4
            }
        };
        at_least("gate", gate.byte_len(), shape.bytes())?;
        at_least("other", other.byte_len(), other_bytes)?;
        let silu = 2 * usize::from(activation == GateActivation::Silu);
        // the variant that writes one of the two binds a placeholder in the other's place
        let (pipeline, output, half) = match output {
            GateOutput::Float(output) => {
                at_least("output", output.byte_len(), shape.bytes())?;
                (
                    &self.gemma4_gate_f32[silu],
                    output.bind(),
                    MetalBinding::Inline(vec![0; 2]),
                )
            }
            GateOutput::Half(half) => {
                at_least("half copy", half.byte_len(), shape.bytes() / 2)?;
                (
                    &self.gemma4_gate_f32[silu + 1],
                    MetalBinding::Inline(vec![0; 4]),
                    half.bind(),
                )
            }
        };
        let threads = ELEMENTWISE_THREADS.min(pipeline.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                gate.bind(),
                other.bind(),
                output,
                MetalBinding::Inline(words(&[shape.count(), width, stride])),
                half,
            ],
            [(shape.count() as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// Arithmetic mean of every normalized hidden row; normalization policy stays on the host.
    pub fn encoder_mean_f32<'a>(
        &'a self,
        shape: RmsNormShape,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.input_stride() != shape.columns() {
            return Err(MetalError::InvalidShape {
                kernel: "encoder_mean_f32",
                reason: "mean input rows must be contiguous".to_owned(),
            });
        }
        at_least("input", input.byte_len(), shape.matrix_bytes())?;
        at_least("output", output.byte_len(), shape.weight_bytes())?;
        let threads = ELEMENTWISE_THREADS.min(self.encoder_mean_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.encoder_mean_f32,
            vec![
                input.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[shape.rows(), shape.columns()])),
            ],
            [(shape.columns() as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// Writes `value` into every `u32` of `output`.
    pub fn fill_u32<'a>(
        &'a self,
        output: impl KernelOutput<'a>,
        value: u32,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let count = fill_elements(output.byte_len())?;
        let threads = ELEMENTWISE_THREADS.min(self.fill_u32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.fill_u32,
            vec![output.bind(), MetalBinding::Inline(words(&[count, value]))],
            [(count as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// RMSNorm of every row of `input` into `output`, scaled by `weight`.
    pub fn rms_norm_f32<'a>(
        &'a self,
        shape: RmsNormShape,
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let threads = RMS_NORM_THREADS.min(self.rms_norm_f32.max_threads_per_threadgroup());
        self.rms_norm_f32_over(threads, shape, input, weight, output)
    }

    /// [`Self::rms_norm_f32`] over a threadgroup of `threads`, which sets the order of the squares' sum: a pipeline
    /// that cannot hold it is refused, never run narrower. Gemma 4's post norm is held to it at its own width
    /// ([`gemma4_post_norm_threads`]).
    pub(crate) fn rms_norm_f32_over<'a>(
        &'a self,
        threads: usize,
        shape: RmsNormShape,
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("input", input.byte_len(), shape.input_bytes())?;
        at_least("weight", weight.byte_len(), shape.weight_bytes())?;
        at_least("output", output.byte_len(), shape.matrix_bytes())?;
        if threads == 0
            || !threads.is_multiple_of(32)
            || threads > 1_024
            || self.rms_norm_f32.max_threads_per_threadgroup() < threads
        {
            return Err(MetalError::InvalidShape {
                kernel: "rms_norm_f32",
                reason: format!(
                    "a threadgroup of {threads} threads (the pipeline holds {})",
                    self.rms_norm_f32.max_threads_per_threadgroup()
                ),
            });
        }
        Ok(MetalDispatch::checked(
            &self.rms_norm_f32,
            vec![
                input.bind(),
                weight.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    shape.columns(),
                    shape.epsilon().to_bits(),
                    shape.input_stride(),
                ])),
            ],
            [shape.rows() as usize, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **Gemma 4's `h += rms(x) · w` in one dispatch** (`gemma4_post_norm_f32`): `sum = h + rms_norm(x) · weight`, then
    /// under `scale` the product by the layer's scale, and under `next` the next norm of the sum `rms_norm(sum) ·
    /// next.0` into `next.1`. Every value is the one [`Self::rms_norm_f32`], [`Self::residual_add_f32`],
    /// [`Self::scale_in_place`] and [`Self::rms_norm_f32`] give in turn: the same per-thread order of squares over the
    /// threadgroup width (that of [`gemma4_post_norm_threads`], [`Self::rms_norm_f32_over`] at it), each product and
    /// sum rounded on its own
    /// (`gemma4_post_norm_answers_the_kernels_it_replaces`). A row of at most sixteen columns a thread is held in
    /// registers, every read issued before the first reduction; one of at most 24 by the wide form, which holds more
    /// registers and is slower where sixteen hold the row; a wider one is walked by the loop. The form is a function of
    /// the row's width alone, and every form answers the same bits. Contiguous rows.
    /// Under `half` the value the next product reads (the next norm under `next`, else the sum) is also written as its
    /// half copy, `f32_to_f16`'s rounding of the same float. `shape`'s epsilon is the post norm's and `next`'s third the
    /// next norm's (Gemma 4's one epsilon twice; Muse Glimmer's post norms take their own).
    #[allow(clippy::too_many_arguments)]
    pub fn gemma4_post_norm_f32<'a, W: KernelInput<'a>, N: KernelOutput<'a>>(
        &'a self,
        shape: RmsNormShape,
        x: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        h: impl KernelInput<'a>,
        sum: impl KernelOutput<'a>,
        scale: Option<f32>,
        next: Option<(W, N, f32)>,
        half: Option<impl KernelOutput<'a>>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.input_stride() != shape.columns() {
            return Err(MetalError::InvalidShape {
                kernel: "gemma4_post_norm_f32",
                reason: "the rows are strided".to_owned(),
            });
        }
        at_least("x", x.byte_len(), shape.matrix_bytes())?;
        at_least("weight", weight.byte_len(), shape.weight_bytes())?;
        at_least("h", h.byte_len(), shape.matrix_bytes())?;
        at_least("sum", sum.byte_len(), shape.matrix_bytes())?;
        // the width the row's own width names, the one `rms_norm_f32_over` is held to: a pipeline that cannot hold it
        // is refused, never run narrower
        let threads = gemma4_post_norm_threads(shape.columns());
        let variant = usize::from(half.is_some()) * 4
            + usize::from(scale.is_some()) * 2
            + usize::from(next.is_some());
        // the wide form past what the narrow one holds, where its pipeline holds the width; else the narrow form's
        // loop, the same bits
        let wide = shape.columns() as usize > threads * GEMMA4_POST_NORM_HELD
            && self.gemma4_post_norm[8 + variant].max_threads_per_threadgroup() >= threads;
        let pipeline = &self.gemma4_post_norm[usize::from(wide) * 8 + variant];
        let half = match half {
            Some(half) => {
                at_least("half copy", half.byte_len(), shape.matrix_bytes() / 2)?;
                half.bind()
            }
            // a variant without the copy writes none
            None => MetalBinding::Inline(vec![0; 2]),
        };
        let (next_weight, normed, next_epsilon) = match next {
            Some((next_weight, normed, next_epsilon)) => {
                at_least("next weight", next_weight.byte_len(), shape.weight_bytes())?;
                at_least("normed", normed.byte_len(), shape.matrix_bytes())?;
                (next_weight.bind(), normed.bind(), next_epsilon)
            }
            // a variant without the next norm reads neither
            None => (
                MetalBinding::Inline(vec![0; 4]),
                MetalBinding::Inline(vec![0; 4]),
                shape.epsilon(),
            ),
        };
        if pipeline.max_threads_per_threadgroup() < threads {
            return Err(MetalError::InvalidShape {
                kernel: "gemma4_post_norm_f32",
                reason: format!(
                    "the pipeline holds {} threads where the norm it replaces runs {threads}",
                    pipeline.max_threads_per_threadgroup()
                ),
            });
        }
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                x.bind(),
                weight.bind(),
                h.bind(),
                sum.bind(),
                next_weight,
                normed,
                MetalBinding::Inline(words(&[
                    shape.columns(),
                    shape.epsilon().to_bits(),
                    scale.unwrap_or(1.0).to_bits(),
                    next_epsilon.to_bits(),
                ])),
                half,
            ],
            [shape.rows() as usize, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **Gemma 4's head norm and rotary in one dispatch** (`gemma4_head_norm_rotary_f32`): `output` is
    /// [`Self::rms_norm_f32`] of each head of `input` by `weight` (`norm.rows()` heads of `norm.columns()`), then
    /// `gemma4_rotary_f32` of it by `angles` (`rotary`'s rows, heads and pairs), every value the bits the two
    /// give in turn: the norm's threadgroup width (a pipeline that cannot hold it is refused), order of squares and
    /// reduction, and the rotary's rounded products (`gemma4_head_norm_answers_the_kernels_it_replaces`). With
    /// `half_at` (`gemma4_head_norm_rotary_half_f32`) each value is also written rounded to half at its element of the
    /// halves `half_at` bytes into `output` (past the `float`s): the half copy of the queries Gemma 4's prompt walk reads
    /// ([`Self::gemma4_attention_prompt`]), in the queries' one buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn gemma4_head_norm_rotary_f32<'a>(
        &'a self,
        norm: RmsNormShape,
        rotary: RotaryShape,
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        angles: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
        half_at: Option<usize>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        Self::admit_head_rotary(norm, rotary)?;
        at_least("angles", angles.byte_len(), rotary.table_bytes())?;
        at_least("output", output.byte_len(), norm.matrix_bytes())?;
        let (variant, half_offset) = match half_at {
            Some(at) => {
                if at < norm.matrix_bytes() || !at.is_multiple_of(crate::device::VIEW_ALIGNMENT) {
                    return Err(MetalError::InvalidShape {
                        kernel: "gemma4_head_norm_rotary_half_f32",
                        reason: format!(
                            "a half copy at byte {at}, within the {} bytes of floats or off a word",
                            norm.matrix_bytes()
                        ),
                    });
                }
                at_least(
                    "output with its half copy",
                    output.byte_len(),
                    at + norm.matrix_bytes() / 2,
                )?;
                let halves = u32::try_from(at / 2).map_err(|_| MetalError::InvalidShape {
                    kernel: "gemma4_head_norm_rotary_half_f32",
                    reason: format!("a half copy at byte {at}, past a word of halves"),
                })?;
                (3, halves)
            }
            None => (0, 0),
        };
        self.head_norm_dispatch(
            variant,
            norm,
            [
                rotary.heads(),
                rotary.pairs(),
                0,
                half_offset,
                0,
                0,
                adjacent(rotary),
            ],
            input,
            weight,
            [
                angles.bind(),
                output.bind(),
                MetalBinding::Inline(vec![0; 4]),
                // an unread half: the placeholder of one element
                MetalBinding::Inline(vec![0; 2]),
            ],
        )
    }

    /// **A head norm with no rotary** (`gemma4_head_norm_nope_f32`): [`Self::gemma4_head_norm_rotary_f32`] on a layer whose
    /// positions turn nothing (a NoPE layer, Muse Glimmer's full attention): each head of `input` by `weight`, written as
    /// it is, every value the bits the norm gives; with `half_at` (`gemma4_head_norm_nope_half_f32`) also rounded to half
    /// `half_at` bytes into `output`, the queries' half copy the prompt walk reads. A NoPE key or value takes
    /// [`Self::gemma4_head_norm_pool`] with no rotary.
    pub fn gemma4_head_norm_nope_f32<'a>(
        &'a self,
        norm: RmsNormShape,
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
        half_at: Option<usize>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("output", output.byte_len(), norm.matrix_bytes())?;
        let (variant, half_offset) = match half_at {
            Some(at) => {
                if at < norm.matrix_bytes() || !at.is_multiple_of(crate::device::VIEW_ALIGNMENT) {
                    return Err(MetalError::InvalidShape {
                        kernel: "gemma4_head_norm_nope_half_f32",
                        reason: format!(
                            "a half copy at byte {at}, within the {} bytes of floats or off a word",
                            norm.matrix_bytes()
                        ),
                    });
                }
                at_least(
                    "output with its half copy",
                    output.byte_len(),
                    at + norm.matrix_bytes() / 2,
                )?;
                let halves = u32::try_from(at / 2).map_err(|_| MetalError::InvalidShape {
                    kernel: "gemma4_head_norm_nope_half_f32",
                    reason: format!("a half copy at byte {at}, past a word of halves"),
                })?;
                (5, halves)
            }
            None => (4, 0),
        };
        self.head_norm_dispatch(
            variant,
            norm,
            [0, 0, 0, half_offset, 0, 0, 0],
            input,
            weight,
            [
                // an unread angle table: the placeholder of one element
                MetalBinding::Inline(vec![0; 4]),
                output.bind(),
                MetalBinding::Inline(vec![0; 4]),
                MetalBinding::Inline(vec![0; 2]),
            ],
        )
    }

    /// **Gemma 4's key or value head norm written into the pool** (`gemma4_head_norm_rotary_pool_f32`,
    /// `gemma4_head_norm_pool_f32`): [`Self::rms_norm_f32`] of each head of `input` (one run's `append.tokens()` rows of
    /// `append.kv_heads()` heads), under `rotary` then `gemma4_rotary_f32`, then `gemma4_kv_append`'s
    /// rounding to half at the rows of the seat's `table` from `append`'s first position: one dispatch where the key
    /// took three and the value two, every element the bits they write. Under `normed` false (`gemma4_pool_append_f32`,
    /// no rotary: Muse Glimmer's values, which have no norm) each head is written as it is, `weight` bound and unread.
    #[allow(clippy::too_many_arguments)]
    pub fn gemma4_head_norm_pool<'a>(
        &'a self,
        norm: RmsNormShape,
        rotary: Option<(RotaryShape, crate::device::MetalView<'a>)>,
        append: Gemma4AttentionShape,
        input: impl KernelInput<'a>,
        (weight, normed): (impl KernelInput<'a>, bool),
        table: impl KernelInput<'a>,
        plane: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let paging = append.paging();
        // the write reaches the run's own rows alone
        paging.admit_table_from(table.host_bytes(), append.history(), append.positions())?;
        at_least("plane", plane.byte_len(), paging.key_cache_bytes())?;
        if norm.rows() != append.tokens() * append.kv_heads() || norm.columns() != append.width() {
            return Err(MetalError::InvalidShape {
                kernel: "gemma4_head_norm_pool",
                reason: format!(
                    "{} heads of {} against {} rows of {} heads of {}",
                    norm.rows(),
                    norm.columns(),
                    append.tokens(),
                    append.kv_heads(),
                    append.width()
                ),
            });
        }
        let (variant, pairs, angles, adjacent) = match rotary {
            Some(_) if !normed => {
                return Err(MetalError::InvalidShape {
                    kernel: "gemma4_head_norm_pool",
                    reason: "a rotary over heads that are not normed".to_owned(),
                });
            }
            Some((rotary, angles)) => {
                Self::admit_head_rotary(norm, rotary)?;
                if rotary.heads() != append.kv_heads() || rotary.rows() != append.tokens() {
                    return Err(MetalError::InvalidShape {
                        kernel: "gemma4_head_norm_pool",
                        reason: format!(
                            "a rotary of {} rows of {} heads against {} rows of {} key heads",
                            rotary.rows(),
                            rotary.heads(),
                            append.tokens(),
                            append.kv_heads()
                        ),
                    });
                }
                at_least("angles", angles.byte_len(), rotary.table_bytes())?;
                (1, rotary.pairs(), angles.bind(), adjacent(rotary))
            }
            None => (
                if normed { 2 } else { 6 },
                0,
                MetalBinding::Inline(vec![0; 4]),
                0,
            ),
        };
        self.head_norm_dispatch(
            variant,
            norm,
            [
                append.kv_heads(),
                pairs,
                paging.row_elements(),
                append.offset(),
                append.history(),
                paging.block_positions(),
                adjacent,
            ],
            input,
            weight,
            [
                angles,
                MetalBinding::Inline(vec![0; 4]),
                table.bind(),
                plane.bind(),
            ],
        )
    }

    /// A head norm's rows against its rotary: pairs (split or adjacent) of the norm's width, as many rows of heads.
    fn admit_head_rotary(norm: RmsNormShape, rotary: RotaryShape) -> Result<(), MetalError> {
        if norm.input_stride() != norm.columns()
            || norm.columns() != rotary.head_width()
            || rotary.head_width() != 2 * rotary.pairs()
            || norm.rows() != rotary.rows() * rotary.heads()
            || norm.columns() > 512
        {
            return Err(MetalError::InvalidShape {
                kernel: "gemma4_head_norm_f32",
                reason: format!(
                    "{} heads of {} against {} rows of {} heads of {} split in {} pairs",
                    norm.rows(),
                    norm.columns(),
                    rotary.rows(),
                    rotary.heads(),
                    rotary.head_width(),
                    rotary.pairs()
                ),
            });
        }
        Ok(())
    }

    /// One `gemma4_head_norm_f32` dispatch of `variant` (rows, rotary pool, pool, ..., the pool append with no norm): the
    /// words after the width and the
    /// epsilon, and the bindings after the input and the weight.
    fn head_norm_dispatch<'a>(
        &'a self,
        variant: usize,
        norm: RmsNormShape,
        words_after: [u32; 7],
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        rest: [MetalBinding<'a>; 4],
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if norm.columns() > 512 || norm.input_stride() != norm.columns() {
            return Err(MetalError::InvalidShape {
                kernel: "gemma4_head_norm_f32",
                reason: format!("heads of {} (512 at most, contiguous)", norm.columns()),
            });
        }
        at_least("input", input.byte_len(), norm.matrix_bytes())?;
        at_least("weight", weight.byte_len(), norm.weight_bytes())?;
        let pipeline = &self.gemma4_head_norm[variant];
        let threads = RMS_NORM_THREADS.min(self.rms_norm_f32.max_threads_per_threadgroup());
        if pipeline.max_threads_per_threadgroup() < threads {
            return Err(MetalError::InvalidShape {
                kernel: "gemma4_head_norm_f32",
                reason: format!(
                    "the pipeline holds {} threads where the norm it replaces runs {threads}",
                    pipeline.max_threads_per_threadgroup()
                ),
            });
        }
        let mut all = vec![norm.columns(), norm.epsilon().to_bits()];
        all.extend(words_after);
        let [angles, output, table, cache] = rest;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                input.bind(),
                weight.bind(),
                angles,
                output,
                table,
                cache,
                MetalBinding::Inline(words(&all)),
            ],
            [norm.rows() as usize, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **`residual_add_f32` then `rms_norm_f32` in one dispatch**: `sum = left + right` and
    /// `output = rms_norm(sum) * weight`, each value the one the two kernels give in turn. The rows
    /// are contiguous (`shape` has no input stride).
    pub fn residual_rms_norm_f32<'a>(
        &'a self,
        shape: RmsNormShape,
        left: impl KernelInput<'a>,
        right: impl KernelInput<'a>,
        sum: impl KernelOutput<'a>,
        weight: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.input_stride() != shape.columns() {
            return Err(MetalError::InvalidShape {
                kernel: "residual_rms_norm_f32",
                reason: "the rows are strided".to_owned(),
            });
        }
        at_least("left", left.byte_len(), shape.matrix_bytes())?;
        at_least("right", right.byte_len(), shape.matrix_bytes())?;
        at_least("sum", sum.byte_len(), shape.matrix_bytes())?;
        at_least("weight", weight.byte_len(), shape.weight_bytes())?;
        at_least("output", output.byte_len(), shape.matrix_bytes())?;
        let threads =
            RMS_NORM_THREADS.min(self.residual_rms_norm_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.residual_rms_norm_f32,
            vec![
                left.bind(),
                right.bind(),
                sum.bind(),
                weight.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    shape.columns(),
                    shape.epsilon().to_bits(),
                    shape.input_stride(),
                ])),
            ],
            [shape.rows() as usize, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **[`Self::residual_rms_norm_f32`] and the half copy of its norm in one dispatch**: `sum` and `output` are that
    /// kernel's bits, `copy` the rounding of `output` to half (the bits [`Self::convert_f16`] gives it), so the
    /// product that reads the half copy needs no conversion dispatch. Contiguous rows.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_rms_norm_f16_f32<'a>(
        &'a self,
        shape: RmsNormShape,
        left: impl KernelInput<'a>,
        right: impl KernelInput<'a>,
        sum: impl KernelOutput<'a>,
        weight: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
        copy: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.input_stride() != shape.columns() {
            return Err(MetalError::InvalidShape {
                kernel: "residual_rms_norm_f16_f32",
                reason: "the rows are strided".to_owned(),
            });
        }
        at_least("left", left.byte_len(), shape.matrix_bytes())?;
        at_least("right", right.byte_len(), shape.matrix_bytes())?;
        at_least("sum", sum.byte_len(), shape.matrix_bytes())?;
        at_least("weight", weight.byte_len(), shape.weight_bytes())?;
        at_least("output", output.byte_len(), shape.matrix_bytes())?;
        at_least("copy", copy.byte_len(), shape.matrix_bytes() / 2)?;
        let threads =
            RMS_NORM_THREADS.min(self.residual_rms_norm_f16_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.residual_rms_norm_f16_f32,
            vec![
                left.bind(),
                right.bind(),
                sum.bind(),
                weight.bind(),
                output.bind(),
                copy.bind(),
                MetalBinding::Inline(words(&[
                    shape.columns(),
                    shape.epsilon().to_bits(),
                    shape.input_stride(),
                ])),
            ],
            [shape.rows() as usize, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **`rms_norm_f32` and the half copy of its result in one dispatch**: `output` is the float
    /// norm, `copy` its rounding to half (the bits [`Self::convert_f16`] gives it). Contiguous rows.
    pub fn rms_norm_f16_f32<'a>(
        &'a self,
        shape: RmsNormShape,
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
        copy: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.input_stride() != shape.columns() {
            return Err(MetalError::InvalidShape {
                kernel: "rms_norm_f16_f32",
                reason: "the rows are strided".to_owned(),
            });
        }
        at_least("input", input.byte_len(), shape.matrix_bytes())?;
        at_least("weight", weight.byte_len(), shape.weight_bytes())?;
        at_least("output", output.byte_len(), shape.matrix_bytes())?;
        at_least("copy", copy.byte_len(), shape.matrix_bytes() / 2)?;
        let threads = RMS_NORM_THREADS.min(self.rms_norm_f16_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.rms_norm_f16_f32,
            vec![
                input.bind(),
                weight.bind(),
                output.bind(),
                copy.bind(),
                MetalBinding::Inline(words(&[
                    shape.columns(),
                    shape.epsilon().to_bits(),
                    shape.input_stride(),
                ])),
            ],
            [shape.rows() as usize, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **A sub-layer's norm, the residual add and the next norm in one dispatch**: `sum = left +
    /// rms_norm(input) * weight` (written to `sum`) and, with `chain` (`next` the weight of the norm that
    /// follows), `output = rms_norm(sum) * weight_next` with its half copy in `copy`; each value the
    /// one [`Self::rms_norm_f32`], [`Self::residual_add_f32`], [`Self::rms_norm_f32`] and
    /// [`Self::convert_f16`] give in turn. Without `chain`, `output` and `copy` are not written.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn norm_add_norm_f32<'a>(
        &'a self,
        shape: RmsNormShape,
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        left: impl KernelInput<'a>,
        sum: impl KernelOutput<'a>,
        next: impl KernelInput<'a>,
        (chain, scale): (NormChain, f32),
        output: impl KernelOutput<'a>,
        copy: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.input_stride() != shape.columns() {
            return Err(MetalError::InvalidShape {
                kernel: "norm_add_norm_f32",
                reason: "the rows are strided".to_owned(),
            });
        }
        at_least("input", input.byte_len(), shape.matrix_bytes())?;
        at_least("weight", weight.byte_len(), shape.weight_bytes())?;
        at_least("left", left.byte_len(), shape.matrix_bytes())?;
        at_least("sum", sum.byte_len(), shape.matrix_bytes())?;
        if chain == NormChain::Next {
            at_least("next weight", next.byte_len(), shape.weight_bytes())?;
            at_least("output", output.byte_len(), shape.matrix_bytes())?;
            at_least("copy", copy.byte_len(), shape.matrix_bytes() / 2)?;
        }
        let threads = RMS_NORM_THREADS.min(self.norm_add_norm_f32.max_threads_per_threadgroup());
        if chain == NormChain::SumHalf {
            at_least("copy", copy.byte_len(), shape.matrix_bytes() / 2)?;
        }
        let chain_word = chain as u32;
        Ok(MetalDispatch::checked(
            &self.norm_add_norm_f32,
            vec![
                input.bind(),
                weight.bind(),
                left.bind(),
                sum.bind(),
                next.bind(),
                output.bind(),
                copy.bind(),
                MetalBinding::Inline(words(&[
                    shape.columns(),
                    shape.epsilon().to_bits(),
                    chain_word,
                    scale.to_bits(),
                ])),
            ],
            [shape.rows() as usize, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The Gemma encoder's gated GELU and the half copy in one dispatch**
    /// ([`Self::encoder_elementwise_f32`] in mode 2 then [`Self::convert_f16`]): `copy` only.
    pub fn encoder_geglu_f16<'a>(
        &'a self,
        shape: ElementwiseShape,
        left: impl KernelInput<'a>,
        right: impl KernelInput<'a>,
        copy: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("left", left.byte_len(), shape.bytes())?;
        at_least("right", right.byte_len(), shape.bytes())?;
        at_least("copy", copy.byte_len(), shape.count() as usize * 2)?;
        let threads = ELEMENTWISE_THREADS.min(self.encoder_geglu_f16.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.encoder_geglu_f16,
            vec![
                left.bind(),
                right.bind(),
                copy.bind(),
                MetalBinding::Inline(words(&[shape.count(), 2, 1.0_f32.to_bits()])),
            ],
            [(shape.count() as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// `out[r] = [a[r] | b[r]]` for `rows` rows of `columns` floats each: the rows of `a` then the
    /// rows of `b` side by side, `2 * columns` wide.
    pub fn concat_rows_f32<'a>(
        &'a self,
        rows: u32,
        columns: u32,
        a: impl KernelInput<'a>,
        b: impl KernelInput<'a>,
        out: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if rows == 0 || columns == 0 {
            return Err(MetalError::InvalidShape {
                kernel: "concat_rows_f32",
                reason: format!("{rows} rows of {columns} columns is empty"),
            });
        }
        let each = rows as usize * columns as usize * 4;
        at_least("a", a.byte_len(), each)?;
        at_least("b", b.byte_len(), each)?;
        at_least("out", out.byte_len(), 2 * each)?;
        let threads = ELEMENTWISE_THREADS.min(self.concat_rows_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.concat_rows_f32,
            vec![
                a.bind(),
                b.bind(),
                out.bind(),
                MetalBinding::Inline(words(&[rows, columns])),
            ],
            [
                (2 * rows as usize * columns as usize).div_ceil(threads),
                1,
                1,
            ],
            [threads, 1, 1],
        ))
    }

    /// **The DFlash drafter's two-tap convolution** (`dflash_conv_f32`): `rows` rows of `channels`
    /// floats, each channel's taps `[previous, current]` plus its group's per-token coefficient;
    /// `coefficients` rows are `stride` floats, `side_offset` floats in. The previous row is the
    /// input's, and zero at the first row of each `block` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_conv_f32<'a>(
        &'a self,
        (rows, channels, stride): (u32, u32, u32),
        (groups, group_shift, side_offset, block): (u32, u32, u32, u32),
        input: impl KernelInput<'a>,
        taps: impl KernelInput<'a>,
        coefficients: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if rows == 0
            || channels == 0
            || !block.is_power_of_two()
            || groups << group_shift != channels
        {
            return Err(MetalError::InvalidShape {
                kernel: "dflash_conv_f32",
                reason: format!(
                    "{rows} rows of {channels} channels in {groups} groups, block {block}"
                ),
            });
        }
        let elements = rows as usize * channels as usize;
        at_least("input", input.byte_len(), elements * 4)?;
        at_least("taps", taps.byte_len(), channels as usize * 8)?;
        at_least(
            "coefficients",
            coefficients.byte_len(),
            rows as usize * stride as usize * 4,
        )?;
        at_least("output", output.byte_len(), elements * 4)?;
        let threads = ELEMENTWISE_THREADS.min(self.dflash_conv_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.dflash_conv_f32,
            vec![
                input.bind(),
                taps.bind(),
                coefficients.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    rows,
                    channels,
                    stride,
                    groups,
                    side_offset,
                    block - 1,
                    group_shift,
                ])),
            ],
            [elements.div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The DFlash drafter's attention for one block** (`dflash_attention_f16`): `block` query
    /// rows at logical positions `first ..` over a seat's ring of half keys and values whose
    /// physical zero is logical `base`; a row sees the keys at most `behind` positions before it and
    /// `ahead` after it within the block (`u32::MAX` no bound).
    /// An earlier drafter's radius is both; a causal sliding layer's window is `(window, 0)`.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_attention_f16<'a>(
        &'a self,
        (heads, kv_heads, width): (u32, u32, u32),
        (first, block, base): (u32, u32, u32),
        (behind, ahead): (u32, u32),
        query: impl KernelInput<'a>,
        keys: impl KernelInput<'a>,
        values: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || width == 0
            || width > DFLASH_WIDTH_MOST
            || block == 0
            || first < base
        {
            return Err(MetalError::InvalidShape {
                kernel: "dflash_attention_f16",
                reason: format!(
                    "{heads} heads over {kv_heads} of width {width}, block {block} at {first} from {base}"
                ),
            });
        }
        let query_bytes = block as usize * heads as usize * width as usize * 4;
        at_least("query", query.byte_len(), query_bytes)?;
        at_least("output", output.byte_len(), query_bytes)?;
        let needed = (first + block - base) as usize * kv_heads as usize * width as usize * 2;
        at_least("keys", keys.byte_len(), needed)?;
        at_least("values", values.byte_len(), needed)?;
        let threads = fixed_threads(&self.dflash_attention_f16, 8 * SIMD_WIDTH)?;
        let head_groups =
            kv_heads as usize * (heads / kv_heads).div_ceil(DFLASH_GROUP_MOST) as usize;
        Ok(MetalDispatch::checked(
            &self.dflash_attention_f16,
            vec![
                query.bind(),
                keys.bind(),
                values.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    heads,
                    kv_heads,
                    width,
                    first,
                    block,
                    behind,
                    ahead,
                    base,
                    (width as f32).sqrt().recip().to_bits(),
                ])),
            ],
            [head_groups, block as usize, 1],
            [threads, 1, 1],
        ))
    }

    /// Appends `rows` rows of `width` floats, as halves, to a seat's ring at physical row `first`.
    pub fn dflash_append_f16<'a>(
        &'a self,
        (rows, width, first): (u32, u32, u32),
        source: impl KernelInput<'a>,
        ring: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if rows == 0 || width == 0 {
            return Err(MetalError::InvalidShape {
                kernel: "dflash_append_f16",
                reason: "no rows".to_owned(),
            });
        }
        let elements = rows as usize * width as usize;
        at_least("source", source.byte_len(), elements * 4)?;
        at_least(
            "ring",
            ring.byte_len(),
            (first as usize + rows as usize) * width as usize * 2,
        )?;
        let threads = ELEMENTWISE_THREADS.min(self.dflash_append_f16.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.dflash_append_f16,
            vec![
                source.bind(),
                ring.bind(),
                MetalBinding::Inline(words(&[rows, width, first])),
            ],
            [elements.div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The DSpine bridge's row scale** (`dspine_row_scale_f32`): each of `rows` rows of `width`
    /// floats times `scale / (norm + epsilon)`, `norm = sqrt(max(sum of squares * inverse,
    /// FLT_MIN))` kept in `norms`; with `block` nonzero the first row of every `block` rows is the
    /// anchor code `anchors[row / block]` instead (its norm is not written).
    #[allow(clippy::too_many_arguments)]
    pub fn dspine_row_scale_f32<'a>(
        &'a self,
        (rows, width, block): (u32, u32, u32),
        (inverse, epsilon, scale): (f32, f32, f32),
        input: impl KernelInput<'a>,
        anchors: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
        norms: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if rows == 0 || width == 0 || (block != 0 && !rows.is_multiple_of(block)) {
            return Err(MetalError::InvalidShape {
                kernel: "dspine_row_scale_f32",
                reason: format!("{rows} rows of {width} in blocks of {block}"),
            });
        }
        let bytes = rows as usize * width as usize * 4;
        at_least("input", input.byte_len(), bytes)?;
        at_least("output", output.byte_len(), bytes)?;
        at_least("norms", norms.byte_len(), rows as usize * 4)?;
        if let Some(blocks) = rows.checked_div(block) {
            at_least(
                "anchors",
                anchors.byte_len(),
                blocks as usize * width as usize * 4,
            )?;
        }
        Ok(MetalDispatch::checked(
            &self.dspine_row_scale_f32,
            vec![
                input.bind(),
                anchors.bind(),
                output.bind(),
                norms.bind(),
                MetalBinding::Inline(words(&[
                    width,
                    inverse.to_bits(),
                    epsilon.to_bits(),
                    scale.to_bits(),
                    block,
                ])),
            ],
            [rows as usize, 1, 1],
            [
                fixed_threads(&self.dspine_row_scale_f32, DSPINE_ROW_THREADS)?,
                1,
                1,
            ],
        ))
    }

    /// **The DSpine bridge's message** (`dspine_message_f32`): `rows` rows of `rank` from the packed
    /// rows `[q; s; v]` (`3 rank` wide) and the gate's bias, a draft block's first row zero.
    pub fn dspine_message_f32<'a>(
        &'a self,
        (rows, rank, block): (u32, u32, u32),
        packed: impl KernelInput<'a>,
        bias: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if rows == 0 || rank == 0 || block == 0 || !rows.is_multiple_of(block) {
            return Err(MetalError::InvalidShape {
                kernel: "dspine_message_f32",
                reason: format!("{rows} rows of {rank} in blocks of {block}"),
            });
        }
        let elements = rows as usize * rank as usize;
        at_least("packed", packed.byte_len(), elements * 3 * 4)?;
        at_least("bias", bias.byte_len(), rank as usize * 4)?;
        at_least("output", output.byte_len(), elements * 4)?;
        let threads =
            ELEMENTWISE_THREADS.min(self.dspine_message_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.dspine_message_f32,
            vec![
                packed.bind(),
                bias.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[rows, rank, block])),
            ],
            [elements.div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The DSpine bridge write's addition** (`dspine_finish_f32`): `output = fma(norms[row],
    /// delta, residual)` over `rows` rows of `width`, a draft block's first row the residual.
    pub fn dspine_finish_f32<'a>(
        &'a self,
        (rows, width, block): (u32, u32, u32),
        (residual, delta, norms): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if rows == 0 || width == 0 || block == 0 || !rows.is_multiple_of(block) {
            return Err(MetalError::InvalidShape {
                kernel: "dspine_finish_f32",
                reason: format!("{rows} rows of {width} in blocks of {block}"),
            });
        }
        let elements = rows as usize * width as usize;
        at_least("residual", residual.byte_len(), elements * 4)?;
        at_least("delta", delta.byte_len(), elements * 4)?;
        at_least("norms", norms.byte_len(), rows as usize * 4)?;
        at_least("output", output.byte_len(), elements * 4)?;
        let threads = ELEMENTWISE_THREADS.min(self.dspine_finish_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.dspine_finish_f32,
            vec![
                residual.bind(),
                delta.bind(),
                norms.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[rows, width, block])),
            ],
            [elements.div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **Each row's sixteen largest values in each of [`DSPINE_TOP_SLICES`] slices**
    /// (`dspine_top16_f32`): `rows` rows of `width` `f32` values; slice `s` of a row is its elements
    /// `s * slice .. (s + 1) * slice`, `slice = ceil(width / DSPINE_TOP_SLICES)`, and its record the
    /// [`DSPINE_TOP`] best indices (`ids`) and their bits (`bits`) at `(row * DSPINE_TOP_SLICES + s) *
    /// DSPINE_TOP`, the best first by the greedy pick's order (`GreedyPickRepr::of_row`: NaN skipped,
    /// the larger value, then the lower index), `u32::MAX` past a slice's last number. A selection
    /// does no arithmetic: a row's records are its own whatever the rows beside it.
    pub fn dspine_top16_f32<'a>(
        &'a self,
        (rows, width): (u32, u32),
        values: impl KernelInput<'a>,
        ids: impl KernelOutput<'a>,
        bits: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if rows == 0 || width == 0 {
            return Err(MetalError::InvalidShape {
                kernel: "dspine_top16_f32",
                reason: format!("{rows} rows of {width}"),
            });
        }
        let records = rows as usize * DSPINE_TOP_SLICES * DSPINE_TOP * 4;
        at_least(
            "values",
            values.byte_len(),
            rows as usize * width as usize * 4,
        )?;
        at_least("ids", ids.byte_len(), records)?;
        at_least("bits", bits.byte_len(), records)?;
        let slice = width.div_ceil(DSPINE_TOP_SLICES as u32);
        Ok(MetalDispatch::checked(
            &self.dspine_top16_f32,
            vec![
                values.bind(),
                ids.bind(),
                bits.bind(),
                MetalBinding::Inline(words(&[rows, width, slice, DSPINE_TOP_SLICES as u32])),
            ],
            [DSPINE_TOP_SLICES, rows as usize, 1],
            [
                fixed_threads(&self.dspine_top16_f32, DSPINE_TOP_THREADS)?,
                1,
                1,
            ],
        ))
    }

    /// **The DSpine keys and values of `rows` rows appended to a layer's rings**
    /// (`dspine_append_f16`): row `r` (`width` floats of each) to the rings' row `targets[r]`, as
    /// halves; a target of `u32::MAX` is skipped. Every named row must lie inside both rings.
    pub fn dspine_append_f16<'a>(
        &'a self,
        (rows, width): (u32, u32),
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        targets: impl KernelInput<'a>,
        (key_rings, value_rings): (impl KernelOutput<'a>, impl KernelOutput<'a>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let refuse = |reason: String| MetalError::InvalidShape {
            kernel: "dspine_append_f16",
            reason,
        };
        if rows == 0 || width == 0 {
            return Err(refuse("no rows".to_owned()));
        }
        let elements = rows as usize * width as usize;
        at_least("keys", keys.byte_len(), elements * 4)?;
        at_least("values", values.byte_len(), elements * 4)?;
        at_least("targets", targets.byte_len(), rows as usize * 4)?;
        let ring_rows = key_rings.byte_len().min(value_rings.byte_len()) / (width as usize * 2);
        for target in targets.host_bytes()[..rows as usize * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
        {
            if target != u32::MAX && target as usize >= ring_rows {
                return Err(refuse(format!("row {target} of rings of {ring_rows} rows")));
            }
        }
        let threads = ELEMENTWISE_THREADS.min(self.dspine_append_f16.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.dspine_append_f16,
            vec![
                keys.bind(),
                values.bind(),
                targets.bind(),
                key_rings.bind(),
                value_rings.bind(),
                MetalBinding::Inline(words(&[rows, width])),
            ],
            [elements.div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The DSpine block attention's first half** (`dspine_attention_partials_f16`): for every
    /// seat of `seats` (a `[origin, first, base, 0]` record each: the ring's first row in the rings
    /// buffer, the block's first logical position and the ring's), every split of
    /// [`DSPINE_SPLIT_POSITIONS`] positions its block sees and every key head, the four query heads'
    /// records of the block's rows. Every record must address rows inside the rings. Run
    /// [`Self::dspine_attention_combine_f32`] after it.
    pub fn dspine_attention_partials_f16<'a>(
        &'a self,
        shape: DspineAttentionShape,
        seats: impl KernelInput<'a>,
        query: impl KernelInput<'a>,
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        partials: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        shape.admit(seats.host_bytes(), keys.byte_len().min(values.byte_len()))?;
        at_least("query", query.byte_len(), shape.query_bytes())?;
        at_least("partials", partials.byte_len(), shape.partial_bytes())?;
        let per_group = (shape.heads / shape.kv_heads) as usize;
        Ok(MetalDispatch::checked(
            &self.dspine_attention_partials_f16,
            vec![
                query.bind(),
                keys.bind(),
                values.bind(),
                partials.bind(),
                seats.bind(),
                MetalBinding::Inline(shape.words()),
            ],
            [
                shape.splits(),
                shape.kv_heads as usize,
                shape.seats as usize,
            ],
            [
                fixed_threads(&self.dspine_attention_partials_f16, per_group * SIMD_WIDTH)?,
                1,
                1,
            ],
        ))
    }

    /// **The DSpine block attention's second half** (`dspine_attention_combine_f32`): each (row,
    /// head)'s split records merged in split order into the attended rows.
    pub fn dspine_attention_combine_f32<'a>(
        &'a self,
        shape: DspineAttentionShape,
        seats: impl KernelInput<'a>,
        partials: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("seats", seats.byte_len(), shape.seats as usize * 16)?;
        at_least("partials", partials.byte_len(), shape.partial_bytes())?;
        at_least("output", output.byte_len(), shape.query_bytes())?;
        Ok(MetalDispatch::checked(
            &self.dspine_attention_combine_f32,
            vec![
                partials.bind(),
                output.bind(),
                seats.bind(),
                MetalBinding::Inline(shape.words()),
                MetalBinding::Inline(words(&[shape.width])),
            ],
            [
                shape.heads as usize,
                (shape.seats * shape.block) as usize,
                1,
            ],
            [
                fixed_threads(&self.dspine_attention_combine_f32, shape.width as usize)?,
                1,
                1,
            ],
        ))
    }

    /// `destination[..count] = source[..count]` for `count` floats (a multiple of four).
    pub fn copy_f32<'a>(
        &'a self,
        count: u32,
        source: impl KernelInput<'a>,
        destination: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if count == 0 || !count.is_multiple_of(4) {
            return Err(MetalError::InvalidShape {
                kernel: "copy_f32",
                reason: format!("{count} floats are not a positive multiple of four"),
            });
        }
        at_least("source", source.byte_len(), count as usize * 4)?;
        at_least("destination", destination.byte_len(), count as usize * 4)?;
        let threads = ELEMENTWISE_THREADS.min(self.copy_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.copy_f32,
            vec![
                source.bind(),
                destination.bind(),
                MetalBinding::Inline(words(&[count / 4])),
            ],
            [(count as usize / 4).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **Image rows into embedding rows**: row `r` of `output` (`rows` rows of `width` floats)
    /// becomes the half row `map[r] - 1` of `source` where `map[r]` is not zero (widened exactly),
    /// and stays where it is zero.
    pub fn substitute_rows_f32<'a>(
        &'a self,
        rows: u32,
        width: u32,
        map: impl KernelInput<'a>,
        source: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if rows == 0 || width == 0 {
            return Err(MetalError::InvalidShape {
                kernel: "substitute_rows_f32",
                reason: format!("{rows} rows of {width} floats is empty"),
            });
        }
        at_least("map", map.byte_len(), rows as usize * 4)?;
        at_least(
            "output",
            output.byte_len(),
            rows as usize * width as usize * 4,
        )?;
        let threads =
            ELEMENTWISE_THREADS.min(self.substitute_rows_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.substitute_rows_f32,
            vec![
                map.bind(),
                source.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[width])),
            ],
            [(width as usize).div_ceil(threads), rows as usize, 1],
            [threads, 1, 1],
        ))
    }

    /// Whether the matrix-unit decode product serves this matrix: a K-quant, a Q8 or affine step, a
    /// BF16/FP4 resident or a file's `Q4_0` or `F16` plane, in whole 256-element steps, with the
    /// matrix-unit kernels compiled.
    #[must_use]
    pub fn nax_decode_serves(&self, format: BlockFormat, columns: u32) -> bool {
        self.mpp.is_some()
            && matches!(
                format,
                BlockFormat::Q4K
                    | BlockFormat::Q5K
                    | BlockFormat::Q6K
                    | BlockFormat::Q8Step
                    | BlockFormat::Bf16
                    | BlockFormat::Mxfp4
                    | BlockFormat::Nvfp4
                    | BlockFormat::Q40
                    | BlockFormat::F16
            )
            && columns.is_multiple_of(256)
            || (matches!(format, BlockFormat::Affine(_))
                && self.mpp.is_some()
                && columns.is_multiple_of(128))
    }

    /// The refusal of a product no matrix-unit kernel computes: a format or width the engines do
    /// not serve is refused by name, never run by another kernel.
    #[must_use]
    pub fn product_refusal(format: BlockFormat, columns: u32) -> MetalError {
        MetalError::InvalidShape {
            kernel: "matrix-unit product",
            reason: format!("{format:?} with {columns} columns has no matrix-unit product"),
        }
    }

    /// **The decode product on the matrix units** (`nax_decode_q4k`, `nax_decode_q6k`): `tokens`
    /// half input rows against the matrix, every output row bit for bit the same whatever the
    /// other rows are and however many there are (one is the single decode step). Weights are
    /// dequantised to half in the kernel; sums are float.
    pub fn gemv_nax_decode<'a>(
        &'a self,
        shape: GemvShape,
        tokens: u32,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if self.mpp.is_none() {
            return Err(MetalError::InvalidShape {
                kernel: "gemv_nax_decode",
                reason: "the matrix-unit kernels did not compile".to_owned(),
            });
        }
        if let BlockFormat::Affine(setting) = shape.format() {
            return self.gemv_nax_decode_affine(shape, setting, tokens, weights, input, output);
        }
        let simd_groups = self.decode_simd_groups(shape, tokens);
        self.gemv_nax_decode_spread(shape, tokens, simd_groups, weights, input, output)
    }

    /// The 16-row tile an affine decode launch of `tokens` rows runs ([`AFFINE_SHORT_TILES`]); `None` where it runs the
    /// 32-row one.
    pub(crate) fn affine_short_tile(
        &self,
        shape: GemvShape,
        tokens: u32,
    ) -> Option<&MetalPipeline> {
        let BlockFormat::Affine(setting) = shape.format() else {
            return None;
        };
        let tiles = shape.rows().div_ceil(16) as usize * tokens.div_ceil(16) as usize;
        if tiles > AFFINE_SHORT_TILES || self.product_split_of(shape) != NAXD_SPLIT_SMALL_AFFINE {
            return None;
        }
        let width = AFFINE_SHORT_BITS
            .iter()
            .position(|bits| *bits == setting.bits())?;
        self.mpp
            .as_ref()?
            .nax_decode_affine_short
            .as_ref()?
            .of(width, setting)
    }

    /// **Whether a few decode rows' read of the gated residual runs in two launches** ([`Self::short_read_down`],
    /// [`Self::short_read_up`]) over the planes `down` (`[down | inject]`) and `up`: both affine and split eight ways, `up`
    /// of a K of 256 (two of the eight K groups hold a step), four branches, on a device that takes the 16-row tile.
    pub(crate) fn short_read_serves(
        &self,
        read: crate::stream_shape::StreamReadShape,
        [down, up]: [GemvShape; 2],
    ) -> bool {
        let width = read.branches() * read.hidden();
        let planes = [
            (down, read.rank() + read.injects(), width),
            (up, width, read.rank()),
        ];
        read.branches() == 4
            && read.hidden().is_multiple_of(16)
            && read.rank() == 256
            && width.is_multiple_of(128)
            && planes.into_iter().all(|(plane, rows, columns)| {
                plane.rows() as usize == rows
                    && plane.columns() as usize == columns
                    && self.product_split_of(plane) == NAXD_SPLIT_SMALL_AFFINE
                    && self
                        .short_read_pipelines(plane)
                        .is_some_and(|pipelines| pipelines.iter().all(Option::is_some))
            })
    }

    /// The two launches of a read built for `plane`'s setting, `[down | inject]`'s and `up`'s.
    fn short_read_pipelines(&self, plane: GemvShape) -> Option<[Option<&MetalPipeline>; 2]> {
        let BlockFormat::Affine(setting) = plane.format() else {
            return None;
        };
        let width = AFFINE_SHORT_BITS
            .iter()
            .position(|bits| *bits == setting.bits())?;
        let mpp = self.mpp.as_ref()?;
        Some(
            [&mpp.nax_short_read_down, &mpp.nax_short_read_up]
                .map(|family| family.as_ref()?.of(width, setting)),
        )
    }

    /// The words of a read's launch over `plane`: `AffineGemmParams`, then `ShortReadParams`.
    fn short_read_words(
        read: crate::stream_shape::StreamReadShape,
        plane: GemvShape,
        setting: tenta_execution_artifact::AffineResident,
    ) -> [MetalBinding<'static>; 2] {
        [
            MetalBinding::Inline(words(&[
                read.rows() as u32,
                plane.rows(),
                plane.columns(),
                plane.group_shift(),
                setting.bits(),
                setting.group() as u32,
                NAXD_SPLIT_SMALL_AFFINE as u32,
                affine_header(setting),
            ])),
            MetalBinding::Inline(words(&[
                read.rank() as u32,
                read.injects() as u32,
                read.hidden() as u32,
                (read.branches() as f32).to_bits(),
            ])),
        ]
    }

    /// A read's pipeline for `plane`, `at` 0 the `[down | inject]` launch and 1 the `up` one, refused by name where the
    /// read does not run so.
    fn short_read_at(
        &self,
        plane: GemvShape,
        at: usize,
    ) -> Result<(&MetalPipeline, tenta_execution_artifact::AffineResident), MetalError> {
        match plane.format() {
            BlockFormat::Affine(setting) => self
                .short_read_pipelines(plane)
                .and_then(|pipelines| Some((pipelines[at]?, setting))),
            _ => None,
        }
        .ok_or_else(|| MetalError::InvalidShape {
            kernel: "nax_short_read",
            reason: format!("no 16-row tile reads {plane:?}"),
        })
    }

    /// **A few decode rows' `[down | inject]` product with the mix's scalars in its epilogue** (`nax_short_read_down_t`):
    /// over the normed stream's half copy, the `up` product's half operand `low` (`rank` a row) and the write scalars, the
    /// words of [`Self::gemv_nax_decode`] then `stream_mix_scalars_f16`.
    pub(crate) fn short_read_down<'a>(
        &'a self,
        read: crate::stream_shape::StreamReadShape,
        plane: GemvShape,
        weights: impl KernelInput<'a>,
        normed: impl KernelInput<'a>,
        low: impl KernelOutput<'a>,
        scalars: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (pipeline, setting) = self.short_read_at(plane, 0)?;
        at_least("weights", weights.byte_len(), plane.weight_bytes())?;
        at_least("normed", normed.byte_len(), read.stream_bytes() / 2)?;
        at_least("low", low.byte_len(), read.low_bytes() / 2)?;
        at_least("scalars", scalars.byte_len(), read.scalar_bytes())?;
        let [product, mix] = Self::short_read_words(read, plane, setting);
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                normed.bind(),
                low.bind(),
                scalars.bind(),
                product,
                mix,
            ],
            [
                (plane.rows() as usize).div_ceil(16),
                read.rows().div_ceil(16),
                1,
            ],
            [
                fixed_threads(pipeline, NAXD_SPLIT_SMALL_AFFINE * SIMD_WIDTH)?,
                1,
                1,
            ],
        ))
    }

    /// **A few decode rows' `up` product with the block input in its epilogue** (`nax_short_read_up_t`): over the
    /// activations `low` and the `f32` normed stream, the block input and its half copy, the words of
    /// [`Self::gemv_nax_decode`] then `stream_mix_read_f16`.
    pub(crate) fn short_read_up<'a>(
        &'a self,
        read: crate::stream_shape::StreamReadShape,
        plane: GemvShape,
        weights: impl KernelInput<'a>,
        (low, normed): (impl KernelInput<'a>, impl KernelInput<'a>),
        (mixed, copy): (impl KernelOutput<'a>, impl KernelOutput<'a>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (pipeline, setting) = self.short_read_at(plane, 1)?;
        at_least("weights", weights.byte_len(), plane.weight_bytes())?;
        at_least("low", low.byte_len(), read.low_bytes() / 2)?;
        at_least("normed", normed.byte_len(), read.stream_bytes())?;
        at_least("mixed", mixed.byte_len(), read.hidden_bytes())?;
        at_least("copy", copy.byte_len(), read.hidden_bytes() / 2)?;
        let [product, mix] = Self::short_read_words(read, plane, setting);
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                low.bind(),
                normed.bind(),
                mixed.bind(),
                copy.bind(),
                product,
                mix,
            ],
            [read.hidden() / 16, read.rows().div_ceil(16), 1],
            [
                fixed_threads(pipeline, NAXD_SPLIT_SMALL_AFFINE * SIMD_WIDTH)?,
                1,
                1,
            ],
        ))
    }

    /// **The decode tile of an affine step** (MLX 2-8 bit): the K groups of the prompt product's order for the same
    /// split (`product_split`: eight for a matrix of at most [`NAXD_SMALL_BYTES`], four above, and one, the tile of
    /// [`Self::gemv_nax_decode_affine_one`], for a matrix of [`AFFINE_ONE_ACCUMULATOR`]), a SIMD group a K
    /// group, each run of 32 k two 16 x 32 x 16 operations, so a row's bits are the prompt product's
    /// (`the_affine_decode_tile_writes_the_bits_of_the_prompt_product`). A launch of few tiles of the eight-way split runs
    /// them over 16 weight rows ([`Self::affine_short_tile`]), the same bits.
    /// A width that is not whole 128-wide steps has no tile and takes the prompt product.
    #[allow(clippy::too_many_arguments)]
    fn gemv_nax_decode_affine<'a>(
        &'a self,
        shape: GemvShape,
        setting: tenta_execution_artifact::AffineResident,
        tokens: u32,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if tokens == 0 {
            return Err(MetalError::InvalidShape {
                kernel: "gemv_nax_decode",
                reason: "no tokens".to_owned(),
            });
        }
        let split = self.product_split_of(shape);
        let mpp = self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel: "gemv_nax_decode",
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })?;
        if split == 1 {
            return self.gemv_nax_decode_affine_one(shape, setting, tokens, weights, input, output);
        }
        let (bits, group) = (setting.bits(), setting.group() as u32);
        let width = tenta_execution_artifact::AFFINE_BITS
            .iter()
            .position(|known| *known == bits)
            .ok_or_else(|| MetalError::InvalidShape {
                kernel: "gemv_nax_decode",
                reason: format!("an affine width of {bits} bits has no decode tile"),
            })?;
        let short = self.affine_short_tile(shape, tokens);
        let pipeline = match split {
            NAXD_SPLIT => mpp
                .nax_decode_affine
                .at("gemv_nax_decode", width, setting)?,
            NAXD_SPLIT_SMALL_AFFINE => match short {
                Some(short) => short,
                None => mpp
                    .nax_decode_affine_s8
                    .at("gemv_nax_decode", width, setting)?,
            },
            other => {
                return Err(MetalError::InvalidShape {
                    kernel: "gemv_nax_decode",
                    reason: format!("an affine matrix split {other} ways has no decode tile"),
                });
            }
        };
        if !shape.columns().is_multiple_of(128) {
            let product = GemmShape::new(shape.format(), tokens, shape.rows(), shape.columns())?
                .with_group_shift(shape.group_shift())?;
            return self.gemm_mpp_f16(product, weights, input, output);
        }
        at_least("weights", weights.byte_len(), shape.weight_bytes())?;
        at_least(
            "input",
            input.byte_len(),
            shape.input_bytes() / 2 * tokens as usize,
        )?;
        at_least(
            "output",
            output.byte_len(),
            shape.output_bytes() * tokens as usize,
        )?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                input.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    tokens,
                    shape.rows(),
                    shape.input_bytes() as u32 / 4,
                    shape.group_shift(),
                    bits,
                    group,
                    split as u32,
                    affine_header(setting),
                ])),
            ],
            [
                (shape.rows() as usize).div_ceil(if short.is_some() { 16 } else { 32 }),
                (tokens as usize).div_ceil(16),
                1,
            ],
            [fixed_threads(pipeline, split * SIMD_WIDTH)?, 1, 1],
        ))
    }

    /// **The one-accumulator decode tile of an affine step** (`nax_decode_affine_one_t`, a matrix whose
    /// [`product_split`] is one): 16 tokens by 32 weight rows a threadgroup of [`NAXO_SIMD_GROUPS`] SIMD groups, whose
    /// threads stage each 128-wide step and whose first SIMD group runs the one accumulator, so a row's bits are the
    /// one-accumulator prompt product's (`the_affine_decode_tile_writes_the_bits_of_the_prompt_product`).
    #[allow(clippy::too_many_arguments)]
    fn gemv_nax_decode_affine_one<'a>(
        &'a self,
        shape: GemvShape,
        setting: tenta_execution_artifact::AffineResident,
        tokens: u32,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (bits, group) = (setting.bits(), setting.group() as u32);
        let refused = || MetalError::InvalidShape {
            kernel: "gemv_nax_decode",
            reason: format!(
                "an affine setting of {bits} bits and group {group} has no one-accumulator tile"
            ),
        };
        let mpp = self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel: "gemv_nax_decode",
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })?;
        let width = AFFINE_ONE_BITS
            .iter()
            .position(|known| *known == bits)
            .ok_or_else(refused)?;
        let grouping = tenta_execution_artifact::AFFINE_GROUPS
            .iter()
            .position(|known| *known == group as usize)
            .ok_or_else(refused)?;
        let pipeline = mpp.nax_decode_affine_one.at(
            "gemv_nax_decode",
            width * tenta_execution_artifact::AFFINE_GROUPS.len() + grouping,
            setting,
        )?;
        if !shape.columns().is_multiple_of(128) {
            let product = GemmShape::new(shape.format(), tokens, shape.rows(), shape.columns())?
                .with_group_shift(shape.group_shift())?;
            return self.gemm_mpp_f16(product, weights, input, output);
        }
        at_least("weights", weights.byte_len(), shape.weight_bytes())?;
        at_least(
            "input",
            input.byte_len(),
            shape.input_bytes() / 2 * tokens as usize,
        )?;
        at_least(
            "output",
            output.byte_len(),
            shape.output_bytes() * tokens as usize,
        )?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                input.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    tokens,
                    shape.rows(),
                    shape.input_bytes() as u32 / 4,
                    shape.group_shift(),
                    bits,
                    group,
                    1,
                    affine_header(setting),
                ])),
            ],
            [
                (shape.rows() as usize).div_ceil(32),
                (tokens as usize).div_ceil(16),
                1,
            ],
            [
                fixed_threads(pipeline, NAXO_SIMD_GROUPS * SIMD_WIDTH)?,
                1,
                1,
            ],
        ))
    }

    /// Whether the open-time probes answered what they answer on the device the cut-invariance tests
    /// ran on (the M5 Max): a hand-mapped operand layout, 32-wide attention steps and an accumulation
    /// that is not ordered, the answers the prompt pass's kernels are compiled and chosen by.
    pub(crate) fn probed_as_the_cut_tests_ran(&self) -> bool {
        self.mpp
            .as_ref()
            .is_some_and(|mpp| mpp.hand_layout && mpp.wide_steps && !mpp.ordered)
    }

    /// Whether this device sums `format`'s products in the step order ([`STEP_ORDER_GROUPS`]): Q4_K and Q6_K on a
    /// device whose matrix unit adds a step's products one after another (the M4 class).
    pub(crate) fn step_order(&self, format: BlockFormat) -> bool {
        self.mpp.as_ref().is_some_and(|mpp| mpp.ordered)
            && matches!(format, BlockFormat::Q4K | BlockFormat::Q6K)
    }

    /// This set summing in the order by blocks whatever its device's unit (a diagnostic: the step order's timing tests
    /// price its products against the order by blocks on one device; no engine opens one).
    #[cfg(test)]
    pub(crate) fn in_the_order_by_blocks(mut self) -> Self {
        if let Some(mpp) = self.mpp.as_mut() {
            mpp.ordered = false;
        }
        self
    }

    /// This set running the step order's vector product for at most `rows` token rows (0: never) and the decode tile
    /// above (a diagnostic that prices and checks the two on one device; both give a row the same bits).
    #[cfg(test)]
    pub(crate) fn with_vector_rows_most(mut self, rows: u32) -> Self {
        if let Some(mpp) = self.mpp.as_mut() {
            mpp.vector_rows_most = Some(rows);
        }
        self
    }

    /// Every affine matrix of this set summed in `split` K groups (a diagnostic that prices one order against another;
    /// `None` gives the table back).
    #[cfg(test)]
    pub(crate) fn force_affine_split(&self, split: Option<usize>) {
        if let Some(mpp) = self.mpp.as_ref() {
            mpp.affine_split
                .store(split.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// This set running every decode tile at 16 tokens (a diagnostic that prices and checks the 8-token tile against
    /// it; both give a row the same bits).
    #[cfg(test)]
    pub(crate) fn without_narrow_tile(mut self) -> Self {
        if let Some(mpp) = self.mpp.as_mut() {
            mpp.nax_decode_q4k_steps_t8 = None;
            mpp.nax_decode_q6k_steps_t8 = None;
        }
        self
    }

    /// Whether this set holds the 8-token tiles the step order's decode words of 5-8 rows take.
    #[cfg(test)]
    pub(crate) fn narrow_tile(&self) -> bool {
        self.mpp.as_ref().is_some_and(|mpp| {
            mpp.nax_decode_q4k_steps_t8.is_some() && mpp.nax_decode_q6k_steps_t8.is_some()
        })
    }

    /// The K groups of a matrix's order on this device: the step order's groups, else [`product_split`].
    pub(crate) fn product_split_of(&self, shape: GemvShape) -> usize {
        #[cfg(test)]
        if let Some(mpp) = self.mpp.as_ref()
            && matches!(shape.format(), BlockFormat::Affine(_))
        {
            let forced = mpp.affine_split.load(std::sync::atomic::Ordering::Relaxed);
            if forced != 0 {
                return forced;
            }
        }
        if self.step_order(shape.format()) {
            STEP_ORDER_GROUPS
        } else {
            product_split(shape)
        }
    }

    /// **The SIMD groups of the decode tile of a matrix**: SIMD group `w` computes the K groups `w`,
    /// `w + simd_groups`, ... of the split (`nax_decode_*`), so the count, a divisor of the split, moves no bit
    /// (`the_decode_tile_spread_moves_no_bit`). A property of the matrix alone, never of the row count, except a Q8
    /// step matrix split sixteen ways, whose count follows the threadgroups a word of `tokens` rows gives it
    /// ([`Q8_STEP_SPREAD_THREADGROUPS`]; the same test holds both sides of the bound). A Q4_K or
    /// Q6_K matrix split eight ways with 64 to 288 tiles of 32 rows and a K of at least 2,048 runs four SIMD groups
    /// of two K groups each, which halves the fixed cost of a dependent dispatch: on the M5 Max, one-row dependent
    /// dispatches in DRAM mode (`decode_tile_spread_speed`), Q4_K 9216x2560 34.7 us against 38.3 at eight,
    /// 4096x2560 17.4 against 21.0, 8192x2560 31.5 against 35.3, 2560x9216 38.1 against 40.9, Q6_K 2560x9216 51.4
    /// against 57.7, Bielik's 4096x4096 24.0 against 25.6. Fewer row tiles (1,024 rows: 8.7 us against 11.3 at
    /// four) need eight groups' loads in flight, more (11264x4096: 58.8 against 61.1) keep the cores full with
    /// eight, a K of 1,024 (four blocks: half the groups are empty) gains nothing (3584x1024: 8.0 against 8.2).
    /// Q5_K gains at 96 to 192 tiles (4096x2560 24.5 against 30.0, 6144x1024 13.4 against 16.0) and not beside
    /// them (2560x4096 27.2 against 26.5, 8192x2560 50.9 against 46.8). A device without the hand layout keeps a
    /// SIMD group a K group, and so does a `Q4_0` matrix there (its rule below is measured on the M5 Max only). Evidence: `evidence/TF-P02-104/small-product-bandwidth-20261105.md`.
    pub(crate) fn decode_simd_groups(&self, shape: GemvShape, tokens: u32) -> usize {
        if self.step_order(shape.format()) {
            return STEP_ORDER_GROUPS;
        }
        let split = product_split(shape);
        let tiles = shape.rows().div_ceil(32);
        let spreads = self.mpp.as_ref().is_some_and(|mpp| mpp.hand_layout)
            && split == NAXD_SPLIT_SMALL_FP4
            && match shape.format() {
                BlockFormat::Q4K | BlockFormat::Q6K => {
                    (64..=288).contains(&tiles) && shape.columns() >= 2_048
                }
                BlockFormat::Q5K => (96..=192).contains(&tiles),
                _ => false,
            }
            // a Q4_0 matrix of at least 4 MB split sixteen ways runs eight SIMD groups of two K groups each: on the
            // M5 Max, Gemma 4 E2B's chains (`decode_chain_spread_at_the_gemma4_e2b_shapes`) 6144x1536 15.1 us against
            // 16.1 at sixteen, 1536x6144 17.3 against 19.3, 1536x12288 31.6 against 33.7, 12288x1536 27.7 against 28.0;
            // its smaller matrices are level (2048x1536 6.3 and 6.3, 1536x2048 7.0 and 6.9)
            || (self.mpp.as_ref().is_some_and(|mpp| mpp.hand_layout)
                && shape.format() == BlockFormat::Q40
                && split == NAXD_SPLIT_SMALL
                && shape.weight_bytes() >= Q40_SPREAD_BYTES)
            // a Q8 step matrix split sixteen ways runs eight SIMD groups of two K groups each where a word gives it
            // at least `Q8_STEP_SPREAD_THREADGROUPS` threadgroups (row tiles by 16-row token tiles)
            || (self.mpp.as_ref().is_some_and(|mpp| mpp.hand_layout)
                && shape.format() == BlockFormat::Q8Step
                && split == NAXD_SPLIT_SMALL
                && tiles as usize * tokens.div_ceil(16) as usize >= Q8_STEP_SPREAD_THREADGROUPS);
        if spreads { split / 2 } else { split }
    }

    /// **Whether the decode tile of `format` reads float activations** ([`Self::gemv_nax_decode_f32`]): `Q4_0`, whose
    /// products are Gemma 4's, and whose conversions were a fifth of its one-row step's dispatches.
    pub fn nax_decode_reads_f32(&self, format: BlockFormat) -> bool {
        self.mpp.is_some() && format == BlockFormat::Q40
    }

    /// **Whether a lone decode row of `format` over `columns` has its own one-row order** ([`Self::gemv_lone_row`]):
    /// `Q4_0` where the decode tile serves it, and an affine step (MLX 2-8 bit) of whole 128-wide steps.
    pub fn lone_row_serves(&self, format: BlockFormat, columns: u32) -> bool {
        match format {
            BlockFormat::Q40 => self.nax_decode_serves(format, columns),
            BlockFormat::Affine(_) => self.mpp.is_some() && columns.is_multiple_of(128),
            _ => false,
        }
    }

    /// **A lone decode row's product** (the owner's exception of 2026-12-05, ADR-0050 amendment of 2026-12-05, and its
    /// affine twin of 2026-12-07): `output = input · weightsᵀ` for one token row of float activations, in that row's own
    /// `f32` order. A `Q4_0` plane runs `vec_decode_q40_lone_row`, two SIMD groups of [`LONE_ROW_WEIGHT_ROWS`] weight
    /// rows a threadgroup, its bits [`crate::test_support::lone_row_product_oracle`]'s; an affine plane (its rows in
    /// groups of 32, `group_shift` 5) runs `vec_decode_affine_lone_row_b<bits>`, a threadgroup 32, 16 or 8 rows of a
    /// group and one, two or four lanes a row, its [`LONE_AFFINE_SPLIT`] SIMD groups' lanes taking the steps in turn
    /// over the partial sums [`lone_affine_partials`] names for the shape, its bits
    /// [`crate::test_support::lone_row_affine_oracle`]'s. Neither is the tile's, so the engines run it only for a pass of
    /// one decode row under the plan's `lone-decode-row` entry. Only where [`Self::lone_row_serves`] says so.
    pub fn gemv_lone_row<'a>(
        &'a self,
        shape: GemvShape,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let partials = lone_affine_partials(shape.rows(), shape.columns());
        self.gemv_lone_row_over(partials, shape, weights, input, output)
    }

    /// [`Self::gemv_lone_row`] with an affine plane's sums cut into `partials` (8, 16 or 32, see
    /// [`lone_affine_partials`]); a `Q4_0` plane takes no cut.
    pub(crate) fn gemv_lone_row_over<'a>(
        &'a self,
        partials: u32,
        shape: GemvShape,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if ![8, 16, 32].contains(&partials) {
            return Err(MetalError::InvalidShape {
                kernel: "gemv_lone_row",
                reason: format!("{partials} partial sums (8, 16 or 32)"),
            });
        }
        let refused = || MetalError::InvalidShape {
            kernel: "gemv_lone_row",
            reason: format!(
                "{:?} over {} columns at group shift {} has no lone-row product",
                shape.format(),
                shape.columns(),
                shape.group_shift()
            ),
        };
        let (Some(mpp), true) = (
            self.mpp.as_ref(),
            self.lone_row_serves(shape.format(), shape.columns()),
        ) else {
            return Err(refused());
        };
        if let BlockFormat::Affine(setting) = shape.format() {
            let width = tenta_execution_artifact::AFFINE_BITS
                .iter()
                .position(|bits| *bits == setting.bits())
                .ok_or_else(refused)?;
            let group = tenta_execution_artifact::AFFINE_GROUPS
                .iter()
                .position(|group| *group == setting.group())
                .ok_or_else(refused)?;
            let index = width * tenta_execution_artifact::AFFINE_GROUPS.len() + group;
            if shape.group_shift() != 5 {
                return Err(refused());
            }
            at_least("weights", weights.byte_len(), shape.weight_bytes())?;
            at_least("input", input.byte_len(), shape.columns() as usize * 4)?;
            at_least("output", output.byte_len(), shape.rows() as usize * 4)?;
            let pipeline =
                mpp.vec_decode_affine_lone_row
                    .at("vec_decode_affine_lone_row", index, setting)?;
            return Ok(MetalDispatch::checked(
                pipeline,
                vec![
                    weights.bind(),
                    input.bind(),
                    output.bind(),
                    MetalBinding::Inline(words(&[
                        1,
                        shape.rows(),
                        shape.columns(),
                        shape.group_shift(),
                        setting.bits(),
                        setting.group() as u32,
                        partials,
                        affine_header(setting),
                    ])),
                ],
                [
                    (shape.rows() as usize).div_ceil((32 * LONE_AFFINE_SPLIT / partials) as usize),
                    1,
                    1,
                ],
                [
                    fixed_threads(pipeline, LONE_AFFINE_SPLIT as usize * SIMD_WIDTH)?,
                    1,
                    1,
                ],
            ));
        }
        let pipeline = &mpp.vec_decode_q40_lone_row;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                input.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    1,
                    shape.rows(),
                    shape.columns(),
                    shape.group_shift(),
                    0,
                    0,
                    0,
                ])),
            ],
            [
                (shape.rows() as usize).div_ceil(2 * LONE_ROW_WEIGHT_ROWS as usize),
                1,
                1,
            ],
            [fixed_threads(pipeline, 64)?, 1, 1],
        ))
    }

    /// **The decode tile over float activations** (`nax_decode_q40_f32`): [`Self::gemv_nax_decode`] where the tile
    /// rounds each activation to half as it loads it, the rounding `convert_f16` makes, so no conversion runs before
    /// it and every row is the bits of the product over the half copy
    /// (`the_decode_tile_over_float_activations_answers_the_half_copys_bits`). Only where
    /// [`Self::nax_decode_reads_f32`] says so.
    pub fn gemv_nax_decode_f32<'a>(
        &'a self,
        shape: GemvShape,
        tokens: u32,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if !self.nax_decode_reads_f32(shape.format()) {
            return Err(MetalError::InvalidShape {
                kernel: "gemv_nax_decode_f32",
                reason: format!(
                    "{:?} has no decode tile over float activations",
                    shape.format()
                ),
            });
        }
        let simd_groups = self.decode_simd_groups(shape, tokens);
        self.gemv_nax_decode_tile(shape, tokens, simd_groups, true, weights, input, output)
    }

    /// [`Self::gemv_nax_decode`] with the decode tile's SIMD groups named (tests price and check the spread).
    pub(crate) fn gemv_nax_decode_spread<'a>(
        &'a self,
        shape: GemvShape,
        tokens: u32,
        simd_groups: usize,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        self.gemv_nax_decode_tile(shape, tokens, simd_groups, false, weights, input, output)
    }

    /// The decode tile over half activations, or (`floats`, a format of [`Self::nax_decode_reads_f32`]) over float
    /// ones: one choice of pipeline, split, words and grid for both, so the two tiles of a matrix differ only by the
    /// activations' load.
    #[allow(clippy::too_many_arguments)]
    fn gemv_nax_decode_tile<'a>(
        &'a self,
        shape: GemvShape,
        tokens: u32,
        simd_groups: usize,
        floats: bool,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        // a float activation is four bytes where a half is two
        if floats && !self.nax_decode_reads_f32(shape.format()) {
            return Err(MetalError::InvalidShape {
                kernel: "gemv_nax_decode",
                reason: format!(
                    "{:?} has no decode tile over float activations",
                    shape.format()
                ),
            });
        }
        let input_bytes = if floats {
            shape.input_bytes()
        } else {
            shape.input_bytes() / 2
        };
        let mpp = self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel: "gemv_nax_decode",
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })?;
        let small = shape.weight_bytes() <= NAXD_SMALL_BYTES;
        let steps = self.step_order(shape.format());
        let split = self.product_split_of(shape);
        let (vector_pipelines, vector_rows_table): (&[MetalPipeline], &[u32]) = match shape.format()
        {
            BlockFormat::Q4K if steps => (&mpp.vec_decode_q4k_steps, &VECTOR_STEP_ROWS_Q4K),
            BlockFormat::Q6K if steps => (&mpp.vec_decode_q6k_steps, &VECTOR_STEP_ROWS_Q6K),
            _ => (&[], &[]),
        };
        // A word of at most the table's most rows runs the vector product (a diagnostic set may name another bound),
        // a threadgroup holding the fewest of the table's rows that hold the word, else its most.
        let vector_most = mpp
            .vector_rows_most
            .unwrap_or_else(|| vector_rows_table.last().copied().unwrap_or(0));
        let vector = (!vector_rows_table.is_empty() && tokens <= vector_most).then(|| {
            vector_rows_table
                .iter()
                .position(|&rows| rows >= tokens)
                .unwrap_or(vector_rows_table.len() - 1)
        });
        // Past the vector product, a word of at most 8 rows runs the step order's 8-token tile where the device has one.
        let narrow = match shape.format() {
            BlockFormat::Q4K if steps && tokens <= 8 => mpp.nax_decode_q4k_steps_t8.as_ref(),
            BlockFormat::Q6K if steps && tokens <= 8 => mpp.nax_decode_q6k_steps_t8.as_ref(),
            _ => None,
        };
        let token_tile = if narrow.is_some() { 8 } else { 16 };
        let pipeline = if let Some(at) = vector {
            &vector_pipelines[at]
        } else if let Some(narrow) = narrow {
            narrow
        } else {
            match (shape.format(), small) {
                (BlockFormat::Q4K, _) if steps => &mpp.nax_decode_q4k_steps,
                (BlockFormat::Q6K, _) if steps => &mpp.nax_decode_q6k_steps,
                (BlockFormat::Q4K, false) => &mpp.nax_decode_q4k,
                (BlockFormat::Q4K, true) => &mpp.nax_decode_q4k_s8,
                (BlockFormat::Q5K, false) => &mpp.nax_decode_q5k,
                (BlockFormat::Q5K, true) => &mpp.nax_decode_q5k_s8,
                (BlockFormat::Q6K, false) => &mpp.nax_decode_q6k,
                (BlockFormat::Q6K, true) => &mpp.nax_decode_q6k_s8,
                (BlockFormat::Q8Step, false) => &mpp.nax_decode_q8step,
                (BlockFormat::Q8Step, true) => &mpp.nax_decode_q8step_s16,
                (BlockFormat::Q40, false) if floats => &mpp.nax_decode_q40_f32,
                (BlockFormat::Q40, true) if floats => &mpp.nax_decode_q40_s16_f32,
                (BlockFormat::Q40, false) => &mpp.nax_decode_q40,
                (BlockFormat::Q40, true) => &mpp.nax_decode_q40_s16,
                (BlockFormat::F16, false) => &mpp.nax_decode_f16,
                (BlockFormat::F16, true) => &mpp.nax_decode_f16_s16,
                (BlockFormat::Bf16, false) => &mpp.nax_decode_bf16,
                (BlockFormat::Bf16, true) => &mpp.nax_decode_bf16_s16,
                (BlockFormat::Mxfp4, false) => &mpp.nax_decode_mxfp4,
                (BlockFormat::Mxfp4, true) => &mpp.nax_decode_mxfp4_s8,
                (BlockFormat::Nvfp4, false) => &mpp.nax_decode_nvfp4,
                (BlockFormat::Nvfp4, true) => &mpp.nax_decode_nvfp4_s8,
                (other, _) => {
                    return Err(MetalError::InvalidShape {
                        kernel: "gemv_nax_decode",
                        reason: format!("{other:?} has no matrix-unit decode kernel"),
                    });
                }
            }
        };
        if tokens == 0 {
            return Err(MetalError::InvalidShape {
                kernel: "gemv_nax_decode",
                reason: "no tokens".to_owned(),
            });
        }
        if simd_groups == 0 || !split.is_multiple_of(simd_groups) {
            return Err(MetalError::InvalidShape {
                kernel: "gemv_nax_decode",
                reason: format!("{simd_groups} SIMD groups for {split} K groups"),
            });
        }
        // The vector product has its own lanes (a row's groups on adjacent lanes, eight weight rows a SIMD group, two
        // SIMD groups, `VECTOR_STEP_ROWS_*` token rows a threadgroup); the tile spreads its K groups over `simd_groups`.
        if let Some(at) = vector {
            at_least("weights", weights.byte_len(), shape.weight_bytes())?;
            at_least("input", input.byte_len(), input_bytes * tokens as usize)?;
            at_least(
                "output",
                output.byte_len(),
                shape.output_bytes() * tokens as usize,
            )?;
            return Ok(MetalDispatch::checked(
                pipeline,
                vec![
                    weights.bind(),
                    input.bind(),
                    output.bind(),
                    MetalBinding::Inline(words(&[
                        tokens,
                        shape.rows(),
                        shape.input_bytes() as u32 / 4,
                        shape.group_shift(),
                        0,
                        0,
                        split as u32,
                    ])),
                ],
                [
                    (shape.rows() as usize)
                        .div_ceil(SIMD_WIDTH / STEP_ORDER_GROUPS * VECTOR_STEP_SIMD_GROUPS),
                    tokens.div_ceil(vector_rows_table[at]) as usize,
                    1,
                ],
                [
                    fixed_threads(pipeline, VECTOR_STEP_SIMD_GROUPS * SIMD_WIDTH)?,
                    1,
                    1,
                ],
            ));
        }
        at_least("weights", weights.byte_len(), shape.weight_bytes())?;
        at_least("input", input.byte_len(), input_bytes * tokens as usize)?;
        at_least(
            "output",
            output.byte_len(),
            shape.output_bytes() * tokens as usize,
        )?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                input.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    tokens,
                    shape.rows(),
                    shape.input_bytes() as u32 / 4,
                    shape.group_shift(),
                    if simd_groups == split {
                        0
                    } else {
                        simd_groups as u32
                    },
                    0,
                    split as u32,
                ])),
            ],
            [
                (shape.rows() as usize).div_ceil(32),
                (tokens as usize).div_ceil(token_tile),
                1,
            ],
            [fixed_threads(pipeline, simd_groups * SIMD_WIDTH)?, 1, 1],
        ))
    }

    /// **The matrix-vector Q4_K product** (`vec_mv_q4k_t`) over `tokens` rows: the kernel for 1, 2, 4, 8 or 16 rows a
    /// threadgroup that holds them (`pass_rows` names one of those; a row's value does not depend on which), a SIMD
    /// group a weight row, two SIMD groups a threadgroup. A row's value is a function of the row and its activations
    /// alone. NOT the matrix unit's order.
    pub fn gemv_vec_mv<'a>(
        &'a self,
        tokens: u32,
        pass_rows: usize,
        shape: GemvShape,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let mpp = self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel: "gemv_vec_mv",
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })?;
        let variant = match pass_rows {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            16 => 4,
            other => {
                return Err(MetalError::InvalidShape {
                    kernel: "gemv_vec_mv",
                    reason: format!("{other} rows a threadgroup"),
                });
            }
        };
        let pipeline = &mpp.vec_mv_q4k[variant];
        if tokens == 0 || shape.format() != BlockFormat::Q4K || !shape.columns().is_multiple_of(256)
        {
            return Err(MetalError::InvalidShape {
                kernel: "gemv_vec_mv",
                reason: "Q4_K with a multiple of 256 columns and at least one row".to_owned(),
            });
        }
        at_least("weights", weights.byte_len(), shape.weight_bytes())?;
        at_least(
            "input",
            input.byte_len(),
            shape.input_bytes() / 2 * tokens as usize,
        )?;
        at_least(
            "output",
            output.byte_len(),
            shape.output_bytes() * tokens as usize,
        )?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                input.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    tokens,
                    shape.rows(),
                    shape.input_bytes() as u32 / 4,
                    shape.group_shift(),
                    0,
                    0,
                    4,
                ])),
            ],
            [
                (shape.rows() as usize).div_ceil(2),
                (tokens as usize).div_ceil(pass_rows),
                1,
            ],
            [fixed_threads(pipeline, 2 * SIMD_WIDTH)?, 1, 1],
        ))
    }

    /// `output = gate / (1 + exp(-gate)) * up`, element by element.
    pub fn gated_silu_f32<'a>(
        &'a self,
        shape: ElementwiseShape,
        gate: impl KernelInput<'a>,
        up: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        self.elementwise(
            &self.gated_silu_f32,
            shape,
            ("gate", gate),
            ("up", up),
            output,
        )
    }

    /// `output = left + right`, element by element.
    pub fn residual_add_f32<'a>(
        &'a self,
        shape: ElementwiseShape,
        left: impl KernelInput<'a>,
        right: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        self.elementwise(
            &self.residual_add_f32,
            shape,
            ("left", left),
            ("right", right),
            output,
        )
    }

    fn elementwise<'a>(
        &'a self,
        pipeline: &'a MetalPipeline,
        shape: ElementwiseShape,
        (left_name, left): (&'static str, impl KernelInput<'a>),
        (right_name, right): (&'static str, impl KernelInput<'a>),
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least(left_name, left.byte_len(), shape.bytes())?;
        at_least(right_name, right.byte_len(), shape.bytes())?;
        at_least("output", output.byte_len(), shape.bytes())?;
        let threads = ELEMENTWISE_THREADS.min(pipeline.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                left.bind(),
                right.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[shape.count()])),
            ],
            [(shape.count() as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **Gemma 4's rotary**: `values` turned in place by the host's angle table ([`RotaryShape::table_of`]), the
    /// pairs split (`p` with `p + pairs`), each product rounded before the sum as the CPU oracle's `rotate_halves`
    /// rounds it (no fused multiply-add). A subnormal may be flushed (the device's class, exact-or-flush). The pass
    /// turns its heads in [`Self::gemma4_head_norm_rotary_f32`] and [`Self::gemma4_head_norm_pool`]; this kernel is the
    /// bit oracle their tests hold them to, test-only.
    #[cfg(test)]
    pub fn gemma4_rotary_f32<'a>(
        &'a self,
        shape: RotaryShape,
        values: impl KernelOutput<'a>,
        table: impl KernelInput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.pairing() != RotaryPairing::Split {
            return Err(MetalError::InvalidShape {
                kernel: "gemma4_rotary_f32",
                reason: "Gemma 4's rotary pairs a head's halves".to_owned(),
            });
        }
        at_least("values", values.byte_len(), shape.values_bytes())?;
        at_least("table", table.byte_len(), shape.table_bytes())?;
        let threads_total = shape.rows() as usize * shape.heads() as usize * shape.pairs() as usize;
        let threads = ELEMENTWISE_THREADS.min(self.gemma4_rotary_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.gemma4_rotary_f32,
            vec![
                values.bind(),
                table.bind(),
                MetalBinding::Inline(words(&[
                    shape.rows(),
                    shape.heads(),
                    shape.head_width(),
                    shape.pairs(),
                    0,
                ])),
            ],
            [threads_total.div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// Rotates `values` in place by `table`, built by [`RotaryShape::table`].
    pub fn rotary_f32<'a>(
        &'a self,
        shape: RotaryShape,
        values: impl KernelOutput<'a>,
        table: impl KernelInput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("values", values.byte_len(), shape.values_bytes())?;
        at_least("table", table.byte_len(), shape.table_bytes())?;
        let threads_total = shape.rows() as usize * shape.heads() as usize * shape.pairs() as usize;
        let threads = ELEMENTWISE_THREADS.min(self.rotary_f32.max_threads_per_threadgroup());
        let adjacent = u32::from(shape.pairing() == RotaryPairing::Adjacent);
        Ok(MetalDispatch::checked(
            &self.rotary_f32,
            vec![
                values.bind(),
                table.bind(),
                MetalBinding::Inline(words(&[
                    shape.rows(),
                    shape.heads(),
                    shape.head_width(),
                    shape.pairs(),
                    adjacent,
                ])),
            ],
            [threads_total.div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **A chained step's token from the pick the round before it wrote** (`chain_tokens_u32`, ABI 44 group 41's
    /// `PREVIOUS_PICK`): row `r` of `tokens` (`rows` rows) becomes the token of record `sources[r]` of
    /// `previous` (records of `record`'s words), where the source is not [`CHAIN_SOURCE_GIVEN`]; a pick that is no
    /// token or past `vocabulary` reads token 0. Every source is checked against the records `previous` holds before
    /// the dispatch is made.
    pub fn chain_tokens_u32<'a>(
        &'a self,
        vocabulary: u32,
        record: crate::shape::PickRecord,
        rows: usize,
        sources: impl KernelInput<'a>,
        tokens: impl KernelOutput<'a>,
        previous: impl KernelInput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let refused = |reason: String| MetalError::InvalidShape {
            kernel: "chain_tokens_u32",
            reason,
        };
        if rows == 0 {
            return Err(refused("no rows".to_owned()));
        }
        at_least("tokens", tokens.byte_len(), rows * 4)?;
        at_least("sources", sources.byte_len(), rows * 4)?;
        let named: Vec<u32> = sources.host_bytes()[..rows * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        let record_bytes = record.words() as usize * 4;
        let held = previous.byte_len() / record_bytes;
        if let Some(source) = named
            .iter()
            .find(|source| **source != CHAIN_SOURCE_GIVEN && **source as usize >= held)
        {
            return Err(refused(format!(
                "source record {source} is outside the {held} records the previous round holds"
            )));
        }
        let threads = ELEMENTWISE_THREADS.min(self.chain_tokens_u32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.chain_tokens_u32,
            vec![
                tokens.bind(),
                sources.bind(),
                previous.bind(),
                MetalBinding::Inline(words(&[
                    u32::try_from(rows).map_err(|_| refused(format!("{rows} rows")))?,
                    vocabulary,
                    record.words(),
                ])),
            ],
            [rows.div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// Dequantises the table rows named by `tokens` into consecutive `f32` rows of `output`.
    /// Every token is checked against the vocabulary before the dispatch is made.
    pub fn gather_rows_f32<'a>(
        &'a self,
        shape: GatherShape,
        table: impl KernelInput<'a>,
        tokens: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("table", table.byte_len(), shape.table_bytes())?;
        at_least("tokens", tokens.byte_len(), shape.token_bytes())?;
        at_least("output", output.byte_len(), shape.output_bytes())?;
        let named = tokens.host_bytes()[..shape.token_bytes()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word));
        if let Some(token) = named.into_iter().find(|token| *token >= shape.vocabulary()) {
            return Err(MetalError::InvalidShape {
                kernel: "rows_f32",
                reason: format!(
                    "token {token} is outside a {}-row vocabulary",
                    shape.vocabulary()
                ),
            });
        }
        let pipeline = match shape.format() {
            BlockFormat::Q4K => &self.q4_k_rows_f32,
            BlockFormat::Q5K => &self.q5_k_rows_f32,
            BlockFormat::Q6K => &self.q6_k_rows_f32,
            BlockFormat::Q8Step => &self.q8_step_rows_f32,
            BlockFormat::Affine(_) => &self.affine_rows_f32,
            BlockFormat::Bf16 => &self.bf16_rows_f32,
            BlockFormat::Mxfp4 => &self.mxfp4_rows_f32,
            BlockFormat::Nvfp4 => &self.nvfp4_rows_f32,
            BlockFormat::Q80 | BlockFormat::Q40 | BlockFormat::F16 => {
                unreachable!("GatherShape refuses Q8_0, Q4_0 and F16 tables")
            }
        };
        let mut parameters = vec![
            shape.tokens(),
            shape.blocks_per_row(),
            shape.vocabulary(),
            shape.group_shift(),
        ];
        if matches!(shape.format(), BlockFormat::Affine(_)) {
            parameters.extend(affine_setting(shape.format()));
        }
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                table.bind(),
                tokens.bind(),
                output.bind(),
                MetalBinding::Inline(words(&parameters)),
            ],
            [shape.tokens() as usize, 1, 1],
            [fixed_threads(pipeline, GATHER_THREADS)?, 1, 1],
        ))
    }

    /// Causal scaled dot-product attention of the shape's query rows over a cache, every query
    /// head reading the key head it groups with.
    pub fn attention_f32<'a>(
        &'a self,
        shape: AttentionShape,
        query: impl KernelInput<'a>,
        keys: impl KernelInput<'a>,
        values: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("query", query.byte_len(), shape.query_bytes())?;
        at_least("keys", keys.byte_len(), shape.cache_bytes())?;
        at_least("values", values.byte_len(), shape.cache_bytes())?;
        at_least("output", output.byte_len(), shape.query_bytes())?;
        // One query row splits its positions across the SIMD groups of a threadgroup; several
        // rows share each staged block of keys and values, one SIMD group per row.
        let (pipeline, grid, threads) = if shape.tokens() == 1 {
            let simd_groups = ATTENTION_MAX_SIMD_GROUPS
                .min(self.attention_f32.max_threads_per_threadgroup() / SIMD_WIDTH);
            if simd_groups == 0 {
                return Err(MetalError::InvalidThreadgroup {
                    requested: SIMD_WIDTH,
                    maximum: self.attention_f32.max_threads_per_threadgroup(),
                });
            }
            (
                &self.attention_f32,
                [shape.query_heads() as usize, 1, 1],
                simd_groups * SIMD_WIDTH,
            )
        } else {
            let threads = fixed_threads(&self.attention_prefill_f32, PREFILL_ROWS * SIMD_WIDTH)?;
            (
                &self.attention_prefill_f32,
                [
                    shape.query_heads() as usize,
                    (shape.tokens() as usize).div_ceil(PREFILL_ROWS),
                    1,
                ],
                threads,
            )
        };
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                query.bind(),
                keys.bind(),
                values.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    shape.query_heads(),
                    shape.kv_heads(),
                    shape.width(),
                    shape.history(),
                    shape.scale().to_bits(),
                    shape.tokens(),
                ])),
            ],
            grid,
            [threads, 1, 1],
        ))
    }

    /// The chunked attention pipelines for `paging`'s cache format and `width`.
    fn chunk_pipelines(
        &self,
        paging: KvPaging,
        width: u32,
        kernel: &'static str,
    ) -> Result<(&ChunkPipelines, &MppKernels), MetalError> {
        let mpp = self.mpp_or_refuse(kernel)?;
        let suffix = match paging.format() {
            KvCacheFormat::Half => "f16",
            KvCacheFormat::Fp8 { .. } => "fp8",
        };
        mpp.chunk
            .iter()
            .find(|entry| entry.suffix == suffix && entry.width == width)
            .map(|entry| (entry, mpp))
            .ok_or_else(|| MetalError::InvalidShape {
                kernel,
                reason: format!("no chunked attention for a {suffix} cache of head width {width}"),
            })
    }

    /// Bytes of the partials [`Self::attention_chunk_partials`] writes and
    /// [`Self::attention_chunk_combine`] reads: a `[maximum, denominator, width values]` record per
    /// (row, query head, chunk of the longest row).
    pub fn attention_chunk_bytes(shape: AttentionShape) -> usize {
        shape.tokens() as usize
            * shape.query_heads() as usize
            * Self::attention_chunks(shape)
            * (shape.width() as usize + 2)
            * 4
    }

    /// Chunks of the longest row of `shape`.
    pub fn attention_chunks(shape: AttentionShape) -> usize {
        (shape.history() as usize + shape.tokens() as usize).div_ceil(ATTENTION_CHUNK_POSITIONS)
    }

    /// Whether the attention's scores run 32 dimensions an op on this device (`MATRIX_WIDE_STEPS`); the
    /// attention pin tests read it.
    #[cfg(test)]
    pub(crate) fn attention_wide_steps(&self) -> bool {
        self.mpp.as_ref().is_some_and(|mpp| mpp.wide_steps)
    }

    /// Whether this device's matrix unit is of the M5 class as the open-time probes measured it: its tensors have the hand
    /// layout and its accumulation is not an ordered adder (the class whose pins the attention's fingerprints are).
    #[cfg(test)]
    pub(crate) fn matrix_unit_is_m5_class(&self) -> bool {
        self.mpp
            .as_ref()
            .is_some_and(|mpp| mpp.hand_layout && !mpp.ordered)
    }

    /// Whether the chunk partials serve this shape: at most eight query heads to a KV head. A decode or verify attention
    /// of a shape past eight query heads a KV head is not split: it falls to the one-dispatch prompt kernel.
    pub fn attention_chunk_serves(shape: AttentionShape) -> bool {
        shape.query_heads().is_multiple_of(shape.kv_heads())
            && shape.query_heads() / shape.kv_heads() <= 8
    }

    fn chunk_words(shape: AttentionShape, paging: KvPaging) -> Vec<u8> {
        Self::chunk_words_in(shape, paging, (0, u32::MAX))
    }

    /// [`Self::chunk_words`] for the chunks of positions `[begin, end)` alone (a part of a span).
    fn chunk_words_in(
        shape: AttentionShape,
        paging: KvPaging,
        (begin, end): (u32, u32),
    ) -> Vec<u8> {
        words(&[
            shape.query_heads(),
            shape.kv_heads(),
            shape.width(),
            shape.history(),
            shape.scale().to_bits(),
            shape.tokens(),
            paging.block_positions(),
            Self::attention_chunks(shape) as u32,
            begin,
            end,
        ])
    }

    /// **First half of the decode attention**: every row of `shape` is a decode row, row `r`
    /// attending over `history + r + 1` positions. A step's one row: one SIMD group computes one
    /// chunk for the query heads of a KV head, a threadgroup the KV heads of one chunk. Two rows or
    /// more (a verify run): a threadgroup takes one chunk of up to eight rows over four KV heads, its
    /// SIMD groups fragments of sixteen (row, query head) pairs of a KV head, so the rows read each
    /// key and value tile once. The choice is by the pass's row count, and both kernels give a row
    /// the same bits (`attention_rows_have_one_answer_whichever_pass_carries_them`). Run
    /// [`Self::attention_chunk_combine`] after it.
    pub fn attention_chunk_partials<'a>(
        &'a self,
        shape: AttentionShape,
        paging: KvPaging,
        query: impl KernelInput<'a>,
        table: impl KernelInput<'a>,
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        partials: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        self.attention_chunk_partials_in_part(
            shape,
            paging,
            (query, table),
            (keys, values),
            partials,
            (0, u32::MAX),
        )
    }

    /// **The chunk partials of the chunks of positions `[begin, end)` alone** (ADR-0069 B3: a span past the stream
    /// window, attended part by part): a chunk outside writes no record, so parts of whole chunks run in order over one
    /// partials buffer leave it as [`Self::attention_chunk_partials`] leaves it, and the one combine after the last
    /// gives every row the resident bits.
    ///
    /// # Errors
    /// [`MetalError::InvalidShape`] for a part not of whole chunks, and what [`Self::attention_chunk_partials`] refuses.
    pub fn attention_chunk_partials_in_part<'a>(
        &'a self,
        shape: AttentionShape,
        paging: KvPaging,
        (query, table): (impl KernelInput<'a>, impl KernelInput<'a>),
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        partials: impl KernelOutput<'a>,
        (begin, end): (u32, u32),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        admit_chunk_part((begin, end), "attention_chunk_partials")?;
        if !Self::attention_chunk_serves(shape)
            || paging.row_elements() != shape.kv_heads() * shape.width()
        {
            return Err(MetalError::InvalidShape {
                kernel: "attention_chunk_partials",
                reason: format!(
                    "{} query heads over {} KV heads of width {} is not a chunked-attention shape",
                    shape.query_heads(),
                    shape.kv_heads(),
                    shape.width()
                ),
            });
        }
        self.admit_head_width(paging, shape, "attention_chunk_partials")?;
        let (entry, _) = self.chunk_pipelines(paging, shape.width(), "attention_chunk_partials")?;
        paging.admit_table(table.host_bytes(), shape.history() + shape.tokens())?;
        at_least("query", query.byte_len(), shape.query_bytes())?;
        at_least("keys", keys.byte_len(), paging.key_cache_bytes())?;
        at_least("values", values.byte_len(), paging.value_cache_bytes())?;
        at_least(
            "partials",
            partials.byte_len(),
            Self::attention_chunk_bytes(shape),
        )?;
        let (pipeline, across) = if shape.tokens() == 1 {
            (&entry.partials, Self::attention_chunks(shape))
        } else {
            (
                &entry.verify,
                Self::attention_chunks(shape)
                    * (shape.tokens() as usize).div_ceil(ATTENTION_CHUNK_ROWS),
            )
        };
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                query.bind(),
                keys.bind(),
                values.bind(),
                partials.bind(),
                table.bind(),
                MetalBinding::Inline(Self::chunk_words_in(shape, paging, (begin, end))),
            ],
            [
                across,
                (shape.kv_heads() as usize).div_ceil(ATTENTION_CHUNK_GROUP),
                1,
            ],
            [
                fixed_threads(pipeline, SIMD_WIDTH * ATTENTION_CHUNK_GROUP)?,
                1,
                1,
            ],
        ))
    }

    /// **Second half of the decode attention**: merges each (row, head)'s chunks in order, a
    /// threadgroup of one SIMD group for 32 columns of a (row, head).
    pub fn attention_chunk_combine<'a>(
        &'a self,
        shape: AttentionShape,
        paging: KvPaging,
        partials: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let mpp = self.mpp_or_refuse("attention_chunk_combine")?;
        at_least(
            "partials",
            partials.byte_len(),
            Self::attention_chunk_bytes(shape),
        )?;
        at_least("output", output.byte_len(), shape.query_bytes())?;
        Ok(MetalDispatch::checked(
            &mpp.chunk_combine,
            vec![
                partials.bind(),
                output.bind(),
                MetalBinding::Inline(Self::chunk_words(shape, paging)),
            ],
            [
                shape.query_heads() as usize * (shape.width() as usize).div_ceil(SIMD_WIDTH),
                shape.tokens() as usize,
                1,
            ],
            [SIMD_WIDTH, 1, 1],
        ))
    }

    /// **Attention over a paged cache** (the prompt; any number of rows): a SIMD group walks the
    /// chunks of sixteen query rows of one head in order. Keys and values are read as halves, or as
    /// E4M3 codes under their scales, from the blocks `table` names; the table is read here, on the
    /// host, and every entry the dispatch will read must name a block of `paging`; a cache of
    /// another row width is refused. Every row has the bits the chunk partials and their combine
    /// give it.
    pub fn attention_paged<'a>(
        &'a self,
        shape: AttentionShape,
        paging: KvPaging,
        query: impl KernelInput<'a>,
        table: impl KernelInput<'a>,
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        // the one part that is the whole span, first and last: the carry is neither read nor written
        self.attention_paged_in_part(
            shape,
            paging,
            (query, table),
            (keys, values),
            output,
            (PromptPart::whole(shape.tokens()), None),
        )
    }

    /// **The prompt's attention over one part of its span** (ADR-0069 B3: a span past the stream window, attended part
    /// by part through the window's table): the positions `part` holds, a part after the first resuming what the one
    /// before it stored in `carry` and a part before the last storing there in place of the output
    /// ([`PromptPart`]). Parts of whole chunks, in order, give every row the bits of [`Self::attention_paged`].
    pub fn attention_paged_in_part<'a>(
        &'a self,
        shape: AttentionShape,
        paging: KvPaging,
        (query, table): (impl KernelInput<'a>, impl KernelInput<'a>),
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        output: impl KernelOutput<'a>,
        (part, carry): (PromptPart, Option<crate::device::MetalViewMut<'a>>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        part.admit(shape)?;
        // a part of a span carries through its own buffer; the whole span binds a stand-in no lane reads or writes
        let carry = match carry {
            Some(carry) => {
                at_least(
                    "carry",
                    KernelOutput::byte_len(&carry),
                    PromptPart::carry_bytes(shape),
                )?;
                carry.bind()
            }
            None if part.is_whole() => MetalBinding::Inline(vec![0; 4]),
            None => {
                return Err(MetalError::InvalidShape {
                    kernel: "attention_prefill_paged",
                    reason: "a part of a span with no carry".to_owned(),
                });
            }
        };
        if paging.row_elements() != shape.kv_heads() * shape.width() {
            return Err(MetalError::InvalidShape {
                kernel: "attention_prefill_paged",
                reason: format!(
                    "a cache row of {} elements is not {} heads of {}",
                    paging.row_elements(),
                    shape.kv_heads(),
                    shape.width()
                ),
            });
        }
        self.admit_head_width(paging, shape, "attention_prefill_paged")?;
        let (entry, _) = self.chunk_pipelines(paging, shape.width(), "attention_prefill_paged")?;
        paging.admit_table(table.host_bytes(), shape.history() + shape.tokens())?;
        at_least("query", query.byte_len(), shape.query_bytes())?;
        at_least("keys", keys.byte_len(), paging.key_cache_bytes())?;
        at_least("values", values.byte_len(), paging.value_cache_bytes())?;
        at_least("output", output.byte_len(), shape.query_bytes())?;
        let (pipeline, grid, threads) = (
            &entry.prefill,
            [
                shape.query_heads() as usize,
                (shape.tokens() as usize).div_ceil(64),
                1,
            ],
            4 * SIMD_WIDTH,
        );
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                query.bind(),
                keys.bind(),
                values.bind(),
                output.bind(),
                table.bind(),
                MetalBinding::Inline(words(&[
                    shape.query_heads(),
                    shape.kv_heads(),
                    shape.width(),
                    shape.history(),
                    shape.scale().to_bits(),
                    shape.tokens(),
                    paging.block_positions(),
                ])),
                MetalBinding::Inline(words(&[
                    part.chunk_begin,
                    part.chunk_end,
                    part.flags,
                    part.token_groups,
                ])),
                carry,
            ],
            grid,
            [fixed_threads(pipeline, threads)?, 1, 1],
        ))
    }

    /// **A prompt chunk's grouped MLX affine gate and up products with their activation** (the Stream program's routed
    /// block, the delta rule): each sorted position's `width` activated values `(g · sigmoid(g)) · u`, in the road's
    /// operands, from its slot's row of `input` (`order`: on the bf16 road the block input's bf16 copy,
    /// `stream_mix_read_bf16`'s, the bits the tiles gave the `f32` rows as they read them; on the exact road the `f32`
    /// rows) and its expert's planes, the positions of an expert cut in runs of
    /// [`crate::stream_shape::PROMPT_EXPERT_TILE`] by `offsets` (`stream_route_order`'s). One accumulator a value over K
    /// in increasing order on either road ([`ExpertOperands`]): a slot's values are a function of its row and its expert
    /// alone.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for a stack that is not MLX affine, a gate stack another than the up stack, a width
    /// that is not whole 64-row blocks, or a device whose matrix units did not compile; [`MetalError::BufferTooSmall`]
    /// for a short buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expert_gate_up_prompt<'a>(
        &'a self,
        shape: crate::stream_shape::RoutedShape,
        (gate, up): (
            crate::stream_shape::ExpertStack,
            crate::stream_shape::ExpertStack,
        ),
        (gate_planes, up_planes): (impl KernelInput<'a>, impl KernelInput<'a>),
        input: impl KernelInput<'a>,
        (order, offsets): (impl KernelInput<'a>, impl KernelInput<'a>),
        activated: impl KernelOutput<'a>,
        operands: ExpertOperands,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let kernel = "nax_expert_gate_up_affine_prompt";
        let mpp = self.mpp_or_refuse(kernel)?;
        if !gate.pairs_with(up) {
            return Err(MetalError::InvalidShape {
                kernel,
                reason: format!(
                    "a gate stack of {:?} beside an up stack of {:?}: one product reads them together",
                    gate.format, up.format
                ),
            });
        }
        let (pipelines, tile) = match operands {
            ExpertOperands::Bf16 => (
                &mpp.nax_expert_gate_up_prompt,
                crate::stream_shape::ExpertTile::MATRIX,
            ),
            ExpertOperands::Exact => (
                &mpp.simd_expert_gate_up_prompt,
                crate::stream_shape::ExpertTile::EXACT,
            ),
        };
        let pipeline = expert_prompt_pipeline(pipelines, gate, kernel)?;
        // the bf16 road reads the block input's bf16 copy, the exact road the `f32` rows
        expert_gate_up_prompt_on(
            pipeline,
            shape,
            (gate, up),
            (gate_planes, up_planes),
            (input, operands.activated_bytes()),
            (order, offsets),
            activated,
            (operands, tile),
        )
    }

    /// (a test's definition) **[`Self::expert_gate_up_prompt`]'s bf16 tiles over the `f32` rows**, each value rounded
    /// to bf16 as a lane reads it: the road before the block input's bf16 copy, compiled for MLX affine 4/64 only
    /// (`NAXE_F32_INPUT_DEFINITION` of `kernels_mpp.metal`, never in an engine's library).
    #[cfg(test)]
    pub(crate) fn expert_gate_up_prompt_f32_definition(
        device: &MetalDevice,
        setting: tenta_execution_artifact::AffineResident,
    ) -> Result<MetalPipeline, MetalError> {
        let (source, _) = mpp_source(device, "#define NAXE_F32_INPUT_DEFINITION 1\n")?;
        let library = device.compile(&source)?;
        device.pipeline_with(
            &library,
            "nax_expert_gate_up_affine_prompt_f32_input_b4_g64",
            &[affine_header(setting)],
        )
    }

    /// **A prompt chunk's router logits on the bf16 activation road** (`nax_route_logits_bf16`, series item (d)): each
    /// row's `experts + 1` `f32` logits (the experts', then the shared expert's gate logit) from its bf16 block input,
    /// the experts' on the matrix units against the router rounded to bf16 (a release's bf16 router read as stored where
    /// [`crate::stream_shape::RoutedShape::router_bf16`], the same values), one accumulator over K in increasing order a logit; the shared gate's in `f32` over the row
    /// widened. A row's logits are its own in any pass.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for experts or a hidden size that is not whole 64-wide tiles, or a device whose
    /// matrix units did not compile; [`MetalError::BufferTooSmall`] for a short buffer.
    pub(crate) fn route_logits_prompt_bf16<'a>(
        &'a self,
        shape: crate::stream_shape::RoutedShape,
        input: impl KernelInput<'a>,
        router: impl KernelInput<'a>,
        shared_gate: impl KernelInput<'a>,
        logits: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let kernel = "nax_route_logits_bf16";
        let mpp = self.mpp_or_refuse(kernel)?;
        if !crate::stream_shape::router_tiles_serve(shape.experts(), shape.hidden()) {
            return Err(MetalError::InvalidShape {
                kernel,
                reason: format!(
                    "{} experts over {} columns: the tiles are 64 experts by 64 columns",
                    shape.experts(),
                    shape.hidden()
                ),
            });
        }
        at_least("input", input.byte_len(), shape.hidden_bytes() / 2)?;
        at_least("router", router.byte_len(), shape.router_bytes())?;
        at_least("shared_gate", shared_gate.byte_len(), shape.hidden() * 4)?;
        at_least("logits", logits.byte_len(), shape.logits_bytes())?;
        let rows = u32::try_from(shape.rows()).map_err(|_| MetalError::InvalidShape {
            kernel,
            reason: "rows past 32 bits".to_owned(),
        })?;
        let mut params = shape.route_words();
        params.extend_from_slice(&rows.to_le_bytes());
        let pipeline = if shape.router_bf16() {
            &mpp.nax_route_logits_bf16_bf16r
        } else {
            &mpp.nax_route_logits_bf16
        };
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                input.bind(),
                router.bind(),
                shared_gate.bind(),
                logits.bind(),
                MetalBinding::Inline(params),
            ],
            [
                shape.experts() / crate::stream_shape::ROUTER_NAX_TILE + 1,
                shape.rows().div_ceil(crate::stream_shape::ROUTER_NAX_TILE),
                1,
            ],
            [fixed_threads(pipeline, 4 * SIMD_WIDTH)?, 1, 1],
        ))
    }

    /// (a test's definition) **every matrix-unit expert tile height and layout at 4-bit group 64**
    /// (`NAXE_TILE_TUNING` of `kernels_mpp.metal`, never in an engine's library): `(height, across)` and its gate and
    /// up, down and bf16-output down pipelines, built for `setting`'s header.
    #[cfg(test)]
    pub(crate) fn expert_tile_tuning(
        device: &MetalDevice,
        setting: tenta_execution_artifact::AffineResident,
    ) -> Result<Vec<(crate::stream_shape::ExpertTile, [MetalPipeline; 3])>, MetalError> {
        let (source, _) = mpp_source(device, "#define NAXE_TILE_TUNING 1\n")?;
        let library = device.compile(&source)?;
        let header = [affine_header(setting)];
        let mut tiles = Vec::new();
        for across in [0_usize, 32] {
            for (height, fragments, column_groups) in [
                (64_usize, 1_usize, 1_usize),
                (96, 1, 1),
                (128, 1, 1),
                (64, 2, 2),
                (96, 2, 2),
                (128, 2, 2),
            ] {
                let tile = crate::stream_shape::ExpertTile::matrix(
                    height,
                    fragments,
                    column_groups,
                    across,
                );
                // the engine's own tile is its own pipelines
                let names = if tile == crate::stream_shape::ExpertTile::MATRIX {
                    [
                        "nax_expert_gate_up_affine_prompt_bf16_b4_g64".to_owned(),
                        "nax_expert_down_affine_prompt_bf16_b4_g64".to_owned(),
                        "nax_expert_down_affine_prompt_bf16_out_b4_g64".to_owned(),
                    ]
                } else {
                    ["gate_up", "down", "down_out"].map(|kind| {
                        format!(
                            "naxe_tune_{kind}_m{height}_r{fragments}_n{column_groups}_x{across}"
                        )
                    })
                };
                tiles.push((
                    tile,
                    [
                        device.pipeline_with(&library, &names[0], &header)?,
                        device.pipeline_with(&library, &names[1], &header)?,
                        device.pipeline_with(&library, &names[2], &header)?,
                    ],
                ));
            }
        }
        Ok(tiles)
    }

    /// **A prompt chunk's grouped MLX affine down product** ([`Self::expert_gate_up_prompt`]'s order): each sorted
    /// position's `hidden` outputs from its activated row and its expert's plane, `f32` words, or on the bf16 activation
    /// road (`bf16_out`, bf16 operands only) bf16 ones as oMLX's `gather_qmm` writes them (each sum rounded once; series
    /// item (d), 2026-12-13), half the bytes the combine reads.
    ///
    /// # Errors
    ///
    /// As [`Self::expert_gate_up_prompt`]'s, and [`MetalError::InvalidShape`] for bf16 outputs on the exact road.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expert_down_prompt<'a>(
        &'a self,
        shape: crate::stream_shape::RoutedShape,
        down: crate::stream_shape::ExpertStack,
        planes: impl KernelInput<'a>,
        activated: impl KernelInput<'a>,
        offsets: impl KernelInput<'a>,
        outputs: impl KernelOutput<'a>,
        (operands, bf16_out): (ExpertOperands, bool),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let kernel = "nax_expert_down_affine_prompt";
        let mpp = self.mpp_or_refuse(kernel)?;
        let (pipelines, tile) = match (operands, bf16_out) {
            (ExpertOperands::Bf16, false) => (
                &mpp.nax_expert_down_prompt,
                crate::stream_shape::ExpertTile::MATRIX,
            ),
            (ExpertOperands::Bf16, true) => (
                &mpp.nax_expert_down_prompt_bf16_out,
                crate::stream_shape::ExpertTile::MATRIX,
            ),
            (ExpertOperands::Exact, false) => (
                &mpp.simd_expert_down_prompt,
                crate::stream_shape::ExpertTile::EXACT,
            ),
            (ExpertOperands::Exact, true) => {
                return Err(MetalError::InvalidShape {
                    kernel,
                    reason: "bf16 outputs on the exact road".to_owned(),
                });
            }
        };
        let pipeline = expert_prompt_pipeline(pipelines, down, kernel)?;
        expert_down_prompt_on(
            pipeline,
            shape,
            down,
            (planes, activated, offsets),
            outputs,
            (operands, tile, bf16_out),
        )
    }

    /// **The prompt's attention of a QSA layer** (TF-P02-140; the oracle's `attend` before the output gate): `shape`'s
    /// rows are one seat's prompt rows from position `history`, row `t`'s mask the `mask_stride` words from word
    /// `t * mask_stride` of `mask` (`stream_qsa_select_u32`'s, a bit a block of four positions). Rows before
    /// [`SELECTED_LIST_FROM`] run as causal attention (the rule gives them every block; their masks are not read), steel's
    /// tiles of sixteen rows of one head, two SIMD groups splitting each head; a row at or past it lists the blocks its
    /// mask sets and walks exactly those, 32 keys a step, its key head's query heads one fragment, two SIMD groups
    /// splitting the head (oMLX's `qsa_nax`; `kernels_mpp.metal`). The rows are all on one side of
    /// [`SELECTED_LIST_FROM`] (a run across it is cut at [`causal_prompt_rows`]), so a row's kernel is its position's and
    /// its bits a function of its position, its mask and the cache alone, whatever rows share its launch. A half cache of
    /// heads of [`SELECTED_ATTENTION_WIDTH`], at most [`SELECTED_GROUP_MOST`] query heads a key head; a mask of at most
    /// the rule's blocks past [`SELECTED_LIST_FROM`] (the budget and the open block: a row whose mask sets more is
    /// written NaN, never walked short; `SELECTED_LIST_BLOCKS` of `kernels_mpp.metal`).
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for rows across [`SELECTED_LIST_FROM`], another cache or head width or a wider head
    /// group, pool blocks of a count of positions not a power of two, a mask row short of the last row's blocks, or a
    /// table short of the positions; [`MetalError::BufferTooSmall`] for a short buffer.
    pub(crate) fn attention_prompt_selected<'a>(
        &'a self,
        shape: AttentionShape,
        paging: KvPaging,
        (query, table, mask): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        output: impl KernelOutput<'a>,
        mask_stride: usize,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let kernel = "attention_prompt_selected_paged";
        let mpp = self.mpp_or_refuse(kernel)?;
        let refuse = |reason: String| MetalError::InvalidShape { kernel, reason };
        if paging.format() != KvCacheFormat::Half || shape.width() != SELECTED_ATTENTION_WIDTH {
            return Err(refuse(format!(
                "a {:?} cache of heads of {}: only a half cache of heads of {SELECTED_ATTENTION_WIDTH}",
                paging.format(),
                shape.width()
            )));
        }
        if paging.row_elements() != shape.kv_heads() * shape.width() {
            return Err(refuse(format!(
                "a cache row of {} elements is not {} heads of {}",
                paging.row_elements(),
                shape.kv_heads(),
                shape.width()
            )));
        }
        let group = shape.query_heads() / shape.kv_heads().max(1);
        if group > SELECTED_GROUP_MOST || shape.query_heads() != group * shape.kv_heads() {
            return Err(refuse(format!(
                "{} query heads over {} key heads: at most {SELECTED_GROUP_MOST} a key head",
                shape.query_heads(),
                shape.kv_heads()
            )));
        }
        let last = (shape.history() + shape.tokens() - 1) as usize;
        let words_needed =
            tenta_schedule::qsa::mask_words(tenta_schedule::qsa::attended_blocks(last));
        if mask_stride < words_needed {
            return Err(refuse(format!(
                "a row at position {last} attends {words_needed} mask words, past the {mask_stride} a row"
            )));
        }
        let stride =
            u32::try_from(mask_stride).map_err(|_| refuse("a mask row past a word".to_owned()))?;
        paging.admit_table(table.host_bytes(), shape.history() + shape.tokens())?;
        at_least("query", query.byte_len(), shape.query_bytes())?;
        at_least("keys", keys.byte_len(), paging.key_cache_bytes())?;
        at_least("values", values.byte_len(), paging.value_cache_bytes())?;
        at_least("output", output.byte_len(), shape.query_bytes())?;
        at_least(
            "mask",
            mask.byte_len(),
            shape.tokens() as usize * mask_stride * 4,
        )?;
        if !paging.block_positions().is_power_of_two() {
            return Err(refuse(format!(
                "blocks of {} positions: the walks shift by a power of two",
                paging.block_positions()
            )));
        }
        let causal = causal_prompt_rows(shape.history(), shape.tokens());
        let params = MetalBinding::Inline(words(&[
            shape.query_heads(),
            shape.kv_heads(),
            shape.width(),
            shape.history(),
            shape.scale().to_bits(),
            shape.tokens(),
            paging.block_positions(),
        ]));
        if causal == shape.tokens() {
            let pipeline = &mpp.attention_prompt_causal;
            return Ok(MetalDispatch::checked(
                pipeline,
                vec![
                    query.bind(),
                    keys.bind(),
                    values.bind(),
                    output.bind(),
                    table.bind(),
                    params,
                ],
                [
                    shape.query_heads() as usize,
                    (shape.tokens() as usize).div_ceil(16),
                    1,
                ],
                [fixed_threads(pipeline, 2 * SIMD_WIDTH)?, 1, 1],
            ));
        }
        if causal != 0 {
            return Err(refuse(format!(
                "rows from {} to {} cross {SELECTED_LIST_FROM}: cut them after {causal}",
                shape.history(),
                last
            )));
        }
        let pipeline = &mpp.attention_prompt_selected;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                query.bind(),
                keys.bind(),
                values.bind(),
                output.bind(),
                table.bind(),
                params,
                mask.bind(),
                MetalBinding::Inline(words(&[stride])),
            ],
            [shape.kv_heads() as usize, shape.tokens() as usize, 1],
            [fixed_threads(pipeline, 2 * SIMD_WIDTH)?, 1, 1],
        ))
    }

    /// Gemma 4's attention pipelines of `shape`'s head width.
    fn gemma4_attention_pipelines(
        &self,
        shape: Gemma4AttentionShape,
        kernel: &'static str,
    ) -> Result<(&Gemma4AttentionPipelines, &MppKernels), MetalError> {
        let mpp = self.mpp_or_refuse(kernel)?;
        mpp.gemma4_attention
            .iter()
            .find(|entry| entry.width == shape.width())
            .map(|entry| (entry, mpp))
            .ok_or_else(|| MetalError::InvalidShape {
                kernel,
                reason: format!("no instance reads heads of {}", shape.width()),
            })
    }

    /// The words of `ChunkParams` for `shape` (its scale, every chunk).
    fn gemma4_chunk_words(shape: Gemma4AttentionShape) -> Vec<u8> {
        Self::gemma4_chunk_words_in(shape, (0, u32::MAX))
    }

    /// The words of `ChunkParams` for `shape` (its scale), the chunks of positions `[begin, end)` alone.
    fn gemma4_chunk_words_in(shape: Gemma4AttentionShape, (begin, end): (u32, u32)) -> Vec<u8> {
        words(&[
            shape.query_heads(),
            shape.kv_heads(),
            shape.width(),
            shape.history(),
            shape.scale().to_bits(),
            shape.tokens(),
            shape.paging().block_positions(),
            shape.chunks() as u32,
            begin,
            end,
        ])
    }

    /// What every Gemma 4 attention dispatch reads: the table's entries for the seat's positions, the queries (`query`
    /// bytes of at least `query_need`: the `float`s, or the prompt walk's half copy) and the pool's two planes whole.
    fn admit_gemma4_reads(
        shape: Gemma4AttentionShape,
        (query, query_need): (usize, usize),
        table: &[u8],
        (keys, values): (usize, usize),
    ) -> Result<(), MetalError> {
        let paging = shape.paging();
        paging.admit_table_from(table, shape.first_read(), shape.positions())?;
        at_least("query", query, query_need)?;
        at_least("keys", keys, paging.key_cache_bytes())?;
        at_least("values", values, paging.value_cache_bytes())
    }

    /// **Gemma 4's prompt attention** (ADR-0016 amendment of 2026-12-02, slice 7): the rows of one seat at positions
    /// `history ..`, a row group of sixteen rows of one head walking the chunks from the one that holds its first row's
    /// lowest visible position, reading the layer's place in the pool's rows: its four SIMD groups compute a chunk
    /// pair's scores a sub-block each and accumulate a quarter of the columns each. A threadgroup holds the row groups
    /// [`gemma4_prompt_row_groups`] names for the head layout, walking one grid of chunks so each chunk's keys and values
    /// are read by all of them while cached; each row group's work and bits are its own. `query` is the half copy of the
    /// queries ([`Self::gemma4_head_norm_rotary_f32`]'s, [`Gemma4AttentionShape::half_query_bytes`]). A row has the bits
    /// [`Self::gemma4_attention_partials`] and [`Self::gemma4_attention_combine`] give it over the `float` queries.
    ///
    /// # Errors
    /// [`MetalError::InvalidShape`] without the matrix-unit kernels, for a table entry past the pool, and for a buffer
    /// shorter than the shape.
    pub fn gemma4_attention_prompt<'a>(
        &'a self,
        shape: Gemma4AttentionShape,
        (query, table): (impl KernelInput<'a>, impl KernelInput<'a>),
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        output: impl KernelOutput<'a>,
        half: Option<impl KernelOutput<'a>>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        // the one part that is the whole span, first and last: the carry is neither read nor written
        self.gemma4_attention_prompt_in_part(
            shape,
            (query, table),
            (keys, values),
            (output, half),
            (PromptPart::whole(shape.tokens()), None),
        )
    }

    /// **Gemma 4's prompt attention over one part of its span** (ADR-0069 B3: a span past the stream window, attended
    /// part by part through the window's table): the positions `part` holds, a part after the first resuming what the
    /// one before it stored in `carry` and a part before the last storing there in place of the output (and of the half
    /// copy). Parts of whole chunks, in order, give every row the bits of [`Self::gemma4_attention_prompt`]: every chunk
    /// runs the same instructions on the same floats in the same ascending order whatever the parts.
    ///
    /// # Errors
    /// As [`Self::gemma4_attention_prompt`], a part not of whole chunks or of another row count, a part of a span with
    /// no carry, and a carry shorter than [`gemma4_prompt_carry_bytes`].
    pub fn gemma4_attention_prompt_in_part<'a>(
        &'a self,
        shape: Gemma4AttentionShape,
        (query, table): (impl KernelInput<'a>, impl KernelInput<'a>),
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        (output, half): (impl KernelOutput<'a>, Option<impl KernelOutput<'a>>),
        (part, carry): (PromptPart, Option<crate::device::MetalViewMut<'a>>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let row_groups = gemma4_prompt_row_groups(shape, self.hand_layout());
        self.gemma4_attention_prompt_walk(
            shape,
            row_groups,
            (query, table),
            (keys, values),
            (output, half),
            (part, carry),
        )
    }

    /// **The prompt walk at `row_groups` row groups a threadgroup** (one or two, two under the hand layout alone): the
    /// rule's choice ([`gemma4_prompt_row_groups`]) for the kernels, either one for a test or a timing; every row's bits
    /// are the same at both.
    pub(crate) fn gemma4_attention_prompt_walk<'a>(
        &'a self,
        shape: Gemma4AttentionShape,
        row_groups: usize,
        (query, table): (impl KernelInput<'a>, impl KernelInput<'a>),
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        (output, half): (impl KernelOutput<'a>, Option<impl KernelOutput<'a>>),
        (part, carry): (PromptPart, Option<crate::device::MetalViewMut<'a>>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (entry, _) = self.gemma4_attention_pipelines(shape, "gemma4_attention_prompt")?;
        part.admit_rows(shape.tokens(), "gemma4_attention_prompt")?;
        let carry = match carry {
            Some(carry) => {
                at_least(
                    "carry",
                    KernelOutput::byte_len(&carry),
                    gemma4_prompt_carry_bytes(shape),
                )?;
                carry.bind()
            }
            None if part.is_whole() => MetalBinding::Inline(vec![0; 4]),
            None => {
                return Err(MetalError::InvalidShape {
                    kernel: "gemma4_attention_prompt",
                    reason: "a part of a span with no carry".to_owned(),
                });
            }
        };
        Self::admit_gemma4_reads(
            shape,
            (query.byte_len(), shape.half_query_bytes()),
            table.host_bytes(),
            (keys.byte_len(), values.byte_len()),
        )?;
        at_least("output", output.byte_len(), shape.query_bytes())?;
        let pipelines = match row_groups {
            1 => &entry.prompt,
            2 => entry
                .prompt_two_row_groups
                .as_ref()
                .ok_or_else(|| MetalError::InvalidShape {
                    kernel: "gemma4_attention_prompt",
                    reason: "two row groups a threadgroup outside the hand layout".to_owned(),
                })?,
            _ => {
                return Err(MetalError::InvalidShape {
                    kernel: "gemma4_attention_prompt",
                    reason: format!("{row_groups} row groups a threadgroup (one or two)"),
                });
            }
        };
        let pipeline = &pipelines[usize::from(half.is_some())];
        let half = match half {
            Some(half) => {
                at_least("half copy", half.byte_len(), shape.query_bytes() / 2)?;
                half.bind()
            }
            // the variant without the copy writes none
            None => MetalBinding::Inline(vec![0; 2]),
        };
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                query.bind(),
                keys.bind(),
                values.bind(),
                output.bind(),
                table.bind(),
                MetalBinding::Inline(words(&[
                    shape.query_heads(),
                    shape.kv_heads(),
                    shape.width(),
                    shape.history(),
                    shape.scale().to_bits(),
                    shape.tokens(),
                    shape.paging().block_positions(),
                ])),
                MetalBinding::Inline(words(&shape.reading_words())),
                half,
                MetalBinding::Inline(words(&[
                    part.chunk_begin,
                    part.chunk_end,
                    part.flags,
                    part.token_groups,
                ])),
                carry,
            ],
            // a threadgroup a head's row groups of sixteen rows, each row group's four SIMD groups sharing them
            [
                shape.query_heads() as usize,
                (shape.tokens() as usize).div_ceil(16 * row_groups),
                1,
            ],
            [fixed_threads(pipeline, 4 * row_groups * SIMD_WIDTH)?, 1, 1],
        ))
    }

    /// **First half of Gemma 4's decode attention**: row `r` of `shape` at position `history + r`, one chunk of 64
    /// positions a threadgroup (the KV heads of the chunk, one a SIMD group), so a row's window spreads over a
    /// threadgroup a chunk. A chunk wholly below a row's window writes no record. Run
    /// [`Self::gemma4_attention_combine`] after it.
    ///
    /// # Errors
    /// As [`Self::gemma4_attention_prompt`], and for partials shorter than [`Gemma4AttentionShape::partials_bytes`].
    pub fn gemma4_attention_partials<'a>(
        &'a self,
        shape: Gemma4AttentionShape,
        (query, table): (impl KernelInput<'a>, impl KernelInput<'a>),
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        partials: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        self.gemma4_attention_partials_in_part(
            shape,
            (query, table),
            (keys, values),
            partials,
            (0, u32::MAX),
        )
    }

    /// **The decode partials of the chunks of positions `[begin, end)` alone** (ADR-0069 B3: a span past the stream
    /// window, attended part by part): a chunk outside writes no record, so parts of whole chunks run in order over one
    /// partials buffer leave it as [`Self::gemma4_attention_partials`] leaves it, and the one combine after the last
    /// gives every row the resident bits.
    ///
    /// # Errors
    /// As [`Self::gemma4_attention_partials`], and a part not of whole chunks.
    pub fn gemma4_attention_partials_in_part<'a>(
        &'a self,
        shape: Gemma4AttentionShape,
        (query, table): (impl KernelInput<'a>, impl KernelInput<'a>),
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        partials: impl KernelOutput<'a>,
        (begin, end): (u32, u32),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        admit_chunk_part((begin, end), "gemma4_attention_partials")?;
        let (entry, _) = self.gemma4_attention_pipelines(shape, "gemma4_attention_partials")?;
        Self::admit_gemma4_reads(
            shape,
            (query.byte_len(), shape.query_bytes()),
            table.host_bytes(),
            (keys.byte_len(), values.byte_len()),
        )?;
        at_least("partials", partials.byte_len(), shape.partials_bytes())?;
        // spread: a threadgroup a (chunk, KV head, row), its SIMD groups the chunk's value columns; else a threadgroup a
        // chunk's KV heads of a row, a SIMD group each
        let spread = shape.tokens() <= GEMMA4_SPREAD_ROWS_MOST;
        let pipeline = if spread {
            &entry.partials_spread
        } else {
            &entry.partials
        };
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                query.bind(),
                keys.bind(),
                values.bind(),
                partials.bind(),
                table.bind(),
                MetalBinding::Inline(Self::gemma4_chunk_words_in(shape, (begin, end))),
                MetalBinding::Inline(words(&shape.reading_words())),
            ],
            [
                shape.chunks(),
                if spread {
                    shape.kv_heads() as usize
                } else {
                    (shape.kv_heads() as usize).div_ceil(ATTENTION_CHUNK_GROUP)
                },
                shape.tokens() as usize,
            ],
            [
                fixed_threads(pipeline, SIMD_WIDTH * ATTENTION_CHUNK_GROUP)?,
                1,
                1,
            ],
        ))
    }

    /// **Second half of Gemma 4's decode attention**: each (row, head)'s chunk records merged in order from the row's
    /// first chunk, a threadgroup of one SIMD group for 32 columns of a (row, head).
    ///
    /// # Errors
    /// [`MetalError::InvalidShape`] without the matrix-unit kernels, and for a buffer shorter than the shape.
    pub fn gemma4_attention_combine<'a>(
        &'a self,
        shape: Gemma4AttentionShape,
        partials: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let mpp = self.mpp_or_refuse("gemma4_attention_combine")?;
        at_least("partials", partials.byte_len(), shape.partials_bytes())?;
        at_least("output", output.byte_len(), shape.query_bytes())?;
        Ok(MetalDispatch::checked(
            &mpp.gemma4_attention_combine,
            vec![
                partials.bind(),
                output.bind(),
                MetalBinding::Inline(Self::gemma4_chunk_words(shape)),
                MetalBinding::Inline(words(&shape.reading_words())),
            ],
            [
                shape.query_heads() as usize * (shape.width() as usize).div_ceil(SIMD_WIDTH),
                shape.tokens() as usize,
                1,
            ],
            [SIMD_WIDTH, 1, 1],
        ))
    }

    /// **Gemma 4's key/value write**: `tokens` rows of `kv_heads × width` floats (`shape`'s) from `source`, rounded to
    /// half, at the seat's positions `history ..` and the layer's offset within the pool's rows; nothing else of the
    /// plane is written. One plane a dispatch. The pass writes its keys and values in [`Self::gemma4_head_norm_pool`];
    /// this kernel is the bit oracle its tests hold it to, test-only.
    ///
    /// # Errors
    /// [`MetalError::InvalidShape`] for a table entry past the pool and a buffer shorter than the shape.
    #[cfg(test)]
    pub fn gemma4_kv_append<'a>(
        &'a self,
        shape: Gemma4AttentionShape,
        source: impl KernelInput<'a>,
        table: impl KernelInput<'a>,
        plane: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let paging = shape.paging();
        paging.admit_table(table.host_bytes(), shape.positions())?;
        let width = shape.kv_heads() * shape.width();
        let count = shape.tokens() * width;
        at_least("source", source.byte_len(), count as usize * 4)?;
        at_least("plane", plane.byte_len(), paging.key_cache_bytes())?;
        let threads =
            ELEMENTWISE_THREADS.min(self.gemma4_kv_append_f16.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.gemma4_kv_append_f16,
            vec![
                source.bind(),
                table.bind(),
                plane.bind(),
                MetalBinding::Inline(words(&[
                    count,
                    width,
                    paging.row_elements(),
                    shape.offset(),
                    shape.history(),
                    paging.block_positions(),
                ])),
            ],
            [(count as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// The narrow cache's pipelines for `format`; `None` for half precision.
    fn cache_kernels(&self, format: KvCacheFormat) -> Option<&CacheKernels> {
        match format {
            KvCacheFormat::Half => None,
            KvCacheFormat::Fp8 { .. } => Some(&self.fp8),
        }
    }

    /// The narrow cache's pipelines `paging` reads, or `None` for a half-precision cache; refuses
    /// a narrow cache whose scale group is not this shape's head.
    fn admit_head_width(
        &self,
        paging: KvPaging,
        shape: AttentionShape,
        kernel: &'static str,
    ) -> Result<Option<&CacheKernels>, MetalError> {
        match paging.format() {
            KvCacheFormat::Half => Ok(None),
            KvCacheFormat::Fp8 { head_width } if head_width == shape.width() => {
                Ok(self.cache_kernels(paging.format()))
            }
            KvCacheFormat::Fp8 { head_width } => Err(MetalError::InvalidShape {
                kernel,
                reason: format!(
                    "a narrow cache with a scale for every {head_width} elements is read by \
                         heads of {}",
                    shape.width()
                ),
            }),
        }
    }

    /// **Appends rows to one plane of a paged cache**: each value rounded to the nearest half (ties
    /// to even); for an FP8 cache, each head's `width` values written as E4M3 codes under that
    /// head's scale. The table is checked on the host as [`Self::attention_paged`] checks it.
    pub fn kv_append_paged<'a>(
        &'a self,
        shape: PagedAppendShape,
        plane: KvPlane,
        source: impl KernelInput<'a>,
        table: impl KernelInput<'a>,
        cache: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let paging = shape.paging();
        paging.admit_table(table.host_bytes(), shape.positions())?;
        at_least("source", source.byte_len(), shape.source_bytes())?;
        at_least(
            "cache",
            cache.byte_len(),
            match plane {
                KvPlane::Key => paging.key_cache_bytes(),
                KvPlane::Value => paging.value_cache_bytes(),
            },
        )?;
        // One SIMD group a (position, scale group), or one thread eight elements.
        enum Launch<'p> {
            Grouped(&'p MetalPipeline, u32, u32),
            Elementwise(&'p MetalPipeline),
        }
        let launch = match paging.format() {
            KvCacheFormat::Fp8 { head_width } => Launch::Grouped(
                &self.fp8.kv_append,
                shape.tokens() * (paging.row_elements() / head_width),
                head_width,
            ),
            KvCacheFormat::Half => Launch::Elementwise(&self.kv_append_paged_f16),
        };
        Ok(match launch {
            Launch::Grouped(pipeline, groups, width) => MetalDispatch::checked(
                pipeline,
                vec![
                    source.bind(),
                    table.bind(),
                    cache.bind(),
                    MetalBinding::Inline(words(&[
                        groups,
                        paging.row_elements(),
                        width,
                        shape.first_position(),
                        paging.block_positions(),
                    ])),
                ],
                [groups as usize, 1, 1],
                [SIMD_WIDTH, 1, 1],
            ),
            Launch::Elementwise(pipeline) => {
                let threads = ELEMENTWISE_THREADS.min(pipeline.max_threads_per_threadgroup());
                MetalDispatch::checked(
                    pipeline,
                    vec![
                        source.bind(),
                        table.bind(),
                        cache.bind(),
                        MetalBinding::Inline(words(&[
                            shape.count(),
                            paging.row_elements(),
                            shape.first_position(),
                            paging.block_positions(),
                        ])),
                    ],
                    [(shape.count() as usize).div_ceil(8).div_ceil(threads), 1, 1],
                    [threads, 1, 1],
                )
            }
        })
    }

    /// Whether the matrix-unit product serves this format, token count and width: the kernels
    /// compiled, the format is a K-quant, a Q8 or affine step, a BF16/FP4 resident or a file's `Q4_0` or `F16` plane, enough tokens fill a tile, and the width is whole
    /// K chunks.
    #[must_use]
    pub fn mpp_gemm_serves(&self, format: BlockFormat, tokens: u32, columns: u32) -> bool {
        self.mpp.is_some() && mpp_format_serves(format, columns) && tokens >= MPP_MIN_TOKENS
    }

    /// Whether a whole-input encoder product of any size above one row runs on the matrix units
    /// ([`Self::mpp_gemm_serves`] without its prompt-size floor): an encoder answers every input
    /// by one forward pass, so a short input reads the weights once as a long one does.
    #[must_use]
    pub fn mpp_encoder_serves(&self, format: BlockFormat, tokens: u32, columns: u32) -> bool {
        tokens > 1 && self.mpp_gemm_serves(format, tokens.max(MPP_MIN_TOKENS), columns)
    }

    /// Whether the cooperative tensors have the layout the hand-mapped kernels are written for
    /// (false: the products are served by the kernels that read the device's own maps).
    #[must_use]
    pub fn hand_layout(&self) -> bool {
        self.mpp.as_ref().is_some_and(|mpp| mpp.hand_layout)
    }

    fn mpp_or_refuse(&self, kernel: &'static str) -> Result<&MppKernels, MetalError> {
        self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel,
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })
    }

    /// **Whether the W8A8 prompt product serves `format` over `columns`**: `Q4_0`, `Q4_K` and `Q6_K` in whole
    /// 256-column blocks, MLX affine in whole 128-column steps whose groups are no narrower than the 32-column block an
    /// activation scale covers; on a device whose matrix units compiled.
    #[must_use]
    pub fn i8_serves(&self, format: BlockFormat, columns: u32) -> bool {
        self.mpp.is_some() && i8_block_format(format, columns).is_some()
    }

    /// **Quantises `tokens` rows of `columns` floats to int8 a 32-column block at a time** (Q8_0's rule): each block's
    /// codes, its scale (the largest magnitude over 127, kept as its half) and its sum (the scale times the codes' sum),
    /// the input of [`Self::i8_block_gemm`].
    pub fn quantize_act_q8_blocks<'a>(
        &'a self,
        (tokens, columns): (u32, u32),
        input: impl KernelInput<'a>,
        codes: impl KernelOutput<'a>,
        scales: impl KernelOutput<'a>,
        sums: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let mpp = self.mpp_or_refuse("quantize_act_q8_blocks")?;
        if columns == 0 || !columns.is_multiple_of(32) {
            return Err(MetalError::InvalidShape {
                kernel: "quantize_act_q8_blocks",
                reason: format!("{columns} columns are not whole 32-column blocks"),
            });
        }
        let (count, blocks) = (tokens as usize * columns as usize, (columns / 32) as usize);
        at_least("input", input.byte_len(), count * 4)?;
        at_least("codes", codes.byte_len(), count)?;
        at_least("scales", scales.byte_len(), tokens as usize * blocks * 4)?;
        at_least("sums", sums.byte_len(), tokens as usize * blocks * 4)?;
        Ok(MetalDispatch::checked(
            &mpp.quantize_act_q8_blocks,
            vec![
                input.bind(),
                codes.bind(),
                scales.bind(),
                sums.bind(),
                MetalBinding::Inline(words(&[tokens, columns])),
            ],
            [blocks.div_ceil(8), tokens as usize, 1],
            [256, 1, 1],
        ))
    }

    /// **The W8A8 prompt product of one plane over its own blocks** (`i8_block_gemm`): `output[t][r]`, `tokens` rows of
    /// the plane's rows, from [`Self::quantize_act_q8_blocks`]'s codes, scales and sums of the input and the plane's
    /// integer codes under its own block scales. A row's sums are its own, in one order, whatever the tile.
    #[allow(clippy::too_many_arguments)]
    pub fn i8_block_gemm<'a>(
        &'a self,
        shape: GemvShape,
        tokens: u32,
        weights: impl KernelInput<'a>,
        codes: impl KernelInput<'a>,
        scales: impl KernelInput<'a>,
        sums: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let mpp = self.mpp_or_refuse("i8_block_gemm")?;
        let format = i8_block_format(shape.format(), shape.columns()).ok_or_else(|| {
            MetalError::InvalidShape {
                kernel: "i8_block_gemm",
                reason: format!(
                    "{:?} over {} columns has no W8A8 block product",
                    shape.format(),
                    shape.columns()
                ),
            }
        })?;
        let (rows, columns) = (shape.rows() as usize, shape.columns() as usize);
        let count = tokens as usize * columns;
        at_least("weights", weights.byte_len(), shape.weight_bytes())?;
        at_least("codes", codes.byte_len(), count)?;
        at_least("scales", scales.byte_len(), count / 32 * 4)?;
        at_least("sums", sums.byte_len(), count / 32 * 4)?;
        at_least("output", output.byte_len(), tokens as usize * rows * 4)?;
        // a short chunk fills the device with 64-token tiles; the tile moves no bit
        let (pipeline, tile) = if tokens <= 64 {
            (&mpp.i8_block_gemm[format][0], 64)
        } else {
            (&mpp.i8_block_gemm[format][1], 128)
        };
        let [bits, group, header] = affine_setting(shape.format());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                codes.bind(),
                scales.bind(),
                sums.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    tokens,
                    shape.rows(),
                    shape.columns(),
                    shape.group_shift(),
                    bits,
                    group,
                    header,
                ])),
            ],
            [rows.div_ceil(64), (tokens as usize).div_ceil(tile), 1],
            [tile / 16 * 32, 1, 1],
        ))
    }

    /// `output[i] *= scale` for `count` values: the per-tensor scale of an NVFP4 plane, applied to
    /// the finished product (`Plane::tensor_scale`).
    pub fn scale_in_place<'a>(
        &'a self,
        count: u32,
        scale: f32,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("output", output.byte_len(), count as usize * 4)?;
        Ok(MetalDispatch::checked(
            &self.scale_in_place_f32,
            vec![
                output.bind(),
                MetalBinding::Inline(words(&[count, scale.to_bits()])),
            ],
            [(count as usize).div_ceil(256), 1, 1],
            [256, 1, 1],
        ))
    }

    /// **The quantize-dequantize and the half copy in one pass** (`mxfp4_qdq` then `convert_f16`,
    /// the same bits): `values` quantized in place, `copy` their half precision.
    pub fn mxfp4_qdq_convert_f16<'a>(
        &'a self,
        count: u32,
        values: impl KernelOutput<'a>,
        copy: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let mpp = self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel: "mxfp4_qdq_f16",
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })?;
        if count == 0 || !count.is_multiple_of(32) {
            return Err(MetalError::InvalidShape {
                kernel: "mxfp4_qdq_f16",
                reason: format!("{count} values are not a positive multiple of 32"),
            });
        }
        at_least("values", values.byte_len(), count as usize * 4)?;
        at_least("copy", copy.byte_len(), count as usize * 2)?;
        let blocks = count / 32;
        Ok(MetalDispatch::checked(
            &mpp.mxfp4_qdq_f16,
            vec![
                values.bind(),
                copy.bind(),
                MetalBinding::Inline(words(&[blocks])),
            ],
            [(blocks as usize).div_ceil(8), 1, 1],
            [256, 1, 1],
        ))
    }

    /// **Quark's dynamic MXFP4 quantize-dequantize of `count` activations in place**, one scale a
    /// block of 32 along the row (`count` a multiple of 32): the W4A4 input of an MXFP4 product.
    pub fn mxfp4_qdq<'a>(
        &'a self,
        count: u32,
        values: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("values", values.byte_len(), count as usize * 4)?;
        let blocks = count / 32;
        Ok(MetalDispatch::checked(
            &self.mxfp4_qdq_f32,
            vec![values.bind(), MetalBinding::Inline(words(&[blocks]))],
            [(blocks as usize).div_ceil(8), 1, 1],
            [256, 1, 1],
        ))
    }

    /// **The gated SiLU and the half copy in one pass** ([`Self::gated_silu_f32`] then
    /// [`Self::convert_f16`]): `output` is the float activation, `copy` its half copy.
    pub fn gated_silu_convert_f16<'a>(
        &'a self,
        shape: ElementwiseShape,
        gate: impl KernelInput<'a>,
        up: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
        copy: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let mpp = self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel: "gated_silu_f16",
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })?;
        at_least("gate", gate.byte_len(), shape.bytes())?;
        at_least("up", up.byte_len(), shape.bytes())?;
        at_least("output", output.byte_len(), shape.bytes())?;
        at_least("copy", copy.byte_len(), shape.count() as usize * 2)?;
        let threads = ELEMENTWISE_THREADS.min(mpp.gated_silu_f16.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &mpp.gated_silu_f16,
            vec![
                gate.bind(),
                up.bind(),
                output.bind(),
                copy.bind(),
                MetalBinding::Inline(words(&[shape.count()])),
            ],
            [(shape.count() as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// `output[i] = half(input[i])` for `count` values (a multiple of four): the half copy of a
    /// projection's input that [`Self::gemm_mpp_f16`] reads.
    pub fn convert_f16<'a>(
        &'a self,
        count: u32,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let mpp = self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel: "f32_to_f16",
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })?;
        if count == 0 || !count.is_multiple_of(4) {
            return Err(MetalError::InvalidShape {
                kernel: "f32_to_f16",
                reason: format!("{count} values are not a positive multiple of four"),
            });
        }
        at_least("input", input.byte_len(), count as usize * 4)?;
        at_least("output", output.byte_len(), count as usize * 2)?;
        let threads = ELEMENTWISE_THREADS.min(mpp.f32_to_f16.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &mpp.f32_to_f16,
            vec![
                input.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[count / 4])),
            ],
            [(count as usize / 4).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// `output = input · weightsᵀ` on the matrix units for `tokens` rows of **half** input
    /// (`tokens × columns` halves), as [`Self::gemm_f32`] computes it from float input: the sums are
    /// float, the operands half. Serves what [`Self::mpp_gemm_serves`] says.
    pub fn gemm_mpp_f16<'a>(
        &'a self,
        shape: GemmShape,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        self.gemm_mpp_f16_tiled(shape, self.token_tile_of(shape), weights, input, output)
    }

    /// **The affine prompt product in one chain over K** (`nax_affine_gemm_one_*`, MLX's own order): the order a prompt
    /// row of Gemma 4's affine planes takes at any row count, whatever the matrix's table split
    /// ([`product_split`], which the decode tile keeps; ADR-0050 amendment of 2026-12-15, the order by row kind). One
    /// accumulator folds no K groups' sums: Gemma 4 31B's 4-bit planes 57.0 against 61.3 TFLOPS at 512 rows (M5 Max,
    /// diagnostic). Refused by name for a width with no one-chain pipeline ([`Self::affine_prompt_chain_serves`]).
    pub(crate) fn gemm_affine_prompt_chain<'a>(
        &'a self,
        shape: GemmShape,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if !self.affine_prompt_chain_serves(shape.matrix().format()) {
            return Err(MetalError::InvalidShape {
                kernel: "nax_affine_gemm_one",
                reason: format!(
                    "{:?} has no one-chain prompt product",
                    shape.matrix().format()
                ),
            });
        }
        self.gemm_affine(shape, false, 1, weights, input, output)
    }

    /// Whether [`Self::gemm_affine_prompt_chain`] computes a plane of `format`: an affine width of
    /// [`AFFINE_ONE_BITS`] on a device whose matrix-unit kernels compiled.
    pub(crate) fn affine_prompt_chain_serves(&self, format: BlockFormat) -> bool {
        self.mpp.is_some()
            && matches!(format, BlockFormat::Affine(setting) if AFFINE_ONE_BITS.contains(&setting.bits()))
    }

    /// The GPU cores the token tile is chosen for (`None`: unknown, or no matrix-unit kernels).
    #[cfg(test)]
    pub(crate) fn gpu_cores(&self) -> Option<u32> {
        self.mpp.as_ref().and_then(|mpp| mpp.gpu_cores)
    }

    /// The token tile [`Self::gemm_mpp_f16`] runs `shape` in.
    pub(crate) fn token_tile_of(&self, shape: GemmShape) -> usize {
        self.mpp.as_ref().map_or(MPP_TOKENS_TILE, |mpp| {
            let matrix = shape.matrix();
            mpp.token_tile(
                matrix.format(),
                matrix.rows() as usize,
                matrix.columns() as usize,
                shape.tokens() as usize,
            )
        })
    }

    /// [`Self::gemm_mpp_f16`] with the token tile named: 128 or 64 tokens a threadgroup. Every
    /// output element is the same sum in the same order for either (the tile only cuts the grid),
    /// which `the_narrow_token_tile_writes_the_bits_of_the_wide_one` holds.
    pub(crate) fn gemm_mpp_f16_tiled<'a>(
        &'a self,
        shape: GemmShape,
        tile: usize,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let matrix = shape.matrix();
        let mpp = self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel: "mpp_gemm_h",
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })?;
        if matches!(matrix.format(), BlockFormat::Affine(_)) {
            let split = self.product_split_of(matrix);
            return self.gemm_affine(shape, false, split, weights, input, output);
        }
        let steps = self.step_order(matrix.format());
        let tiles = match matrix.format() {
            BlockFormat::Q4K if steps => &mpp.q4_k_gemm_steps,
            BlockFormat::Q6K if steps => &mpp.q6_k_gemm_steps,
            BlockFormat::Q4K => &mpp.q4_k_gemm_h,
            BlockFormat::Q5K => &mpp.q5_k_gemm_h,
            BlockFormat::Q6K => &mpp.q6_k_gemm_h,
            BlockFormat::Q8Step => &mpp.q8_step_gemm_h,
            BlockFormat::Q40 => &mpp.q4_0_gemm_h,
            BlockFormat::F16 => &mpp.f16_gemm_h,
            BlockFormat::Bf16 => &mpp.bf16_gemm_h,
            BlockFormat::Mxfp4 => &mpp.mxfp4_gemm_h,
            BlockFormat::Nvfp4 => &mpp.nvfp4_gemm_h,
            other => {
                return Err(MetalError::InvalidShape {
                    kernel: "mpp_gemm_h",
                    reason: format!("{other:?} has no matrix-unit kernel"),
                });
            }
        };
        let pipeline = match tile {
            MPP_TOKENS_TILE => &tiles.wide,
            MPP_TOKENS_TILE_NARROW => &tiles.narrow,
            other => {
                return Err(MetalError::InvalidShape {
                    kernel: "mpp_gemm_h",
                    reason: format!("a token tile of {other} is not 128 or 64"),
                });
            }
        };
        at_least("weights", weights.byte_len(), matrix.weight_bytes())?;
        at_least(
            "input",
            input.byte_len(),
            shape.tokens() as usize * matrix.columns() as usize * 2,
        )?;
        at_least("output", output.byte_len(), shape.output_bytes())?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                input.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    shape.tokens(),
                    matrix.rows(),
                    matrix.columns(),
                    matrix.group_shift(),
                    affine_setting(matrix.format())[0],
                    affine_setting(matrix.format())[1],
                    self.product_split_of(matrix) as u32,
                ])),
            ],
            [
                (matrix.rows() as usize).div_ceil(MPP_ROWS_TILE),
                (shape.tokens() as usize).div_ceil(tile),
                1,
            ],
            [fixed_threads(pipeline, tile / 32 * 2 * SIMD_WIDTH)?, 1, 1],
        ))
    }

    /// **The affine prompt product** (MLX 2-8 bit, `nax_affine_gemm_t`): 64 tokens by 64 weight rows a threadgroup of
    /// four SIMD groups whatever the token tile, so either tile answers its bits; the decode tile's order
    /// (`the_affine_decode_tile_writes_the_bits_of_the_prompt_product`).
    /// Under `bf16` the bf16 activation road's twin (`nax_affine_gemm_bf16_*`): the same walk over a bf16 operand, its
    /// weights dequantised to bf16 as MLX's (`fma(code, scale, bias)` rounded once), the `f32` sums written as bf16.
    /// `split` is the order: the matrix's table split ([`Self::product_split_of`], the decode tile's), or one under
    /// [`Self::gemm_affine_prompt_chain`].
    fn gemm_affine<'a>(
        &'a self,
        shape: GemmShape,
        bf16: bool,
        split: usize,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let matrix = shape.matrix();
        let mpp = self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel: "nax_affine_gemm",
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })?;
        let (setting, width, grouping) = affine_gemm_entry(matrix.format(), "nax_affine_gemm")?;
        let [bits, group, header] = affine_setting(matrix.format());
        let pipeline = if split == 1 {
            let one = AFFINE_ONE_BITS
                .iter()
                .position(|known| *known == bits)
                .ok_or_else(|| MetalError::InvalidShape {
                    kernel: "nax_affine_gemm",
                    reason: format!(
                        "an affine width of {bits} bits has no one-accumulator product"
                    ),
                })?;
            let family = if bf16 {
                &mpp.nax_affine_gemm_one_bf16
            } else {
                &mpp.nax_affine_gemm_one
            };
            family.at(
                "nax_affine_gemm",
                one * tenta_execution_artifact::AFFINE_GROUPS.len() + grouping,
                setting,
            )?
        } else {
            let family = if bf16 {
                &mpp.nax_affine_gemm_bf16
            } else {
                &mpp.nax_affine_gemm
            };
            family.at(
                "nax_affine_gemm",
                width * tenta_execution_artifact::AFFINE_GROUPS.len() + grouping,
                setting,
            )?
        };
        at_least("weights", weights.byte_len(), matrix.weight_bytes())?;
        at_least(
            "input",
            input.byte_len(),
            shape.tokens() as usize * matrix.columns() as usize * 2,
        )?;
        at_least(
            "output",
            output.byte_len(),
            shape.output_bytes() / if bf16 { 2 } else { 1 },
        )?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                input.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    shape.tokens(),
                    matrix.rows(),
                    matrix.columns(),
                    matrix.group_shift(),
                    bits,
                    group,
                    split as u32,
                    header,
                ])),
            ],
            [
                (matrix.rows() as usize).div_ceil(MPP_ROWS_TILE),
                (shape.tokens() as usize).div_ceil(64),
                1,
            ],
            [fixed_threads(pipeline, 4 * SIMD_WIDTH)?, 1, 1],
        ))
    }

    /// **The gated residual's `up` product with the block input in its epilogue** (`nax_affine_mix_read_*`, the Stream
    /// program's prompt read): the `up` product of `shape` (its rows `branches · hidden` of
    /// [`crate::stream_shape::StreamReadShape`] `read`, four branches) over the half copy `input` of the mix's
    /// activations, each sum [`Self::gemm_mpp_f16`]'s affine product word, and in its epilogue the block input as
    /// `stream_mix_read_f32` writes it from those sums and the normed stream `normed`, written to `mixed`, its rounding
    /// to half to `half` (the bits `f32_to_f16` gives it) and, under `write_copy`, its bf16 rounding to `copy`
    /// (`stream_mix_read_bf16`'s). The `up` rows themselves are written nowhere. A threadgroup holds 64 tokens and 16
    /// columns of every branch.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] where [`Self::mix_read_product_serves`] answers false; [`MetalError::BufferTooSmall`]
    /// for a short buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_affine_mix_read<'a>(
        &'a self,
        shape: GemmShape,
        read: crate::stream_shape::StreamReadShape,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        normed: impl KernelInput<'a>,
        outputs: (
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
        ),
        write_copy: bool,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("weights", weights.byte_len(), shape.matrix().weight_bytes())?;
        at_least("normed", normed.byte_len(), read.stream_bytes())?;
        self.mix_read_dispatch(
            false,
            (shape, read),
            (
                weights.bind(),
                input.byte_len(),
                input.bind(),
                normed.bind(),
            ),
            outputs,
            write_copy,
            Vec::new(),
        )
    }

    /// [`Self::gemm_affine_mix_read`] over the stream itself (`nax_affine_mix_read_stream_*`): each normed value made
    /// again from `stream` as the norm before it made it, `(x · inverse_b) · g_b`, `gain` the norm's gain (branch-major)
    /// and `inverses` each (token, branch)'s inverse (`branches` a token) as
    /// [`crate::stream_kernels::StreamKernels::stream_norm_inverse`] wrote them: the same words, with no `f32` normed
    /// stream written or read.
    ///
    /// # Errors
    ///
    /// As [`Self::gemm_affine_mix_read`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_affine_mix_read_stream<'a>(
        &'a self,
        shape: GemmShape,
        read: crate::stream_shape::StreamReadShape,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        (stream, gain, inverses): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        outputs: (
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
        ),
        write_copy: bool,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("weights", weights.byte_len(), shape.matrix().weight_bytes())?;
        at_least("stream", stream.byte_len(), read.stream_bytes())?;
        at_least("gain", gain.byte_len(), read.gain_bytes())?;
        at_least(
            "inverses",
            inverses.byte_len(),
            read.rows() * read.branches() * 4,
        )?;
        self.mix_read_dispatch(
            true,
            (shape, read),
            (
                weights.bind(),
                input.byte_len(),
                input.bind(),
                stream.bind(),
            ),
            outputs,
            write_copy,
            vec![gain.bind(), inverses.bind()],
        )
    }

    /// The dispatch of either folded read: `rows` the normed stream's binding or the stream's, `extra` what the
    /// stream's kernel reads past its eight arguments.
    #[allow(clippy::too_many_arguments)]
    fn mix_read_dispatch<'a>(
        &'a self,
        from_stream: bool,
        (shape, read): (GemmShape, crate::stream_shape::StreamReadShape),
        (weights, input_bytes, input, rows): (
            MetalBinding<'a>,
            usize,
            MetalBinding<'a>,
            MetalBinding<'a>,
        ),
        (mixed, half, copy): (
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
        ),
        write_copy: bool,
        extra: Vec<MetalBinding<'a>>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let matrix = shape.matrix();
        if !self.mix_read_product_serves(shape, read) {
            return Err(MetalError::InvalidShape {
                kernel: "nax_affine_mix_read",
                reason: format!(
                    "{:?} of {} rows by {} columns over {} tokens is no four-branch `up` product of a split K",
                    matrix.format(),
                    matrix.rows(),
                    matrix.columns(),
                    shape.tokens()
                ),
            });
        }
        let mpp = self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel: "nax_affine_mix_read",
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })?;
        let (setting, width, grouping) = affine_gemm_entry(matrix.format(), "nax_affine_mix_read")?;
        let [bits, group, header] = affine_setting(matrix.format());
        let family = if from_stream {
            &mpp.nax_affine_mix_read_stream
        } else {
            &mpp.nax_affine_mix_read
        };
        let pipeline = family.at(
            "nax_affine_mix_read",
            width * tenta_execution_artifact::AFFINE_GROUPS.len() + grouping,
            setting,
        )?;
        let tokens = shape.tokens() as usize;
        let hidden = u32::try_from(read.hidden()).map_err(|_| MetalError::InvalidShape {
            kernel: "nax_affine_mix_read",
            reason: "a hidden size past 32 bits".to_owned(),
        })?;
        at_least("input", input_bytes, tokens * matrix.columns() as usize * 2)?;
        at_least("mixed", mixed.byte_len(), read.hidden_bytes())?;
        at_least("half", half.byte_len(), read.hidden_bytes() / 2)?;
        if write_copy {
            at_least("copy", copy.byte_len(), read.hidden_bytes() / 2)?;
        }
        let mut bindings = vec![
            weights,
            input,
            rows,
            MetalBinding::Inline(words(&[
                shape.tokens(),
                matrix.rows(),
                matrix.columns(),
                matrix.group_shift(),
                bits,
                group,
                self.product_split_of(matrix) as u32,
                header,
            ])),
            mixed.bind(),
            half.bind(),
            copy.bind(),
            MetalBinding::Inline(words(&[hidden, u32::from(write_copy)])),
        ];
        bindings.extend(extra);
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            [read.hidden() / 16, tokens.div_ceil(64), 1],
            [fixed_threads(pipeline, 4 * SIMD_WIDTH)?, 1, 1],
        ))
    }

    /// **The bf16 activation road's prompt product** (ADR-0050 amendment of 2026-12-13): an MLX affine matrix the prompt
    /// product runs ([`Self::mpp_gemm_serves`]) over the bf16 rows `input`, its `f32` sums written as bf16 to `output`
    /// (MLX's `qmm_t` over a bf16 model), the split and the tile [`Self::gemm_mpp_f16`]'s.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for another format or a shape the prompt product does not run.
    pub(crate) fn gemm_affine_bf16<'a>(
        &'a self,
        shape: GemmShape,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let matrix = shape.matrix();
        if !matches!(matrix.format(), BlockFormat::Affine(_))
            || !self.mpp_bf16_serves(matrix.format(), shape.tokens(), matrix.columns())
        {
            return Err(MetalError::InvalidShape {
                kernel: "nax_affine_gemm_bf16",
                reason: format!(
                    "{:?} of {} columns over {} tokens is no affine prompt product",
                    matrix.format(),
                    matrix.columns(),
                    shape.tokens()
                ),
            });
        }
        let split = self.product_split_of(shape.matrix());
        self.gemm_affine(shape, true, split, weights, input, output)
    }

    /// **The bf16 activation road's read** (`nax_affine_mix_read_bf16_*`): [`Self::gemm_affine_mix_read`] over the bf16
    /// activations `input` and the bf16 normed stream `normed`, the block input written once, as bf16, to `mixed`.
    ///
    /// # Errors
    ///
    /// As [`Self::gemm_affine_mix_read`].
    pub(crate) fn gemm_affine_mix_read_bf16<'a>(
        &'a self,
        shape: GemmShape,
        read: crate::stream_shape::StreamReadShape,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        normed: impl KernelInput<'a>,
        mixed: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let matrix = shape.matrix();
        if !self.mix_read_product_serves_bf16(shape, read) {
            return Err(MetalError::InvalidShape {
                kernel: "nax_affine_mix_read_bf16",
                reason: "no four-branch `up` product of a split K".to_owned(),
            });
        }
        let mpp = self.mpp.as_ref().ok_or(MetalError::InvalidShape {
            kernel: "nax_affine_mix_read_bf16",
            reason: "the matrix-unit kernels did not compile".to_owned(),
        })?;
        let (setting, width, grouping) =
            affine_gemm_entry(matrix.format(), "nax_affine_mix_read_bf16")?;
        let [bits, group, header] = affine_setting(matrix.format());
        let pipeline = mpp.nax_affine_mix_read_bf16.at(
            "nax_affine_mix_read_bf16",
            width * tenta_execution_artifact::AFFINE_GROUPS.len() + grouping,
            setting,
        )?;
        let tokens = shape.tokens() as usize;
        let hidden = u32::try_from(read.hidden()).map_err(|_| MetalError::InvalidShape {
            kernel: "nax_affine_mix_read_bf16",
            reason: "a hidden size past 32 bits".to_owned(),
        })?;
        at_least("weights", weights.byte_len(), matrix.weight_bytes())?;
        at_least(
            "input",
            input.byte_len(),
            tokens * matrix.columns() as usize * 2,
        )?;
        at_least("normed", normed.byte_len(), read.stream_bytes() / 2)?;
        at_least("mixed", mixed.byte_len(), read.hidden_bytes() / 2)?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                input.bind(),
                normed.bind(),
                MetalBinding::Inline(words(&[
                    shape.tokens(),
                    matrix.rows(),
                    matrix.columns(),
                    matrix.group_shift(),
                    bits,
                    group,
                    self.product_split_of(matrix) as u32,
                    header,
                ])),
                mixed.bind(),
                MetalBinding::Inline(words(&[hidden, 0])),
            ],
            [read.hidden() / 16, tokens.div_ceil(64), 1],
            [fixed_threads(pipeline, 4 * SIMD_WIDTH)?, 1, 1],
        ))
    }

    /// Whether [`Self::gemm_affine_mix_read`] runs the `up` product `shape` of the read `read`: an MLX affine matrix the
    /// prompt product runs ([`Self::mpp_gemm_serves`]) in K groups (a split past one: `nax_affine_gemm_b*`, never the
    /// one-accumulator product), of `branches · hidden` rows over the read's `rows` tokens, four branches of whole
    /// 16-column tiles.
    #[must_use]
    pub(crate) fn mix_read_product_serves(
        &self,
        shape: GemmShape,
        read: crate::stream_shape::StreamReadShape,
    ) -> bool {
        self.mpp_gemm_serves(
            shape.matrix().format(),
            shape.tokens(),
            shape.matrix().columns(),
        ) && self.mix_read_folds(shape, read)
    }

    /// [`Self::mix_read_product_serves`] on the bf16 road, at any number of rows ([`Self::mpp_bf16_serves`]).
    pub(crate) fn mix_read_product_serves_bf16(
        &self,
        shape: GemmShape,
        read: crate::stream_shape::StreamReadShape,
    ) -> bool {
        self.mpp_bf16_serves(
            shape.matrix().format(),
            shape.tokens(),
            shape.matrix().columns(),
        ) && self.mix_read_folds(shape, read)
    }

    /// **Whether the bf16 activation road's products serve `format` over `tokens` rows** (ADR-0050 amendment of
    /// 2026-12-13): [`Self::mpp_gemm_serves`] without its prompt-size floor, since the road runs every prompt row in the
    /// one product whatever its pass's width (the tile of 64 rows is cut at the pass's rows).
    #[must_use]
    pub fn mpp_bf16_serves(&self, format: BlockFormat, tokens: u32, columns: u32) -> bool {
        tokens >= 1 && self.mpp_gemm_serves(format, tokens.max(MPP_MIN_TOKENS), columns)
    }

    /// The fold's own conditions on the read ([`mix_read_folds_at`] at this set's split of the matrix).
    fn mix_read_folds(&self, shape: GemmShape, read: crate::stream_shape::StreamReadShape) -> bool {
        mix_read_folds_at(shape, read, self.product_split_of(shape.matrix()))
    }

    /// Copies `source` into `cache` at the shape's rows.
    pub fn kv_append_f32<'a>(
        &'a self,
        shape: AppendShape,
        source: impl KernelInput<'a>,
        cache: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("source", source.byte_len(), shape.source_bytes())?;
        at_least("cache", cache.byte_len(), shape.cache_bytes())?;
        let threads = ELEMENTWISE_THREADS.min(self.kv_append_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.kv_append_f32,
            vec![
                source.bind(),
                cache.bind(),
                MetalBinding::Inline(words(&shape.words())),
            ],
            [(shape.count() as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// `values[r][e] *= 1 / (1 + exp(-gate[r * gate_stride + e]))`, in place.
    pub fn sigmoid_gate_f32<'a>(
        &'a self,
        shape: GateShape,
        gate: impl KernelInput<'a>,
        values: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("gate", gate.byte_len(), shape.gate_bytes())?;
        at_least("values", values.byte_len(), shape.value_bytes())?;
        let threads = ELEMENTWISE_THREADS.min(self.sigmoid_gate_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.sigmoid_gate_f32,
            vec![
                gate.bind(),
                values.bind(),
                MetalBinding::Inline(words(&[shape.count(), shape.width(), shape.gate_stride()])),
            ],
            [(shape.count() as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// [`Self::sigmoid_gate_f32`] with each gated value's rounding to half written to `copy` too (`sigmoid_gate_f16`, the
    /// bits `f32_to_f16` gives it: the operand of the product after it on the matrix units).
    pub(crate) fn sigmoid_gate_f16<'a>(
        &'a self,
        shape: GateShape,
        gate: impl KernelInput<'a>,
        values: impl KernelOutput<'a>,
        copy: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("gate", gate.byte_len(), shape.gate_bytes())?;
        at_least("values", values.byte_len(), shape.value_bytes())?;
        at_least("copy", copy.byte_len(), shape.value_bytes() / 2)?;
        let threads = ELEMENTWISE_THREADS.min(self.sigmoid_gate_f16.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.sigmoid_gate_f16,
            vec![
                gate.bind(),
                values.bind(),
                copy.bind(),
                MetalBinding::Inline(words(&[shape.count(), shape.width(), shape.gate_stride()])),
            ],
            [(shape.count() as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// Divides every row of `values` by its length, clamped from below by epsilon, in place.
    pub fn l2_norm_f32<'a>(
        &'a self,
        shape: L2NormShape,
        values: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("values", values.byte_len(), shape.bytes())?;
        let threads = fixed_threads(&self.l2_norm_f32, L2_NORM_ROWS_PER_THREADGROUP * SIMD_WIDTH)?;
        Ok(MetalDispatch::checked(
            &self.l2_norm_f32,
            vec![
                values.bind(),
                MetalBinding::Inline(words(&[
                    shape.rows(),
                    shape.width(),
                    shape.epsilon().to_bits(),
                    shape.group_rows(),
                    shape.group_stride(),
                ])),
            ],
            [
                (shape.rows() as usize).div_ceil(L2_NORM_ROWS_PER_THREADGROUP),
                1,
                1,
            ],
            [threads, 1, 1],
        ))
    }

    /// Causal convolution of `input`'s rows through SiLU into `output`, carrying the window in
    /// `history` across calls; a thread answers one channel's [`CONV_TOKEN_BLOCK`] tokens.
    pub fn causal_conv_silu_f32<'a>(
        &'a self,
        shape: ConvShape,
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        history: impl KernelOutput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("input", input.byte_len(), shape.rows_bytes())?;
        at_least("weight", weight.byte_len(), shape.weight_bytes())?;
        at_least("history", history.byte_len(), shape.history_bytes())?;
        at_least("output", output.byte_len(), shape.rows_bytes())?;
        let threads =
            ELEMENTWISE_THREADS.min(self.causal_conv_silu_f32.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.causal_conv_silu_f32,
            vec![
                input.bind(),
                weight.bind(),
                history.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[shape.tokens(), shape.channels(), shape.kernel()])),
            ],
            [
                (shape.channels() as usize).div_ceil(threads),
                (shape.tokens() as usize).div_ceil(CONV_TOKEN_BLOCK),
                1,
            ],
            [threads, 1, 1],
        ))
    }

    /// **A Gated DeltaNet layer's prework in one launch** ([`PreworkShape`]): [`Self::causal_conv_silu_f32`] of `input`
    /// into `output`, the window carried in `history`, then [`Self::l2_norm_f32`] of every row's first normed heads,
    /// word for word the two launches; a SIMD group answers one head's [`CONV_TOKEN_BLOCK`] tokens.
    pub fn gdn_prework_f32<'a>(
        &'a self,
        shape: PreworkShape,
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        history: impl KernelOutput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let conv = shape.conv();
        at_least("input", input.byte_len(), conv.rows_bytes())?;
        at_least("weight", weight.byte_len(), conv.weight_bytes())?;
        at_least("history", history.byte_len(), conv.history_bytes())?;
        at_least("output", output.byte_len(), conv.rows_bytes())?;
        let threads = fixed_threads(
            &self.gdn_prework_f32,
            PREWORK_HEADS_PER_THREADGROUP * SIMD_WIDTH,
        )?;
        Ok(MetalDispatch::checked(
            &self.gdn_prework_f32,
            vec![
                input.bind(),
                weight.bind(),
                history.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    conv.tokens(),
                    conv.channels(),
                    conv.kernel(),
                    shape.width(),
                    shape.normed_heads(),
                    shape.epsilon().to_bits(),
                ])),
            ],
            [
                shape
                    .items(CONV_TOKEN_BLOCK as u32)
                    .div_ceil(PREWORK_HEADS_PER_THREADGROUP),
                1,
                1,
            ],
            [threads, 1, 1],
        ))
    }

    /// **The bf16 activation road's dispatches** (ADR-0050 amendment of 2026-12-13): each the `f32` dispatch of its stem
    /// over bf16 rows, a bf16 buffer half the `f32` bytes, every sum `f32`.
    ///
    /// [`Self::rms_norm_f32`] of bf16 rows into `f32` ones (`rms_norm_bf16_f32`).
    pub(crate) fn rms_norm_bf16_f32<'a>(
        &'a self,
        shape: RmsNormShape,
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("input", input.byte_len(), shape.input_bytes() / 2)?;
        at_least("weight", weight.byte_len(), shape.weight_bytes())?;
        at_least("output", output.byte_len(), shape.matrix_bytes())?;
        let pipeline = &self.bf16.rms_norm_f32;
        let threads = RMS_NORM_THREADS.min(pipeline.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                input.bind(),
                weight.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    shape.columns(),
                    shape.epsilon().to_bits(),
                    shape.input_stride(),
                ])),
            ],
            [shape.rows() as usize, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// [`Self::gated_silu_f32`] over bf16 rows (`gated_silu_bf16`).
    pub(crate) fn gated_silu_bf16<'a>(
        &'a self,
        shape: ElementwiseShape,
        gate: impl KernelInput<'a>,
        up: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let pipeline = &self.bf16.gated_silu;
        at_least("gate", gate.byte_len(), shape.bytes() / 2)?;
        at_least("up", up.byte_len(), shape.bytes() / 2)?;
        at_least("output", output.byte_len(), shape.bytes() / 2)?;
        let threads = ELEMENTWISE_THREADS.min(pipeline.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                gate.bind(),
                up.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[shape.count()])),
            ],
            [(shape.count() as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// [`Self::sigmoid_gate_f16`] on the bf16 road (`sigmoid_gate_bf16`): bf16 gates, the `f32` values gated in place,
    /// each one's bf16 rounding written to `copy`.
    pub(crate) fn sigmoid_gate_bf16<'a>(
        &'a self,
        shape: GateShape,
        gate: impl KernelInput<'a>,
        values: impl KernelOutput<'a>,
        copy: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let pipeline = &self.bf16.sigmoid_gate;
        at_least("gate", gate.byte_len(), shape.gate_bytes() / 2)?;
        at_least("values", values.byte_len(), shape.value_bytes())?;
        at_least("copy", copy.byte_len(), shape.value_bytes() / 2)?;
        let threads = ELEMENTWISE_THREADS.min(pipeline.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                gate.bind(),
                values.bind(),
                copy.bind(),
                MetalBinding::Inline(words(&[shape.count(), shape.width(), shape.gate_stride()])),
            ],
            [(shape.count() as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// [`Self::gdn_prework_f32`] over bf16 rows (`gdn_prework_bf16`): the window, a seat's record, `f32` as ever.
    pub(crate) fn gdn_prework_bf16<'a>(
        &'a self,
        shape: PreworkShape,
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        history: impl KernelOutput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let conv = shape.conv();
        let pipeline = &self.bf16.gdn_prework;
        at_least("input", input.byte_len(), conv.rows_bytes() / 2)?;
        at_least("weight", weight.byte_len(), conv.weight_bytes())?;
        at_least("history", history.byte_len(), conv.history_bytes())?;
        at_least("output", output.byte_len(), conv.rows_bytes() / 2)?;
        let threads = fixed_threads(pipeline, PREWORK_HEADS_PER_THREADGROUP * SIMD_WIDTH)?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                input.bind(),
                weight.bind(),
                history.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    conv.tokens(),
                    conv.channels(),
                    conv.kernel(),
                    shape.width(),
                    shape.normed_heads(),
                    shape.epsilon().to_bits(),
                ])),
            ],
            [
                shape
                    .items(CONV_TOKEN_BLOCK as u32)
                    .div_ceil(PREWORK_HEADS_PER_THREADGROUP),
                1,
                1,
            ],
            [threads, 1, 1],
        ))
    }

    /// The prompt pass's delta rule on the bf16 road (`gated_delta_w128_bf16`): [`Self::gated_delta_lanes`]'s pipelined
    /// kernel over bf16 rows and gates, its output bf16 and its state `f32` (oMLX's, ADR-0050 amendment of 2026-12-13).
    /// Refused for another width or a half state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gated_delta_bf16<'a>(
        &'a self,
        shape: DeltaShape,
        mixed: impl KernelInput<'a>,
        alpha: impl KernelInput<'a>,
        beta: impl KernelInput<'a>,
        dt_bias: impl KernelInput<'a>,
        decay_scale: impl KernelInput<'a>,
        state: impl KernelOutput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.width() != 128 || self.state_is_half(128) {
            return Err(MetalError::InvalidShape {
                kernel: "gated_delta_w128_bf16",
                reason: format!(
                    "width {} or a half state (the bf16 road's delta rule is the width-128 `f32` state's)",
                    shape.width()
                ),
            });
        }
        at_least("mixed", mixed.byte_len(), shape.mixed_bytes() / 2)?;
        at_least("alpha", alpha.byte_len(), shape.gate_bytes() / 2)?;
        at_least("beta", beta.byte_len(), shape.gate_bytes() / 2)?;
        at_least("dt_bias", dt_bias.byte_len(), shape.head_bytes())?;
        at_least("decay_scale", decay_scale.byte_len(), shape.head_bytes())?;
        at_least("state", state.byte_len(), shape.state_bytes())?;
        at_least("output", output.byte_len(), shape.output_bytes() / 2)?;
        Ok(Self::delta_lanes_dispatch(
            &self.bf16.gated_delta_w128,
            shape,
            [mixed.bind(), alpha.bind(), beta.bind()],
            [
                dt_bias.bind(),
                decay_scale.bind(),
                state.bind(),
                output.bind(),
            ],
        ))
    }

    /// [`Self::kv_append_paged`] of bf16 rows into a half pool (`kv_append_paged_bf16_f16`): each value rounded to half
    /// once from its exact widening. Refused for an FP8 pool.
    pub(crate) fn kv_append_paged_bf16<'a>(
        &'a self,
        shape: PagedAppendShape,
        plane: KvPlane,
        source: impl KernelInput<'a>,
        table: impl KernelInput<'a>,
        cache: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let paging = shape.paging();
        if !matches!(paging.format(), KvCacheFormat::Half) {
            return Err(MetalError::InvalidShape {
                kernel: "kv_append_paged_bf16_f16",
                reason: "the bf16 road appends to a half pool only".to_owned(),
            });
        }
        paging.admit_table(table.host_bytes(), shape.positions())?;
        at_least("source", source.byte_len(), shape.source_bytes() / 2)?;
        at_least(
            "cache",
            cache.byte_len(),
            match plane {
                KvPlane::Key => paging.key_cache_bytes(),
                KvPlane::Value => paging.value_cache_bytes(),
            },
        )?;
        let pipeline = &self.bf16.kv_append_paged_f16;
        let count = shape.count();
        let threads = ELEMENTWISE_THREADS.min(pipeline.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                source.bind(),
                table.bind(),
                cache.bind(),
                MetalBinding::Inline(words(&[
                    count,
                    paging.row_elements(),
                    shape.first_position(),
                    paging.block_positions(),
                ])),
            ],
            [(count as usize).div_ceil(8).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// [`Self::gather_rows_f32`] of an MLX affine table into bf16 rows (`affine_rows_bf16`, each the `f32` row's one
    /// rounding): the bf16 road's stream.
    pub(crate) fn gather_rows_bf16<'a>(
        &'a self,
        shape: GatherShape,
        table: impl KernelInput<'a>,
        tokens: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if !matches!(shape.format(), BlockFormat::Affine(_)) {
            return Err(MetalError::InvalidShape {
                kernel: "affine_rows_bf16",
                reason: format!("{:?} is no affine table", shape.format()),
            });
        }
        at_least("table", table.byte_len(), shape.table_bytes())?;
        at_least("tokens", tokens.byte_len(), shape.token_bytes())?;
        at_least("output", output.byte_len(), shape.output_bytes() / 2)?;
        if let Some(token) = tokens.host_bytes()[..shape.token_bytes()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .find(|token| *token >= shape.vocabulary())
        {
            return Err(MetalError::InvalidShape {
                kernel: "affine_rows_bf16",
                reason: format!(
                    "token {token} is outside a {}-row vocabulary",
                    shape.vocabulary()
                ),
            });
        }
        let pipeline = &self.bf16.affine_rows;
        let mut parameters = vec![
            shape.tokens(),
            shape.blocks_per_row(),
            shape.vocabulary(),
            shape.group_shift(),
        ];
        parameters.extend(affine_setting(shape.format()));
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                table.bind(),
                tokens.bind(),
                output.bind(),
                MetalBinding::Inline(words(&parameters)),
            ],
            [shape.tokens() as usize, 1, 1],
            [fixed_threads(pipeline, GATHER_THREADS)?, 1, 1],
        ))
    }

    /// `count` bf16 values widened exactly into `f32` ones (`widen_bf16_f32`).
    pub(crate) fn widen_bf16_f32<'a>(
        &'a self,
        count: u32,
        source: impl KernelInput<'a>,
        destination: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("source", source.byte_len(), count as usize * 2)?;
        at_least("destination", destination.byte_len(), count as usize * 4)?;
        let pipeline = &self.bf16.widen_f32;
        let threads = ELEMENTWISE_THREADS.min(pipeline.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                source.bind(),
                destination.bind(),
                MetalBinding::Inline(words(&[count])),
            ],
            [(count as usize).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// Selects whether a recurrent state of heads of 128 is kept in half (the default) or in float: the Stream
    /// program's bf16 road keeps it in float, as oMLX does (`SeatPlan::recurrent_state_f32`, ADR-0050 amendment of
    /// 2026-12-13), and the tests compare both.
    pub(crate) fn set_recurrent_state_half(&mut self, half: bool) {
        self.state_f16 = half;
    }

    /// Whether a recurrent state of heads this wide is kept in half between calls (width 128; any
    /// other width keeps float).
    #[must_use]
    pub fn state_is_half(&self, width: u32) -> bool {
        self.state_f16 && crate::placement::recurrent_state_is_half(width)
    }

    /// The gated delta rule over the shape's tokens, updating `state` in place: for heads of 128, a pass of at most
    /// [`DELTA_PARTS_MOST_TOKENS`] rows on [`Self::gated_delta_parts`] and every other on [`Self::gated_delta_lanes`]
    /// (the same bytes either way, half or `f32` state); any other width on `gated_delta_f32`, four threads a column of
    /// a `f32` state.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_f32<'a>(
        &'a self,
        shape: DeltaShape,
        mixed: impl KernelInput<'a>,
        alpha: impl KernelInput<'a>,
        beta: impl KernelInput<'a>,
        dt_bias: impl KernelInput<'a>,
        decay_scale: impl KernelInput<'a>,
        state: impl KernelOutput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.width() == 128 {
            return if shape.tokens() <= DELTA_PARTS_MOST_TOKENS {
                self.gated_delta_parts(
                    shape,
                    mixed,
                    alpha,
                    beta,
                    dt_bias,
                    decay_scale,
                    state,
                    output,
                )
            } else {
                self.gated_delta_lanes(
                    shape,
                    mixed,
                    alpha,
                    beta,
                    dt_bias,
                    decay_scale,
                    state,
                    output,
                )
            };
        }
        at_least("mixed", mixed.byte_len(), shape.mixed_bytes())?;
        at_least("alpha", alpha.byte_len(), shape.gate_bytes())?;
        at_least("beta", beta.byte_len(), shape.gate_bytes())?;
        at_least("dt_bias", dt_bias.byte_len(), shape.head_bytes())?;
        at_least("decay_scale", decay_scale.byte_len(), shape.head_bytes())?;
        at_least("state", state.byte_len(), shape.state_bytes())?;
        at_least("output", output.byte_len(), shape.output_bytes())?;
        let pipeline = &self.gated_delta_f32;
        let threads = fixed_threads(
            pipeline,
            (shape.width() as usize * DELTA_SPLIT).next_multiple_of(SIMD_WIDTH),
        )?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                mixed.bind(),
                alpha.bind(),
                beta.bind(),
                dt_bias.bind(),
                decay_scale.bind(),
                state.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    shape.tokens(),
                    shape.key_heads(),
                    shape.value_heads(),
                    shape.width(),
                    shape.query_scale().to_bits(),
                    1,
                    u32::from(shape.order() == ValueHeadOrder::Grouped),
                ])),
            ],
            [shape.value_heads() as usize, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The width-128 delta rule, pipelined** (`gated_delta_w128_h16` or `gated_delta_w128_f32` by the state, oMLX's
    /// `gated_delta_pipelined`): eight lanes a value column, a threadgroup a head's 16-column block, its tokens staged
    /// sixteen at a time. Refused for another width.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gated_delta_lanes<'a>(
        &'a self,
        shape: DeltaShape,
        mixed: impl KernelInput<'a>,
        alpha: impl KernelInput<'a>,
        beta: impl KernelInput<'a>,
        dt_bias: impl KernelInput<'a>,
        decay_scale: impl KernelInput<'a>,
        state: impl KernelOutput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.width() != 128 {
            return Err(MetalError::InvalidShape {
                kernel: "gated_delta_w128_f32",
                reason: format!(
                    "width {} (the pipelined eight-lane kernel is the width-128 state's)",
                    shape.width()
                ),
            });
        }
        let half = self.state_is_half(128);
        at_least("mixed", mixed.byte_len(), shape.mixed_bytes())?;
        at_least("alpha", alpha.byte_len(), shape.gate_bytes())?;
        at_least("beta", beta.byte_len(), shape.gate_bytes())?;
        at_least("dt_bias", dt_bias.byte_len(), shape.head_bytes())?;
        at_least("decay_scale", decay_scale.byte_len(), shape.head_bytes())?;
        at_least(
            "state",
            state.byte_len(),
            shape.state_bytes() / if half { 2 } else { 1 },
        )?;
        at_least("output", output.byte_len(), shape.output_bytes())?;
        Ok(Self::delta_lanes_dispatch(
            if half {
                &self.gated_delta_w128_h16
            } else {
                &self.gated_delta_w128_f32
            },
            shape,
            [mixed.bind(), alpha.bind(), beta.bind()],
            [
                dt_bias.bind(),
                decay_scale.bind(),
                state.bind(),
                output.bind(),
            ],
        ))
    }

    /// The pipelined kernel's dispatch: a threadgroup of `DELTA_LANE_COLUMNS` columns' eight lanes a head's block, the
    /// grid's second dimension the head's blocks.
    fn delta_lanes_dispatch<'a>(
        pipeline: &'a MetalPipeline,
        shape: DeltaShape,
        rows: [MetalBinding<'a>; 3],
        rest: [MetalBinding<'a>; 4],
    ) -> MetalDispatch<'a> {
        let blocks = 128 / DELTA_LANE_COLUMNS;
        let mut bindings: Vec<MetalBinding<'a>> = rows.into_iter().chain(rest).collect();
        bindings.push(MetalBinding::Inline(words(&[
            shape.tokens(),
            shape.key_heads(),
            shape.value_heads(),
            shape.width(),
            shape.query_scale().to_bits(),
            blocks as u32,
            u32::from(shape.order() == ValueHeadOrder::Grouped),
        ])));
        MetalDispatch::checked(
            pipeline,
            bindings,
            [shape.value_heads() as usize, blocks, 1],
            [DELTA_LANE_COLUMNS * DELTA_LANES, 1, 1],
        )
    }

    /// **The width-128 delta rule with a column's parts on SIMD groups** (`gated_delta_w128_h16_parts` or
    /// `gated_delta_w128_f32_parts` by the state, a threadgroup a head's 32-column block): the bytes of
    /// [`Self::gated_delta_lanes`]. Refused for another width.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gated_delta_parts<'a>(
        &'a self,
        shape: DeltaShape,
        mixed: impl KernelInput<'a>,
        alpha: impl KernelInput<'a>,
        beta: impl KernelInput<'a>,
        dt_bias: impl KernelInput<'a>,
        decay_scale: impl KernelInput<'a>,
        state: impl KernelOutput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.width() != 128 {
            return Err(MetalError::InvalidShape {
                kernel: "gated_delta_w128_f32_parts",
                reason: format!(
                    "width {} (the parts kernels are the width-128 state's)",
                    shape.width()
                ),
            });
        }
        let half = self.state_is_half(128);
        at_least("mixed", mixed.byte_len(), shape.mixed_bytes())?;
        at_least("alpha", alpha.byte_len(), shape.gate_bytes())?;
        at_least("beta", beta.byte_len(), shape.gate_bytes())?;
        at_least("dt_bias", dt_bias.byte_len(), shape.head_bytes())?;
        at_least("decay_scale", decay_scale.byte_len(), shape.head_bytes())?;
        at_least(
            "state",
            state.byte_len(),
            shape.state_bytes() / if half { 2 } else { 1 },
        )?;
        at_least("output", output.byte_len(), shape.output_bytes())?;
        let pipeline = if half {
            &self.gated_delta_w128_h16_parts
        } else {
            &self.gated_delta_w128_f32_parts
        };
        let threads = fixed_threads(pipeline, DELTA_LANES * SIMD_WIDTH)?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                mixed.bind(),
                alpha.bind(),
                beta.bind(),
                dt_bias.bind(),
                decay_scale.bind(),
                state.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    shape.tokens(),
                    shape.key_heads(),
                    shape.value_heads(),
                    shape.width(),
                    shape.query_scale().to_bits(),
                    // the head's 32-column blocks, the grid's second dimension
                    (128 / SIMD_WIDTH) as u32,
                    u32::from(shape.order() == ValueHeadOrder::Grouped),
                ])),
            ],
            [shape.value_heads() as usize, 128 / SIMD_WIDTH, 1],
            [threads, 1, 1],
        ))
    }
}

/// The W8A8 block product's index of `format` over `columns` (`Q4_0`, `Q4_K`, `Q6_K`, affine), or `None` where it has none.
pub(crate) fn i8_block_format(format: BlockFormat, columns: u32) -> Option<usize> {
    match format {
        BlockFormat::Q40 if columns.is_multiple_of(256) => Some(0),
        BlockFormat::Q4K if columns.is_multiple_of(256) => Some(1),
        BlockFormat::Q6K if columns.is_multiple_of(256) => Some(2),
        BlockFormat::Affine(setting)
            if columns.is_multiple_of(128)
                && setting.group() >= 32
                && 128 % setting.group() == 0 =>
        {
            Some(3)
        }
        _ => None,
    }
}

/// `(bits, group, header)` of an affine format ([`affine_header`]), zero for every other.
fn affine_setting(format: BlockFormat) -> [u32; 3] {
    match format {
        BlockFormat::Affine(setting) => [
            setting.bits(),
            setting.group() as u32,
            affine_header(setting),
        ],
        _ => [0, 0, 0],
    }
}

pub(crate) use crate::stream_shape::affine_header;

/// A kernel written for exactly `threads` threads per threadgroup, refused when its pipeline
/// cannot run that many, so the refusal comes when the dispatch is made rather than at `run`.
fn fixed_threads(pipeline: &MetalPipeline, threads: usize) -> Result<usize, MetalError> {
    let maximum = pipeline.max_threads_per_threadgroup();
    if threads > maximum {
        return Err(MetalError::InvalidThreadgroup {
            requested: threads,
            maximum,
        });
    }
    Ok(threads)
}

fn at_least(argument: &'static str, actual: usize, needed: usize) -> Result<(), MetalError> {
    if actual < needed {
        return Err(MetalError::BufferTooSmall {
            argument,
            needed,
            actual,
        });
    }
    Ok(())
}

/// A parameter struct of 32-bit fields, as the kernels declare them, in the device's byte order.
fn words(fields: &[u32]) -> Vec<u8> {
    fields
        .iter()
        .flat_map(|field| field.to_le_bytes())
        .collect()
}

#[cfg(test)]
mod token_tile_tests {
    use super::{MPP_TOKENS_TILE, MPP_TOKENS_TILE_NARROW, token_tile_for};
    use crate::shape::BlockFormat;

    /// The wave model's points as they were before the format mattered: the Q8 step, outside the
    /// short cheap products, so the columns do not move them.
    fn tile(cores: usize, rows: usize, tokens: usize) -> usize {
        token_tile_for(cores, BlockFormat::Q8Step, rows, 5_120, tokens)
    }

    /// The two measured points of the tie rule (forced tiles, TF-P02-104): ties go narrow at 10 cores
    /// (M4: 2,048 rows at 512 and 640 tokens, 512 rows at 513-640) and wide at 40 cores (M5 Max: 5,120
    /// rows at 640 tokens, 512 rows at 513), and a clear gain goes narrow on both.
    #[test]
    fn the_tile_tie_goes_by_the_core_count() {
        assert_eq!(tile(10, 2_048, 512), MPP_TOKENS_TILE_NARROW);
        assert_eq!(tile(10, 2_048, 640), MPP_TOKENS_TILE_NARROW);
        assert_eq!(tile(10, 512, 513), MPP_TOKENS_TILE_NARROW);
        assert_eq!(tile(40, 5_120, 640), MPP_TOKENS_TILE);
        assert_eq!(tile(40, 512, 513), MPP_TOKENS_TILE);
        assert_eq!(tile(40, 5_120, 513), MPP_TOKENS_TILE_NARROW);
        assert_eq!(tile(10, 5_120, 513), MPP_TOKENS_TILE_NARROW);
    }

    /// The thresholds, from the wave model: a tie (rows 128, tokens 641: 128 vs 128) goes narrow up
    /// to 16 cores and wide above; a near gain (rows 1600, tokens 1089) is narrow at 16 (tie rule)
    /// and wide at 17; a clear gain (rows 64, tokens 33) is narrow everywhere; exactly 5 % (cores 20,
    /// rows 2944, tokens 1025: 2560 x 105 == 2688 x 100) stays wide because the comparison is strict.
    #[test]
    fn the_tile_thresholds_hold() {
        for cores in [17, 20] {
            assert_eq!(tile(cores, 128, 641), MPP_TOKENS_TILE, "{cores}");
        }
        assert_eq!(tile(16, 128, 641), MPP_TOKENS_TILE_NARROW);
        assert_eq!(tile(16, 1_600, 1_089), MPP_TOKENS_TILE_NARROW);
        assert_eq!(tile(17, 1_600, 1_089), MPP_TOKENS_TILE);
        for cores in [16, 40] {
            assert_eq!(tile(cores, 64, 33), MPP_TOKENS_TILE_NARROW);
        }
        assert_eq!(tile(20, 2_944, 1_025), MPP_TOKENS_TILE);
    }

    /// **A long Q4_K pass takes the narrow tile above 16 cores** (`MPP_LONG_PASS_COLUMNS`): Qwen3-Reranker 4B's o and
    /// down shapes and the 27B's 17,408 columns at 4,096 to 8,192 rows; the Q8 step, BF16 and Q6_K, which the band left
    /// no faster in the narrow tile, and Q4_K below 4,096 columns or 4,096 rows or at 16 cores or fewer, take the wave
    /// model's tile.
    #[test]
    fn a_long_pass_takes_the_narrow_tile_on_many_cores() {
        let wave = |cores: usize, rows: usize, tokens: usize| {
            let row_tiles = rows.div_ceil(super::MPP_ROWS_TILE);
            let cost = |tile: usize| (row_tiles * tokens.div_ceil(tile)).div_ceil(cores) * tile;
            (cost(MPP_TOKENS_TILE_NARROW), cost(MPP_TOKENS_TILE))
        };
        for (rows, columns) in [(2_560, 4_096), (2_560, 9_728), (5_120, 17_408)] {
            for tokens in [4_096, 8_100, 8_192] {
                assert_eq!(
                    token_tile_for(40, BlockFormat::Q4K, rows, columns, tokens),
                    MPP_TOKENS_TILE_NARROW,
                    "Q4K {tokens}x{rows}x{columns}"
                );
                for format in [BlockFormat::Q8Step, BlockFormat::Bf16, BlockFormat::Q6K] {
                    assert_eq!(
                        token_tile_for(40, format, rows, columns, tokens),
                        token_tile_for(40, format, rows, 2_560, tokens),
                        "{format:?} {tokens}x{rows}x{columns}: the wave model's tile"
                    );
                }
            }
        }
        // the reranker's o and down, where the band made the wide tile the faster: the wave model ties there and keeps it
        assert_eq!(wave(40, 2_560, 8_192).0, wave(40, 2_560, 8_192).1);
        assert_eq!(
            token_tile_for(40, BlockFormat::Bf16, 2_560, 9_728, 8_192),
            MPP_TOKENS_TILE
        );
        // (6,144 columns: past the short cheap products', `MPP_SHORT_PRODUCT_COLUMNS`)
        assert_eq!(
            token_tile_for(40, BlockFormat::Q4K, 2_560, 9_728, 2_048),
            token_tile_for(40, BlockFormat::Q4K, 2_560, 6_144, 2_048)
        );
        assert_eq!(
            token_tile_for(16, BlockFormat::Q4K, 2_560, 9_728, 8_192),
            token_tile_for(16, BlockFormat::Q4K, 2_560, 6_144, 8_192)
        );
    }

    /// **A tall `Q4_0` pass takes the narrow tile above 16 cores** ([`tall_q4_0_pass`]): from 1,536 weight rows over 256
    /// to 1,024 token rows, where the wave model ties to the wide one; 512 rows, a pass past 1,024 token rows, another
    /// format and few cores keep the model.
    #[test]
    fn a_tall_q4_0_pass_takes_the_narrow_tile_on_many_cores() {
        let wave = |cores: usize, format: BlockFormat, rows: usize, tokens: usize| {
            token_tile_for(cores, format, rows, 1_536, tokens)
        };
        for rows in [1_536, 2_048, 6_144, 12_288] {
            for tokens in [256, 512, 1_024] {
                assert_eq!(
                    wave(40, BlockFormat::Q40, rows, tokens),
                    MPP_TOKENS_TILE_NARROW,
                    "Q40 {tokens}x{rows}"
                );
            }
        }
        // where the model gave the wide tile and the rule takes the narrow one: the measured ties
        assert_eq!(wave(40, BlockFormat::Q6K, 6_144, 512), MPP_TOKENS_TILE);
        assert_eq!(wave(40, BlockFormat::Q6K, 1_536, 1_024), MPP_TOKENS_TILE);
        assert_eq!(wave(40, BlockFormat::Q6K, 2_048, 256), MPP_TOKENS_TILE);
        // 512 rows, a pass past 1,024 token rows and few cores keep the model
        assert_eq!(wave(40, BlockFormat::Q40, 512, 512), MPP_TOKENS_TILE);
        assert_eq!(
            wave(40, BlockFormat::Q40, 6_144, 2_048),
            wave(40, BlockFormat::Q6K, 6_144, 2_048)
        );
        assert_eq!(
            wave(10, BlockFormat::Q40, 6_144, 512),
            wave(10, BlockFormat::Q6K, 6_144, 512)
        );
    }

    /// **A short cheap product takes the narrow tile above 16 cores wherever it is modelled no slower**
    /// (the M5 Max scan of 2026-11-13, `MPP_SHORT_PRODUCT_COLUMNS`): the 27B's Q4_K products of 5,120
    /// columns at a pass of 256 tokens (ties), Q4_K and Q5_K of 4,096 and Q4_K of 2,560 columns (gains
    /// under the margin) and MXFP4 alike; Q6_K, BF16 and the Q8 step keep the wide tile at the same tie,
    /// as does Q4_K past 5,120 columns and below 2,560 (the 2026-11-05 scan's 2,048 x 512 at 640 tokens);
    /// a clear gain still goes narrow whatever the format.
    #[test]
    fn a_short_cheap_products_tie_goes_narrow_on_many_cores() {
        for rows in [17_408, 12_288, 10_240, 6_144, 1_024] {
            assert_eq!(
                token_tile_for(40, BlockFormat::Q4K, rows, 5_120, 256),
                MPP_TOKENS_TILE_NARROW,
                "{rows}"
            );
        }
        assert_eq!(
            token_tile_for(40, BlockFormat::Q4K, 14_336, 4_096, 256),
            MPP_TOKENS_TILE_NARROW
        );
        assert_eq!(
            token_tile_for(40, BlockFormat::Q5K, 14_336, 4_096, 256),
            MPP_TOKENS_TILE_NARROW
        );
        assert_eq!(
            token_tile_for(40, BlockFormat::Q4K, 9_216, 2_560, 256),
            MPP_TOKENS_TILE_NARROW
        );
        assert_eq!(
            token_tile_for(40, BlockFormat::Q4K, 2_048, 512, 640),
            MPP_TOKENS_TILE
        );
        assert_eq!(
            token_tile_for(40, BlockFormat::Q4K, 512, 2_048, 640),
            MPP_TOKENS_TILE
        );
        assert_eq!(
            token_tile_for(40, BlockFormat::Mxfp4, 17_408, 5_120, 256),
            MPP_TOKENS_TILE_NARROW
        );
        for format in [BlockFormat::Q6K, BlockFormat::Bf16, BlockFormat::Q8Step] {
            assert_eq!(
                token_tile_for(40, format, 17_408, 5_120, 256),
                MPP_TOKENS_TILE,
                "{format:?}"
            );
        }
        assert_eq!(
            token_tile_for(40, BlockFormat::Q4K, 5_120, 6_144, 256),
            MPP_TOKENS_TILE
        );
        assert_eq!(
            token_tile_for(40, BlockFormat::Q4K, 5_120, 17_408, 256),
            MPP_TOKENS_TILE
        );
        assert_eq!(
            token_tile_for(40, BlockFormat::Q6K, 64, 17_408, 33),
            MPP_TOKENS_TILE_NARROW
        );
    }
}

/// **Refuses a part `[begin, end)` the kernels would misread** (ADR-0069 B3): a start inside a chunk, an end inside one
/// (but the span's end, `u32::MAX`), or an empty part, for the kernel named `kernel`.
///
/// # Errors
/// [`MetalError::InvalidShape`] naming the part.
fn admit_chunk_part((begin, end): (u32, u32), kernel: &'static str) -> Result<(), MetalError> {
    let chunk = ATTENTION_CHUNK_POSITIONS as u32;
    if !begin.is_multiple_of(chunk)
        || (end != u32::MAX && !end.is_multiple_of(chunk))
        || end <= begin
    {
        return Err(MetalError::InvalidShape {
            kernel,
            reason: format!("a part [{begin}, {end}) not of whole chunks of {chunk}"),
        });
    }
    Ok(())
}

/// **The carry Gemma 4's prompt walk keeps between two parts of a span** (`gemma4_attention_prompt`'s
/// `gemma4_prompt_carry`): each threadgroup's sixteen rows of each head, its four SIMD groups of 32 lanes, each lane four
/// floats and its group's quarter of the accumulation, an eighth of a head. One figure (`crate::shape`'s) for the
/// kernel's admission and for the stream window's price (`crate::pool_copies::stream_window_bytes`).
#[must_use]
pub const fn gemma4_prompt_carry_bytes(shape: Gemma4AttentionShape) -> usize {
    crate::shape::gemma4_prompt_carry_bytes(
        shape.query_heads() as usize,
        shape.tokens() as usize,
        shape.width() as usize,
    )
}

/// **A part of a seat's span the prompt's attention holds** (the kernels' `PromptPart`; ADR-0069 B3): the positions
/// `[chunk_begin, chunk_end)`, whole chunks of [`ATTENTION_CHUNK_POSITIONS`], and whether it is the span's first part
/// (its rows start from nothing) and its last (their output is written). Between two parts each SIMD group's lanes
/// carry their running maximum, sum and accumulation in a carry buffer ([`Self::carry_bytes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptPart {
    pub chunk_begin: u32,
    pub chunk_end: u32,
    pub flags: u32,
    pub token_groups: u32,
}

impl PromptPart {
    /// The part's rows start from nothing.
    pub const FIRST: u32 = 1;
    /// The part's rows write their output.
    pub const LAST: u32 = 2;

    /// **The whole span**, first and last: a resident dispatch.
    #[must_use]
    pub const fn whole(tokens: u32) -> Self {
        Self {
            chunk_begin: 0,
            chunk_end: u32::MAX,
            flags: Self::FIRST | Self::LAST,
            token_groups: tokens.div_ceil(16),
        }
    }

    /// **The part `[first, end)` of a span of `tokens` rows**, `is_first` and `is_last` as the stream plan's
    /// `SpanPart` says.
    #[must_use]
    pub const fn of(first: u32, end: u32, is_first: bool, is_last: bool, tokens: u32) -> Self {
        Self {
            chunk_begin: first,
            chunk_end: end,
            flags: if is_first { Self::FIRST } else { 0 } | if is_last { Self::LAST } else { 0 },
            token_groups: tokens.div_ceil(16),
        }
    }

    /// Whether this is the whole span (the carry is neither read nor written).
    #[must_use]
    pub const fn is_whole(&self) -> bool {
        self.chunk_begin == 0 && self.flags == Self::FIRST | Self::LAST
    }

    /// **Refuses a part of whole chunks of another row count**, for a kernel of `tokens` rows named `kernel`.
    ///
    /// # Errors
    /// [`MetalError::InvalidShape`] naming the part.
    pub fn admit_rows(&self, tokens: u32, kernel: &'static str) -> Result<(), MetalError> {
        admit_chunk_part((self.chunk_begin, self.chunk_end), kernel)?;
        if self.token_groups != tokens.div_ceil(16) {
            return Err(MetalError::InvalidShape {
                kernel,
                reason: format!(
                    "a part [{}, {}) of {} token groups for {tokens} rows",
                    self.chunk_begin, self.chunk_end, self.token_groups
                ),
            });
        }
        Ok(())
    }

    /// **The carry's bytes for `shape`**: each SIMD group of sixteen rows of each head, 32 lanes of four floats and
    /// half a head of accumulation.
    #[must_use]
    pub fn carry_bytes(shape: AttentionShape) -> usize {
        crate::shape::prompt_carry_bytes(
            shape.query_heads() as usize,
            shape.tokens() as usize,
            shape.width() as usize,
        )
    }

    /// **Refuses a part the kernel would misread**: a start inside a chunk, an end inside one (but the span's end), or
    /// a part of another row count.
    ///
    /// # Errors
    /// [`MetalError::InvalidShape`] naming the part.
    pub fn admit(&self, shape: AttentionShape) -> Result<(), MetalError> {
        self.admit_rows(shape.tokens(), "attention_prefill_paged")
    }
}

#[cfg(test)]
mod soft_cap_tests {
    /// **`soft_cap_rows_f32`'s constants are `tenta-tanh-f32`'s**: each `SOFT_CAP_TANH_*` constant of the kernel source
    /// is the binary32 bits of the definition's own (`tenta_numerics::TANH_F32_*`), in the definition's order, so the
    /// card's soft-cap cannot drift from the host's by a coefficient.
    #[test]
    fn soft_cap_constants_are_the_definitions() {
        let source = super::picks::PICK_SOURCE;
        let line = |name: &str| -> String {
            let at = source
                .find(&format!("constant uint {name}"))
                .unwrap_or_else(|| panic!("{name} is in the kernel source"));
            let end = source[at..].find(';').expect("the constant ends") + at;
            source[at..end].to_owned()
        };
        let words = |text: String| -> Vec<u32> {
            text.split(|c: char| !c.is_ascii_alphanumeric())
                .filter_map(|word| word.strip_prefix("0x"))
                .map(|word| {
                    u32::from_str_radix(word.trim_end_matches('u'), 16).expect("a hex word")
                })
                .collect()
        };
        assert_eq!(
            words(line("SOFT_CAP_TANH_SMALL")),
            [tenta_numerics::TANH_F32_SMALL_BITS]
        );
        assert_eq!(
            words(line("SOFT_CAP_TANH_NEAR ")),
            [tenta_numerics::TANH_F32_NEAR_BITS]
        );
        assert_eq!(
            words(line("SOFT_CAP_TANH_SATURATION")),
            [tenta_numerics::TANH_F32_SATURATION_BITS]
        );
        assert_eq!(
            words(line("SOFT_CAP_TANH_NEAR_COEFFICIENTS")),
            tenta_numerics::TANH_F32_NEAR_COEFFICIENTS
        );
        assert_eq!(
            words(line("SOFT_CAP_TANH_EXP_COEFFICIENTS")),
            tenta_numerics::TANH_F32_EXP_COEFFICIENTS
        );
        assert_eq!(
            words(line("SOFT_CAP_TANH_INV_LN2")),
            [tenta_numerics::TANH_F32_INV_LN2_BITS]
        );
        assert_eq!(
            words(line("SOFT_CAP_TANH_LN2_HI")),
            [tenta_numerics::TANH_F32_LN2_HI_BITS]
        );
        assert_eq!(
            words(line("SOFT_CAP_TANH_LN2_LO")),
            [tenta_numerics::TANH_F32_LN2_LO_BITS]
        );
        // the rounding shift of the far form, `1.5 * 2^23`
        assert!(source.contains("(h + 12582912.0f) - 12582912.0f"));
    }
}

#[cfg(test)]
mod partials_chunk_tests {
    /// **The placement prices the partials by the kernels' chunk**: `placement::PARTIALS_CHUNK_POSITIONS` is
    /// `ATTENTION_CHUNK_POSITIONS`, and a Gemma 4 shape's record covers as many positions.
    #[test]
    fn the_priced_partials_chunk_is_the_kernels() {
        assert_eq!(
            crate::placement::PARTIALS_CHUNK_POSITIONS,
            super::ATTENTION_CHUNK_POSITIONS as u64
        );
        let paging = crate::shape::KvPaging::new(512, 16, 64).expect("a paging");
        let shape = crate::shape::Gemma4AttentionShape::new(paging, (8, 1, 256), 1, 64, 0, None)
            .expect("a shape");
        assert_eq!(shape.chunks(), 2);
    }
}

#[cfg(test)]
mod selected_list_tests {
    use tenta_schedule::qsa;

    /// **The host's widest convolution is the kernels' window**: `MAX_CONV_KERNEL` (the taps `ConvShape` and the lone
    /// row's `lone_rows_conv` admit) is `CONV_MAX_KERNEL` of `kernels.metal`, the window `causal_conv_silu_f32` and
    /// `stream_lone_rows_conv_affine` hold, so no admitted tap lies past it.
    #[test]
    fn the_widest_convolution_is_the_kernels_window() {
        assert!(
            super::KERNEL_SOURCE.contains(&format!(
                "constant uint CONV_MAX_KERNEL = {};",
                crate::shape::MAX_CONV_KERNEL
            )),
            "CONV_MAX_KERNEL is MAX_CONV_KERNEL"
        );
    }

    /// **The most blocks a selected row's list holds** (`SELECTED_LIST_BLOCKS` of `kernels_mpp.metal`): the shared
    /// rule's budget and the open block. A mask that sets more writes its row NaN.
    const SELECTED_LIST_BLOCKS: usize = 513;

    /// **The shared rule never selects more blocks than a deep row's list holds**: `tenta_schedule::qsa::select_words`
    /// over the last positions of windows that are and are not multiples of 64, up to the served 135,168, under scores
    /// random, all equal, ascending, descending and not numbers, and a score row longer than the complete blocks, sets
    /// at most the budget and the open block, none past the row's own; the kernel's list (`SELECTED_LIST_BLOCKS` of
    /// `kernels_mpp.metal`) is that.
    #[test]
    fn the_rule_never_selects_more_than_the_list_holds() {
        assert!(
            super::MPP_SOURCE.contains(&format!(
                "constant uint SELECTED_LIST_BLOCKS = {SELECTED_LIST_BLOCKS};"
            )),
            "the kernel's list is SELECTED_LIST_BLOCKS"
        );
        assert_eq!(SELECTED_LIST_BLOCKS, qsa::BUDGET_BLOCKS + 1);
        let mut windows: Vec<usize> = (1..=2_112).step_by(37).collect();
        windows.extend((2_048..=135_168).step_by(4_096));
        windows.extend((2_048..=135_168).step_by(4_099));
        windows.extend([
            2_050, 2_051, 2_052, 2_053, 4_096, 4_097, 65_536, 65_601, 135_105, 135_167, 135_168,
        ]);
        let mut state = 0x9e37_79b9_u32;
        for window in windows {
            for position in window.saturating_sub(5)..window {
                let complete = qsa::visible_blocks(position);
                let attended = qsa::attended_blocks(position);
                let random: Vec<f32> = (0..complete + 3)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        (state % 2_001) as f32 / 100.0 - 10.0
                    })
                    .collect();
                let kinds: [Vec<f32>; 5] = [
                    random,
                    vec![1.0; complete],
                    (0..complete).map(|block| block as f32).collect(),
                    (0..complete).map(|block| -(block as f32)).collect(),
                    (0..complete)
                        .map(|block| {
                            if block % 2 == 0 {
                                f32::NAN
                            } else {
                                f32::INFINITY
                            }
                        })
                        .collect(),
                ];
                for (kind, scores) in kinds.iter().enumerate() {
                    let words = qsa::select_words(scores, position);
                    assert_eq!(words.len(), qsa::mask_words(attended));
                    let set: usize = words.iter().map(|word| word.count_ones() as usize).sum();
                    assert!(
                        set <= qsa::BUDGET_BLOCKS + 1,
                        "{set} blocks at {position} (scores of kind {kind})"
                    );
                    let past = (attended..words.len() * 32)
                        .any(|block| words[block / 32] >> (block % 32) & 1 == 1);
                    assert!(
                        !past,
                        "a block past the row at {position} (scores of kind {kind})"
                    );
                }
            }
        }
    }
}

/// Construct only for Nano, without changing the common kernel library.
pub struct NanoDelta {
    /// Without rows that wait, and with them.
    pipelines: [MetalPipeline; 2],
}

/// **The rows of a seat that wait for its state**, as a pass meets them: `waiting` of them run before its own rows, and
/// the state takes the first `stored` of all. Their rates lie in the plane `side` of the two behind `kept`'s start, and
/// those of the rows left waiting go to the other.
pub(crate) struct NanoDeltaWaits<'a> {
    pub(crate) waiting: u32,
    pub(crate) stored: u32,
    pub(crate) side: u32,
    pub(crate) kept: MetalViewMut<'a>,
}

impl NanoDelta {
    /// Compile the isolated Nano GDP library on this device.
    pub fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        let library = device.compile(concat!(
            include_str!("nano_correct.metal"),
            "\n",
            include_str!("nano_delta.metal")
        ))?;
        Ok(Self {
            pipelines: [
                device.pipeline_with(&library, "nano_delta_f32", &[0])?,
                device.pipeline_with(&library, "nano_delta_f32", &[1])?,
            ],
        })
    }

    /// Nano's three ordered corrections share a single decayed state per head.
    /// The rows are consecutive ones of the seat whose state it is.
    pub fn nano_delta_f32<'a>(
        &'a self,
        tokens: u32,
        heads: u32,
        mixed: impl KernelInput<'a>,
        rates: impl KernelInput<'a>,
        state: &'a mut MetalBuffer,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        self.advance(tokens, heads, mixed, rates, state, output, None)
    }

    /// [`Self::nano_delta_f32`] of a seat with rows that wait: `mixed` begins with them, `rates` and `output` with the
    /// pass's own.
    pub(crate) fn nano_delta_waiting<'a>(
        &'a self,
        (tokens, heads): (u32, u32),
        mixed: impl KernelInput<'a>,
        rates: impl KernelInput<'a>,
        state: &'a mut MetalBuffer,
        output: impl KernelOutput<'a>,
        waits: NanoDeltaWaits<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        self.advance(tokens, heads, mixed, rates, state, output, Some(waits))
    }

    #[allow(clippy::too_many_arguments)]
    fn advance<'a>(
        &'a self,
        tokens: u32,
        heads: u32,
        mixed: impl KernelInput<'a>,
        rates: impl KernelInput<'a>,
        state: &'a mut MetalBuffer,
        output: impl KernelOutput<'a>,
        waits: Option<NanoDeltaWaits<'a>>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (waiting, stored) = waits
            .as_ref()
            .map_or((0, tokens), |own| (own.waiting, own.stored));
        // a pass of no row of its own only stores those that waited
        let left = (waiting + tokens).checked_sub(stored);
        let whole = waits.is_none() || left.is_some_and(|left| left as usize <= WAITING_ROWS);
        if waiting as usize > WAITING_ROWS || !whole {
            return Err(MetalError::InvalidShape {
                kernel: "nano_delta_f32",
                reason: format!("{waiting} rows wait and {stored} are stored of {tokens} more"),
            });
        }
        if !(1..=1048576).contains(&(waiting + tokens))
            || !(1..=24).contains(&heads)
            || u64::from(waiting + tokens) * u64::from(heads) * 704 > u64::from(u32::MAX)
        {
            return Err(MetalError::InvalidShape {
                kernel: "nano_delta_f32",
                reason: "invalid Nano pass or projection address".into(),
            });
        }
        let count = tokens as usize * heads as usize;
        let walked = count + waiting as usize * heads as usize;
        at_least("mixed", mixed.byte_len(), walked * 704 * 4)?;
        at_least("rates", rates.byte_len(), count * 4 * 4)?;
        at_least("state", state.byte_len(), heads as usize * 64 * 128 * 4)?;
        at_least("output", output.byte_len(), count * 64 * 4)?;
        let pipeline = &self.pipelines[usize::from(waits.is_some())];
        let plane = WAITING_ROWS as u32 * heads * 4;
        let side = waits.as_ref().map_or(0, |own| own.side);
        let [from, to] = [side * plane, (1 - side) * plane];
        let args = words(&[tokens, heads, waiting, stored, from, to]);
        let mut bindings = vec![
            mixed.bind(),
            rates.bind(),
            MetalBinding::Write(state),
            output.bind(),
            MetalBinding::Inline(args),
        ];
        if let Some(own) = waits {
            at_least("kept", own.kept.byte_len(), 2 * plane as usize * 4)?;
            bindings.push(MetalBinding::WriteAt(own.kept));
        }
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            // four SIMD groups together, two of a head's 64 state rows each
            [heads as usize * 8, 1, 1],
            [fixed_threads(pipeline, 4 * SIMD_WIDTH)?, 1, 1],
        ))
    }
}

/// Score one normalized query against a compact local prefix of Nano index keys. No engine runs it: the device tests hold
/// its kernels, the draft layer's cache format among them.
#[cfg(test)]
pub(crate) struct NanoIndex {
    logits: MetalPipeline,
    partial: MetalPipeline,
    pipeline: MetalPipeline,
}

#[cfg(test)]
impl NanoIndex {
    pub fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        let library = device.compile(concat!(
            include_str!("nano_index.metal"),
            "\n",
            include_str!("nano_attention.metal")
        ))?;
        Ok(Self {
            pipeline: device.pipeline(&library, "nano_index_f32")?,
            logits: device.pipeline(&library, "nano_logits")?,
            partial: device.pipeline(&library, "nano_partial")?,
        })
    }

    /// The caller merges only finite scores from the visible prefix.
    /// Empty ranks do not dispatch.
    pub fn score<'a>(
        &'a self,
        visible: u32,
        keys: &'a MetalBuffer,
        queries: &'a MetalBuffer,
        weights: &'a MetalBuffer,
        scores: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if !(1..=1 << 20).contains(&visible) {
            return Err(MetalError::InvalidShape {
                kernel: "nano_index_f32",
                reason: "invalid Nano index prefix".into(),
            });
        }
        let count = visible as usize;
        at_least("keys", keys.byte_len(), count * 128)?;
        at_least("queries", queries.byte_len(), 4 * 128 * 4)?;
        at_least("weights", weights.byte_len(), 4 * 4)?;
        at_least("scores", scores.byte_len(), count * 4)?;
        Ok(MetalDispatch::checked(
            &self.pipeline,
            vec![
                MetalBinding::Read(keys),
                MetalBinding::Read(queries),
                MetalBinding::Read(weights),
                MetalBinding::Write(scores),
            ],
            [count, 1, 1],
            [fixed_threads(&self.pipeline, SIMD_WIDTH)?, 1, 1],
        ))
    }
}

/// Paired score and value passes over selected local target or prediction rows.
/// Empty ranks do not dispatch. Keep the same rows and dimensions for both
/// passes and reject nonfinite summaries or nonpositive masses before merging.
#[cfg(test)]
impl NanoIndex {
    fn args(
        [count, capacity]: [u32; 2],
        half: bool,
        plane: &MetalBuffer,
        rows: &MetalBuffer,
        scores: &MetalBuffer,
    ) -> Result<Vec<u8>, MetalError> {
        if !(1..=1 << 20).contains(&capacity) || !(1..=capacity.min(2048)).contains(&count) {
            return Err(MetalError::InvalidShape {
                kernel: "nano_partial",
                reason: "invalid Nano local selection or plane capacity".into(),
            });
        }
        at_least(
            "plane",
            plane.byte_len(),
            capacity as usize * if half { 512 } else { 256 },
        )?;
        at_least("rows", rows.byte_len(), count as usize * 4)?;
        at_least("scores", scores.byte_len(), count as usize * 16 * 4)?;
        Ok(words(&[count, capacity, u32::from(half), 0]))
    }

    /// The shape is [selected count, plane capacity]. Half selects MTP storage.
    pub fn logits<'a>(
        &'a self,
        shape: [u32; 2],
        half: bool,
        keys: &'a MetalBuffer,
        queries: &'a MetalBuffer,
        rows: &'a MetalBuffer,
        scores: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let args = Self::args(shape, half, keys, rows, scores)?;
        at_least("queries", queries.byte_len(), 16 * 256 * 4)?;
        Ok(MetalDispatch::checked(
            &self.logits,
            vec![
                MetalBinding::Read(keys),
                MetalBinding::Read(queries),
                MetalBinding::Read(rows),
                MetalBinding::Write(scores),
                MetalBinding::Inline(args),
            ],
            [shape[0] as usize, 16, 1],
            [fixed_threads(&self.logits, SIMD_WIDTH)?, 1, 1],
        ))
    }

    /// Return 256 weighted sums followed by a peak and mass for each of 16 heads.
    pub fn partial<'a>(
        &'a self,
        shape: [u32; 2],
        half: bool,
        values: &'a MetalBuffer,
        scores: &'a MetalBuffer,
        rows: &'a MetalBuffer,
        out: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let args = Self::args(shape, half, values, rows, scores)?;
        at_least("out", out.byte_len(), 16 * 258 * 4)?;
        Ok(MetalDispatch::checked(
            &self.partial,
            vec![
                MetalBinding::Read(values),
                MetalBinding::Read(scores),
                MetalBinding::Read(rows),
                MetalBinding::Write(out),
                MetalBinding::Inline(args),
            ],
            [16, 1, 1],
            [fixed_threads(&self.partial, 256)?, 1, 1],
        ))
    }
}

/// Isolated Nano matrix pipeline with optional registry-derived IQ and K maps.
pub struct NanoProduct {
    pipeline: MetalPipeline,
    indexed: MetalPipeline,
    tables: std::collections::BTreeMap<u32, MetalBuffer>,
}

impl NanoProduct {
    pub fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        let library = device.compile(include_str!("nano_product.metal"))?;
        Ok(Self {
            pipeline: device.pipeline(&library, "nano_product")?,
            indexed: device.pipeline(&library, "nano_indexed_product")?,
            tables: Default::default(),
        })
    }

    /// Allocate each requested K or IQ map once. Keep the table private
    /// so a dispatch cannot substitute arbitrary addresses or widths.
    pub fn compile_mixed(
        device: &MetalDevice,
        registry: &tenta_quant::NumericRegistry,
        types: &[u32],
    ) -> Result<Self, MetalError> {
        let mut kernels = Self::compile(device)?;
        for &code in types {
            if kernels.tables.contains_key(&code) {
                continue;
            }
            let bytes = tenta_quant::packed_lanes::compile(registry, code).ok_or_else(|| {
                MetalError::InvalidShape {
                    kernel: "nano_indexed_product",
                    reason: "unsupported Nano lane map".into(),
                }
            })?;
            let mut buffer = device.allocate(bytes.len())?;
            buffer.write(&bytes)?;
            kernels.tables.insert(code, buffer);
        }
        Ok(kernels)
    }

    /// The matrix starts at a byte offset within one packed tensor.
    /// The encoding is the original GGUF type, not the manifest tag.
    pub fn product<'a>(
        &'a self,
        code: u32,
        shape: [u32; 2],
        offset: usize,
        weights: &'a MetalBuffer,
        input: &'a MetalBuffer,
        output: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        self.project::<false>(code, shape, offset, weights, input, output)
    }

    /// Apply Nano's squared, positive soft cap after the complete up projection.
    /// The output can feed the down projection in the same serial Metal batch.
    pub fn up<'a>(
        &'a self,
        code: u32,
        shape: [u32; 2],
        offset: usize,
        weights: &'a MetalBuffer,
        input: &'a MetalBuffer,
        output: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        self.project::<true>(code, shape, offset, weights, input, output)
    }

    fn project<'a, const UP: bool>(
        &'a self,
        code: u32,
        [width, rows]: [u32; 2],
        offset: usize,
        weights: &'a MetalBuffer,
        input: &'a MetalBuffer,
        output: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let bad = || MetalError::InvalidShape {
            kernel: "nano_product",
            reason: "invalid Nano product geometry, encoding or offset".into(),
        };
        let (stride, align) = match code {
            0 => (128u32, 4),
            30 => (64, 2),
            8 => (34, 2),
            39 => (17, 1),
            12 => (144, 2),
            13 => (176, 2),
            14 => (210, 2),
            16 => (66, 2),
            17 => (74, 2),
            18 => (98, 2),
            19 => (50, 2),
            21 => (110, 2),
            22 => (82, 2),
            23 => (136, 2),
            _ => return Err(bad()),
        };
        let group = if (12..=23).contains(&code) { 256 } else { 32 };
        if width == 0 || !width.is_multiple_of(group) || rows == 0 || !offset.is_multiple_of(align)
        {
            return Err(bad());
        }
        let base = u32::try_from(offset).map_err(|_| bad())?;
        let blocks = width / group;
        let end = blocks
            .checked_mul(stride)
            .and_then(|v| v.checked_mul(rows))
            .and_then(|v| v.checked_add(base))
            .ok_or_else(bad)?;
        at_least("weights", weights.byte_len(), end as usize)?;
        at_least("input", input.byte_len(), width as usize * 4)?;
        at_least("output", output.byte_len(), rows as usize * 4)?;
        let mut bindings = vec![
            MetalBinding::Read(weights),
            MetalBinding::Read(input),
            MetalBinding::Write(output),
            MetalBinding::Inline(words(&[code | (u32::from(UP) << 31), blocks, stride, base])),
        ];
        let pipeline = if group == 256 {
            bindings.push(MetalBinding::Read(self.tables.get(&code).ok_or_else(bad)?));
            &self.indexed
        } else {
            &self.pipeline
        };
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            [rows as usize, 1, 1],
            [fixed_threads(pipeline, SIMD_WIDTH)?, 1, 1],
        ))
    }
}
