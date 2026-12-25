// =============================================================================
// File: dspine.rs
// Description: The DSpine drafter on the card (TF-P02-104 S3): its resident image, each seat's drafter context in a ring of 12,288 positions (the keys and values of the target's residual features), the append that projects them, and the draft pass that runs a block of 16 through five layers, each followed by the code bridge's write.
// Example: let plan = drafter.draft_plan(&requests, embed)?; runner.submit(&plan)?; let rows = drafter.read_draft(requests.len())?;
// =============================================================================

//! **What the pass computes** (`evidence/TF-P02-104/amd-dspine-drafter-design-20261108.md`,
//! section 3; the CPU reference is `tenta-reference::dspine`):
//!
//! 1. *Context.* A position's features are the target's residuals after its five target layers.
//!    Each target layer's are projected by its part of `fc` and the five summed (the cut is exact),
//!    RMS-normalized (`hidden_norm`) and projected into each layer's key and value; the key takes the
//!    layer's key norm and the rotary at its position. Both go into the seat's ring at the position.
//! 2. *Draft.* A block of 16 rows at `P .. P + 16` — the anchor, then mask tokens, embedded by the
//!    target's table through the caller's `embed` — runs each layer: input norm, the query, key and
//!    value products, the norms and rotary, the block's keys appended at its positions, the causal
//!    windowed attention ([`Program::AttentionFlashDspine`], a key at most 8,191 positions behind its
//!    query), the output product added in; the post-attention norm, the MLP (`Q8_0`, or MXFP4 W4A4
//!    through `PrefillHalfMx` and `SiluHalfMx`) added in; then the **bridge**: the read's
//!    normalization ([`Program::DspineRowScale`], `rms` kept), the read product, the code's
//!    normalization, each block's first row's code replaced by the anchor's (written by the host from
//!    the codebook, `sqrt(C) * codebook[anchor]`: the row the packed product then turns into
//!    `TSV[anchor]`), the packed gates, the message ([`Program::DspineMessage`]), the write product
//!    and its addition ([`Program::DspineFinish`]); then the next layer's input norm, or after the
//!    last layer the output norm.
//! 3. *What it leaves.* The output norm's rows of every block and the last write's pre-write state
//!    (`raw`, `rms`, the packed rows): what the head's candidates and the serial refinement read
//!    (S4).
//!
//! **A row's bits are its own.** Every product is row-exact whatever its tile, the norms and the
//! bridge's programs are one workgroup a row, the message reads only its block's previous row, and
//! the attention is one dispatch a seat; so a seat's rows are the same alone and beside any others
//! (the card test holds it).
//!
//! **This is the drafter alone, beside no target**: the host hands it the features, as the S3 card
//! test does from the dumped target passes. Fed by the target's own passes (the capture inside a
//! target pass, the ring pool, snapshots) is S4's, through the engine's drafter interface.

use std::io;

use tenta_execution_artifact::pass_cost::{PassCost, PassCostRow};

use tenta_cache::{BlockTable, CacheGeometry};
use tenta_execution_artifact::{
    DSpineEncoding, DSpineLayout, DSpineMatrix, DSpinePlacedMatrix, DSpineShape, DSpineTable,
    DSpineVector,
};

use crate::kernels::append_room::{AppendRoom, AppendSizes, TargetRows};
use crate::kernels::chunk::{KV_BLOCK_POSITIONS as BLOCK_POSITIONS, RowVa};
use crate::kernels::dflash::{
    AppendRun, DSPINE_SPLIT_REGION, DraftRequest, SELECTOR_TOP_K, row_top,
};
use crate::kernels::product::{Product, covering_tokens, matrix_product};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{
    ElementwiseOp, KV_APPEND_FOLD_OFFSET, ROW_ENTRY_BYTES, attention_flash_wide_arguments,
    elementwise_flat, fold_arguments, half_arguments, head_norm_rotary_arguments,
    kv_append_arguments, norm_arguments, silu_half_arguments, sliced_workgroups,
};
use crate::kernels::resident::{Kind, Plane};
use crate::kernels::ring_cache::{RingCache, RingMode};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;

/// The walk is the shared, backend-free one (`tenta_execution_artifact::dspine_walk`), which the
/// Apple GPU drafter walks by too.
pub use tenta_execution_artifact::dspine_walk::Walked;
use tenta_execution_artifact::dspine_walk::{
    WALK_CANDIDATES, WalkRow, WalkTables, anchor_code, bf16, walk_block,
};

// The head's scan hands the walk as many candidates a row as the walk scores.
const _: () = assert!(SELECTOR_TOP_K == WALK_CANDIDATES);

/// The ring, its slide and its pool are the shared ones (`tenta_execution_artifact`), which the Apple
/// GPU drafter is cut by too.
pub use tenta_execution_artifact::{
    DSPINE_KEPT_POSITIONS, DSPINE_POOL_RINGS, DSPINE_RING_POSITIONS, DSPINE_VERIFY_SEATS,
    dspine_pool_rings,
};

/// **The query heads a DSpine drafter's programs are compiled for**: the published drafter's 32 on one
/// card, and one rank's share of them over a tensor group of two (16) or four (8) by key head
/// (TF-P02-104 S4), each over a quarter of them as key heads of 128.
pub const DSPINE_HEADS: [usize; 3] = [32, 16, 8];

/// **The all-seats attention over `heads` query heads** and the workgroups one seat takes, as a shift
/// (kernel-forge's `attention_flash_wide::dspine_seat_shift`): `None` for a head count no program is
/// compiled for.
#[must_use]
pub const fn dspine_seats_attention(heads: usize) -> Option<(Program, u32)> {
    match heads {
        32 => Some((Program::AttentionFlashDspineSeats, DSPINE_SEAT_SHIFT)),
        16 => Some((Program::AttentionFlashDspineSeatsH16, DSPINE_SEAT_SHIFT - 1)),
        8 => Some((Program::AttentionFlashDspineSeatsH8, DSPINE_SEAT_SHIFT - 2)),
        _ => None,
    }
}

/// **The append over a cache row of `row` elements** (a position's key heads side by side): the 1,024
/// of the published drafter, 512 and 256 of a rank's share.
#[must_use]
pub const fn dspine_append(row: usize) -> Option<Program> {
    match row {
        1024 => Some(Program::KvAppendBatched),
        512 => Some(Program::KvAppendBatched512),
        256 => Some(Program::KvAppendBatched256),
        _ => None,
    }
}
/// Rows one context append carries at least: a target pass's own rows are carried, and a pass
/// narrower than this is padded to it.
pub const APPEND_ROWS: usize = 256;
/// **Bytes of one seat's record of the all-seats attention** (`AttentionFlashDspineSeats`, kernel-forge's
/// `attention_flash_wide::SEAT_RECORD_BYTES`): a one-seat dispatch's argument block.
pub const SEAT_RECORD_BYTES: usize = 64;
/// **Workgroups one seat of the all-seats attention takes, as a shift** (kernel-forge's
/// `attention_flash_wide::DSPINE_SEAT_SHIFT`): a block of sixteen rows, thirty-two heads, sixteen
/// splits.
pub const DSPINE_SEAT_SHIFT: u32 = 9;
/// Where the split attention reads its scratch region in its argument block.
const SPLIT_ARGUMENT: usize = 40;

fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// **Whether a DSpine drafter reads a target head of `kind`** (section 3.5): its candidates are the
/// head's own product over the proposal rows and its walk tables the head's product over the last
/// write's weighted columns ([`DSpineDrafter::build_walk_tables`]), both whatever the head's encoding;
/// every candidate's base logit is its own row of the head dotted with the weighted pre-write row by a
/// rerank program that reads the head's rows ([`head_rerank`]): resident BF16 (`Bf16Rerank`, the
/// Quark W4A4 export's head) or `Q6_K` (`Q6Rerank`, the frozen Qwen 3.8 27B Q4_K_M's). A head of any
/// other encoding is refused by name at attach; [`crate::plugin::capability::dspine_drafts_over`] is
/// the same rule over a resident profile, which the host asks before it plans a drafter.
#[must_use]
pub const fn reads_head(kind: Kind) -> bool {
    head_rerank(kind).is_some()
}

/// **The program that gives a candidate its base logit by its own row of a head of `kind`**: the
/// candidate's row times the half-precision activation tile, one fused multiply-add a value into a
/// lane's single-precision sum (a lane's eight elements of each 256-value step in the order the tile
/// holds them, `gemm::HALF_LANE_ORDER`, the steps in ascending order) and the lanes summed by one
/// fixed permutation network, so a candidate's value is a function of its row and its activation row
/// alone, the same alone and in any batch. A BF16 row's value is the step's value widened; a `Q6_K` row's is the block's value as
/// `dequantize_row_q6_K` and the registry decode it, `(f32(d) * f32(scale)) * f32(q - 32)`.
#[must_use]
pub const fn head_rerank(kind: Kind) -> Option<Program> {
    match kind {
        Kind::Bf16 => Some(Program::Bf16Rerank),
        Kind::Q6 => Some(Program::Q6Rerank),
        _ => None,
    }
}

/// **A zeroed buffer on `context`'s card for a split DSpine rank's image** (TF-P02-104 S4), rounded as
/// the drafter's own buffers are, so [`DSpineDrafter::device_bytes`] counts it.
pub(crate) fn image_buffer(context: &NativeContext, bytes: u64) -> io::Result<MemoryBuffer> {
    // the image is the drafter's weights on the card's ledger (ADR-0069 step 2a)
    device(context, bytes).map(|buffer| buffer.held_as(crate::memory::ChargedAs::Weights))
}

#[track_caller]
fn device(context: &NativeContext, bytes: u64) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(
        context,
        crate::kernels::qwen::allocation_bytes(bytes.max(4096)),
        MemoryKind::DeviceData,
    )?;
    buffer.zero()?;
    Ok(buffer)
}

fn host(context: &NativeContext, bytes: u64) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(
        context,
        crate::kernels::qwen::allocation_bytes(bytes.max(4096)),
        MemoryKind::HostData,
    )?;
    buffer.zero()?;
    Ok(buffer)
}

fn plane(layout: &DSpineLayout, kind: DSpineMatrix, index: usize) -> io::Result<Plane> {
    let placed: DSpinePlacedMatrix = layout
        .placed_matrix(kind, index)
        .map_err(|error| refused(error.to_string()))?;
    Ok(Plane {
        offset: placed.offset as u64,
        scales: 0,
        rows: placed.rows,
        groups: placed.rows / 32,
        columns: placed.columns,
        kind: match placed.encoding {
            DSpineEncoding::Q8_0 => Kind::Q8,
            DSpineEncoding::Mxfp4 => Kind::Mxfp4,
        },
        bytes: placed.bytes(),
        block_bytes: placed.encoding.step_bytes(),
        group_shift: 5,
        tensor_scale: 1.0,
    })
}

fn vector(base: u64, layout: &DSpineLayout, kind: DSpineVector, index: usize) -> io::Result<u64> {
    layout
        .placed_vector(kind, index)
        .map(|placed| base + placed.offset as u64)
        .map_err(|error| refused(error.to_string()))
}

fn gemm(
    plane: &Plane,
    output: u64,
    activation: u64,
    base: u64,
    rows: usize,
) -> io::Result<Dispatch> {
    matrix_product(Product {
        plane: *plane,
        weights: base + plane.offset,
        scales: base + plane.scales,
        output,
        activation,
        tokens: covering_tokens(*plane, rows),
        residual: 0,
        accumulate: false,
        narrow_long: false,
    })
}

/// `rows` rows of `width` into the products' half-precision tile, MXFP4-quantized when `mx`.
///
/// **One row is the single-token form's flat row** (`HalfFlat`), as the DFlash drafter's `half`
/// writes it: a one-row product (`covering_tokens` keeps one token) reads its activation flat, so a
/// one-row append written as the sixteen-row tile read its first row's place across the tile's
/// sixteen rows, and its context depended on whatever the other fifteen held (found by
/// `append_room_device_tests`: borrowed rows hold the target's bytes there).
fn half(output: u64, input: u64, width: usize, rows: usize, mx: bool) -> Dispatch {
    if rows == 1 && !mx {
        return Dispatch {
            program: Program::HalfFlat,
            barrier: true,
            workgroups: width.div_ceil(2_048) as u32,
            arguments: half_arguments(output, input, width),
        };
    }
    Dispatch {
        program: if mx {
            Program::PrefillHalfMx
        } else {
            Program::PrefillHalf
        },
        barrier: true,
        workgroups: sliced_workgroups(width, rows.next_multiple_of(16)),
        arguments: half_arguments(output, input, width),
    }
}

/// The gated activation into the down product's tile, MXFP4-quantized when `mx`.
fn silu(output: u64, gate: u64, up: u64, width: usize, rows: usize, mx: bool) -> Dispatch {
    Dispatch {
        program: if mx {
            Program::SiluHalfMx
        } else {
            Program::SiluHalf
        },
        barrier: true,
        workgroups: sliced_workgroups(width, rows.next_multiple_of(16)),
        arguments: silu_half_arguments(output, gate, up, width),
    }
}

fn add(output: u64, addend: u64, elements: usize) -> Dispatch {
    Dispatch {
        program: Program::Elementwise,
        barrier: true,
        workgroups: elements.div_ceil(256) as u32,
        arguments: elementwise_flat(output, output, addend, 0, elements, ElementwiseOp::Add),
    }
}

fn rms(output: u64, input: u64, weight: u64, width: usize, epsilon: f32, rows: usize) -> Dispatch {
    Dispatch {
        program: Program::RmsRow,
        barrier: true,
        workgroups: rows as u32,
        arguments: norm_arguments(
            output,
            input,
            weight,
            width,
            epsilon,
            1.0 / width as f32,
            0,
            0,
            0,
            0,
            0,
            0,
        ),
    }
}

fn copy(destination: u64, source: u64, bytes: usize) -> Dispatch {
    let quads = bytes / 16;
    Dispatch {
        program: Program::CopyFlat,
        barrier: true,
        workgroups: quads.div_ceil(512).max(1) as u32,
        arguments: vec![(0, destination), (8, source), (16, quads as u64)],
    }
}

/// **`DspineRowScale`'s arguments**: out, in, norms (zero for none), width, the inverse divisor,
/// epsilon and the scale.
#[must_use]
pub fn row_scale_arguments(
    out: u64,
    input: u64,
    norms: u64,
    width: usize,
    inverse: f32,
    epsilon: f32,
    scale: f32,
) -> Vec<(usize, u64)> {
    vec![
        (0, out),
        (8, input),
        (16, norms),
        (24, width as u64 | (u64::from(inverse.to_bits()) << 32)),
        (
            32,
            u64::from(epsilon.to_bits()) | (u64::from(scale.to_bits()) << 32),
        ),
    ]
}

/// The rows an append's buffers hold for target passes of `append_rows`: a power of two, at least
/// [`APPEND_ROWS`].
const fn append_pass_rows(append_rows: usize) -> usize {
    let rows = if append_rows > APPEND_ROWS {
        append_rows
    } else {
        APPEND_ROWS
    };
    rows.next_power_of_two()
}

/// **The append's buffers a drafter houses at attach** ([`AppendRoom`]) for target passes of
/// `append_rows`: its tile, part, key and value rows and its stash, a row of every captured layer.
fn append_sizes(shape: &DSpineShape, append_rows: usize) -> AppendSizes {
    let d = shape.model_dim;
    let cache_row = shape.kv_width();
    let rows = append_pass_rows(append_rows);
    AppendSizes {
        rows,
        tile: (rows.next_multiple_of(16) * d * 2) as u64,
        part: (rows * d * 4) as u64,
        key: (rows * cache_row * 4) as u64,
        value: (rows * cache_row * 4) as u64,
        stash_row: (shape.feature_width() * 4) as u64,
    }
}

/// **Every device allocation of a drafter besides its image, in the order [`DSpineDrafter::new`]
/// takes them**: the block table, each layer's keys and values (`rings` rings and one block past the
/// last, which the attention's last tile reads), the append's load stash and accumulated row, the
/// slide's stage and the draft pass's buffers. The one source of both the allocation and
/// [`DSpineDrafter::device_bytes`]; the append's other rows are housed at attach ([`append_sizes`]).
fn device_sizes(
    shape: &DSpineShape,
    rings: usize,
    (append_rows, draft_seats, head_rows): (usize, usize, usize),
    mode: RingMode,
) -> io::Result<Vec<u64>> {
    let d = shape.model_dim;
    let cache_row = shape.kv_width();
    let f32_rows = |rows: usize, width: usize| (rows * width * 4) as u64;
    let tile_rows = |rows: usize, width: usize| (rows.next_multiple_of(16) * width * 2) as u64;
    let table =
        BlockTable::identity(ring_geometry(shape, rings, mode)?).map_err(io::Error::other)?;
    let mut sizes = vec![table.to_le_bytes().len() as u64];
    // **Under the one byte budget the rings are records** mapped when a seat takes one
    // ([`RingCache`]): no buffer of them is allocated with the drafter
    if mode == RingMode::Buffers {
        let cache = ((rings * DSPINE_RING_POSITIONS + BLOCK_POSITIONS) * cache_row * 2) as u64;
        for _ in 0..2 * shape.layers {
            sizes.push(cache);
        }
    }
    let append = append_sizes(shape, append_rows);
    sizes.extend([
        append.stash(append.load_stash_rows()),
        f32_rows(append.rows, d),
        (DSPINE_KEPT_POSITIONS * cache_row * 2) as u64,
    ]);
    let rows = draft_seats.next_power_of_two() * shape.block_size;
    let widest = d.max(shape.hidden_dim).max(shape.query_width());
    sizes.extend([
        f32_rows(rows, d),
        f32_rows(rows, d),
        tile_rows(rows, widest),
        f32_rows(rows, shape.query_width()),
        f32_rows(rows, cache_row),
        f32_rows(rows, cache_row),
        f32_rows(rows, shape.query_width()),
        f32_rows(rows, d),
        f32_rows(rows, shape.hidden_dim),
        f32_rows(rows, shape.hidden_dim),
        f32_rows(rows, d),
        f32_rows(rows, 1),
        f32_rows(rows, shape.code),
        f32_rows(rows, 3 * shape.rank),
        f32_rows(rows, shape.rank),
        f32_rows(rows, d),
        f32_rows(rows, d),
        (draft_seats * DSPINE_SPLIT_REGION) as u64,
        f32_rows(rows, d),
        f32_rows(rows, d),
        f32_rows(rows, head_rows),
        tile_rows(rows, d),
    ]);
    Ok(sizes)
}

/// **The positions a ring's region of the block table spans**: a ring's own under every pool kind on
/// the wire, a whole ring record (every layer's keys and values and a tail block, in whole granules)
/// under the one byte budget ([`crate::kernels::ring_cache::record_stride`]).
fn ring_stride(shape: &DSpineShape, mode: RingMode) -> u64 {
    let row = (shape.kv_width() * 2) as u64;
    match mode {
        RingMode::Buffers => DSPINE_RING_POSITIONS as u64 * row,
        RingMode::Records => crate::kernels::ring_cache::record_stride(
            shape.layers,
            DSPINE_RING_POSITIONS as u64 * row,
            BLOCK_POSITIONS as u64 * row,
        ),
    }
}

fn ring_geometry(shape: &DSpineShape, rings: usize, mode: RingMode) -> io::Result<CacheGeometry> {
    let row = (shape.kv_width() * 2) as u64;
    let positions = usize::try_from(ring_stride(shape, mode) / row)
        .map_err(|_| refused("a ring past usize"))?;
    CacheGeometry::new(positions, rings, shape.kv_width(), BLOCK_POSITIONS)
        .map_err(io::Error::other)
}

/// **What a whole DSpine drafter needs to be made again from its image** (TF-P02-104 S4): a split over a
/// tensor group takes the whole drafter apart, every buffer but the image freed ([`DSpineDrafter::into_image`]),
/// and a split that fails from there makes it again over that image ([`Self::remake`]). A split that lands
/// drops this: a detach keeps the ranks in their target and never makes the whole drafter again
/// (2026-11-20, `plugin::drafter_holdings`).
pub(crate) struct DSpineLent {
    pub(crate) shape: DSpineShape,
    pub(crate) codebook: Vec<u8>,
    seats: usize,
    append_rows: usize,
    draft_seats: usize,
    pub(crate) rings: RingMode,
}

impl DSpineLent {
    /// **The whole drafter made again** over `image`, its card part on `context`'s card: its rings,
    /// buffers and a logits buffer of the whole vocabulary cut anew (its walk tables are built when it
    /// attaches, as at its first attach).
    pub(crate) fn remake(
        self,
        context: &NativeContext,
        image: MemoryBuffer,
    ) -> io::Result<DSpineDrafter> {
        let vocabulary = self.shape.vocabulary as usize;
        DSpineDrafter::resident_with_rings(
            context,
            self.shape,
            image,
            self.codebook,
            (self.seats, self.append_rows, self.draft_seats),
            vocabulary,
            self.rings,
        )
    }
}

/// The buffers an append holds from the drafter's load ([`device_sizes`]' three after the rings:
/// the load stash, the accumulated row and the slide's stage).
const APPEND_BUFFERS: usize = 3;

/// **Where a DSpine drafter's device bytes go** ([`DSpineDrafter::device_parts`]), each rounded as
/// the allocator rounds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DSpineDeviceParts {
    /// The image's card part.
    pub(crate) image: u64,
    /// The ring pool: its block table and every layer's keys and values.
    pub(crate) rings: u64,
    /// The context append's buffers (a target pass's captured rows), those it houses at attach
    /// beside a target that lends none among them ([`Self::housed`]).
    pub(crate) append: u64,
    /// **Of [`Self::append`], what an attach beside a target that lends no rows allocates**
    /// ([`AppendSizes::own_bytes`]): a split rank's and a tensor group's drafter hold it, a drafter on
    /// one whole card is lent its target's rows and holds none of it.
    pub(crate) housed: u64,
    /// The draft pass's buffers, the head's logits among them.
    pub(crate) draft: u64,
}

impl DSpineDeviceParts {
    /// Every part, the housed rows included: what a drafter beside a target that lends none holds.
    #[must_use]
    pub(crate) const fn total(&self) -> u64 {
        self.image + self.rings + self.append + self.draft
    }

    /// What the drafter holds from its load, before its rows are housed.
    #[must_use]
    pub(crate) const fn loaded(&self) -> u64 {
        self.total() - self.housed
    }
}

/// **What each rank of a DSpine drafter split over `ranks` cards holds on its card** (TF-P02-104 S4), in
/// rank order: a helper its rank drafter (no head logits: its share of the head is the engine's own) and
/// its slot region; the drafting rank, the last, the same with its share of the head's logits, beside
/// the whole drafter the host lent, which stays parked on that card. Refused by name where the group
/// does not cut the drafter (`dspine_rank_shares`: 3 and 8 cards of the published drafter).
pub(crate) fn split_device_parts(
    shape: &DSpineShape,
    seats: usize,
    append_rows: usize,
    ranks: usize,
) -> io::Result<Vec<(DSpineDeviceParts, u64)>> {
    let rank_shape = tenta_execution_artifact::dspine_rank_shape(shape, ranks)
        .map_err(|error| refused(format!("a DSpine drafter over {ranks} cards: {error}")))?;
    let draft_seats = dspine_pool_rings(seats);
    let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
    let slots = crate::kernels::qwen::allocation_bytes(DSpineExchange::region_bytes(
        ranks,
        DSpineExchange::slot_bytes(&rank_shape, draft_seats),
    ))
    .div_ceil(granule)
        * granule;
    let share = shape.vocabulary as usize / ranks;
    (0..ranks)
        .map(|rank| {
            let head_rows = if rank + 1 == ranks { share } else { 0 };
            DSpineDrafter::device_parts(&rank_shape, seats, append_rows, draft_seats, head_rows)
                .map(|parts| (parts, slots))
        })
        .collect()
}

/// **What a rank of a split DSpine drafter holds on its card** (its slot region aside): attached, every
/// part ([`DSpineDrafter::device_parts`], every ring a record backed); kept detached in its target
/// (2026-11-20, `ScheduleEngine::keep_detached_rank`), less the ring records and the housed rows its
/// detach gave back, the rings' block table, the image and the other buffers staying.
pub(crate) fn split_rank_bytes(
    shape: &DSpineShape,
    (seats, append_rows, draft_seats): (usize, usize, usize),
    head_rows: usize,
    kept: bool,
) -> io::Result<u64> {
    if kept {
        DSpineDrafter::device_parts_in(
            shape,
            seats,
            (append_rows, draft_seats, head_rows),
            RingMode::Records,
        )
        .map(|parts| parts.loaded())
    } else {
        DSpineDrafter::device_parts(shape, seats, append_rows, draft_seats, head_rows)
            .map(|parts| parts.total())
    }
}

/// **What the drafter's card holds at each step of a split** (TF-P02-104 S4, window a49-dspine-split3 refused
/// the share while the whole drafter was still resident): `[the whole drafter lent to it, the whole image
/// beside its share once the whole drafter's rings and buffers are freed, its share alone]`, each share with
/// its slot region. The host charges that card the largest ([`split_charges`]); the card admits its share
/// against its free bytes plus what taking the whole drafter apart frees (`steps[1] - steps[0]`).
pub(crate) fn drafting_card_steps(
    shape: &DSpineShape,
    seats: usize,
    append_rows: usize,
    ranks: usize,
) -> io::Result<[u64; 3]> {
    let whole = DSpineDrafter::device_parts(
        shape,
        seats,
        append_rows,
        dspine_pool_rings(seats),
        shape.vocabulary as usize,
    )?;
    let parts = split_device_parts(shape, seats, append_rows, ranks)?;
    let (drafting, slots) = parts[ranks - 1];
    let share = drafting.total() + slots;
    Ok([whole.total(), whole.image + share, share])
}

/// **What the whole drafter on the drafter's card holds when it is taken apart** beside a target under
/// the one byte budget (2026-11-15): its fixed part alone, no ring record mapped before a seat drafts;
/// [`drafting_card_steps`]' first step holds every ring backed, as beside a target cut at its size.
pub(crate) fn whole_fixed_bytes(
    shape: &DSpineShape,
    seats: usize,
    append_rows: usize,
) -> io::Result<u64> {
    DSpineDrafter::device_parts_in(
        shape,
        seats,
        (
            append_rows,
            dspine_pool_rings(seats),
            shape.vocabulary as usize,
        ),
        RingMode::Records,
    )
    .map(|parts| parts.total())
}

/// **What the host charges each card of a split before it cuts the pool** (TF-P02-104 S4), in rank order:
/// a helper its share and slot region, the drafter's card the largest of its [`drafting_card_steps`]. The one
/// figure both the host (`capability::dspine_split_device_bytes`) and the card's admission read, for the
/// target pass's append rows the drafter was loaded with.
pub(crate) fn split_charges(
    shape: &DSpineShape,
    seats: usize,
    append_rows: usize,
    ranks: usize,
) -> io::Result<Vec<u64>> {
    let parts = split_device_parts(shape, seats, append_rows, ranks)?;
    let steps = drafting_card_steps(shape, seats, append_rows, ranks)?;
    let mut charges: Vec<u64> = parts
        .iter()
        .map(|(parts, slots)| parts.total() + slots)
        .collect();
    charges[ranks - 1] = steps.into_iter().max().unwrap_or(0);
    Ok(charges)
}

/// **What each card of a split holds while it serves, and the drafter card's load-time peak past
/// that** (2026-11-14: the 2x R9700 pair's drafter card ended 1.5 GB under the plan that charged it the
/// largest of its [`drafting_card_steps`]): `(charges, peak)`, a helper its share and slot region, the
/// drafter's card its share alone (the last step), and how much more than that share the card holds at
/// once while the split is made (the larger of the first two steps less the last). The host charges the
/// charges to every card's ceiling and the peak only to the card's memory past its ceiling, at the load.
pub(crate) fn split_serving_charges(
    shape: &DSpineShape,
    seats: usize,
    append_rows: usize,
    ranks: usize,
) -> io::Result<(Vec<u64>, u64)> {
    let mut charges = split_charges(shape, seats, append_rows, ranks)?;
    let steps = drafting_card_steps(shape, seats, append_rows, ranks)?;
    let held = steps[2];
    let peak = steps[0].max(steps[1]).saturating_sub(held);
    charges[ranks - 1] = held;
    Ok((charges, peak))
}

/// **[`split_serving_charges`] beside a tensor group under the one byte budget** (2026-11-15): every
/// rank's share without its rings, which are records of that rank's `P` mapped when a seat drafts (its
/// block table alone is held), the drafter's card its share's fixed part, and that card's load-time
/// peak past it: the whole drafter lent to it holds its fixed part alone (no ring mapped before a seat
/// drafts, [`whole_fixed_bytes`]), then the whole image beside its share, then its share. Each share is
/// [`split_device_parts`]' less its rings' records.
pub(crate) fn split_one_budget_charges(
    shape: &DSpineShape,
    seats: usize,
    append_rows: usize,
    ranks: usize,
) -> io::Result<(Vec<u64>, u64)> {
    let rank_shape = tenta_execution_artifact::dspine_rank_shape(shape, ranks)
        .map_err(|error| refused(format!("a DSpine drafter over {ranks} cards: {error}")))?;
    let rings = dspine_pool_rings(seats) as u64 * DSpineDrafter::ring_record_bytes(&rank_shape);
    let charges: Vec<u64> = split_device_parts(shape, seats, append_rows, ranks)?
        .iter()
        .map(|(parts, slots)| parts.total() + slots - rings)
        .collect();
    let held = charges[ranks - 1];
    let whole = whole_fixed_bytes(shape, seats, append_rows)?;
    let image = DSpineDrafter::device_parts(
        shape,
        seats,
        append_rows,
        dspine_pool_rings(seats),
        shape.vocabulary as usize,
    )?
    .image;
    let peak = whole.max(image + held).saturating_sub(held);
    Ok((charges, peak))
}

/// One drafter layer's planes and vectors.
#[derive(Clone, Copy, Debug)]
struct Layer {
    input_norm: u64,
    query: Plane,
    key: Plane,
    value: Plane,
    query_norm: u64,
    key_norm: u64,
    output: Plane,
    post_norm: u64,
    gate: Plane,
    up: Plane,
    down: Plane,
    read: Plane,
    write: Plane,
}

/// The buffers the context append writes, cut for [`APPEND_ROWS`] rows: the accumulated projection,
/// the drafter's own, and the tile, part, key and value rows and the stash (`f32 [target layers, rows,
/// model_dim]`: each captured target layer's rows, kept from where the target's pass leaves them until
/// the context projection reads them after its head), housed where the target lends them or in
/// buffers of the drafter's own ([`AppendRoom`]).
struct Append {
    /// Rows the append's buffers hold: a power of two.
    rows: usize,
    room: AppendRoom,
    accumulated: MemoryBuffer,
}

/// The buffers one draft pass writes, cut for `rows` rows.
struct Draft {
    rows: usize,
    ids: MemoryBuffer,
    hidden: MemoryBuffer,
    normed: MemoryBuffer,
    tile: MemoryBuffer,
    query: MemoryBuffer,
    key: MemoryBuffer,
    value: MemoryBuffer,
    attended: MemoryBuffer,
    projected: MemoryBuffer,
    gate: MemoryBuffer,
    up: MemoryBuffer,
    scaled: MemoryBuffer,
    norms: MemoryBuffer,
    code: MemoryBuffer,
    packed: MemoryBuffer,
    message: MemoryBuffer,
    delta: MemoryBuffer,
    /// Each seat's anchor code, `f32 [seats, code]`, written by the host.
    anchors: MemoryBuffer,
    /// Each row's position, `u32 [rows]`, written by the host: the rotary's table.
    positions_table: MemoryBuffer,
    /// The context append's row fold, a seat's entry each, written by the host.
    append_folds: MemoryBuffer,
    /// The attention's seat records, `[layers, seats, SEAT_RECORD_BYTES]`, written by the host.
    attention_records: MemoryBuffer,
    /// The last write's pre-write state: the rows, their `rms` and the packed rows.
    raw: MemoryBuffer,
    raw_norms: MemoryBuffer,
    raw_packed: MemoryBuffer,
    split: MemoryBuffer,
    /// The head's buffers: the compacted proposal rows of the output norm and of the last write's
    /// weighted pre-write state, `f32 [rows, model_dim]` each; their logits, `f32 [rows,
    /// vocabulary]`; each row's slices' candidates, their logits and their base logits, `[rows,
    /// MAX_CANDIDATES]` each, in host memory.
    proposals: MemoryBuffer,
    weighted: MemoryBuffer,
    logits: MemoryBuffer,
    candidates: MemoryBuffer,
    values: MemoryBuffer,
    bases: MemoryBuffer,
    /// Each row's sixteen positions among its slices' candidates, the second scan's.
    positions: MemoryBuffer,
    /// Each row's sixteen candidates as the head's rows, and their logits (host memory).
    top_ids: MemoryBuffer,
    top_values: MemoryBuffer,
    /// The weighted pre-write rows' half-precision tile, beside the output norm's.
    y_tile: MemoryBuffer,
    /// Every card's region of a split draft's candidates, by rank, copied from the drafter's
    /// buffer the helpers write into.
    gathered: MemoryBuffer,
}

/// **The target's vocabulary head as the drafter's head reads it**: the resident plane the verify
/// reads (BF16 or `Q6_K`, [`reads_head`]), its weights at `base` plus the plane's offset on the
/// drafter's card, and the coarse copy of the same rows the card holds, if it holds one (a BF16
/// head's only).
#[derive(Clone, Copy, Debug)]
pub struct DSpineHead {
    pub plane: Plane,
    pub base: u64,
    /// **The head in two stages** (TF-P02-104 S4, after the reference's coarse head, SGLang DSpine
    /// `layers/fp8/coarse.py`, `fp8/gather.py`): where `Some`, the product over the vocabulary reads
    /// this copy of `plane`'s rows instead of the BF16 plane, each slice's sixteen largest coarse
    /// logits are the shortlist, every one of them is rescored by its own BF16 row over the same
    /// half-precision proposal tile ([`Program::Bf16Rerank`]), and the row's sixteen are the sixteen
    /// largest rescored logits. The base logits are the BF16 rows' as before.
    pub(crate) coarse: Option<CoarseHead>,
}

/// **A coarse copy of a head's rows** ([`DSpineHead::coarse`]): the plane, over exactly the BF16
/// plane's rows and columns, and the base its offset is counted from (the engine's MXFP4 copy of
/// its card's head rows, `ScheduleEngine::build_draft_head`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CoarseHead {
    pub plane: Plane,
    pub base: u64,
}

impl CoarseHead {
    /// The copy, where it covers exactly `head`'s rows and columns and is of another kind.
    #[must_use]
    pub(crate) fn covering(head: &Plane, plane: Plane, base: u64) -> Option<Self> {
        (plane.kind != head.kind && plane.rows == head.rows && plane.columns == head.columns)
            .then_some(Self { plane, base })
    }
}

/// The most candidates a proposal row's slices hand the walk: sixteen of each of at most 64 slices
/// ([`crate::kernels::rerank::slices_of`]).
const MAX_CANDIDATES: usize = 64 * SELECTOR_TOP_K;
/// **The cards a DSpine verify width table is measured on** (TF-P02-104 S4): a row of
/// [`dspine_verify_rows_of`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DspineVerifyTarget {
    /// RDNA4 (the R9700).
    Gfx1201,
}

/// The card this backend's programs are written for.
pub(crate) const DSPINE_VERIFY_TARGET: DspineVerifyTarget = DspineVerifyTarget::Gfx1201;

/// **The verify rows a DSpine request's run carries beside `n` live requests**, entry `n - 1`
/// (TF-P02-104 S4, the owner's decision of 2026-11-09: the draft proposes its whole block, the
/// width verified is chosen by measurement on the card). Its anchor and `rows - 1` proposals.
///
/// **`Gfx1201`, from window a49-dspine-sweep on the pair** (`79f74f312`, 8K prompts, every answer
/// speculation off's; each request's own decode rate, 256 / 1,024 tokens): one request 16 rows
/// (230 against 218 at 12); two to eight 8 (two 126, four 68.5 / 96.2, eight 38.7 / 65.0, where 12
/// and 16 rows at eight cut a round into two verify calls and fall to about 31 / 46). Three, five,
/// six and seven requests were not measured and take their neighbours' 8. `ranks` is the group's
/// size: the pair's row serves one card too until one card is measured.
#[must_use]
pub(crate) const fn dspine_verify_rows_of(
    target: DspineVerifyTarget,
    ranks: usize,
) -> [usize; DSPINE_VERIFY_SEATS] {
    let _ = ranks;
    match target {
        DspineVerifyTarget::Gfx1201 => [16, 8, 8, 8, 8, 8, 8, 8],
    }
}

/// [`dspine_verify_rows_of`] for this backend's card.
#[must_use]
pub const fn dspine_verify_rows(ranks: usize) -> [usize; DSPINE_VERIFY_SEATS] {
    dspine_verify_rows_of(DSPINE_VERIFY_TARGET, ranks)
}

/// **What each kind of pass costs on `target` over a tensor group of `ranks` cards** (ADR-0069 step 6, slice S6-1d, the
/// design note's D2; [`PassCostRow`]: a prompt pass, a step and a verify round, each in units of the call's fixed part,
/// and that part in milliseconds), each part stated where it was fitted on the card and absent otherwise (the
/// coordinator's ruling after S6-1d: one source, no twins; an absent part claims nothing). `None` where no part is
/// stated.
///
/// **The prompt and step parts and the call are not fitted yet, on any card or group: AMD's agent fits them** (the
/// gfx1201 card and pair first, from the windows already measured or one window to fit them); until then the host's
/// planner prices whether a prompt fits the hold by what ran.
///
/// **The verify part is the DSpine verify round's cost** (the serving rule's [`PassCost`]: in units of the round's own
/// fixed part, which holds the drafter's work, a round of `w` rows at `k` thousand positions costs
/// `1 + base_per_k · k + w · (row + row_per_k · k)`), read by a drafting request's adaptive width beside a DSpine drafter only (the host's
/// `compose_pass_rules`); `None` where none was measured (the table's width at every length then).
///
/// **`Gfx1201`, a pair (`ranks` 2), from windows a49-avw and a49-avw3** (Qwen 3.8 27B MXFP4 W4A4,
/// FP8 cache, the drafter split over the pair, one client over HTTP). The sweep (every run fixed at 2
/// to 16 rows by `--diagnostics verify-width`, 2K to 128K prompts, round ms = tokens a round over the
/// decode rate) fits a round as a fixed part of 21.04 ms, 0.0233 ms more a thousand positions, and a
/// row of 0.162 ms, 0.00256 ms more a thousand positions (every round within 2.1 %): in units of the
/// fixed part `base_per_k` 0.0011, `row` 0.0077, `row_per_k` 0.000122. **The row stated is that fit
/// recalibrated**: with it the rule picked 13 to 14 rows at 32K and lost 4.5 % to the table's 16
/// (a49-avw3: 184.7 against 193.4 tok/s), because its geometric acceptance prices deep rows below
/// what DSpine keeps (32K: 4.25 / 4.64 / 5.00 tokens a round at 8 / 12 / 16 rows, where the
/// request's 0.78 says 3.85 / 4.22 / 4.38). Folding the row's no-context part into its growth (`row`
/// 0, `row_per_k` 0.0002: 0.0262 at 128K against the fit's 0.0237) keeps 16 rows through 32K at the
/// acceptance those prompts show and narrows at 64K (11) and 128K (9), the sweep's fastest there
/// being 8 to 12. Beside two to eight requests the table's 8 stays the cap, which the sweep measured
/// fastest at 2, 4 and 8 clients of 8K and 4 of 32K; a fixed part shared by the seats is not stated,
/// since it would narrow those to 6 or 7 rows, which measured slower (a pass's rows cost in steps).
/// Evidence `evidence/TF-P02-104/amd-dspine-adaptive-verify-width-20261112.md`. One card and a group
/// of four are not measured: `None`.
#[must_use]
pub(crate) const fn pass_cost_of(target: DspineVerifyTarget, ranks: usize) -> Option<PassCostRow> {
    match (target, ranks) {
        (DspineVerifyTarget::Gfx1201, 2) => Some(PassCostRow {
            verify: Some(PassCost {
                base_per_k: 0.0011,
                row: 0.0,
                row_per_k: 0.0002,
            }),
            ..PassCostRow::NOTHING
        }),
        _ => None,
    }
}

/// [`pass_cost_of`] for this backend's card.
#[must_use]
pub const fn pass_cost(ranks: usize) -> Option<PassCostRow> {
    pass_cost_of(DSPINE_VERIFY_TARGET, ranks)
}

/// **The proposal rows a draft split over a tensor group carries at most**: eight seats of fifteen
/// proposals, a power of two. A helper's logits of its share of these rows fill at most its buffer of
/// whole rows of a split pass (`schedule::tensor`'s `HEAD_SPLIT_SELECTED` rows of the vocabulary, a
/// share of a group of two or more), and its tiles and scratch its tile slot
/// ([`split_slot_bytes`]).
pub const DSPINE_SPLIT_ROWS: usize = 128;
/// Bytes of one of the three arrays a card's share of a split draft leaves its candidates in: each
/// row's sixteen candidates as the head's rows of the share, their logits and their base logits,
/// `[DSPINE_SPLIT_ROWS, 16]` each.
const SHARE_ARRAY_BYTES: usize = DSPINE_SPLIT_ROWS * SELECTOR_TOP_K * 4;
/// Bytes of a helper's scratch past its two tiles: its slices' candidates and their logits, the
/// second scan's positions, then its three arrays.
const SHARE_SCRATCH_BYTES: usize =
    2 * DSPINE_SPLIT_ROWS * MAX_CANDIDATES * 4 + SHARE_ARRAY_BYTES + DSPINE_SHARE_REGION;

/// **The bytes of a helper's tile slot a split draft uses**: the two tiles and the scratch.
#[must_use]
pub const fn split_slot_bytes(model_dim: usize) -> u64 {
    2 * split_tile_offset(model_dim) + SHARE_SCRATCH_BYTES as u64
}
/// **Bytes of one card's region of a split draft's gathered candidates**: its three arrays.
pub const DSPINE_SHARE_REGION: usize = 3 * SHARE_ARRAY_BYTES;

/// **Where the second tile of a split draft lies past the first** in a helper's tile buffer: the
/// proposal rows' output norm first, the weighted pre-write rows `y` after it, each a tile of up to
/// [`DSPINE_SPLIT_ROWS`] rows of `model_dim`.
#[must_use]
pub const fn split_tile_offset(model_dim: usize) -> u64 {
    (DSPINE_SPLIT_ROWS * model_dim * 2) as u64
}

/// **A DSpine draft whose head is split over a tensor group of any size** (TF-P02-104 S4): every
/// card computes its own share of the vocabulary's logits over the proposal rows, each of its slices'
/// sixteen largest and their exact base logits; the helpers write theirs into this card's `gathered`
/// buffer, a [`DSPINE_SHARE_REGION`] each by rank, and the host merges every card's in rank order.
/// The shares are equal runs of the vocabulary in rank order (rank `r` holds rows `r * share ..`).
#[derive(Clone, Debug)]
pub struct DSpineSplit {
    /// The group's size and this card's rank (the drafter's).
    pub ranks: usize,
    pub rank: usize,
    /// Every helper's tile buffer, as this card addresses it, in rank order.
    pub tiles: Vec<u64>,
    /// This card's buffer the helpers' regions land in.
    pub gathered: u64,
}

/// **The device exchange of a DSpine drafter split over a tensor group** (TF-P02-104 S4, the owner's
/// terms of 2026-11-09): at each of a layer's two residual sums, this card writes its partial (its
/// projected rows) into its own slot on every card of the group, its own included, in rank order —
/// rounded to BF16 (`PackBf16`, two bytes a value) under the default exchange, as it is under
/// `--exchange-precision f32` — raises its exchange signal, waits for every other card's, and sums
/// the group's slots by the rank tree into its projected rows (`DspineRankSum`), so every card adds the
/// same sum to the same residual and holds the same bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DSpineExchange {
    /// The group's size (two or more) and this card's rank.
    pub ranks: usize,
    pub rank: usize,
    /// Whether the partials cross as BF16 (the default) or exactly.
    pub bf16: bool,
    /// By rank, each card's slot region as this card addresses it, its own included: card `r`'s region
    /// holds two sets of `ranks` slots of `slot_bytes` ([`Self::region_bytes`]), the set of a layer's
    /// exchange `part` at `part * ranks * slot_bytes` and sender `s`'s slot in it at `s * slot_bytes`.
    ///
    /// **Two sets, because one card may run one exchange ahead of another**: a card that has summed
    /// exchange `k` writes its partial of `k + 1` while a slower card may not yet have read its
    /// partials of `k`. It cannot run two ahead: past `k + 1` it waits for every card's signal of
    /// `k + 1`, which each raises only after it summed `k`. A layer's two exchanges alternate, so
    /// the set is the exchange's part (window a49-dspine-tp4 found one set read overwritten).
    pub regions: Vec<u64>,
    /// Bytes of one slot: at least [`Self::slot_bytes`] for the drafter's widest draft.
    pub slot_bytes: u64,
}

impl DSpineExchange {
    /// **The bytes one slot needs** for a drafter of `shape` drafting up to `draft_seats` seats: a
    /// pass's rows times the model's width in `f32` (a BF16 slot uses half).
    #[must_use]
    pub(crate) fn slot_bytes(shape: &DSpineShape, draft_seats: usize) -> u64 {
        (draft_seats.next_power_of_two() * shape.block_size * shape.model_dim * 4) as u64
    }

    /// **The bytes of one card's region**: two sets of a slot a card of the group.
    #[must_use]
    pub(crate) const fn region_bytes(ranks: usize, slot_bytes: u64) -> u64 {
        2 * ranks as u64 * slot_bytes
    }

    /// The first byte of the slot set of exchange `part` in a region.
    const fn set(&self, part: usize) -> u64 {
        (part % 2) as u64 * self.ranks as u64 * self.slot_bytes
    }

    /// **Admits the exchange for a drafter of `shape` drafting up to `draft_seats` seats**: a group of
    /// two or more within the widest group, this card's rank inside it, a region a card, and slots
    /// wide enough for the widest draft. Refused by name otherwise.
    fn admit(&self, shape: &DSpineShape, draft_seats: usize) -> io::Result<()> {
        if self.ranks < 2
            || self.ranks > crate::kernels::group::MAX_GROUP_CARDS.min(RANK_SUM_MAX_RANKS)
            || self.rank >= self.ranks
            || self.regions.len() != self.ranks
            || self.regions.contains(&0)
            || self.slot_bytes < Self::slot_bytes(shape, draft_seats)
            || self.slot_bytes > u64::from(u32::MAX)
            || !self.slot_bytes.is_multiple_of(16)
        {
            return Err(refused(format!(
                "a split DSpine drafter's exchange names rank {} of {} over {} regions of {} bytes",
                self.rank,
                self.ranks,
                self.regions.len(),
                self.slot_bytes
            )));
        }
        Ok(())
    }

    /// **This card's partial written into its slot on every card**, in rank order: `count` values of
    /// `partial`, packed to BF16 or copied as they are, into the set of exchange `part`.
    fn share(&self, partial: u64, count: usize, part: usize) -> Vec<Dispatch> {
        let own = self.set(part) + self.rank as u64 * self.slot_bytes;
        self.regions
            .iter()
            .enumerate()
            .map(|(index, region)| {
                let mut dispatch = if self.bf16 {
                    Dispatch {
                        program: Program::Elementwise,
                        barrier: true,
                        workgroups: count.div_ceil(256) as u32,
                        arguments: elementwise_flat(
                            region + own,
                            partial,
                            partial,
                            0,
                            count,
                            ElementwiseOp::PackBf16,
                        ),
                    }
                } else {
                    copy(region + own, partial, count * 4)
                };
                // the writes read the same partial: behind the first one's barrier side by side
                dispatch.barrier = index == 0;
                dispatch
            })
            .collect()
    }

    /// **The group's slots of exchange `part` summed by the rank tree into `out`**, `count` values (a
    /// multiple of [`RANK_SUM_ELEMENTS`]).
    fn sum(&self, out: u64, count: usize, part: usize) -> Dispatch {
        Dispatch {
            program: Program::DspineRankSum,
            barrier: true,
            workgroups: (count / RANK_SUM_ELEMENTS) as u32,
            arguments: vec![
                (0, out),
                (8, self.regions[self.rank] + self.set(part)),
                (16, count as u64 | (self.slot_bytes << 32)),
                (24, self.ranks as u64 | (u64::from(self.bf16) << 32)),
            ],
        }
    }
}

/// The values one workgroup of `DspineRankSum` sums: four a thread of 256.
pub const RANK_SUM_ELEMENTS: usize = 1024;

/// **The widest group whose rank tree `DspineRankSum` walks** (one unrolled tree a group size, under
/// the program's 32 KiB bound): a DSpine split over more ranks is refused by name. `kernel-forge`'s
/// `dspine::RANK_SUM_MAX_RANKS`.
pub const RANK_SUM_MAX_RANKS: usize = 16;

/// **A helper's share of a split DSpine draft**, once the drafter's two tiles have landed in `tile`:
/// its `share` of the head over the `compact` proposal rows into `logits` (a buffer of this card's
/// own), each of the first `scanned` rows' sixteen largest and their base logits over the second
/// tile, in a scratch past the tiles in the same slot ([`split_slot_bytes`]), then the three arrays
/// copied into `region` on the drafter's card. Every value is the one the drafter's card computes
/// over the same rows of the head: a row of a product depends on its own weights alone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assist_plan(
    share: &Plane,
    base: u64,
    coarse: Option<&CoarseHead>,
    tile: u64,
    logits: u64,
    region: u64,
    (scanned, compact): (usize, usize),
    model_dim: usize,
) -> io::Result<Vec<Dispatch>> {
    let slices = crate::kernels::rerank::slices_of(share.rows)
        .filter(|slices| slices * SELECTOR_TOP_K <= MAX_CANDIDATES)
        .ok_or_else(|| refused("a share of the head the resident slices do not cut"))?;
    let rerank = head_rerank(share.kind)
        .filter(|_| compact <= DSPINE_SPLIT_ROWS && scanned <= compact)
        .ok_or_else(|| refused("a split DSpine head of another kind or wider than its tiles"))?;
    let scratch = tile + 2 * split_tile_offset(model_dim);
    let partial = (DSPINE_SPLIT_ROWS * MAX_CANDIDATES * 4) as u64;
    let arrays = scratch + 2 * partial + SHARE_ARRAY_BYTES as u64;
    let coarse = coarse.filter(|coarse| {
        share.kind == Kind::Bf16
            && coarse.plane.rows == share.rows
            && coarse.plane.columns == share.columns
    });
    let mut plan = vec![match coarse {
        Some(coarse) => gemm(&coarse.plane, logits, tile, coarse.base, compact)?,
        None => gemm(share, logits, tile, base, compact)?,
    }];
    plan.extend(head_scan(
        &HeadScan {
            rerank,
            weights: base + share.offset,
            logits,
            rescore: coarse.map(|_| tile),
            activation: tile + split_tile_offset(model_dim),
            partial_ids: scratch,
            partial_values: scratch + partial,
            positions: scratch + 2 * partial,
            ids: arrays,
            values: arrays + SHARE_ARRAY_BYTES as u64,
            bases: arrays + 2 * SHARE_ARRAY_BYTES as u64,
        },
        share.rows,
        slices,
        scanned,
        model_dim,
    ));
    plan.push(copy(region, arrays, DSPINE_SHARE_REGION));
    Ok(plan)
}

/// Where one card's scan of its share of the head reads and writes.
struct HeadScan {
    /// The program that gives each candidate its base logit by its own row ([`head_rerank`] of the
    /// head's encoding).
    rerank: Program,
    weights: u64,
    logits: u64,
    /// **The proposal rows' tile the logits were computed over, where they are a coarse head's**:
    /// every slice's candidates are then rescored by their BF16 rows over it before the row's
    /// sixteen are chosen.
    rescore: Option<u64>,
    activation: u64,
    /// Each slice's sixteen largest of a row (`[rows, per_row]`) and their logits.
    partial_ids: u64,
    partial_values: u64,
    /// The row's sixteen largest among them, as positions (`[rows, 16]`).
    positions: u64,
    /// Those sixteen as the head's rows, their logits and their base logits (`[rows, 16]` each).
    ids: u64,
    values: u64,
    bases: u64,
}

/// **The scan of a card's share of the head**: each slice's sixteen largest logits of each of the
/// first `scanned` rows (rows of `rows` logits), the row's sixteen largest among those (the larger
/// first, then the lower position: the row's own sixteen largest, ties to the lower row of the head),
/// those positions resolved to the head's rows, and each of the sixteen's base logit by its own row
/// of the head over the activation tile ([`head_rerank`] of the head's encoding). Over a coarse head's
/// logits ([`HeadScan::rescore`], a BF16 head's) every slice's candidate is first given its BF16
/// row's logit, so the row's sixteen are chosen by those.
fn head_scan(
    scan: &HeadScan,
    rows: usize,
    slices: usize,
    scanned: usize,
    d: usize,
) -> Vec<Dispatch> {
    use crate::kernels::rerank as r;
    let slice = rows / slices;
    let per_row = slices * SELECTOR_TOP_K;
    let both = |count: usize| (count as u64) | ((count as u64) << 32);
    let rescore = scan.rescore.map(|tile| Dispatch {
        program: Program::Bf16Rerank,
        barrier: true,
        workgroups: (scanned * per_row / (r::RERANK_THREADS / 32)) as u32,
        arguments: vec![
            (r::RERANK_VALUES_ARGUMENT, scan.partial_values),
            (r::RERANK_INDICES_ARGUMENT, scan.partial_ids),
            (r::RERANK_ACTIVATION_ARGUMENT, tile),
            (r::RERANK_WEIGHTS_ARGUMENT, scan.weights),
            (
                r::RERANK_STEPS_ARGUMENT,
                (d / 256) as u64 | (u64::from(per_row.trailing_zeros()) << 32),
            ),
            (r::RERANK_SLICE_ARGUMENT, slice as u64),
            (r::RERANK_SCATTER_ARGUMENT, 0),
            (r::RERANK_SCATTER_STRIDE_ARGUMENT, 0),
        ],
    });
    let mut plan = vec![Dispatch {
        program: Program::F32Top16,
        barrier: true,
        workgroups: (scanned * slices) as u32,
        arguments: vec![
            (0, scan.partial_ids),
            (8, scan.partial_values),
            (16, scan.logits),
            (24, both(slice)),
        ],
    }];
    plan.extend(rescore);
    plan.extend([
        Dispatch {
            program: Program::F32Top16,
            barrier: true,
            workgroups: scanned as u32,
            arguments: vec![
                (0, scan.positions),
                (8, scan.values),
                (16, scan.partial_values),
                (24, both(per_row)),
            ],
        },
        Dispatch {
            program: Program::DspineResolve,
            barrier: true,
            workgroups: scanned as u32,
            arguments: vec![
                (0, scan.ids),
                (8, scan.positions),
                (16, scan.partial_ids),
                (24, per_row as u64 | ((slice as u64) << 32)),
            ],
        },
        Dispatch {
            program: scan.rerank,
            barrier: true,
            workgroups: (scanned * SELECTOR_TOP_K / (r::RERANK_THREADS / 32)) as u32,
            arguments: vec![
                (r::RERANK_VALUES_ARGUMENT, scan.bases),
                (r::RERANK_INDICES_ARGUMENT, scan.ids),
                (r::RERANK_ACTIVATION_ARGUMENT, scan.activation),
                (r::RERANK_WEIGHTS_ARGUMENT, scan.weights),
                (
                    r::RERANK_STEPS_ARGUMENT,
                    (d / 256) as u64 | (u64::from(SELECTOR_TOP_K.trailing_zeros()) << 32),
                ),
                (r::RERANK_SLICE_ARGUMENT, 0),
                (r::RERANK_SCATTER_ARGUMENT, 0),
                (r::RERANK_SCATTER_STRIDE_ARGUMENT, 0),
            ],
        },
    ]);
    plan
}

/// **How the last draft's head was cut**: its slices' candidates a row and a slice's length, and
/// the group whose shares it was cut over (one card: one share, rank zero).
#[derive(Clone, Copy, Debug, Default)]
struct Sliced {
    per_row: usize,
    share: usize,
    ranks: usize,
    rank: usize,
    /// Where the plan's head begins (the proposal rows' compaction) and its scan (the slices'
    /// candidates and their base logits): what the card test's cost measurement cuts the plan at.
    #[cfg_attr(not(test), allow(dead_code))]
    head_at: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    scan_at: usize,
}

/// **A draft's head as the card left it** ([`DSpineDrafter::read_head`]).
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct HeadRead {
    pub logits: Vec<f32>,
    pub ids: Vec<u32>,
    pub values: Vec<f32>,
    pub bases: Vec<f32>,
    pub tile: Vec<u8>,
}

/// Codebook rows one product of the sender table's build carries.
const TABLE_CHUNK: usize = 2048;
/// Vocabulary rows one product of the score table's build covers: whole 128-row tiles that cut the
/// published vocabulary of 248,320 into ten.
const TABLE_HEAD_ROWS: usize = 24_832;

/// **The DSpine drafter resident on one card**, a ring for each of its seats.
pub struct DSpineDrafter {
    shape: DSpineShape,
    weights: MemoryBuffer,
    /// The image's host table, `BF16 [vocabulary, code]` little-endian, read in place.
    codebook: Vec<u8>,
    context: Vec<Plane>,
    context_norm: u64,
    output_norm: u64,
    packed: Plane,
    gate_bias: u64,
    /// The same bias, `f32 [rank]`, for the walk's tables.
    gate_bias_host: Vec<f32>,
    /// The head rows a draft's logits buffer holds: the whole vocabulary on one card, the drafting
    /// rank's share of a split drafter, none on a helper rank (whose share of the head is the
    /// engine's own, `assist_plan`).
    head_rows: usize,
    layers: Vec<Layer>,
    /// **Every layer's ring keys and values** ([`RingCache`]): buffers backed at the load, or ring
    /// records of the one byte budget mapped when a seat takes its ring.
    rings: RingCache,
    block_table: MemoryBuffer,
    block_map: BlockTable,
    /// **Positions each seat's context holds**, or `None` when a pass wrote the seat out of order
    /// and its context is unknown; and the logical position of its ring's first row.
    held: Vec<Option<usize>>,
    base: Vec<usize>,
    /// **The first position of each seat's ring a followed pass wrote** (ABI 48): the positions
    /// before it were passed over ([`Self::pass_over`]) and the ring holds no rows for them, so a
    /// cut below it leaves the context unknown.
    real: Vec<usize>,
    /// The ring each seat holds, taken at its first append and given back with its sequence.
    pool: crate::kernels::dflash::RingPool,
    stage: MemoryBuffer,
    append: Append,
    draft: Draft,
    /// The seats one draft pass carries at most.
    draft_seats: usize,
    /// **The residual rows after each layer's attention, MLP and bridge write** (development only,
    /// [`Self::enable_trace`]): `f32 [layers, 3, draft rows, model_dim]` in host memory.
    trace: Option<MemoryBuffer>,
    /// The output norm's weights, `f32 [model_dim]`, read from the image (the score table's build).
    output_weights: Vec<f32>,
    /// The walk's tables, once [`Self::build_walk_tables`] has built them.
    walk: Option<WalkTables>,
    /// How the last draft's head was cut.
    sliced: Sliced,
    /// **Where the last draft's plan sums the group's partials** (TF-P02-104 S4, the drafter split
    /// over a tensor group): the index of each residual addition of an attention output and of a
    /// down projection, two a layer, in plan order. A rank's drafter (`dspine_rank_shape`) computes
    /// a partial of each into its projected rows; the group's exchange sums every rank's partial by
    /// the rank tree into those rows before the addition runs. A whole drafter's plan has the same
    /// points and needs nothing there. Read by the card test's host exchange until the group's device
    /// exchange (the next step) reads it.
    #[cfg_attr(not(test), allow(dead_code))]
    exchanges: Vec<usize>,
    /// **The group's device exchange**, when this drafter is a rank of a drafter split over a tensor
    /// group ([`Self::set_exchange`]); `None` for a whole drafter, or a rank whose sums the card test
    /// takes on the host.
    exchange: Option<DSpineExchange>,
}

/// **What a draft pass left**, read back: each block's output-norm rows and the last write's
/// pre-write state, row-major over the blocks of the pass.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftRows {
    pub normed: Vec<f32>,
    pub raw: Vec<f32>,
    pub rms: Vec<f32>,
    pub packed: Vec<f32>,
}

impl DSpineDrafter {
    /// **Makes a drafter resident**: `image` (laid out by [`DSpineLayout::of`] for `shape`) on the
    /// card but its codebook, which stays in host memory; a ring of [`DSPINE_RING_POSITIONS`] for each
    /// of `seats`, and the buffers of an append and of a draft of up to `draft_seats` seats. A drafter
    /// made alone houses its append's rows in buffers of its own ([`Self::house_own`]); the plugin's
    /// load makes it with [`Self::resident`] and houses them at attach.
    pub fn new(
        native: &NativeContext,
        shape: DSpineShape,
        image: &[u8],
        seats: usize,
        append_rows: usize,
        draft_seats: usize,
    ) -> io::Result<Self> {
        Self::new_with_rings(
            native,
            shape,
            image,
            (seats, append_rows, draft_seats),
            RingMode::Buffers,
        )
    }

    /// **[`Self::new`] with its rings housed as `mode` says** ([`Self::resident_with_rings`]).
    pub fn new_with_rings(
        native: &NativeContext,
        shape: DSpineShape,
        image: &[u8],
        (seats, append_rows, draft_seats): (usize, usize, usize),
        mode: RingMode,
    ) -> io::Result<Self> {
        let layout = DSpineLayout::of(&shape).map_err(|error| refused(error.to_string()))?;
        if image.len() != layout.total_bytes() {
            return Err(refused(format!(
                "a DSpine image of {} bytes; its layout is {}",
                image.len(),
                layout.total_bytes()
            )));
        }
        let (card, table) = image.split_at(layout.device_bytes());
        let mut weights = device(native, card.len() as u64)?;
        weights.hold_as(crate::memory::ChargedAs::Weights);
        weights.write(0, card)?;
        let head_rows = shape.vocabulary as usize;
        let mut drafter = Self::resident_with_rings(
            native,
            shape,
            weights,
            table.to_vec(),
            (seats, append_rows, draft_seats),
            head_rows,
            mode,
        )?;
        // a drafter made alone appends with no target to lend it rows
        drafter.house_own(native)?;
        Ok(drafter)
    }

    /// **Makes a drafter resident over an image already on the card**: `weights` holds the image's
    /// card part (laid out by [`DSpineLayout::of`] for `shape`) and `table` its host part, the
    /// codebook, which is moved in and read in place. The plugin's load writes the image straight
    /// into `weights`. `head_rows` are the head rows a draft's logits buffer holds: the whole
    /// vocabulary on one card, a drafting rank's share, zero on a helper rank of a split drafter.
    pub fn resident(
        native: &NativeContext,
        shape: DSpineShape,
        weights: MemoryBuffer,
        table: Vec<u8>,
        dims: (usize, usize, usize),
        head_rows: usize,
    ) -> io::Result<Self> {
        Self::resident_with_rings(
            native,
            shape,
            weights,
            table,
            dims,
            head_rows,
            RingMode::Buffers,
        )
    }

    /// **[`Self::resident`] with its rings housed as `mode` says**: buffers backed here
    /// ([`RingMode::Buffers`], every pool kind on the wire), or ring records reserved here and mapped
    /// from the one byte budget of the target it attaches to when a seat takes its ring
    /// ([`RingMode::Records`], the memory plan's S4b).
    pub fn resident_with_rings(
        native: &NativeContext,
        shape: DSpineShape,
        weights: MemoryBuffer,
        table: Vec<u8>,
        (seats, append_rows, draft_seats): (usize, usize, usize),
        head_rows: usize,
        mode: RingMode,
    ) -> io::Result<Self> {
        let layout = DSpineLayout::of(&shape).map_err(|error| refused(error.to_string()))?;
        if shape.head_dim != 128
            || !DSPINE_HEADS.contains(&shape.heads)
            || shape.heads != 4 * shape.kv_heads
            || dspine_append(shape.kv_width()).is_none()
            || shape.block_size != 16
            || shape.window != 8192
        {
            return Err(refused(format!(
                "the DSpine programs are compiled for 32, 16 or 8 heads of 128 over a quarter of them \
                 (one card, or one rank of a group of two or four), a block of 16 and a window of 8,192; \
                 this drafter has {} heads over {}",
                shape.heads, shape.kv_heads
            )));
        }
        if seats == 0 || draft_seats == 0 || draft_seats > seats {
            return Err(refused(
                "a drafter of no seat, or a draft wider than its seats",
            ));
        }
        let codebook_placed = layout
            .placed_table(DSpineTable::Codebook)
            .map_err(|error| refused(error.to_string()))?;
        if weights.size() < layout.device_bytes() || table.len() != codebook_placed.bytes() {
            return Err(refused(
                "the drafter's card part or codebook is not its layout's length",
            ));
        }
        let codebook = table;
        let base = weights.va();
        let mut layers = Vec::with_capacity(shape.layers);
        for index in 0..shape.layers {
            let matrix = |kind| plane(&layout, kind, index);
            let vector = |kind| vector(base, &layout, kind, index);
            layers.push(Layer {
                input_norm: vector(DSpineVector::InputNorm)?,
                query: matrix(DSpineMatrix::Query)?,
                key: matrix(DSpineMatrix::Key)?,
                value: matrix(DSpineMatrix::Value)?,
                query_norm: vector(DSpineVector::QueryNorm)?,
                key_norm: vector(DSpineVector::KeyNorm)?,
                output: matrix(DSpineMatrix::Output)?,
                post_norm: vector(DSpineVector::PostAttentionNorm)?,
                gate: matrix(DSpineMatrix::Gate)?,
                up: matrix(DSpineMatrix::Up)?,
                down: matrix(DSpineMatrix::Down)?,
                read: matrix(DSpineMatrix::Read)?,
                write: matrix(DSpineMatrix::Write)?,
            });
        }
        let context = (0..shape.target_layers.len())
            .map(|index| plane(&layout, DSpineMatrix::Context, index))
            .collect::<io::Result<Vec<_>>>()?;
        let rings = dspine_pool_rings(seats);
        let block_map =
            BlockTable::identity(ring_geometry(&shape, rings, mode)?).map_err(io::Error::other)?;
        let table_bytes = block_map.to_le_bytes();
        let sizes = device_sizes(&shape, rings, (append_rows, draft_seats, head_rows), mode)?;
        let mut next_size = sizes.iter().copied();
        let mut next = || -> io::Result<MemoryBuffer> {
            device(
                native,
                next_size.next().ok_or_else(|| {
                    refused("the drafter's buffer table is shorter than its buffers")
                })?,
            )
        };
        let mut block_table = next()?;
        block_table.write(0, &table_bytes)?;
        let layer_bytes = (DSPINE_RING_POSITIONS * shape.kv_width() * 2) as u64;
        let ring_cache = match mode {
            RingMode::Buffers => {
                let (mut keys, mut values) = (Vec::new(), Vec::new());
                for _ in 0..shape.layers {
                    keys.push(next()?);
                    values.push(next()?);
                }
                RingCache::buffers(keys, values, layer_bytes)
            }
            RingMode::Records => RingCache::records(
                native,
                rings,
                shape.layers,
                layer_bytes,
                (BLOCK_POSITIONS * shape.kv_width() * 2) as u64,
            )?,
        };
        debug_assert_eq!(ring_cache.stride(), ring_stride(&shape, mode));
        let f32_rows = |rows: usize, width: usize| (rows * width * 4) as u64;
        let room = next()?;
        let append = Append {
            rows: append_pass_rows(append_rows),
            room: AppendRoom::new(room, append_sizes(&shape, append_rows))?,
            accumulated: next()?,
        };
        let stage = next()?;
        let rows = draft_seats.next_power_of_two() * shape.block_size;
        let draft = Draft {
            rows,
            ids: host(native, (rows * 4) as u64)?,
            hidden: next()?,
            normed: next()?,
            tile: next()?,
            query: next()?,
            key: next()?,
            value: next()?,
            attended: next()?,
            projected: next()?,
            gate: next()?,
            up: next()?,
            scaled: next()?,
            norms: next()?,
            code: next()?,
            packed: next()?,
            message: next()?,
            delta: next()?,
            anchors: host(native, f32_rows(draft_seats, shape.code))?,
            positions_table: host(native, f32_rows(rows, 1))?,
            append_folds: host(native, (draft_seats * ROW_ENTRY_BYTES) as u64)?,
            attention_records: host(
                native,
                (shape.layers * draft_seats * SEAT_RECORD_BYTES) as u64,
            )?,
            raw: next()?,
            // the walk reads these two: in host memory, so its reads are not over the bus
            raw_norms: host(native, f32_rows(rows, 1))?,
            raw_packed: host(native, f32_rows(rows, 3 * shape.rank))?,
            split: next()?,
            proposals: next()?,
            weighted: next()?,
            logits: next()?,
            candidates: host(native, f32_rows(rows, MAX_CANDIDATES))?,
            values: host(native, f32_rows(rows, MAX_CANDIDATES))?,
            bases: host(native, f32_rows(rows, SELECTOR_TOP_K))?,
            positions: host(native, f32_rows(rows, SELECTOR_TOP_K))?,
            top_ids: host(native, f32_rows(rows, SELECTOR_TOP_K))?,
            top_values: host(native, f32_rows(rows, SELECTOR_TOP_K))?,
            y_tile: next()?,
            gathered: host(
                native,
                (crate::kernels::group::MAX_GROUP_CARDS * DSPINE_SHARE_REGION) as u64,
            )?,
        };
        if next_size.next().is_some() {
            return Err(refused(
                "the drafter's buffer table is longer than its buffers",
            ));
        }
        let floats_of = |kind: DSpineVector| -> io::Result<Vec<f32>> {
            let placed = layout
                .placed_vector(kind, 0)
                .map_err(|error| refused(error.to_string()))?;
            let mut bytes = vec![0_u8; placed.elements * 4];
            weights.read(placed.offset, &mut bytes)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect())
        };
        let output_weights = floats_of(DSpineVector::OutputNorm)?;
        let gate_bias = floats_of(DSpineVector::GateBias)?;
        Ok(Self {
            context,
            context_norm: vector(base, &layout, DSpineVector::ContextNorm, 0)?,
            output_norm: vector(base, &layout, DSpineVector::OutputNorm, 0)?,
            packed: plane(&layout, DSpineMatrix::Packed, 0)?,
            gate_bias: vector(base, &layout, DSpineVector::GateBias, 0)?,
            layers,
            rings: ring_cache,
            block_table,
            block_map,
            held: vec![Some(0); seats],
            base: vec![0; seats],
            real: vec![0; seats],
            pool: crate::kernels::dflash::RingPool::new(seats, rings),
            stage,
            append,
            draft,
            draft_seats,
            trace: None,
            output_weights,
            walk: None,
            sliced: Sliced::default(),
            exchanges: Vec::new(),
            exchange: None,
            gate_bias_host: gate_bias,
            head_rows,
            codebook,
            weights,
            shape,
        })
    }

    /// This drafter's image on the card.
    pub(crate) fn weights_va(&self) -> u64 {
        self.weights.va()
    }

    /// **Whether this drafter is a rank of a drafter split over a tensor group** ([`Self::set_exchange`]):
    /// its sums wait for every other rank's partials, so it never drafts alone.
    #[must_use]
    pub(crate) const fn is_rank(&self) -> bool {
        self.exchange.is_some()
    }

    /// The codebook, the image's host part.
    pub(crate) fn codebook(&self) -> &[u8] {
        &self.codebook
    }

    /// The target pass rows one append carries.
    #[must_use]
    pub(crate) const fn append_rows(&self) -> usize {
        self.append.rows
    }

    #[must_use]
    pub const fn shape(&self) -> &DSpineShape {
        &self.shape
    }

    /// **The device bytes a drafter for `shape` takes** beside `seats` seats, appending target passes
    /// of `append_rows` and drafting `draft_seats` seats a pass: its image's card part and every
    /// buffer [`Self::new`] allocates, rounded as the allocator rounds them — what placement counts
    /// before anything is loaded. **The append's housed rows are not among them** (owner decision of
    /// 2026-11-13): one whole card lends them from its target's feed-forward rows, and an attach
    /// beside any other target allocates [`Self::unlent_bytes`].
    pub fn device_bytes(
        shape: &DSpineShape,
        seats: usize,
        append_rows: usize,
        draft_seats: usize,
    ) -> io::Result<u64> {
        Self::device_parts(
            shape,
            seats,
            append_rows,
            draft_seats,
            shape.vocabulary as usize,
        )
        .map(|parts| parts.loaded())
    }

    /// **One ring record of the one byte budget** ([`RingMode::Records`]): every layer's keys and
    /// values of a ring and a tail block, in whole granules.
    #[must_use]
    pub fn ring_record_bytes(shape: &DSpineShape) -> u64 {
        ring_stride(shape, RingMode::Records)
    }

    /// **The device bytes an attach beside a target that lends no rows adds** ([`Self::house_own`]):
    /// the append's tile, part, key and value rows and a stash of every row of an `append_rows` pass.
    #[must_use]
    pub fn unlent_bytes(shape: &DSpineShape, append_rows: usize) -> u64 {
        append_sizes(shape, append_rows).own_bytes()
    }

    /// **[`Self::device_bytes`] by part**, for a drafter whose logits buffer holds `head_rows` head
    /// rows (TF-P02-104 S4: a split rank's line names where its bytes go).
    pub(crate) fn device_parts(
        shape: &DSpineShape,
        seats: usize,
        append_rows: usize,
        draft_seats: usize,
        head_rows: usize,
    ) -> io::Result<DSpineDeviceParts> {
        // **Every ring a record backed at the attach** beside a target cut at its size (a drafter's
        // rings are reserved as records at its load whatever pool kind it names, 2026-11-15)
        let mut parts = Self::device_parts_in(
            shape,
            seats,
            (append_rows, draft_seats, head_rows),
            RingMode::Records,
        )?;
        parts.rings += dspine_pool_rings(seats) as u64 * Self::ring_record_bytes(shape);
        Ok(parts)
    }

    /// **[`Self::device_parts`] for rings housed as `mode` says**: under the one byte budget
    /// ([`RingMode::Records`]) the rings' part is the block table and the records' zero seed
    /// ([`crate::kernels::ring_cache::records_device_bytes`]), every ring a record of the budget
    /// ([`Self::ring_record_bytes`]).
    pub(crate) fn device_parts_in(
        shape: &DSpineShape,
        seats: usize,
        (append_rows, draft_seats, head_rows): (usize, usize, usize),
        mode: RingMode,
    ) -> io::Result<DSpineDeviceParts> {
        let layout = DSpineLayout::of(shape).map_err(|error| refused(error.to_string()))?;
        // **Each buffer in whole granules, as the card takes it** (2026-11-14, window a49-amdmem: the
        // split pair's every card held about 90 MB past its share, the 36 buffers a rank's drafter
        // allocates each rounded up to 2 MiB; a DFlash drafter's charge rounds the same way)
        let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
        let rounded = |bytes: u64| {
            crate::kernels::qwen::allocation_bytes(bytes.max(4096)).div_ceil(granule) * granule
        };
        let sizes = device_sizes(
            shape,
            dspine_pool_rings(seats),
            (append_rows, draft_seats, head_rows),
            mode,
        )?;
        // the table and the rings' keys and values, then the append's seven buffers, then the draft's
        let rings_end = match mode {
            RingMode::Buffers => 1 + 2 * shape.layers,
            RingMode::Records => 1,
        };
        let sum = |part: &[u64]| part.iter().copied().map(rounded).sum::<u64>();
        let (rings, rest) = sizes.split_at(rings_end.min(sizes.len()));
        let (append, draft) = rest.split_at(APPEND_BUFFERS.min(rest.len()));
        let housed = append_sizes(shape, append_rows).own_bytes();
        // **a pool of records holds its zero seed beside them** (`RingCache::records`)
        let seed = match mode {
            RingMode::Buffers => 0,
            RingMode::Records => crate::kernels::ring_cache::records_device_bytes(),
        };
        Ok(DSpineDeviceParts {
            image: rounded(layout.device_bytes() as u64),
            rings: sum(rings) + seed,
            append: sum(append) + housed,
            draft: sum(draft),
            housed,
        })
    }

    /// **Takes this drafter apart into its image's card part and what remaking it needs** ([`DSpineLent`]):
    /// its rings and every other buffer are freed here.
    pub(crate) fn into_image(self) -> (MemoryBuffer, DSpineLent) {
        let seats = self.seats();
        let ring_mode = self.rings.mode();
        let Self {
            weights,
            codebook,
            shape,
            append,
            draft_seats,
            ..
        } = self;
        (
            weights,
            DSpineLent {
                shape,
                codebook,
                seats,
                append_rows: append.rows,
                draft_seats,
                rings: ring_mode,
            },
        )
    }

    /// The head rows this drafter's logits buffer holds.
    #[must_use]
    pub(crate) const fn head_rows(&self) -> usize {
        self.head_rows
    }

    /// **The host bytes a drafter for `shape` holds**: the codebook, and the walk's two tables
    /// ([`Self::build_walk_tables`]), each `BF16`.
    pub fn host_bytes(shape: &DSpineShape) -> io::Result<u64> {
        let layout = DSpineLayout::of(shape).map_err(|error| refused(error.to_string()))?;
        let vocabulary = shape.vocabulary as u64;
        Ok((layout.total_bytes() - layout.device_bytes()) as u64
            + vocabulary * 3 * shape.rank as u64 * 2)
    }

    /// Positions `seat`'s context holds; `None` when it is unknown.
    #[must_use]
    pub fn held(&self, seat: usize) -> Option<usize> {
        self.held.get(seat).copied().flatten()
    }

    /// **What `--diagnostics seat-trace` prints of `seat`**: the logical position its window's first
    /// row holds and the ring it holds (`None` for none), beside the rings free.
    #[must_use]
    pub fn traced(&self, seat: usize) -> (usize, Option<usize>, usize) {
        (
            self.base.get(seat).copied().unwrap_or(0),
            self.pool.region(seat),
            self.pool.free(),
        )
    }

    /// The seats one draft pass carries.
    #[must_use]
    pub const fn draft_seats(&self) -> usize {
        self.draft_seats
    }

    /// The seats this drafter was cut for.
    #[must_use]
    pub fn seats(&self) -> usize {
        self.held.len()
    }

    /// Whether `seat` holds a ring: only a seat that does can draft.
    #[must_use]
    pub fn has_ring(&self, seat: usize) -> bool {
        self.pool.region(seat).is_some()
    }

    /// Appends that found the pool dry since the drafter was made.
    #[must_use]
    pub fn ring_dry(&self) -> u64 {
        self.pool.dry()
    }

    /// Whether a pass of `count` rows can be captured.
    #[must_use]
    pub const fn captures(&self, count: usize) -> bool {
        count <= self.append.rows
    }

    /// **Houses the append's rows in the target's `lent` rows** (one whole card, owner decision of
    /// 2026-11-13), `false` (nothing changed) where they do not hold them.
    pub(crate) fn house_lent(&mut self, lent: &TargetRows) -> bool {
        self.append.room.house_lent(lent)
    }

    /// **Houses the append's rows in buffers of the drafter's own** ([`Self::unlent_bytes`]): beside a
    /// target that lends none (a rank of a tensor group) or for a card test of the drafter alone.
    pub fn house_own(&mut self, native: &NativeContext) -> io::Result<()> {
        self.append.room.house_own(native)
    }

    /// Gives the append's rows back at detach: a target's are its own again, the drafter's own freed.
    pub(crate) fn unhouse(&mut self) {
        self.append.room.unhouse();
    }

    /// Gives every ring back and draws them on no ledger (the detach).
    pub(crate) fn undraw_rings(&mut self) -> io::Result<()> {
        self.rings.undraw()
    }

    /// The device bytes its attach allocated for the append's rows ([`Self::unlent_bytes`] or nothing).
    pub(crate) fn own_rows_bytes(&self) -> u64 {
        self.append.room.own_bytes()
    }

    /// Every layer's ring keys then values, read back (a card test's comparison).
    #[cfg(test)]
    pub(crate) fn ring_bytes(&self) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for buffer in self.rings.buffers_of() {
            let at = bytes.len();
            bytes.resize(at + buffer.size(), 0);
            buffer.read(0, &mut bytes[at..])?;
        }
        Ok(bytes)
    }

    fn region(&self, seat: usize) -> io::Result<usize> {
        self.pool
            .region(seat)
            .ok_or_else(|| refused("a seat that holds no drafter ring"))
    }

    /// **Takes a ring for `seat`** (or finds the one it holds): `None` when the pool is dry. Under
    /// the one byte budget a ring is a record ([`RingCache`]): a free ring still mapped is taken
    /// first; otherwise one is mapped from the budget, and a budget that cannot give one leaves the
    /// seat without a ring (`draft_skipped=no-room`), the ring given back, nothing taken.
    fn acquire_ring(&mut self, seat: usize) -> Option<usize> {
        let rings = &self.rings;
        let ring = self
            .pool
            .take_preferring(seat, |ring| rings.is_backed(ring))?;
        match self.rings.back(ring) {
            Ok(true) => Some(ring),
            Ok(false) | Err(_) => {
                self.pool.give(seat);
                None
            }
        }
    }

    /// **Lends the rings to the target engine's one table** (the attach, ADR-0069 step 4:
    /// `RingPool::lend_to`); `false` where its id bound is not this drafter's.
    pub(crate) fn lend_rings_to(
        &mut self,
        records: &crate::kernels::schedule::SharedRecords,
    ) -> bool {
        self.pool.lend_to(records)
    }

    /// **Takes the rings back from the target's table** (the detach: `RingPool::take_back`).
    pub(crate) fn take_rings_back(&mut self) {
        self.pool.take_back();
    }

    /// **Notes whether `seat`'s ring rides its promise** (`RingPool::hold_ahead`).
    pub fn hold_ring_ahead(&mut self, seat: usize, held: bool) {
        self.pool.hold_ahead(seat, held);
    }

    /// **Whether `seat`'s ring rides its promise and is still to be taken**: its ring was held ahead
    /// with its promise, its context is known (its first append takes the ring) and it holds none yet.
    #[must_use]
    pub fn ring_held_ahead(&self, seat: usize) -> bool {
        self.pool.held_ahead(seat) && self.held(seat).is_some() && !self.has_ring(seat)
    }

    /// Rings no seat holds now.
    #[must_use]
    pub fn free_rings(&self) -> usize {
        self.pool.free()
    }

    /// **An idle seat's ring for `seat`** (`RingPool::reclaim`); under the one byte budget beside
    /// free rings it cannot back too (`RingPool::reclaim_unbacked`).
    fn reclaim_ring(&mut self, seat: usize, busy: &[usize]) -> Option<usize> {
        if self.rings.on_demand() {
            self.pool.reclaim_unbacked(seat, busy)
        } else {
            self.pool.reclaim(seat, busy)
        }
    }

    /// **The rings no seat holds that still hold memory**, given back to the one byte budget
    /// ([`RingCache::give_back`]); the caller has waited every queue that could read them.
    ///
    /// # Errors
    ///
    /// A ring past the range.
    pub fn give_back_spare_rings(&mut self) -> io::Result<usize> {
        let spare = self.pool.free_list();
        self.rings.give_back(&spare)
    }

    /// **The rings draw on `ledger` from now on**, or are all backed now where the target has none
    /// ([`RingCache::draw_on`]).
    ///
    /// # Errors
    ///
    /// A ring the card refuses, or one not yet retired.
    pub(crate) fn draw_rings_on(
        &mut self,
        ledger: Option<crate::memory::PoolLedger>,
    ) -> io::Result<()> {
        let rings = self.pool.rings();
        self.rings.draw_on(ledger, rings)
    }

    /// The rings' housing.
    #[must_use]
    pub const fn ring_cache(&self) -> &RingCache {
        &self.rings
    }

    /// The rings' housing, for the target engine's zeroing of the rings a take mapped
    /// ([`RingCache::zero_plan`]).
    pub fn ring_cache_mut(&mut self) -> &mut RingCache {
        &mut self.rings
    }

    /// `seat`'s ring read back, every layer's keys then values (a card test's comparison).
    #[cfg(test)]
    pub(crate) fn seat_ring_bytes(&self, seat: usize) -> io::Result<Vec<u8>> {
        self.rings.read_ring(self.region(seat)?)
    }

    /// **The free rings with memory behind them**: rings a seat's take reuses without mapping.
    #[must_use]
    pub fn spare_backed_rings(&self) -> usize {
        self.pool
            .free_list()
            .into_iter()
            .filter(|&ring| self.rings.is_backed(ring))
            .count()
    }

    /// **The bytes the rings `runs` would take must map** (the one byte budget's rings): a ring
    /// record for each seat of `runs` whose context is known and that holds no ring, past the free
    /// rings still mapped; zero where the rings are backed at the load.
    #[must_use]
    pub fn ring_bytes_wanted(&self, runs: &[crate::kernels::dflash::AppendRun]) -> u64 {
        if !self.rings.on_demand() {
            return 0;
        }
        let mut seats: Vec<usize> = runs
            .iter()
            .map(|run| run.seat)
            .filter(|&seat| !self.has_ring(seat) && self.held(seat).is_some())
            .collect();
        seats.sort_unstable();
        seats.dedup();
        let spare = self
            .pool
            .free_list()
            .into_iter()
            .filter(|&ring| self.rings.is_backed(ring))
            .count();
        seats.len().saturating_sub(spare) as u64 * self.rings.stride()
    }

    /// **Forgets every seat's context**, as a drafter newly attached to a target whose seats hold
    /// nothing.
    pub fn reset(&mut self) {
        self.pool.reset();
        self.held.iter_mut().for_each(|held| *held = Some(0));
        self.base.iter_mut().for_each(|base| *base = 0);
        self.real.iter_mut().for_each(|real| *real = 0);
    }

    /// **`seat`'s context is cut to `positions`.** Cutting to zero makes an unknown context known
    /// again and gives the seat's ring back; cutting below what it holds keeps the prefix, and
    /// cutting below what a followed pass wrote ([`Self::pass_over`]) leaves it unknown.
    pub fn truncate(&mut self, seat: usize, positions: usize) {
        if positions != 0 && self.real.get(seat).is_some_and(|real| positions < *real) {
            self.forget_seat(seat);
            return;
        }
        if let Some(held) = self.held.get_mut(seat) {
            *held = match *held {
                _ if positions == 0 => Some(0),
                Some(now) => Some(now.min(positions)),
                None => None,
            };
        }
        if positions == 0 {
            // a context cut to nothing is known again
            self.pool.note_context(seat, true);
            self.pool.give(seat);
            if let Some(base) = self.base.get_mut(seat) {
                *base = 0;
            }
            if let Some(real) = self.real.get_mut(seat) {
                *real = 0;
            }
        }
    }

    /// **`seat`'s context starts empty at `position`**: it was attached to a shared prefix whose
    /// target rows this drafter never captured. The drafter only proposes, so a context that starts
    /// late changes acceptance, never an answer.
    pub fn start_at(&mut self, seat: usize, position: usize) {
        if let Some(held) = self.held.get_mut(seat) {
            *held = Some(position);
        }
        self.pool.note_context(seat, true);
        if let Some(base) = self.base.get_mut(seat) {
            *base = position;
        }
        if let Some(real) = self.real.get_mut(seat) {
            *real = position;
        }
    }

    /// **The appended runs reached the card**: each seat whose run continued its context now holds
    /// through the run's end; a run that did not continue it leaves the context unknown.
    pub fn settle_appended(&mut self, runs: &[AppendRun]) {
        for run in runs {
            if let Some(held) = self.held.get_mut(run.seat) {
                *held = match *held {
                    Some(now) if now == run.first => Some(run.first + run.length),
                    Some(now) if run.first < now => Some(run.first + run.length),
                    _ => None,
                };
                if held.is_none() {
                    self.pool.note_context(run.seat, false);
                    self.pool.give(run.seat);
                    // a context left unknown takes no ring this request
                    self.pool.hold_ahead(run.seat, false);
                }
            }
        }
    }

    /// The runs' seats hold a context nothing can name: they draft again once cut back to zero.
    pub fn forget(&mut self, runs: &[AppendRun]) {
        for run in runs {
            self.forget_seat(run.seat);
        }
    }

    /// `seat`'s context is unknown from here.
    pub fn forget_seat(&mut self, seat: usize) {
        if let Some(held) = self.held.get_mut(seat) {
            *held = None;
        }
        self.pool.note_context(seat, false);
        self.pool.give(seat);
        // a seat that cannot draft again this request takes no ring: nothing rides its promise
        self.pool.hold_ahead(seat, false);
    }

    /// A target pass that fed this drafter nothing ran: the ring pool's clock counts it
    /// (`RingPool::reclaim`).
    pub fn pass_unfed(&mut self) {
        self.pool.appended(std::iter::empty());
    }

    /// **Pins or unpins `seat`'s ring against reclaim** (`RingPool::pin`).
    pub fn pin_ring(&mut self, seat: usize, pinned: bool) {
        self.pool.pin(seat, pinned);
    }

    /// A seat whose run was verified keeps `kept` of it: the context holds `first + kept`.
    pub fn commit(&mut self, seat: usize, first: usize, kept: usize) {
        if let Some(held) = self.held.get_mut(seat)
            && held.is_some_and(|now| now >= first)
        {
            *held = Some(first + kept);
        }
    }

    /// Where `seat`'s rows `first .. end` (logical) lie in its ring, sliding the ring first when they
    /// would pass its end: the newest [`DSPINE_KEPT_POSITIONS`] before `first` go to the front,
    /// through the stage, and the base moves. Answers the physical position of `first`.
    fn place(
        &mut self,
        seat: usize,
        first: usize,
        end: usize,
        plan: &mut Vec<Dispatch>,
    ) -> io::Result<usize> {
        let base = *self
            .base
            .get(seat)
            .ok_or_else(|| refused("a seat outside the drafter's"))?;
        let region = self.region(seat)?;
        let moved = match crate::kernels::dflash::window_base(
            base,
            first,
            end,
            DSPINE_RING_POSITIONS,
            DSPINE_KEPT_POSITIONS,
        ) {
            Ok(moved) => moved,
            Err(crate::kernels::dflash::WindowRefusal::Before) => {
                return Err(refused("a write before the seat's window"));
            }
            Err(crate::kernels::dflash::WindowRefusal::Wider) => {
                return Err(refused("a write wider than a seat's ring"));
            }
        };
        if moved == base {
            return Ok(first - base);
        }
        let (shift, kept) = (moved - base, first - moved);
        let cache_row = self.shape.kv_width();
        let row = (cache_row * 2) as u64;
        let ring_bytes = self.rings.stride();
        if kept > 0 {
            for layer in 0..self.shape.layers {
                for buffer in [self.rings.key_va(layer), self.rings.value_va(layer)] {
                    let start = buffer + region as u64 * ring_bytes;
                    plan.push(copy(
                        self.stage.va(),
                        start + shift as u64 * row,
                        kept * cache_row * 2,
                    ));
                    plan.push(copy(start, self.stage.va(), kept * cache_row * 2));
                }
            }
        }
        self.base[seat] = moved;
        Ok(first - moved)
    }

    /// The block-table row of `seat`'s ring, mapped out to `reach` physical positions.
    fn block_row(&mut self, seat: usize, reach: usize) -> io::Result<RowVa> {
        let region = self.region(seat)?;
        let mapped = self
            .block_map
            .map_and_row(region, reach)
            .map_err(io::Error::other)?;
        if mapped.region() != region {
            return Err(io::Error::other("a drafter row mapped for another ring"));
        }
        if let Some(row) = mapped.to_send() {
            self.block_table.write(mapped.at(), row)?;
        }
        Ok(RowVa::mapped(self.block_table.va(), &mapped))
    }

    /// **One target layer's rows copied aside** when it is one the drafter reads: `count` rows of the
    /// target's residual after `target_layer`, projected after the pass's head
    /// ([`Self::stashed_capture_plan`]).
    pub fn stash_plan(
        &self,
        target_layer: usize,
        hidden: u64,
        count: usize,
    ) -> io::Result<Vec<Dispatch>> {
        let Some(index) = self
            .shape
            .target_layers
            .iter()
            .position(|layer| *layer as usize == target_layer)
        else {
            return Ok(Vec::new());
        };
        if !self.captures(count) {
            return Ok(Vec::new());
        }
        // the projection after the head reads the housed rows: refused here, before the pass
        let at = self.append.room.at()?;
        let d = self.shape.model_dim;
        let pass = count.next_power_of_two().min(self.append.rows);
        if !self.append.room.stashes(pass) {
            // **A pass wider than the stash projects this layer now** (owner decision of 2026-11-13):
            // the dispatches [`Self::stashed_capture_plan`] runs over the stashed copy, over the pass's
            // own rows, which a lending target's pass holds for every row of the append
            return self.projection_plan(index, hidden, pass, at);
        }
        let (stash, stash_rows) = self.append.room.stash();
        Ok(vec![copy(
            stash + (index * stash_rows * d * 4) as u64,
            hidden,
            count * d * 4,
        )])
    }

    /// **What a prompt pass of `count` rows keeps between two captured layers**: the projected context's address and its
    /// bytes. `None` for a pass whose captures wait in the stash, and for one the drafter does not follow.
    #[must_use]
    pub(crate) fn context_between_captures(&self, count: usize) -> Option<(u64, usize)> {
        let pass = count.next_power_of_two().min(self.append.rows);
        (self.captures(count) && !self.append.room.stashes(pass)).then(|| {
            let bytes = pass * self.shape.model_dim * 4;
            (self.append.accumulated.va(), bytes)
        })
    }

    /// **The context projection of captured layer `index`** over `pass` rows at `rows`: the layer's
    /// rows turned into the half-precision tile, the layer's context product over it into the
    /// accumulated row (the first layer) or the part, added into the accumulated row (every other).
    fn projection_plan(
        &self,
        index: usize,
        rows: u64,
        pass: usize,
        at: crate::kernels::append_room::AppendRows,
    ) -> io::Result<Vec<Dispatch>> {
        let d = self.shape.model_dim;
        let context = self
            .context
            .get(index)
            .ok_or_else(|| refused("a captured layer the drafter has no context product for"))?;
        let output = if index == 0 {
            self.append.accumulated.va()
        } else {
            at.part
        };
        let mut plan = vec![
            half(at.tile, rows, d, pass, false),
            gemm(context, output, at.tile, self.weights.va(), pass)?,
        ];
        if index > 0 {
            plan.push(add(self.append.accumulated.va(), at.part, pass * d));
        }
        Ok(plan)
    }

    /// **Writes `count` positions' features into the stash** as the target's passes leave them: each
    /// position's target layers' residuals side by side (`count x feature_width`). A card test's
    /// road in place of the target pass.
    pub fn write_features(&mut self, features: &[f32], count: usize) -> io::Result<()> {
        let (d, layers) = (self.shape.model_dim, self.shape.target_layers.len());
        let stash_rows = self.append.room.stash().1;
        if count == 0
            || !self.captures(count)
            || count > stash_rows
            || features.len() != count * layers * d
        {
            return Err(refused(
                "an append of no position, too many, or of the wrong width",
            ));
        }
        for layer in 0..layers {
            let mut bytes = Vec::with_capacity(count * d * 4);
            for position in 0..count {
                let row = &features[(position * layers + layer) * d..][..d];
                bytes.extend(row.iter().flat_map(|value| value.to_le_bytes()));
            }
            self.append
                .room
                .stash_buffer()
                .write(layer * stash_rows * d * 4, &bytes)?;
        }
        Ok(())
    }

    /// **The context projection of every stashed layer**, in layer order, over the pass's `count`
    /// rows (a legal pass: one token or a power of two of whole tiles).
    /// A pass wider than the stash was projected as it was captured and has nothing here.
    pub fn stashed_capture_plan(&self, count: usize) -> io::Result<Vec<Dispatch>> {
        if !self.captures(count) {
            return Ok(Vec::new());
        }
        let pass = count.next_power_of_two().min(self.append.rows);
        if !self.append.room.stashes(pass) {
            return Ok(Vec::new());
        }
        let at = self.append.room.at()?;
        let (stash, stash_rows) = self.append.room.stash();
        let d = self.shape.model_dim;
        let mut plan = Vec::new();
        for index in 0..self.context.len() {
            let rows = stash + (index * stash_rows * d * 4) as u64;
            plan.extend(self.projection_plan(index, rows, pass, at)?);
        }
        Ok(plan)
    }

    /// **The runs of a pass whose seats hold a ring for them**, the pool's clock counting the pass
    /// (the rule [`Self::append_plan`] states).
    fn ring_runs(&mut self, runs: &[AppendRun]) -> Vec<AppendRun> {
        let busy: Vec<usize> = runs.iter().map(|run| run.seat).collect();
        let mut ringed = Vec::with_capacity(runs.len());
        for run in runs {
            if self.has_ring(run.seat) {
                ringed.push(*run);
            } else if self.held(run.seat).is_some() {
                if self.acquire_ring(run.seat).is_some() {
                    ringed.push(*run);
                } else if let Some(idle) = self.reclaim_ring(run.seat, &busy) {
                    self.forget_seat(idle);
                    ringed.push(*run);
                } else {
                    self.pool.count_dry();
                    self.forget_seat(run.seat);
                }
            }
        }
        self.pool.appended(ringed.iter().map(|run| run.seat));
        ringed
    }

    /// **Whether `run` may be passed over for a prompt ending at `prompt_end`** (ABI 48): its seat's
    /// context stands at the run's start and the run ends at least a ring's positions before the
    /// prompt's end ([`crate::kernels::dflash::passes_over`]).
    #[must_use]
    pub fn passes_over(&self, run: &AppendRun, prompt_end: usize) -> bool {
        self.held(run.seat) == Some(run.first)
            && crate::kernels::dflash::passes_over(
                run.first,
                run.length,
                prompt_end,
                DSPINE_RING_POSITIONS,
            )
    }

    /// **A prompt pass whose runs are passed over** (ABI 48): the rings taken, the pool's clock and
    /// each window placed exactly as [`Self::append_plan`] moves them, nothing captured, projected,
    /// copied or appended; each seat's real positions start at the run's end. The caller settles the
    /// runs as it settles an append.
    pub fn pass_over(&mut self, runs: &[AppendRun]) -> io::Result<()> {
        let ringed = self.ring_runs(runs);
        // the slide's copies move rows the ring will not hold at the prompt's end
        let mut copies = Vec::new();
        for (seat, first, end) in crate::kernels::dflash::run_spans(&ringed) {
            self.place(seat, first, end, &mut copies)?;
        }
        for run in &ringed {
            if let Some(real) = self.real.get_mut(run.seat) {
                *real = (*real).max(run.first + run.length);
            }
        }
        Ok(())
    }

    /// **The context append after the stashed projection**: the projection normalized, projected
    /// into every layer's key and value, the key normalized and turned at each run's positions, and
    /// both appended to each run's seat. A seat's first append takes its ring; a seat whose context
    /// is unknown takes none, and one that finds the pool dry is left without a context, unless an
    /// idle seat's ring is handed over (`RingPool::reclaim`: that seat's context is forgotten).
    pub fn append_plan(&mut self, count: usize, runs: &[AppendRun]) -> io::Result<Vec<Dispatch>> {
        if !self.captures(count) {
            return Err(refused("an append wider than the drafter's buffers"));
        }
        let at = self.append.room.at()?;
        let ringed = self.ring_runs(runs);
        let runs = &ringed[..];
        let pass = count.next_power_of_two().min(self.append.rows);
        let d = self.shape.model_dim;
        let base = self.weights.va();
        let mut plan = Vec::new();
        // each seat's window is placed once for all of its runs, then each run's offset read
        for (seat, first, end) in crate::kernels::dflash::run_spans(runs) {
            self.place(seat, first, end, &mut plan)?;
        }
        let mut rows = Vec::with_capacity(runs.len());
        for run in runs {
            let physical = run
                .first
                .checked_sub(self.base[run.seat])
                .ok_or_else(|| refused("a write before the seat's window"))?;
            rows.push((physical, self.block_row(run.seat, physical + run.length)?));
        }
        plan.push(rms(
            at.part,
            self.append.accumulated.va(),
            self.context_norm,
            d,
            self.shape.epsilon,
            pass,
        ));
        plan.push(half(at.tile, at.part, d, pass, false));
        for (layer, weights) in self.layers.iter().enumerate() {
            plan.push(gemm(&weights.key, at.key, at.tile, base, pass)?);
            plan.push(gemm(&weights.value, at.value, at.tile, base, pass)?);
            let cache_row = self.shape.kv_width();
            let append_program = dspine_append(cache_row)
                .ok_or_else(|| refused("a cache row no append is compiled for"))?;
            for (index, run) in runs.iter().enumerate() {
                let mut turn = self.head_norm_rotary(
                    at.key + (run.row * cache_row * 4) as u64,
                    weights.key_norm,
                    self.shape.kv_heads,
                    run.first,
                    run.length,
                );
                turn.barrier = index == 0;
                plan.push(turn);
            }
            for (index, (run, (physical, row))) in runs.iter().zip(&rows).enumerate() {
                plan.push(Dispatch {
                    program: append_program,
                    barrier: index == 0,
                    workgroups: (run.length * cache_row / 256) as u32,
                    arguments: kv_append_arguments(
                        self.rings.key_va(layer),
                        self.rings.value_va(layer),
                        at.key + (run.row * cache_row * 4) as u64,
                        at.value + (run.row * cache_row * 4) as u64,
                        *physical,
                        0,
                        *row,
                    ),
                });
            }
        }
        Ok(plan)
    }

    /// [`Self::head_norm_rotary`] over `count` rows, each at the position the `positions` table
    /// names (`HeadNormRotaryRows`).
    fn rows_rotary(
        &self,
        rows: u64,
        weight: u64,
        heads: usize,
        positions: u64,
        count: usize,
    ) -> Dispatch {
        let mut dispatch = self.head_norm_rotary(rows, weight, heads, 0, count);
        dispatch.program = Program::HeadNormRotaryRows;
        dispatch.arguments.push((48, positions));
        dispatch
    }

    fn head_norm_rotary(
        &self,
        rows: u64,
        weight: u64,
        heads: usize,
        first: usize,
        count: usize,
    ) -> Dispatch {
        let s = &self.shape;
        Dispatch {
            program: Program::HeadNormRotary,
            barrier: true,
            workgroups: (count * heads) as u32,
            arguments: head_norm_rotary_arguments(
                rows,
                rows,
                weight,
                heads,
                first,
                s.epsilon,
                1.0 / s.head_dim as f32,
                s.rope_base,
                1.0 / s.head_dim as f32,
            ),
        }
    }

    /// **One draft pass over `requests`** (each a seat whose context holds exactly `position`
    /// positions, and its anchor): `embed` gathers the target's embedding of the pass's token ids
    /// (written here into the ids buffer, `[anchor, mask x 15]` a request) into `rows` rows of
    /// `f32 [rows, model_dim]` at its first argument. The first `want` proposal rows of each block
    /// then cross `head` (section 3.5): their logits, each slice's sixteen largest, and each of
    /// those candidates' base logit `E[c] . (w ⊙ raw)` by the head's own row ([`head_rerank`]). Answers the
    /// plan; [`Self::read_walk`] walks what it left once it has run, [`Self::read_draft`] reads its
    /// rows.
    ///
    /// **`head` `None` plans the layers alone** (TF-P02-104 S4, a helper rank of a drafter split over
    /// a tensor group): the embedding, every layer with its exchange cuts and the output norm, and
    /// none of the head; the helper's share of the head runs behind it as before
    /// ([`assist_plan`]), over the tiles the drafter's card sends.
    pub(crate) fn draft_plan(
        &mut self,
        requests: &[DraftRequest],
        want: usize,
        embed: impl FnOnce(u64, u64, usize) -> io::Result<Dispatch>,
        head: Option<&DSpineHead>,
        split: Option<&DSpineSplit>,
    ) -> io::Result<(Vec<Dispatch>, Vec<crate::kernels::dflash::DraftCut>)> {
        let s = self.shape.clone();
        let vocabulary = s.vocabulary as usize;
        let slices = head
            .map(|head| {
                crate::kernels::rerank::slices_of(head.plane.rows)
                    .filter(|slices| slices * SELECTOR_TOP_K <= MAX_CANDIDATES)
                    .ok_or_else(|| refused("a head whose rows cannot be cut into resident slices"))
            })
            .transpose()?;
        let (ranks, own_rank) = split.map_or((1, 0), |split| (split.ranks, split.rank));
        let want_rows = requests.len() * want.clamp(1, s.block_size - 1);
        if split.is_some_and(|split| {
            split.ranks < 2
                || split.rank >= split.ranks
                || split.tiles.len() + 1 != split.ranks
                || split.ranks > crate::kernels::group::MAX_GROUP_CARDS
                || want_rows.next_power_of_two().max(16) > DSPINE_SPLIT_ROWS
        }) {
            return Err(refused(
                "a split DSpine draft names another group or is wider than its tiles",
            ));
        }
        if head.is_some_and(|head| {
            !reads_head(head.plane.kind)
                || head.plane.rows * ranks != vocabulary
                || head.plane.rows > self.head_rows
                || head.plane.columns != s.model_dim
                || !(s.model_dim / 256).is_multiple_of(crate::kernels::rerank::RERANK_BATCH_STEPS)
        }) {
            return Err(refused(
                "the drafter's head is the target's head (BF16 or Q6_K), whole or an equal share of the group",
            ));
        }
        let (d, block, code, rank) = (s.model_dim, s.block_size, s.code, s.rank);
        if requests.is_empty() || requests.len() > self.draft_seats {
            return Err(refused(format!(
                "a draft of {} requests; this drafter carries 1 to {}",
                requests.len(),
                self.draft_seats
            )));
        }
        let rows = requests.len() * block;
        // **The per-row programs run over a legal pass**: a tiled product covers one token or a
        // power of two of whole tiles, so three blocks are a pass of four whose last block is the
        // rows its buffers hold; only the requests' blocks are embedded, turned, attended and read.
        let pass = requests.len().next_power_of_two() * block;
        let mut ids = Vec::with_capacity(rows * 4);
        let mut anchors = Vec::with_capacity(requests.len() * code * 4);
        for request in requests {
            if self.held(request.seat) != Some(request.position) {
                return Err(refused(format!(
                    "seat {} holds {:?} positions, not the {} its draft starts at",
                    request.seat,
                    self.held(request.seat),
                    request.position
                )));
            }
            for row in 0..block {
                let token = if row == 0 {
                    request.anchor
                } else {
                    s.mask_token
                };
                ids.extend_from_slice(&token.to_le_bytes());
            }
            for value in anchor_code(&self.codebook, code, request.anchor)? {
                anchors.extend_from_slice(&value.to_le_bytes());
            }
        }
        self.draft.ids.write(0, &ids)?;
        self.draft.anchors.write(0, &anchors)?;
        let mut table = Vec::with_capacity(rows * 4);
        for request in requests {
            for row in 0..block {
                table.extend_from_slice(&((request.position + row) as u32).to_le_bytes());
            }
        }
        self.draft.positions_table.write(0, &table)?;
        let mut plan = Vec::new();
        let mut exchanges = Vec::with_capacity(2 * s.layers);
        let mut exchange_cuts = Vec::new();
        let mut placed = Vec::with_capacity(requests.len());
        for request in requests {
            let physical = self.place(
                request.seat,
                request.position,
                request.position + block,
                &mut plan,
            )?;
            let row = self.block_row(request.seat, physical + block)?;
            placed.push((physical, row));
        }
        let base = self.weights.va();
        // the append's row fold: row zero is the first seat's, every other row its deltas
        let fold_shift = requests.len().next_power_of_two().trailing_zeros();
        let cache_row = s.kv_width();
        let (attention_program, seat_shift) = dspine_seats_attention(s.heads)
            .ok_or_else(|| refused("a head count no DSpine attention is compiled for"))?;
        let append_program = dspine_append(cache_row)
            .ok_or_else(|| refused("a cache row no append is compiled for"))?;
        let at_key = |buffer: &MemoryBuffer, slot: usize| {
            buffer.va() + (slot * block * cache_row * 4) as u64
        };
        let mut folds = vec![0_u8; requests.len() * ROW_ENTRY_BYTES];
        for (slot, (physical, row)) in placed.iter().enumerate() {
            let deltas = [
                at_key(&self.draft.key, slot).wrapping_sub(at_key(&self.draft.key, 0)),
                at_key(&self.draft.value, slot).wrapping_sub(at_key(&self.draft.value, 0)),
                row.argument(0).1.wrapping_sub(placed[0].1.argument(0).1),
                (*physical as u64).wrapping_sub(placed[0].0 as u64),
            ];
            for (word, delta) in deltas.iter().enumerate() {
                folds[slot * ROW_ENTRY_BYTES + word * 8..][..8]
                    .copy_from_slice(&delta.to_le_bytes());
            }
        }
        self.draft.append_folds.write(0, &folds)?;
        // the attention's seat records, a layer's after another's: each the argument block a
        // dispatch of that seat alone carries, laid as the runner lays one
        let slot_at = |buffer: &MemoryBuffer, slot: usize, width: usize| {
            buffer.va() + (slot * block * width * 4) as u64
        };
        let mut records = vec![0_u8; s.layers * requests.len() * SEAT_RECORD_BYTES];
        let mut layer_records = Vec::with_capacity(s.layers);
        for layer in 0..s.layers {
            let first = layer * requests.len() * SEAT_RECORD_BYTES;
            layer_records.push(self.draft.attention_records.va() + first as u64);
            for (slot, (physical, row)) in placed.iter().enumerate() {
                let mut arguments = attention_flash_wide_arguments(
                    slot_at(&self.draft.attended, slot, s.query_width()),
                    slot_at(&self.draft.query, slot, s.query_width()),
                    self.rings.key_va(layer),
                    self.rings.value_va(layer),
                    *physical,
                    0,
                    block,
                    *row,
                );
                arguments.push((
                    SPLIT_ARGUMENT,
                    self.draft.split.va() + (slot * DSPINE_SPLIT_REGION) as u64,
                ));
                let record = &mut records[first + slot * SEAT_RECORD_BYTES..][..SEAT_RECORD_BYTES];
                for (offset, value) in arguments {
                    record
                        .get_mut(offset..offset + 8)
                        .ok_or_else(|| refused("an attention argument past its seat record"))?
                        .copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        self.draft.attention_records.write(0, &records)?;
        let b = &self.draft;
        let mx = s.mlp == DSpineEncoding::Mxfp4;
        plan.push(embed(b.hidden.va(), b.ids.va(), rows)?);
        plan.push(rms(
            b.normed.va(),
            b.hidden.va(),
            self.layers[0].input_norm,
            d,
            s.epsilon,
            pass,
        ));
        let at = |buffer: &MemoryBuffer, slot: usize, width: usize| {
            buffer.va() + (slot * block * width * 4) as u64
        };
        for (index, layer) in self.layers.iter().enumerate() {
            // attention
            plan.push(half(b.tile.va(), b.normed.va(), d, pass, false));
            plan.push(gemm(&layer.query, b.query.va(), b.tile.va(), base, pass)?);
            plan.push(gemm(&layer.key, b.key.va(), b.tile.va(), base, pass)?);
            plan.push(gemm(&layer.value, b.value.va(), b.tile.va(), base, pass)?);
            // **Every seat's rows turn in one dispatch**, each at its own position from the
            // positions table, the bits a dispatch of that seat alone gives them
            plan.push(self.rows_rotary(
                b.query.va(),
                layer.query_norm,
                s.heads,
                b.positions_table.va(),
                rows,
            ));
            let mut keys = self.rows_rotary(
                b.key.va(),
                layer.key_norm,
                s.kv_heads,
                b.positions_table.va(),
                rows,
            );
            keys.barrier = false;
            plan.push(keys);
            // **Every seat's block appended in one dispatch**: row zero's arguments and, for every
            // other seat, the deltas of its sources, its block-table row and its position (the
            // program's row fold), so each seat's rows land where a dispatch of it alone puts them
            let (physical, row) = placed[0];
            let mut append = Dispatch {
                program: append_program,
                barrier: true,
                workgroups: ((block * cache_row / 256) << fold_shift) as u32,
                arguments: kv_append_arguments(
                    self.rings.key_va(index),
                    self.rings.value_va(index),
                    at(&b.key, 0, cache_row),
                    at(&b.value, 0, cache_row),
                    physical,
                    0,
                    row,
                ),
            };
            append.arguments.extend(fold_arguments(
                KV_APPEND_FOLD_OFFSET,
                b.append_folds.va(),
                fold_shift,
                requests.len(),
            ));
            plan.push(append);
            // **Every seat's attention in one dispatch**: each workgroup reads its seat's record,
            // the arguments a dispatch of that seat alone carries, written here
            let records = layer_records[index];
            plan.push(Dispatch {
                program: attention_program,
                barrier: true,
                workgroups: (requests.len() << seat_shift) as u32,
                arguments: vec![(0, records)],
            });
            plan.push(half(
                b.tile.va(),
                b.attended.va(),
                s.query_width(),
                pass,
                false,
            ));
            plan.push(gemm(
                &layer.output,
                b.projected.va(),
                b.tile.va(),
                base,
                pass,
            )?);
            self.exchange_into(
                &mut plan,
                &mut exchanges,
                &mut exchange_cuts,
                index,
                0,
                pass * d,
            );
            plan.push(add(b.hidden.va(), b.projected.va(), pass * d));
            self.trace_stage(&mut plan, index, 0, rows);
            // MLP
            plan.push(rms(
                b.normed.va(),
                b.hidden.va(),
                layer.post_norm,
                d,
                s.epsilon,
                pass,
            ));
            plan.push(half(b.tile.va(), b.normed.va(), d, pass, mx));
            plan.push(gemm(&layer.gate, b.gate.va(), b.tile.va(), base, pass)?);
            plan.push(gemm(&layer.up, b.up.va(), b.tile.va(), base, pass)?);
            plan.push(silu(
                b.tile.va(),
                b.gate.va(),
                b.up.va(),
                s.hidden_dim,
                pass,
                mx,
            ));
            plan.push(gemm(
                &layer.down,
                b.projected.va(),
                b.tile.va(),
                base,
                pass,
            )?);
            self.exchange_into(
                &mut plan,
                &mut exchanges,
                &mut exchange_cuts,
                index,
                1,
                pass * d,
            );
            plan.push(add(b.hidden.va(), b.projected.va(), pass * d));
            self.trace_stage(&mut plan, index, 1, rows);
            // the bridge: read, code, the anchor's code, gates, message, write
            plan.push(Dispatch {
                program: Program::DspineRowScale,
                barrier: true,
                workgroups: pass as u32,
                arguments: row_scale_arguments(
                    b.scaled.va(),
                    b.hidden.va(),
                    b.norms.va(),
                    d,
                    1.0 / d as f32,
                    s.bridge_epsilon,
                    1.0,
                ),
            });
            plan.push(half(b.tile.va(), b.scaled.va(), d, pass, false));
            plan.push(gemm(&layer.read, b.code.va(), b.tile.va(), base, pass)?);
            plan.push(Dispatch {
                program: Program::DspineRowScale,
                barrier: true,
                workgroups: pass as u32,
                arguments: row_scale_arguments(
                    b.code.va(),
                    b.code.va(),
                    0,
                    code,
                    1.0,
                    s.bridge_epsilon,
                    (code as f32).sqrt(),
                ),
            });
            // every seat's anchor code in one list copy (seven a dispatch)
            let anchors: Vec<(u64, u64, usize)> = (0..requests.len())
                .map(|slot| {
                    (
                        at(&b.code, slot, code),
                        b.anchors.va() + (slot * code * 4) as u64,
                        code * 4,
                    )
                })
                .collect();
            plan.extend(crate::kernels::stage::copy_list(&anchors));
            plan.push(half(b.tile.va(), b.code.va(), code, pass, false));
            plan.push(gemm(&self.packed, b.packed.va(), b.tile.va(), base, pass)?);
            plan.push(Dispatch {
                program: Program::DspineMessage,
                barrier: true,
                workgroups: pass as u32,
                arguments: vec![
                    (0, b.message.va()),
                    (8, b.packed.va()),
                    (16, self.gate_bias),
                    (24, rank as u64 | (((block - 1) as u64) << 32)),
                ],
            });
            plan.push(half(b.tile.va(), b.message.va(), rank, pass, false));
            plan.push(gemm(&layer.write, b.delta.va(), b.tile.va(), base, pass)?);
            if index + 1 == self.layers.len() {
                plan.push(copy(b.raw.va(), b.hidden.va(), rows * d * 4));
                plan.push(copy(
                    b.raw_norms.va(),
                    b.norms.va(),
                    (rows * 4).next_multiple_of(16),
                ));
                plan.push(copy(b.raw_packed.va(), b.packed.va(), rows * 3 * rank * 4));
            }
            plan.push(Dispatch {
                program: Program::DspineFinish,
                barrier: true,
                workgroups: pass as u32,
                arguments: vec![
                    (0, b.hidden.va()),
                    (8, b.delta.va()),
                    (16, b.norms.va()),
                    (24, d as u64 | (((block - 1) as u64) << 32)),
                ],
            });
            self.trace_stage(&mut plan, index, 2, rows);
            let next = self
                .layers
                .get(index + 1)
                .map_or(self.output_norm, |next| next.input_norm);
            plan.push(rms(b.normed.va(), b.hidden.va(), next, d, s.epsilon, pass));
        }
        // a helper rank plans its layers alone: its share of the head is `assist_plan`'s
        let (Some(head), Some(slices)) = (head, slices) else {
            self.exchanges = exchanges;
            self.sliced = Sliced::default();
            return Ok((plan, exchange_cuts));
        };
        // **The head over the proposal rows somebody reads** (section 3.5): the first `want` rows
        // after each anchor, compacted, cross the target's head; each slice's sixteen largest
        // logits are taken, and each of those candidates gets its base logit by its own row of
        // the head (`Bf16Rerank` or `Q6Rerank`) over the last write's pre-write rows normalized with the output norm's
        // weights, `y = w ⊙ raw / sqrt(mean(raw^2) + eps)`: the walk scales it back by the row's
        // `sqrt(rms^2 + eps)`.
        let want = want.clamp(1, block - 1);
        let scanned = requests.len() * want;
        let compact = scanned.next_power_of_two().max(16);
        let row_bytes = d * 4;
        let head_at = plan.len();
        // every seat's proposal rows compacted in list copies (seven ranges a dispatch)
        let mut compaction = Vec::with_capacity(2 * requests.len());
        for slot in 0..requests.len() {
            let source = ((slot * block + 1) * row_bytes) as u64;
            let destination = (slot * want * row_bytes) as u64;
            compaction.push((
                b.proposals.va() + destination,
                b.normed.va() + source,
                want * row_bytes,
            ));
            compaction.push((
                b.scaled.va() + destination,
                b.raw.va() + source,
                want * row_bytes,
            ));
        }
        plan.extend(crate::kernels::stage::copy_list(&compaction));
        plan.push(rms(
            b.weighted.va(),
            b.scaled.va(),
            self.output_norm,
            d,
            s.epsilon,
            compact,
        ));
        plan.push(half(b.tile.va(), b.proposals.va(), d, compact, false));
        plan.push(half(b.y_tile.va(), b.weighted.va(), d, compact, false));
        let mut cuts = exchange_cuts;
        if let Some(split) = split {
            // both tiles to every helper, side by side behind the first copy's barrier
            let bytes = compact * d * 2;
            for (index, tile) in split.tiles.iter().enumerate() {
                let mut normed = copy(*tile, b.tile.va(), bytes);
                normed.barrier = index == 0;
                plan.push(normed);
                let mut weighted = copy(*tile + split_tile_offset(d), b.y_tile.va(), bytes);
                weighted.barrier = false;
                plan.push(weighted);
            }
            cuts.push(crate::kernels::dflash::DraftCut {
                at: plan.len(),
                raise: Some(crate::kernels::dflash::SPLIT_SIGNAL_TILE),
                wait: None,
            });
        }
        let coarse = head.coarse.filter(|coarse| {
            head.plane.kind == Kind::Bf16
                && CoarseHead::covering(&head.plane, coarse.plane, coarse.base).is_some()
        });
        plan.push(match coarse {
            Some(coarse) => gemm(
                &coarse.plane,
                b.logits.va(),
                b.tile.va(),
                coarse.base,
                compact,
            )?,
            None => gemm(&head.plane, b.logits.va(), b.tile.va(), head.base, compact)?,
        });
        let per_row = slices * SELECTOR_TOP_K;
        let rerank = head_rerank(head.plane.kind)
            .ok_or_else(|| refused("a DSpine head of an encoding no rerank reads"))?;
        let scan_at = plan.len();
        plan.extend(head_scan(
            &HeadScan {
                rerank,
                weights: head.base + head.plane.offset,
                logits: b.logits.va(),
                rescore: coarse.map(|_| b.tile.va()),
                activation: b.y_tile.va(),
                partial_ids: b.candidates.va(),
                partial_values: b.values.va(),
                positions: b.positions.va(),
                ids: b.top_ids.va(),
                values: b.top_values.va(),
                bases: b.bases.va(),
            },
            head.plane.rows,
            slices,
            scanned,
            d,
        ));
        if let Some(split) = split {
            // every helper's region, once each has raised its share of the head
            cuts.push(crate::kernels::dflash::DraftCut {
                at: plan.len(),
                raise: None,
                wait: Some(crate::kernels::dflash::SPLIT_SIGNAL_HEAD),
            });
            plan.push(copy(
                b.gathered.va(),
                split.gathered,
                split.ranks * DSPINE_SHARE_REGION,
            ));
        }
        self.exchanges = exchanges;
        self.sliced = Sliced {
            per_row,
            share: head.plane.rows,
            ranks,
            rank: own_rank,
            head_at,
            scan_at,
        };
        Ok((plan, cuts))
    }

    /// **The last draft plan's exchange points** ([`Self::exchanges`]'s field): the index of each
    /// residual addition the group's sum of partials precedes, and the rows those partials are read
    /// from and the sum is written to (`f32 [pass rows, model_dim]`).
    #[must_use]
    #[cfg(test)]
    pub(crate) fn exchange_points(&self) -> (&[usize], u64) {
        (&self.exchanges, self.draft.projected.va())
    }

    /// **The rows a draft's partials and sums occupy**: the pass's, whole blocks of the requests
    /// rounded to a power of two, times the model's width.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn exchange_elements(&self, requests: usize) -> usize {
        requests.next_power_of_two() * self.shape.block_size * self.shape.model_dim
    }

    /// **Where the last draft's plan is cut for a cost measurement**: the start of its head (the
    /// proposal rows' compaction and the head's product) and of its scan (the slices' candidates
    /// and their base logits).
    /// **Layer `layer`'s matrices by name, and the image they are read from** (the card test's
    /// product timing).
    #[cfg(test)]
    pub(crate) fn layer_planes(&self, layer: usize) -> (u64, Vec<(&'static str, Plane)>) {
        let planes = self.layers.get(layer).map_or_else(Vec::new, |l| {
            vec![
                ("query", l.query),
                ("key", l.key),
                ("output", l.output),
                ("gate", l.gate),
                ("down", l.down),
                ("read", l.read),
                ("write", l.write),
            ]
        });
        (self.weights.va(), planes)
    }

    /// One product of `rows` rows over `plane` (the card test's product timing).
    #[cfg(test)]
    pub(crate) fn product(
        plane: &Plane,
        output: u64,
        activation: u64,
        base: u64,
        rows: usize,
    ) -> io::Result<Dispatch> {
        gemm(plane, output, activation, base, rows)
    }

    #[cfg(test)]
    pub(crate) const fn plan_cuts(&self) -> (usize, usize) {
        (self.sliced.head_at, self.sliced.scan_at)
    }

    /// **The last draft's head as the card left it** (the card tests): the first `scanned` compacted
    /// proposal rows' logits over this card's head rows (`[scanned, share]`), each row's sixteen
    /// candidates as the head's rows, their logits and their base logits (`[scanned, 16]` each), and
    /// the weighted pre-write rows' half-precision tile the base logits read.
    #[cfg(test)]
    pub(crate) fn read_head(&self, scanned: usize) -> io::Result<HeadRead> {
        let share = self.sliced.share;
        let compact = scanned.next_power_of_two().max(16);
        let mut ids = vec![0_u8; scanned * SELECTOR_TOP_K * 4];
        self.draft.top_ids.read(0, &mut ids)?;
        let mut tile = vec![0_u8; compact * self.shape.model_dim * 2];
        self.draft.y_tile.read(0, &mut tile)?;
        Ok(HeadRead {
            logits: self.draft.logits.read_f32(0, scanned * share)?,
            ids: ids
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect(),
            values: self
                .draft
                .top_values
                .read_f32(0, scanned * SELECTOR_TOP_K)?,
            bases: self.draft.bases.read_f32(0, scanned * SELECTOR_TOP_K)?,
            tile,
        })
    }

    /// **Builds the walk's host tables on the card** (section 3.5), once at load, beside the target's
    /// `head`: every token's packed sender through the drafter's packed product over its code
    /// (`TSV`, [`TABLE_CHUNK`] codes a product), and every token's score row by the head over the
    /// output norm's weights times each column of the last write (`TG`: the write's columns are its
    /// product over the rank's unit rows, exact), both rounded to BF16.
    pub fn build_walk_tables(
        &mut self,
        runner: &mut crate::kernels::qwen::DispatchRunner,
        head: &DSpineHead,
    ) -> io::Result<()> {
        let s = self.shape.clone();
        let (d, code, rank) = (s.model_dim, s.code, s.rank);
        let vocabulary = s.vocabulary as usize;
        if !reads_head(head.plane.kind) || head.plane.rows != vocabulary || head.plane.columns != d
        {
            return Err(refused(format!(
                "the walk's tables are built over a target head the drafter reads (BF16 or Q6_K), not {:?} of {} rows by {}",
                head.plane.kind, head.plane.rows, head.plane.columns
            )));
        }
        let native = runner.context().clone();
        let base = self.weights.va();
        let mut senders = Vec::new();
        senders
            .try_reserve_exact(vocabulary * 2 * rank)
            .map_err(|error| refused(format!("the sender table: {error}")))?;
        let mut codes = device(&native, (TABLE_CHUNK * code * 4) as u64)?;
        let tile = device(&native, (TABLE_CHUNK * code.max(d) * 2) as u64)?;
        let packed = device(&native, (TABLE_CHUNK * 3 * rank * 4) as u64)?;
        let staging = host(&native, (TABLE_CHUNK * 3 * rank * 4) as u64)?;
        let mut first = 0;
        while first < vocabulary {
            let count = TABLE_CHUNK.min(vocabulary - first);
            let mut bytes = Vec::with_capacity(TABLE_CHUNK * code * 4);
            for token in first..first + count {
                for value in anchor_code(&self.codebook, code, token as u32)? {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            bytes.resize(TABLE_CHUNK * code * 4, 0);
            codes.write(0, &bytes)?;
            runner.submit(&[
                half(tile.va(), codes.va(), code, TABLE_CHUNK, false),
                gemm(&self.packed, packed.va(), tile.va(), base, TABLE_CHUNK)?,
                copy(staging.va(), packed.va(), TABLE_CHUNK * 3 * rank * 4),
            ])?;
            let rows = staging.read_f32(0, count * 3 * rank)?;
            for row in rows.chunks_exact(3 * rank) {
                senders.extend(row[rank..].iter().map(|value| bf16(*value)));
            }
            first += count;
        }
        // the write's columns: its product over the rank's unit rows
        let write = self
            .layers
            .last()
            .map(|layer| layer.write)
            .ok_or_else(|| refused("a drafter of no layer"))?;
        let mut unit = vec![0_u8; rank * rank * 4];
        for row in 0..rank {
            unit[(row * rank + row) * 4..][..4].copy_from_slice(&1.0_f32.to_le_bytes());
        }
        let mut inputs = device(&native, (rank * d * 4) as u64)?;
        inputs.write(0, &unit)?;
        let columns = device(&native, (rank * d * 4) as u64)?;
        let column_staging = host(&native, (rank * d * 4) as u64)?;
        runner.submit(&[
            half(tile.va(), inputs.va(), rank, rank, false),
            gemm(&write, columns.va(), tile.va(), base, rank)?,
            copy(column_staging.va(), columns.va(), rank * d * 4),
        ])?;
        let mut weighted = column_staging.read_f32(0, rank * d)?;
        for column in weighted.chunks_exact_mut(d) {
            for (value, weight) in column.iter_mut().zip(&self.output_weights) {
                *value *= weight;
            }
        }
        let bytes: Vec<u8> = weighted
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        inputs.write(0, &bytes)?;
        // the head over the 512 rows a run of vocabulary rows at a time, so the logits it writes
        // stay a few tens of megabytes beside a fitted pool
        let chunk = TABLE_HEAD_ROWS.min(vocabulary);
        if !vocabulary.is_multiple_of(chunk) {
            return Err(refused("a vocabulary the score table's runs do not cut"));
        }
        let logits = device(&native, (rank * chunk * 4) as u64)?;
        let logit_staging = host(&native, (rank * chunk * 4) as u64)?;
        runner.submit(&[half(tile.va(), inputs.va(), d, rank, false)])?;
        let mut scores = vec![0_u16; vocabulary * rank];
        for first in (0..vocabulary).step_by(chunk) {
            let rows = crate::kernels::dflash::plane_rows(&head.plane, first, chunk)?;
            runner.submit(&[
                gemm(&rows, logits.va(), tile.va(), head.base, rank)?,
                copy(logit_staging.va(), logits.va(), rank * chunk * 4),
            ])?;
            let values = logit_staging.read_f32(0, rank * chunk)?;
            for (column, row) in values.chunks_exact(chunk).enumerate() {
                for (offset, value) in row.iter().enumerate() {
                    scores[(first + offset) * rank + column] = bf16(*value);
                }
            }
        }
        self.walk = Some(WalkTables {
            senders,
            scores,
            gate_bias: self.gate_bias_host.clone(),
            rank,
        });
        Ok(())
    }

    /// **The walk of the last draft's blocks** (section 3.5): each row's slices' candidates merged
    /// into its sixteen largest logits (the larger first, then the lower id), ordered by id, each
    /// one's base logit scaled back, and the serial walk from each request's anchor over the first
    /// `want` proposal rows. Needs [`Self::build_walk_tables`].
    pub fn read_walk(&self, requests: &[DraftRequest], want: usize) -> io::Result<Vec<Walked>> {
        self.read_walk_drawn(requests, want, &[])
    }

    /// **[`Self::read_walk`] with each request walked under its draw** (ABI 46): a request with a
    /// draw (the counter of its first proposal) takes, at each row, the candidate
    /// `DraftProposalRepr::drawn` draws from the row's sixteen refined scores under the draw moved
    /// to the row, and that candidate is the next row's sender; a request without one walks
    /// greedily.
    pub fn read_walk_drawn(
        &self,
        requests: &[DraftRequest],
        want: usize,
        draws: &[Option<tenta_device::plugin::repr::SamplingParamsRepr>],
    ) -> io::Result<Vec<Walked>> {
        let s = &self.shape;
        let tables = self
            .walk
            .as_ref()
            .ok_or_else(|| refused("the walk's tables are not built"))?;
        let (block, rank) = (s.block_size, s.rank);
        let want = want.clamp(1, block - 1);
        let Sliced {
            per_row: sliced,
            share,
            ranks,
            rank: own,
            ..
        } = self.sliced;
        // **Each share answers its rows' sixteen**, chosen on its card among its slices' candidates
        let per_row = SELECTOR_TOP_K;
        let scanned = requests.len() * want;
        if sliced == 0 || scanned > self.draft.rows {
            return Err(refused("no draft's candidates to walk"));
        }
        let words = |buffer: &MemoryBuffer, at: usize| -> io::Result<Vec<u32>> {
            let mut bytes = vec![0_u8; scanned * per_row * 4];
            buffer.read(at, &mut bytes)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect())
        };
        // **Every card's share in rank order**: this card's own buffers, the helpers' regions
        let mut parts: Vec<(Vec<u32>, Vec<f32>, Vec<f32>)> = Vec::with_capacity(ranks);
        for part in 0..ranks {
            parts.push(if part == own {
                (
                    words(&self.draft.top_ids, 0)?,
                    self.draft.top_values.read_f32(0, scanned * per_row)?,
                    self.draft.bases.read_f32(0, scanned * per_row)?,
                )
            } else {
                let at = part * DSPINE_SHARE_REGION;
                (
                    words(&self.draft.gathered, at)?,
                    self.draft
                        .gathered
                        .read_f32(at + SHARE_ARRAY_BYTES, scanned * per_row)?,
                    self.draft
                        .gathered
                        .read_f32(at + 2 * SHARE_ARRAY_BYTES, scanned * per_row)?,
                )
            });
        }
        let rows = requests.len() * block;
        let norms = self.draft.raw_norms.read_f32(0, rows)?;
        let packed = self.draft.raw_packed.read_f32(0, rows * 3 * rank)?;
        // **Each seat's walk on a thread of its own**: a seat's walk reads its own rows and the shared
        // tables only, so the seats walk at once and each answers the bits it would alone
        let walk_slot = |slot: usize, request: &DraftRequest| -> io::Result<Walked> {
            let mut walk_rows = Vec::with_capacity(want);
            let mut row_scales = Vec::with_capacity(want);
            for proposal in 0..want {
                let compacted = slot * want + proposal;
                let row = slot * block + 1 + proposal;
                let range = compacted * per_row..(compacted + 1) * per_row;
                // the row's candidates of every share side by side, in rank order: the order the
                // whole head's slices take on one card
                let mut values = Vec::with_capacity(ranks * per_row);
                let mut ids = Vec::with_capacity(ranks * per_row);
                let mut row_bases = Vec::with_capacity(ranks * per_row);
                for (part, (local, part_values, part_bases)) in parts.iter().enumerate() {
                    for position in 0..per_row {
                        let at = range.start + position;
                        values.push(part_values[at]);
                        ids.push(part * share + local[at] as usize);
                        row_bases.push(part_bases[at]);
                    }
                }
                let top = row_top(&values)
                    .ok_or_else(|| refused("a proposal row of fewer than sixteen candidates"))?;
                let rms = norms[row];
                let scale = (f64::from(rms).powi(2) + f64::from(s.epsilon)).sqrt();
                row_scales.push(scale);
                let mut lanes: Vec<(u32, f32)> = top
                    .iter()
                    .map(|position| {
                        (
                            ids[*position] as u32,
                            (f64::from(row_bases[*position]) * scale) as f32,
                        )
                    })
                    .collect();
                lanes.sort_unstable_by_key(|(id, _)| *id);
                let mut candidates = [0_u32; SELECTOR_TOP_K];
                let mut lane_bases = [0.0_f32; SELECTOR_TOP_K];
                for (lane, (id, value)) in lanes.into_iter().enumerate() {
                    candidates[lane] = id;
                    lane_bases[lane] = value;
                }
                walk_rows.push(WalkRow {
                    candidates,
                    bases: lane_bases,
                    query: &packed[row * 3 * rank..row * 3 * rank + rank],
                    rms,
                });
            }
            match draws.get(slot).copied().flatten() {
                Some(draw) => tenta_execution_artifact::dspine_walk::walk_block_choosing(
                    &walk_rows,
                    request.anchor,
                    tables,
                    |row, ids, scores| {
                        let logits = tenta_execution_artifact::dspine_walk::drawn_logits(
                            scores,
                            row_scales[row],
                        );
                        tenta_device::plugin::repr::DraftProposalRepr::drawn(
                            ids,
                            &logits,
                            &draw.at_row(row as u64),
                        )
                        .map_or(ids[0], |record| record.token)
                    },
                )
                .map(|mut walked| {
                    // the records carry the scores the draw read
                    for (scores, scale) in walked.scores.iter_mut().zip(&row_scales) {
                        *scores =
                            tenta_execution_artifact::dspine_walk::drawn_logits(scores, *scale);
                    }
                    walked
                }),
                None => walk_block(&walk_rows, request.anchor, tables),
            }
        };
        if requests.len() == 1 {
            return requests
                .iter()
                .enumerate()
                .map(|(slot, request)| walk_slot(slot, request))
                .collect();
        }
        std::thread::scope(|scope| {
            let walks: Vec<_> = requests
                .iter()
                .enumerate()
                .map(|(slot, request)| scope.spawn(move || walk_slot(slot, request)))
                .collect();
            walks
                .into_iter()
                .map(|walk| {
                    walk.join()
                        .unwrap_or_else(|_| Err(refused("a seat's walk panicked")))
                })
                .collect()
        })
    }

    /// **Starts leaving the residual rows after every layer's attention, MLP and bridge write in host
    /// memory** (development only): what the card test compares stage by stage with the reference.
    pub fn enable_trace(&mut self, native: &NativeContext) -> io::Result<()> {
        let bytes = self.shape.layers * 3 * self.draft.rows * self.shape.model_dim * 4;
        self.trace = Some(host(native, bytes as u64)?);
        Ok(())
    }

    /// The copy of a draft's real `rows` of the residual into stage `stage` of layer `layer`.
    /// **Makes this drafter a rank of a drafter split over a tensor group whose sums run on the
    /// device** (TF-P02-104 S4): every later draft plan writes its partials into the group's slots, is
    /// cut at each sum with this card's exchange signal raised before and every other card's awaited
    /// after, and sums the group's slots in rank order. `None` takes the exchange away. Refused by name
    /// where the exchange does not fit this drafter's widest draft.
    pub(crate) fn set_exchange(&mut self, exchange: Option<DSpineExchange>) -> io::Result<()> {
        if let Some(exchange) = exchange.as_ref() {
            exchange.admit(&self.shape, self.draft_seats)?;
        }
        self.exchange = exchange;
        Ok(())
    }

    /// **The group's sum at `layer`'s exchange `part`** (0 the attention's, 1 the feed-forward's) of a
    /// pass of `count` values: the point recorded where the plan meets the group, and with a device
    /// exchange the partial shared before it, the cut that raises and awaits the exchange's signal, and
    /// the rank-order sum after it.
    fn exchange_into(
        &self,
        plan: &mut Vec<Dispatch>,
        points: &mut Vec<usize>,
        cuts: &mut Vec<crate::kernels::dflash::DraftCut>,
        layer: usize,
        part: usize,
        count: usize,
    ) {
        let partial = self.draft.projected.va();
        if let Some(exchange) = self.exchange.as_ref() {
            plan.extend(exchange.share(partial, count, part));
            let signal = crate::kernels::dflash::dspine_exchange_signal(layer, part);
            cuts.push(crate::kernels::dflash::DraftCut {
                at: plan.len(),
                raise: Some(signal),
                wait: Some(signal),
            });
            points.push(plan.len());
            plan.push(exchange.sum(partial, count, part));
        } else {
            points.push(plan.len());
        }
    }

    fn trace_stage(&self, plan: &mut Vec<Dispatch>, layer: usize, stage: usize, rows: usize) {
        if let Some(trace) = &self.trace {
            let d = self.shape.model_dim;
            let at = ((layer * 3 + stage) * self.draft.rows * d * 4) as u64;
            plan.push(copy(trace.va() + at, self.draft.hidden.va(), rows * d * 4));
        }
    }

    /// **The traced stages of the last draft's first `requests` blocks**: `layers x 3` stages, each
    /// `requests x block x model_dim`. `None` without [`Self::enable_trace`].
    pub fn read_trace(&self, requests: usize) -> io::Result<Option<Vec<f32>>> {
        let Some(trace) = &self.trace else {
            return Ok(None);
        };
        let d = self.shape.model_dim;
        let rows = requests * self.shape.block_size;
        let mut out = Vec::with_capacity(self.shape.layers * 3 * rows * d);
        for stage in 0..self.shape.layers * 3 {
            out.extend(trace.read_f32(stage * self.draft.rows * d * 4, rows * d)?);
        }
        Ok(Some(out))
    }

    /// **What the last draft pass left for its first `requests` blocks**, read back.
    pub fn read_draft(&self, requests: usize) -> io::Result<DraftRows> {
        let s = &self.shape;
        let rows = requests * s.block_size;
        if rows > self.draft.rows {
            return Err(refused("more blocks than a draft pass carries"));
        }
        Ok(DraftRows {
            normed: self.draft.normed.read_f32(0, rows * s.model_dim)?,
            raw: self.draft.raw.read_f32(0, rows * s.model_dim)?,
            rms: self.draft.raw_norms.read_f32(0, rows)?,
            packed: self.draft.raw_packed.read_f32(0, rows * 3 * s.rank)?,
        })
    }

    /// **This rank's partial at an exchange point** of a draft of `requests` ([`Self::exchange_points`]),
    /// read to the host: what a host-run exchange (the card test of the split drafter) sums.
    #[cfg(test)]
    pub(crate) fn read_partial(&self, requests: usize) -> io::Result<Vec<f32>> {
        self.draft
            .projected
            .read_f32(0, self.exchange_elements(requests))
    }

    /// **Writes the group's sum over this rank's partial**, so the residual addition after the
    /// exchange point adds it.
    #[cfg(test)]
    pub(crate) fn write_sum(&mut self, sum: &[f32]) -> io::Result<()> {
        let bytes: Vec<u8> = sum.iter().flat_map(|value| value.to_le_bytes()).collect();
        self.draft.projected.write(0, &bytes)
    }
}

/// **The group's sum of a split drafter's partials, by the rank tree** (TF-P02-104, one exchange road;
/// ADR-0049 rule 2, `partition::rank_tree_sum`): element by element, `(p0 + p1)`, `((p0 + p1) + p2)`,
/// `((p0 + p1) + (p2 + p3))` in `f32`, every partial first rounded to BF16 (ties to even, every NaN
/// `0x7fc0`) where the exchange is `bf16` (the default, as the target's exchange) and kept exact where it
/// is not (`--exchange-precision f32`). Every rank adds the same sum to the same residual, so every rank
/// holds the same bits, a function of the group's size alone.
#[cfg(test)]
#[must_use]
pub(crate) fn group_sum(partials: &[Vec<f32>], bf16_exchange: bool) -> Vec<f32> {
    let width = partials.first().map_or(0, Vec::len);
    let carried = |value: f32| {
        if bf16_exchange {
            tenta_execution_artifact::dspine_walk::widened(bf16(value))
        } else {
            value
        }
    };
    (0..width)
        .map(|at| {
            let leaves: Vec<f32> = partials
                .iter()
                .map(|partial| carried(partial[at]))
                .collect();
            tenta_tensor_parallel::partition::rank_tree_sum(&leaves)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The DSpine drafter reads a BF16 or a `Q6_K` head and no other** (window a49-dsone; TF-P02-104,
    /// DSpine over a quantized head): every candidate's base logit is its own row of the head through
    /// the rerank program of the head's encoding (`Bf16Rerank`, `Q6Rerank`), so a head of another
    /// encoding is refused by name at attach, and the host's rule over resident profiles
    /// (`dspine_drafts_over`) admits exactly the two profiles whose head is one of those: the MXFP4
    /// export's resident BF16 head and the frozen Q4_K_M's `Q6_K` head.
    ///
    /// **Mutation caught:** a head no program reads admitted (its base logits read as another
    /// encoding's rows), the BF16 head given the `Q6_K` program or the reverse, or either profile
    /// refused (its DSpine lost).
    #[test]
    fn the_drafter_reads_a_bf16_or_q6_head_and_the_host_asks_the_same_rule() {
        use tenta_execution_artifact::ResidentProfileKind as K;
        assert_eq!(head_rerank(Kind::Bf16), Some(Program::Bf16Rerank));
        assert_eq!(head_rerank(Kind::Q6), Some(Program::Q6Rerank));
        assert!(reads_head(Kind::Bf16) && reads_head(Kind::Q6));
        for kind in [Kind::Q4, Kind::Q5, Kind::Q8, Kind::Mxfp4, Kind::Nvfp4] {
            assert!(!reads_head(kind), "{kind:?}");
            assert_eq!(head_rerank(kind), None, "{kind:?}");
        }
        for kind in [K::Qwen38Mxfp4, K::Qwen38Mixed] {
            assert!(
                crate::plugin::capability::dspine_drafts_over(kind),
                "{kind:?}"
            );
        }
        for kind in [K::Qwen35Hybrid, K::Qwen36Nvfp4Mixed, K::DenseNative] {
            assert!(
                !crate::plugin::capability::dspine_drafts_over(kind),
                "{kind:?}"
            );
        }
    }

    /// **A drawn proposal row's distribution is the head's at the request's temperature** (ABI 46):
    /// a refined score is the head's logit times the row's norm, and the draw reads it divided by that
    /// norm, so a row whose logits spread over several candidates at T = 1 is drawn among them, where
    /// the undivided scores (the logits at T = 1 / 48) put every weight on the first.
    ///
    /// **Mutation caught:** the draw reading the refined scores as they are (one candidate weighted).
    #[test]
    fn a_drawn_rows_scores_are_the_heads_logits_not_the_logits_times_the_rows_norm() {
        use tenta_device::plugin::repr::{DraftProposalRepr, SamplingParamsRepr};
        let logits: [f32; SELECTOR_TOP_K] = std::array::from_fn(|lane| 12.0 - 0.25 * lane as f32);
        let norm = 48.0_f64;
        let refined = logits.map(|logit| (f64::from(logit) * norm) as f32);
        let read = tenta_execution_artifact::dspine_walk::drawn_logits(&refined, norm);
        for (read, logit) in read.iter().zip(&logits) {
            assert!((read - logit).abs() <= 1e-5, "{read} against {logit}");
        }
        let params = SamplingParamsRepr {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            soft_cap: 0.0,
            seed: 7,
            position: 3,
        };
        let ids: [u32; SELECTOR_TOP_K] = std::array::from_fn(|lane| 1_000 + lane as u32);
        let weighted = |scores: &[f32; SELECTOR_TOP_K]| {
            let record = DraftProposalRepr::drawn(&ids, scores, &params).expect("a draw");
            assert_eq!(record.admit(248_320, &params, true), Ok(()));
            let (weights, _) = record.weights(&params).expect("weights");
            weights.iter().filter(|&&weight| weight > 0).count()
        };
        assert_eq!(weighted(&refined), 1);
        assert!(weighted(&read) >= 8, "{} candidates", weighted(&read));
    }

    /// **The split drafter's sum is in rank order, each partial rounded to BF16 unless the exchange is
    /// exact**: the order is the group's (a sum the other way round answers other bits where it
    /// rounds), a BF16 partial carries eight bits, and a NaN partial makes a NaN sum.
    ///
    /// **Mutation caught:** the partials summed in another order, the BF16 rounding skipped, a first
    /// partial added to a zero that turns `-0.0` into `+0.0`.
    fn published_rank_shape(ranks: usize) -> DSpineShape {
        let whole = DSpineShape {
            model_dim: 5120,
            hidden_dim: 17_408,
            block_size: 16,
            mask_token: 248_070,
            target_layers: vec![1, 16, 31, 46, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            window: 8192,
            code: 1024,
            rank: 512,
            bridge_epsilon: 1e-6,
            top_k: 16,
            vocabulary: 248_320,
            mlp: tenta_execution_artifact::DSpineEncoding::Mxfp4,
        };
        tenta_execution_artifact::dspine_rank_shape(&whole, ranks).expect("a rank's shape")
    }

    /// **The bytes a rank of a split drafter holds attached and kept detached** (2026-11-20): a kept rank
    /// gave its ring records and its housed rows back, and keeps its image, table and buffers.
    ///
    /// **Mutation caught:** a kept rank charged its rings or rows (group 18's weights read high while a split
    /// stays kept), or charged without its image.
    #[test]
    fn a_kept_rank_holds_its_rank_less_the_ring_records_and_housed_rows() {
        for (seats, append_rows) in [(2, 2_048), (128, 2_048)] {
            let shape = published_rank_shape(2);
            let draft_seats = dspine_pool_rings(seats);
            let head = shape.vocabulary as usize / 2;
            let dims = (seats, append_rows, draft_seats);
            let attached = split_rank_bytes(&shape, dims, head, false).expect("attached");
            let kept = split_rank_bytes(&shape, dims, head, true).expect("kept");
            let records = draft_seats as u64 * DSpineDrafter::ring_record_bytes(&shape);
            let housed = DSpineDrafter::unlent_bytes(&shape, append_rows);
            assert_eq!(attached - kept, records + housed, "{seats} seats");
            let parts = DSpineDrafter::device_parts(&shape, seats, append_rows, draft_seats, head)
                .expect("parts");
            assert_eq!(attached, parts.total());
            assert!(kept > parts.image);
            println!(
                "{seats} seats: attached {attached} kept {kept} given back {}",
                attached - kept
            );
        }
    }

    /// **What each rank of a split drafter holds, by part** (TF-P02-104 S4, window a49-dspine-split refused a
    /// pair's rank 1 at 2.23 GB): a helper holds no head logits (its share of the head is the engine's own), the
    /// drafting rank its share of them; every rank half the one card's rings on a pair; a group the drafter does
    /// not cut is refused by name. The figures are printed for the S4 note.
    ///
    /// **Mutation caught:** a helper charged the whole vocabulary's logits, or the rings cut for the whole
    /// drafter's key heads on every rank.
    #[test]
    fn a_split_rank_holds_its_share_and_a_helper_no_head() {
        let whole = DSpineShape {
            heads: 32,
            kv_heads: 8,
            hidden_dim: 17_408,
            ..published_rank_shape(1)
        };
        let one = DSpineDrafter::device_parts(&whole, 8, 1024, 8, whole.vocabulary as usize)
            .expect("one card");
        for ranks in [2, 4] {
            let parts = split_device_parts(&whole, 8, 1024, ranks).expect("split");
            assert_eq!(parts.len(), ranks);
            let (helper, slots) = parts[0];
            let (drafting, _) = parts[ranks - 1];
            println!(
                "dspine-split-parts ranks={ranks} one={one:?} helper={helper:?} drafting={drafting:?} slots={slots}"
            );
            // the rings by key head (each rank its own block table beside them), every buffer of
            // every rank in whole granules
            let granules = ranks as u64
                * (1 + 2 * whole.layers as u64)
                * crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
            assert!((helper.rings * ranks as u64).abs_diff(one.rings) < one.rings / 100 + granules);
            let logits = |rows: usize| (8 * 16 * rows * 4) as u64;
            assert!(
                drafting.draft
                    >= helper.draft + logits(whole.vocabulary as usize / ranks)
                        - crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES
            );
            assert!(helper.draft < one.draft - logits(whole.vocabulary as usize) + (64 << 20));
            // the drafter's card cuts its share beside the whole image once the whole drafter's rings
            // and buffers are freed: it never holds more than the whole drafter did
            assert!(one.image + drafting.total() + slots <= one.total());
        }
        assert!(split_device_parts(&whole, 8, 1024, 3).is_err());
    }

    /// **Beside a group under the one byte budget a split rank holds its share less its ring records**
    /// (2026-11-15, window a49-amdstream on the pair, 27B MXFP4 with DSpine at 128 seats and passes of
    /// 2,048: the backend's split printed `rank_bytes=2168455168,2231369728`, each share with every ring
    /// backed; each a granule more since 2026-11-21, its records' zero seed): the one-budget charges are
    /// those shares less the rank's eight ring records, which its
    /// `P` maps when a seat drafts, and the drafter card's load-time peak past its share is the larger of
    /// the whole drafter's fixed part and the whole image beside its share.
    ///
    /// **Mutation caught:** a share charged with its rings, the peak read off the whole drafter with every
    /// ring backed.
    #[test]
    fn a_split_beside_the_one_budget_is_charged_its_shares_without_their_rings() {
        let whole = DSpineShape {
            heads: 32,
            kv_heads: 8,
            hidden_dim: 17_408,
            ..published_rank_shape(1)
        };
        let shares: Vec<u64> = split_device_parts(&whole, 128, 2_048, 2)
            .expect("split")
            .iter()
            .map(|(parts, slots)| parts.total() + slots)
            .collect();
        assert_eq!(
            shares,
            vec![2_168_455_168 + 2_097_152, 2_231_369_728 + 2_097_152],
            "the card's split"
        );
        let record = DSpineDrafter::ring_record_bytes(&published_rank_shape(2));
        let (charges, peak) = split_one_budget_charges(&whole, 128, 2_048, 2).expect("charges");
        assert_eq!(
            charges,
            shares
                .iter()
                .map(|share| share - 8 * record)
                .collect::<Vec<_>>()
        );
        let image = DSpineDrafter::device_parts(&whole, 128, 2_048, 8, whole.vocabulary as usize)
            .expect("whole")
            .image;
        let fixed = whole_fixed_bytes(&whole, 128, 2_048).expect("fixed");
        assert_eq!(peak, fixed.max(image + charges[1]) - charges[1]);
        assert_eq!(
            crate::plugin::capability::dspine_split_one_budget_bytes(&whole, 128, 2_048, 2)
                .expect("the host's figure"),
            (charges.clone(), peak)
        );
        println!("dspine split one budget: charges {charges:?} peak {peak} record {record}");
    }

    /// **The host's per-rank ring record is the plan's** (the 27B's DSpine, one ring a seat): a split
    /// rank holds the record of its own shape, which `split_one_budget_charges` takes off its share;
    /// unsplit, the whole record sits on the last card; one card is the whole record.
    #[test]
    fn the_per_rank_ring_record_is_the_plans() {
        use crate::plugin::capability::{DrafterRingKind, drafter_ring_record_bytes_by_rank};
        let whole = tenta_execution_artifact::dspine_rank_shape(&published_rank_shape(1), 1)
            .expect("whole");
        let whole_record = DSpineDrafter::ring_record_bytes(&whole);
        let rank_record = DSpineDrafter::ring_record_bytes(&published_rank_shape(2));
        assert_eq!(whole_record, 253_755_392);
        assert_eq!(rank_record, 127_926_272);
        let split = DrafterRingKind::DSpine {
            shape: &whole,
            split: true,
        };
        let by_rank = drafter_ring_record_bytes_by_rank(split, 2).expect("pair");
        assert_eq!(by_rank, vec![rank_record, rank_record]);
        // the plan charges each rank its share less its eight ring records
        let (charges, _) = split_one_budget_charges(&whole, 128, 2_048, 2).expect("charges");
        let shares: Vec<u64> = split_device_parts(&whole, 128, 2_048, 2)
            .expect("split")
            .iter()
            .map(|(parts, slots)| parts.total() + slots)
            .collect();
        for rank in 0..2 {
            assert_eq!(shares[rank] - charges[rank], 8 * by_rank[rank]);
        }
        let unsplit = DrafterRingKind::DSpine {
            shape: &whole,
            split: false,
        };
        assert_eq!(
            drafter_ring_record_bytes_by_rank(unsplit, 2).expect("pair"),
            vec![0, whole_record]
        );
        for kind in [split, unsplit] {
            assert_eq!(
                drafter_ring_record_bytes_by_rank(kind, 1).expect("one card"),
                vec![whole_record]
            );
        }
    }

    /// **The host's charge covers what each card needs at every step of a split** (TF-P02-104 S4, window
    /// a49-dspine-split3 refused the drafter's card): a helper is charged its share, which it admits; the drafter's
    /// card is charged the largest of holding the whole drafter, the whole image beside its share and its share
    /// alone, and admits its share against its free bytes plus the whole drafter it holds, which that charge
    /// leaves. The host's figure for the serving pass is the card's for the append rows it loaded with.
    ///
    /// **Mutation caught:** the drafter's card charged its share alone, or its admission read without what the
    /// take-apart frees, or the host's append rows rounded otherwise than the card's.
    #[test]
    fn the_hosts_split_charge_covers_every_step_on_every_card() {
        let whole = DSpineShape {
            heads: 32,
            kv_heads: 8,
            hidden_dim: 17_408,
            ..published_rank_shape(1)
        };
        for pass in [256, 512, 1024, 2048, 4096] {
            for ranks in [2, 4] {
                let charges = split_charges(&whole, 8, pass, ranks).expect("charges");
                assert_eq!(
                    charges,
                    split_charges(&whole, 8, append_pass_rows(pass), ranks).expect("charges"),
                    "the host's pass and the card's append rows give one figure"
                );
                let parts = split_device_parts(&whole, 8, pass, ranks).expect("parts");
                for rank in 0..ranks - 1 {
                    assert_eq!(charges[rank], parts[rank].0.total() + parts[rank].1);
                }
                let steps = drafting_card_steps(&whole, 8, pass, ranks).expect("steps");
                let last = charges[ranks - 1];
                assert!(
                    steps.iter().all(|step| *step <= last),
                    "{steps:?} past {last}"
                );
                // the card holds the whole drafter (steps[0]) inside its charge, so its free bytes are
                // at least the rest: free + steps[0] >= the image beside its share
                let free = last - steps[0];
                assert!(free + steps[0] >= steps[1]);
                // serving, the drafter's card holds its share alone, and its share and its load-time
                // peak together are the charge that covers every step
                let (serving, peak) =
                    split_serving_charges(&whole, 8, pass, ranks).expect("serving");
                assert_eq!(serving[..ranks - 1], charges[..ranks - 1]);
                assert_eq!(serving[ranks - 1], steps[2]);
                assert_eq!(serving[ranks - 1] + peak, last);
            }
        }
    }

    /// **The device exchange writes this card's partial into its slot on every card and sums the
    /// group's slots in rank order** (TF-P02-104 S4): one write a card in rank order, each at this
    /// card's slot of the exchange's set (a layer's two exchanges alternate) of that card's region, packed to BF16 or copied whole; the sum reads this card's
    /// own region with the slot stride and the group's size; and an exchange that names another
    /// group, a missing region or slots narrower than the widest draft is refused.
    ///
    /// **Mutation caught:** a partial written at the receiver's slot instead of the sender's, both of a
    /// layer's exchanges in one set (window a49-dspine-tp4), the sum reading another card's region, the BF16 flag lost on the sum, slots too narrow admitted.
    #[test]
    fn the_device_exchange_writes_every_cards_slot_and_sums_its_own() {
        for ranks in [2_usize, 4] {
            let shape = published_rank_shape(ranks);
            let seats = 8;
            let slot_bytes = DSpineExchange::slot_bytes(&shape, seats);
            assert_eq!(slot_bytes, (8 * 16 * 5120 * 4) as u64);
            for bf16 in [true, false] {
                let rank = ranks - 1;
                let exchange = DSpineExchange {
                    ranks,
                    rank,
                    bf16,
                    regions: (0..ranks)
                        .map(|card| 0x1_0000_0000 * (card as u64 + 1))
                        .collect(),
                    slot_bytes,
                };
                exchange.admit(&shape, seats).expect("admitted");
                let (partial, count) = (0x7000_0000_u64, 2 * 16 * 5120);
                for part in [0, 1] {
                    let set = (part * ranks) as u64 * slot_bytes;
                    let writes = exchange.share(partial, count, part);
                    assert_eq!(writes.len(), ranks);
                    for (card, write) in writes.iter().enumerate() {
                        let at = exchange.regions[card] + set + rank as u64 * slot_bytes;
                        assert_eq!(write.barrier, card == 0);
                        let destination = write.arguments.iter().find(|(offset, _)| *offset == 0);
                        assert_eq!(destination, Some(&(0, at)), "card {card}");
                        assert_eq!(
                            write.program,
                            if bf16 {
                                Program::Elementwise
                            } else {
                                Program::CopyFlat
                            }
                        );
                    }
                    let sum = exchange.sum(partial, count, part);
                    assert_eq!(sum.program, Program::DspineRankSum);
                    assert_eq!(sum.workgroups as usize, count / RANK_SUM_ELEMENTS);
                    assert_eq!(
                        sum.arguments,
                        vec![
                            (0, partial),
                            (8, exchange.regions[rank] + set),
                            (16, count as u64 | (slot_bytes << 32)),
                            (24, ranks as u64 | (u64::from(bf16) << 32)),
                        ]
                    );
                }
                for refused in [
                    DSpineExchange {
                        ranks: 1,
                        rank: 0,
                        regions: vec![1],
                        ..exchange.clone()
                    },
                    DSpineExchange {
                        rank: ranks,
                        ..exchange.clone()
                    },
                    DSpineExchange {
                        regions: exchange.regions[1..].to_vec(),
                        ..exchange.clone()
                    },
                    DSpineExchange {
                        slot_bytes: slot_bytes - 16,
                        ..exchange.clone()
                    },
                ] {
                    assert!(refused.admit(&shape, seats).is_err(), "{refused:?}");
                }
            }
        }
    }

    #[test]
    fn the_split_drafters_sum_is_the_rank_tree() {
        let partials = vec![
            vec![1.0e8_f32, -0.0, 1.0 + 1.0 / 256.0],
            vec![-1.0e8, -0.0, 0.0],
            vec![1.0, -0.0, 0.0],
        ];
        let exact = group_sum(&partials, false);
        assert_eq!(exact[0], 1.0, "(1e8 - 1e8) + 1 in rank order");
        assert_eq!(
            exact[1].to_bits(),
            (-0.0_f32).to_bits(),
            "a sum of negative zeros"
        );
        assert_eq!(exact[2], 1.0 + 1.0 / 256.0);
        let rounded = group_sum(&partials, true);
        assert_eq!(
            rounded[2], 1.0,
            "1 + 2^-8 has no BF16 bits past 2^-7: ties to even"
        );
        let reversed: Vec<Vec<f32>> = vec![vec![1.0], vec![-1.0e8], vec![1.0e8]];
        assert_eq!(
            group_sum(&reversed, false)[0],
            0.0,
            "the other order rounds the 1 away"
        );
        assert!(group_sum(&[vec![f32::NAN], vec![1.0]], true)[0].is_nan());
        // four ranks: ((p0 + p1) + (p2 + p3)), not ((p0 + p1) + p2) + p3
        let four: Vec<Vec<f32>> = vec![vec![1.0], vec![0.0], vec![1.0e8], vec![-1.0e8]];
        assert_eq!(group_sum(&four, false)[0], 1.0, "(1 + 0) + (1e8 - 1e8)");
        assert_eq!(
            ((1.0_f32 + 0.0) + 1.0e8) + -1.0e8,
            0.0,
            "rank order would round the 1 away"
        );
    }

    /// **The R9700's verify widths are the sweep's** (window a49-dspine-sweep): one request its whole
    /// block, two to eight requests eight rows, so eight seats' runs are one verify call of 64 rows;
    /// no entry is a run past the block or of no proposal.
    #[test]
    fn the_r9700_verifies_the_widths_its_sweep_chose() {
        let rows = dspine_verify_rows(2);
        assert_eq!(rows, [16, 8, 8, 8, 8, 8, 8, 8]);
        assert_eq!(dspine_verify_rows(1), rows);
        assert_eq!(rows[DSPINE_VERIFY_SEATS - 1] * DSPINE_VERIFY_SEATS, 64);
        assert!(rows.iter().all(|rows| (2..=16).contains(rows)));
    }

    /// **No card states a prompt or step part yet, and the pair states its verify part alone** (ADR-0069 step 6,
    /// S6-1d and the coordinator's ruling after it): AMD's agent fits the gfx1201 prompt and step parts and the call;
    /// until then the host's planner prices whether a prompt fits the hold by what ran. Every group but the pair states
    /// no row at all.
    #[test]
    fn no_card_states_a_prompt_or_step_part_yet() {
        for ranks in 1..=8 {
            let row = pass_cost(ranks);
            assert!(
                row.is_none_or(|row| row.prompt.is_none()
                    && row.step.is_none()
                    && row.call.is_none()
                    && !row.prices_prompts()),
                "{ranks} cards: {row:?}"
            );
            assert_eq!(row.is_some(), ranks == 2, "{ranks} cards");
        }
    }

    /// **The R9700 pair states its verify round cost, and only the pair** (windows a49-avw and
    /// a49-avw3): a round of `w` rows at `k` thousand positions costs `1 + base_per_k k + w (row +
    /// row_per_k k)` of its fixed part. The stated row is the round fit recalibrated: at 128K it prices
    /// the sweep's rounds within 5 % (a row 2.6 % of the fixed part, sixteen rows 42 %), and through 32K
    /// it prices a row below the fit (DSpine keeps more deep tokens than the rule's geometric acceptance
    /// says), never above it. One card and four cards were not measured and keep the table's width.
    #[test]
    fn the_r9700_pair_prices_its_verify_round_and_nothing_else_is_priced() {
        let cost = pass_cost(2)
            .and_then(|row| row.verify)
            .expect("the pair's row");
        assert_eq!(
            cost,
            PassCost {
                base_per_k: 0.0011,
                row: 0.0,
                row_per_k: 0.0002,
            }
        );
        let round =
            |rows: f64, k: f64| 1.0 + cost.base_per_k * k + rows * (cost.row + cost.row_per_k * k);
        // the sweep's 128K rounds, ms over the fitted 21.04 ms fixed part (8, 12 and 16 rows)
        for (rows, ms) in [(8.0, 27.50), (12.0, 30.40), (16.0, 31.96)] {
            let priced = round(rows, 131.2) * 21.04;
            assert!(
                (priced - ms).abs() / ms < 0.05,
                "{rows} rows at 128K: {priced} against {ms}"
            );
        }
        // the round fit's row (0.162 ms and 0.00256 ms a thousand positions, over 21.04 ms)
        let fitted = |k: f64| (0.162 + 0.00256 * k) / 21.04;
        for k in [0.0, 2.2, 8.3, 32.9] {
            assert!(cost.row + cost.row_per_k * k <= fitted(k), "{k}");
        }
        assert_eq!(pass_cost(1), None);
        assert_eq!(pass_cost(4), None);
    }
}
