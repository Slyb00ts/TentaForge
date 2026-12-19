// =============================================================================
// File: routed.rs
// Description: The routed-experts layer of the mixed engine (schedule class 4, ADR-0066, OLMoE):
//              the routed block's buffers and dispatches (router, sort, gather, gate and up expert
//              products, SiLU, down expert products, combine into the residual), and the decode and
//              verify-row attention planned over per-row records.
// Example: plan.extend(routed_block(&layer, planes, &buffers, addresses, count));
// =============================================================================

//! **What a routed layer runs in place of a dense feed-forward** (the AMD design note §4, slices S6
//! and S7): the normalized rows (`f32`, the engine's `normed` buffer) go through `MoeRoute` (64
//! logits, the top 8 and their weights, a row's own arithmetic), `MoeGroup` (a stable counting sort
//! of the pass's `(row, slot)` pairs by expert into tiles of sixteen sorted rows), `MoeGatherHalf`
//! (each sorted row's half-precision input), the gate and up expert products and `SiluHalf` over the
//! sorted rows (one product with `SiluHalf` in its epilogue, `Q4GemmF16ExpertsGlu`, where both planes
//! are `Q4_K` of one size), the down expert products, and `MoeCombine`, which adds each row's eight
//! weighted outputs in ascending expert order to its residual in place.
//!
//! **A row's bits are its own in any batch** (design note §4.2): the route reads the row alone, an
//! expert product's output column depends on its own operand column only (S6's tests), the combine
//! adds the row's own slots in a fixed order, and the grid is a function of the sub-pass's width.
//! A pass wider than the buffers runs the block in sub-passes of [`routed_rows`] rows, each over its
//! own rows; by the same rules a row's bits do not depend on the sub-pass it lands in.
//!
//! **The decode and verify-row attention** are the S5 programs `AttentionDecodeMha128` and
//! `AttentionDecodeRowsMha128`, planned by the dense engine's [`decode_attention_plan`] over a record
//! a row (position, seat, block-table row), every row cut into the slices its own reach asks for.
//! The query arrives normed and turned, and the cache already holds the step's rows (the engine's
//! own append), so neither program rotates or appends.

use std::io;

use tenta_core_types::seat::BatchStream;
use tenta_core_types::{ModelShape, MoeShape};

use crate::kernels::chunk::{
    ATTENTION_DECODE_SPLIT, AttentionRoad, AttentionSpread, DecodeAttentionAddresses, DenseHeads,
    attention_slices, attention_split_scratch_bytes, decode_attention_plan,
};
use crate::kernels::program::{Dispatch, Program, moe_group_e256_workgroups};
use crate::kernels::qwen::{
    allocation_bytes, gemm_arguments, half_arguments, silu_half_arguments, sliced_workgroups,
    tile_group_bytes,
};
use crate::kernels::resident::{Kind, Plane};
use crate::memory::MemoryBuffer;
use tenta_schedule::mixed::RoutedLayer;

/// Sorted rows a tile of the expert products holds, and the rows of one product workgroup.
const TILE_ROWS: usize = 16;
const PRODUCT_ROWS: usize = 32;
/// Rows of one workgroup of the `Q4_K` expert product: two waves of two row tiles
/// (`kernel-forge`'s `gemm_q4::EXPERT_ROW_TILES`).
const Q4_PRODUCT_ROWS: usize = 64;
/// Rows of one workgroup of the one-row `Q4_K` expert forms (`Q4GemmF16ExpertsGluT1`, `Q4GemmF16ExpertsT1`): two waves of
/// one row tile (`kernel-forge`'s `gemm_q4::EXPERT_FLAT_GROUP_ROWS`).
const Q4_ONE_ROW_PRODUCT_ROWS: usize = 32;
/// **The most rows a pass runs over the one-row expert forms a pair a tile** (`kernel-forge`'s
/// `gemm_q4::EXPERT_PAIRS_A_ROW` layout): a step of up to eight rows reads each of its pairs' planes with the one-row
/// walk, which answers a pair's row bit for bit as the sixteen-row tile does, rather than the tile road's sort, gather
/// and sixteen-row tiles (eight rows' 64 pairs over 256 experts fill a tile one or two rows deep). The combine counters
/// of [`routed_working_bytes`] are cut for this many rows.
pub(super) const PAIR_ROWS: usize = 8;

/// **The rows the routed block's buffers are cut for**: a prompt pass runs the block in sub-passes
/// of [`crate::kernels::working::CHUNK_TOKENS`] rows (so a pass of 8,192 rows does not cut a
/// gibibyte of expert outputs), a batched step carries one row a seat (at most [`super::BATCH_TILE`])
/// and a verify pass at most [`super::VERIFY_PASS_ROWS`]; one set of buffers serves all three, so the
/// largest. A routed-stream model's packed pass (`whole`, [`super::PACKED_PROMPT_ROWS`]) runs as one sub-pass: its
/// shared expert's gate reads the logit the pass's one route wrote for every row. A function of the pass and the seats
/// only, never of the routing (design note §5).
#[must_use]
pub(crate) fn routed_rows(pass: usize, seats: usize, whole: bool) -> usize {
    if whole {
        pass
    } else {
        pass.min(crate::kernels::working::CHUNK_TOKENS)
    }
    .max(seats.min(super::BATCH_TILE))
    .max(super::VERIFY_PASS_ROWS)
}

/// **The vector table of a routed shape**: each layer's two RMS weights (`attn_norm`, `ffn_norm`),
/// the whole-vector query and key norms (`query_heads · head_dim` and `kv_elements` values, not a
/// head's, ADR-0066 §1) and the router's `expert_count · hidden` `f32` rows, then `output_norm`.
#[must_use]
pub(crate) fn routed_vector_elements(shape: &ModelShape, moe: &MoeShape) -> usize {
    let layer = 2 * shape.hidden
        + shape.query_heads * shape.head_dim
        + shape.kv_elements
        + moe.expert_count * shape.hidden;
    shape.layers * layer + shape.hidden
}

/// **The tiles a sub-pass of `rows` rows can fill**: its pairs' whole tiles beside the last, partly
/// filled tile of every expert they can reach. `top_k · rows` pairs reach at most
/// `min(experts, top_k · rows)` experts, so a step of one row fills at most nine tiles, not the
/// 72 every expert's last tile would ask for. A function of the rows alone; the expert products'
/// grid is this many tiles (tile-major, `gemm_q4::workgroup_tile`), so no workgroup is launched
/// for a tile no pass can fill, and which tiles exist moves no bit (a tile's rows are its own).
#[must_use]
pub(crate) const fn routed_filled_tiles(moe: &MoeShape, rows: usize) -> usize {
    let pairs = moe.top_k * rows;
    let last_tiles = if moe.expert_count < pairs {
        moe.expert_count
    } else {
        pairs
    };
    pairs.div_ceil(TILE_ROWS) + last_tiles
}

/// **The sort's tile table of a sub-pass of `rows` rows**: [`routed_filled_tiles`] rounded up to a
/// power of two, the length the sort lays the table out over (its fill loops write whole runs of
/// the table). A function of the rows alone.
#[must_use]
pub(crate) const fn routed_tiles(moe: &MoeShape, rows: usize) -> usize {
    routed_filled_tiles(moe, rows).next_power_of_two()
}

/// **The routed block's buffers for sub-passes of `rows` rows**, as `DispatchRunner::allocate_device`
/// is asked for them and in the order the engine allocates them: the route (`2 · top_k` words a
/// row), the tile table (a word a tile), every sorted row's pair (a word a sorted row), every pair's
/// sorted row (a word a pair), the counts (a word an expert), the gathered half-precision inputs
/// (`hidden` halves a sorted row), the gated half-precision activations (`width` halves a sorted row)
/// and the expert outputs before the combine (`hidden` `f32` a sorted row).
///
/// **The gate and up outputs have no buffer of their own** (2026-12-19): where a layer runs them as two products and
/// `SiluHalf` ([`routed_block_roads`]), their `width` `f32` each a sorted row lie in the expert outputs' buffer, which
/// only the down product writes, after `SiluHalf` has read them; that buffer is cut for the larger of the two. The
/// fused tile (`Q4GemmF16ExpertsGlu`) and the one-row forms write no `f32` gate or up at all.
#[must_use]
pub(crate) fn routed_working_bytes(moe: &MoeShape, hidden: usize, rows: usize) -> [u64; 8] {
    let (experts, k, width) = (moe.expert_count, moe.top_k, moe.expert_width);
    let tiles = routed_tiles(moe, rows);
    let sorted = tiles * TILE_ROWS;
    [
        rows * 2 * k * 4,
        tiles * 4,
        sorted * 4,
        rows * k * 4,
        // an expert's count, then the one-row down product's combine counters (a word a row group of each of up to
        // [`PAIR_ROWS`] rows, [`combine_counters`])
        (experts + PAIR_ROWS * hidden / Q4_ONE_ROW_PRODUCT_ROWS) * 4,
        sorted * hidden * 2,
        sorted * width * 2,
        sorted * hidden.max(2 * width) * 4,
    ]
    .map(|bytes| allocation_bytes(bytes as u64))
}

/// The routed block's buffers, allocated in [`routed_working_bytes`]' order.
pub(super) struct RoutedBuffers {
    /// The sub-pass rows they are cut for.
    rows: usize,
    routes: MemoryBuffer,
    tiles: MemoryBuffer,
    slots: MemoryBuffer,
    places: MemoryBuffer,
    counts: MemoryBuffer,
    gathered: MemoryBuffer,
    activated: MemoryBuffer,
    /// The expert outputs, and before the down product writes them the gate's and up's `f32` rows of a layer that
    /// runs them apart, the up's at [`Self::up_at`] bytes in.
    experts: MemoryBuffer,
    up_at: u64,
}

impl RoutedBuffers {
    /// Allocates the buffers for sub-passes of `rows` rows.
    pub(super) fn allocate(
        runner: &crate::kernels::qwen::DispatchRunner,
        moe: &MoeShape,
        hidden: usize,
        rows: usize,
    ) -> io::Result<Self> {
        let [
            routes,
            tiles,
            slots,
            places,
            counts,
            gathered,
            activated,
            experts,
        ] = routed_working_bytes(moe, hidden, rows);
        Ok(Self {
            rows,
            routes: runner.allocate_device(routes)?,
            tiles: runner.allocate_device(tiles)?,
            slots: runner.allocate_device(slots)?,
            places: runner.allocate_device(places)?,
            counts: runner.allocate_device(counts)?,
            gathered: runner.allocate_device(gathered)?,
            activated: runner.allocate_device(activated)?,
            experts: runner.allocate_device(experts)?,
            up_at: (routed_tiles(moe, rows) * TILE_ROWS * moe.expert_width * 4) as u64,
        })
    }

    /// The first `count` pairs' sorted rows the sort wrote (a card test's reading).
    #[cfg(test)]
    pub(super) fn places_read(&self, count: usize) -> io::Result<Vec<u32>> {
        let mut bytes = vec![0_u8; count * 4];
        self.places.read(0, &mut bytes)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect())
    }

    /// Sorted row `row` of the down product's output, `width` values (a card test's reading).
    #[cfg(test)]
    pub(super) fn experts_read(&self, row: usize, width: usize) -> io::Result<Vec<f32>> {
        self.experts.read_f32(row * width * 4, width)
    }

    /// Their addresses, which the plan is built from.
    pub(super) fn addresses(&self) -> RoutedBufferAddresses {
        RoutedBufferAddresses {
            rows: self.rows,
            routes: self.routes.va(),
            tiles: self.tiles.va(),
            slots: self.slots.va(),
            places: self.places.va(),
            counts: self.counts.va(),
            gathered: self.gathered.va(),
            gate: self.experts.va(),
            up: self.experts.va() + self.up_at,
            activated: self.activated.va(),
            experts: self.experts.va(),
        }
    }
}

/// The routed block's buffers as the card addresses them ([`RoutedBuffers::addresses`]).
/// The passes of four experts a routed-stream model's router (256 experts and the shared gate's row) takes, one
/// workgroup each of `MoeRoutePartialsE256` (`kernel-forge`'s `QWEN4_ROUTE_PASSES`).
pub(crate) const ROUTE_E256_PASSES: usize = 65;
/// Rows one workgroup of `MoeRoutePartialsE256` scores, each router term read once for them (`kernel-forge`'s
/// `QWEN4_ROUTE_PARTIAL_ROWS`); every row's partials are its bits alone.
pub(crate) const ROUTE_E256_PARTIAL_ROWS: usize = 8;

/// **The grid of `MoeRoutePartialsE256` over `rows` rows**: a workgroup a pass of every eight rows.
pub(crate) const fn route_partials_workgroups(rows: usize) -> u32 {
    (rows.div_ceil(ROUTE_E256_PARTIAL_ROWS) * ROUTE_E256_PASSES) as u32
}
/// Rows one workgroup of `MoeRoutePartialsE256Rows` scores, every scored row of each (`kernel-forge`'s
/// `QWEN4_ROUTE_ROWS_ROWS`).
pub(crate) const ROUTE_E256_ROWS_ROWS: usize = 8;
/// **The rows from which a pass's router partials run `MoeRoutePartialsE256Rows`**: the two programs write the same
/// words for every row at any count (`qwen4_route_device_tests::the_two_router_partials_programs_write_the_same_words`
/// holds them at counts on both sides of this one), so the choice moves no bit; below it the decode's program, a
/// workgroup of four experts, fills the card where the rows' program would run a few workgroups.
pub(crate) const ROUTE_E256_ROWS_FROM: usize = 128;
/// **The program and grid of a pass's router partials over `rows` rows** ([`ROUTE_E256_ROWS_FROM`]).
pub(crate) const fn route_partials_dispatch(rows: usize) -> (Program, u32) {
    if rows >= ROUTE_E256_ROWS_FROM {
        (
            Program::MoeRoutePartialsE256Rows,
            rows.div_ceil(ROUTE_E256_ROWS_ROWS) as u32,
        )
    } else {
        (
            Program::MoeRoutePartialsE256,
            route_partials_workgroups(rows),
        )
    }
}
/// Bytes of one row's router partials: 257 scored rows of sixteen `f32` (`kernel-forge`'s
/// `QWEN4_ROUTE_PARTIAL_BYTES`).
pub(crate) const ROUTE_E256_PARTIAL_BYTES: usize = 257 * ROUTE_E256_PARTIALS * 4;
/// Partials of one scored row of `MoeRoutePartialsE256` (`kernel-forge`'s `PARTIALS`): sixteen interleaved sums.
pub(crate) const ROUTE_E256_PARTIALS: usize = 16;

/// **Where a routed-stream model's router writes beside its routes** (ADR-0068): row zero of the shared gate's logit
/// and of the router's partials.
#[derive(Clone, Copy, Debug)]
pub(super) struct SharedRouter {
    pub(super) logit: u64,
    pub(super) partials: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RoutedBufferAddresses {
    rows: usize,
    routes: u64,
    tiles: u64,
    slots: u64,
    places: u64,
    counts: u64,
    gathered: u64,
    gate: u64,
    up: u64,
    activated: u64,
    experts: u64,
}

/// **Admits a routed layer the programs are written for**: the route's top-k a power of two (the
/// gather reads a pair's row as `pair >> log2 top_k`), an expert width and a model width that are
/// whole 256-element steps and whole product workgroups, `Q4_K` or `Q6_K` expert planes in the
/// interleaved resident layout, and the hidden width the combine walks in 256-element slices of a
/// power of two.
///
/// # Errors
///
/// `Unsupported` naming what the programs are not written for.
pub(super) fn admit_routed_layer(
    shape: &ModelShape,
    layer: &RoutedLayer,
    planes: [&Plane; 3],
) -> io::Result<()> {
    let refuse = |why: String| io::Error::new(io::ErrorKind::Unsupported, why);
    // the router and sort are written for OLMoE's 64 experts and a routed-stream model's 256
    if !matches!(layer.experts, 64 | 256) {
        return Err(refuse(format!(
            "the routed programs route 64 or 256 experts; this layer routes {}",
            layer.experts
        )));
    }
    if !layer.top_k.is_power_of_two()
        || layer.top_k > layer.experts
        || !layer.width.is_multiple_of(256)
        || !shape.hidden.is_multiple_of(256)
        || !(shape.hidden / 256).is_power_of_two()
    {
        return Err(refuse(format!(
            "the routed programs take a power-of-two top_k, whole 256-element widths and a model \
             width of a power of two of 256-element slices; this layer routes top {} of {} at an \
             expert width of {} beside a model width of {}",
            layer.top_k, layer.experts, layer.width, shape.hidden
        )));
    }
    for plane in planes {
        if !matches!(plane.kind, Kind::Q4 | Kind::Q6)
            || plane.group_shift != 5
            || !plane.rows.is_multiple_of(PRODUCT_ROWS)
            || !(plane.rows / PRODUCT_ROWS).is_power_of_two()
        {
            return Err(refuse(format!(
                "the expert products read Q4_K and Q6_K planes of the interleaved layout in a power \
                 of two of whole groups of {PRODUCT_ROWS} rows (their grid's low bits); this plane \
                 is {:?} at group shift {} with {} rows",
                plane.kind, plane.group_shift, plane.rows
            )));
        }
    }
    Ok(())
}

/// Where a routed block reads and writes on the card.
#[derive(Clone, Copy, Debug)]
pub(super) struct RoutedAddresses {
    /// Row zero of the normalized rows (`f32`, `hidden` a row).
    pub(super) normed: u64,
    /// Row zero of the residual stream the combine adds into, in place.
    pub(super) hidden: u64,
    /// **Row zero of the residual the combine reads**, where it is not `hidden` (ADR-0049
    /// amendment of 2026-12-07): a tensor group's rows of zeros, so the combine writes a card's
    /// experts alone into its partial. `None` adds into `hidden` in place.
    pub(super) residual: Option<u64>,
    /// **The normalized row's flat half** (`half_flat`'s order), where a one-row pass's stages wrote it: the one-row
    /// experts' products read it in place of a gathered tile ([`one_row_experts`]). `None` gathers.
    pub(super) flat_half: Option<u64>,
    /// **A pass of several rows (up to [`PAIR_ROWS`]) may run its experts a pair a tile** ([`one_row_experts`]): its
    /// route lays the pairs out and its rows' flat half is converted into the gather's buffer in place of the gather.
    /// A function of the engine, never of the routing: every pass of the engine up to the bound takes it.
    pub(super) pair_tiles: bool,
    /// **Row zero of the shared expert's gate logit** (`f32`, one a row) and of the router's partials
    /// ([`ROUTE_E256_PARTIAL_BYTES`] a row), where the router scores it (a routed-stream model's router of 256 experts,
    /// its row past the last expert the shared gate, ADR-0068); `None` scores none.
    pub(super) shared_logit: Option<SharedRouter>,
    /// The layer's router in the vector table.
    pub(super) router: u64,
    /// The addresses of the three expert tensors' first planes (gate, up, down): expert `e`'s plane
    /// is `e` planes past.
    pub(super) planes: [u64; 3],
}

/// The expert product over a sub-pass's sorted tiles, on `plane`'s experts at `base`.
///
/// **Its grid is tile-major** (`gemm_q4::workgroup_tile`): the plane's row groups (a power of two,
/// admitted) in the low bits and the tile above them, so words `0x20` and `0x24` are the row groups'
/// shift and mask, and the grid holds the tiles the sub-pass can fill, not the table's length.
#[allow(clippy::too_many_arguments)]
fn experts_dispatch(
    plane: &Plane,
    plane_bytes: usize,
    base: u64,
    output: u64,
    activation: u64,
    // the tiles the sub-pass can fill, and its tile table's address
    (tiles, table): (usize, u64),
    barrier: bool,
    one_row: bool,
) -> Dispatch {
    let groups = plane.rows
        / if one_row {
            Q4_ONE_ROW_PRODUCT_ROWS
        } else if plane.kind == Kind::Q6 {
            PRODUCT_ROWS
        } else {
            Q4_PRODUCT_ROWS
        };
    let mut arguments = gemm_arguments(
        output,
        base,
        activation,
        plane.rows,
        plane.columns,
        // the low bits of the grid are the row groups (tile-major)
        groups,
        0,
        false,
        plane.group_shift,
    );
    arguments.push((128, table));
    arguments.push((136, plane_bytes as u64));
    Dispatch {
        program: if plane.kind == Kind::Q6 {
            Program::Q6GemmF16Experts
        } else {
            Program::Q4GemmF16Experts
        },
        barrier,
        workgroups: (groups * tiles) as u32,
        arguments,
    }
}

/// **The gate-and-up and down products of a sub-pass of up to [`PAIR_ROWS`] rows, a pair a tile** (the decode fusion
/// series), where every expert plane is `Q4_K` and the gate and up planes are one size: tile `t` is pair `t` (row
/// `t / 8`, as the route laid it out), `Q4GemmF16ExpertsGluT1` reads its row's flat half at `flat_half` (no gather) and
/// writes the tile's `half(silu(gate) · up)` as the down product's flat half (`SiluHalf` gone), and
/// `Q4GemmF16ExpertsT1` reads each tile's own and combines each row's eight into the residual. Column zero of a tile is
/// its one row in both and in the sixteen-token tile, so a row's answer is that tile's bits alone and beside any rows
/// (`qwen4_experts_device_tests` holds both against the gather, the tile products and `SiluHalf`).
#[allow(clippy::too_many_arguments)]
fn one_row_experts(
    layer: &RoutedLayer,
    planes: [&Plane; 3],
    buffers: &RoutedBufferAddresses,
    at: &RoutedAddresses,
    flat_half: u64,
    rows: usize,
    // the first row the combine writes and the first residual it adds to, and the model's width
    combine: (u64, u64),
    hidden: usize,
) -> Option<[Dispatch; 2]> {
    let [gate, up, down] = planes;
    if [gate, up, down].iter().any(|plane| plane.kind != Kind::Q4)
        || layer.top_k != 8
        || gate.rows != up.rows
        || gate.columns != up.columns
        || layer.gate_plane_bytes != layer.up_plane_bytes
        || rows > PAIR_ROWS
    {
        return None;
    }
    let pairs = rows * layer.top_k;
    let half_row = (layer.width * 2) as u64;
    let mut fused = experts_dispatch(
        gate,
        layer.gate_plane_bytes,
        at.planes[0],
        buffers.activated,
        flat_half,
        (pairs, buffers.tiles),
        true,
        true,
    );
    fused.program = Program::Q4GemmF16ExpertsGluT1;
    // a row's flat half in (the tile's row's), a tile's half row out
    fused.arguments.extend([
        (144, at.planes[1]),
        (152, (hidden * 2) as u64),
        (156, half_row),
    ]);
    let mut product = experts_dispatch(
        down,
        layer.down_plane_bytes,
        at.planes[2],
        buffers.experts,
        buffers.activated,
        (pairs, buffers.tiles),
        true,
        true,
    );
    product.program = Program::Q4GemmF16ExpertsT1;
    // **The combine rides the down product** (`kernel-forge`'s `gemm_q4::combine_after_down`): the last wave to store
    // a row group adds the row's eight experts in the places' order into the residual, `MoeCombine`'s arithmetic
    product
        .arguments
        .retain(|(offset, _)| !(0x38..0x68).contains(offset));
    product.arguments.extend([
        (144, 0),
        (152, half_row),
        (156, 0),
        (0x38, combine.0),
        (0x40, combine.1),
        (0x48, buffers.routes),
        (0x50, buffers.places),
        (0x58, combine_counters(buffers, layer)),
        (0x60, (hidden as u64) | ((layer.top_k as u64) << 32)),
    ]);
    Some([fused, product])
}

/// **Whether a gathered tile's gate and up run as one product with their activation** (`Q4GemmF16ExpertsGlu`): both
/// planes `Q4_K` of one size, as the fused walk reads the up plane at the gate's expert offset. Its rows are the two
/// products' and `SiluHalf`'s bits (`qwen4_experts_device_tests::qwen4_the_tiles_fused_glu_answers_the_three_launches_bits`).
fn fused_tile_glu(layer: &RoutedLayer, [gate, up, _]: [&Plane; 3]) -> bool {
    gate.kind == Kind::Q4
        && up.kind == Kind::Q4
        && gate.rows == up.rows
        && gate.columns == up.columns
        && layer.gate_plane_bytes == layer.up_plane_bytes
}

/// **The one-row down product's combine counters**: a word a row group of each row past the experts' counts in the
/// counts buffer ([`routed_working_bytes`]), zero between steps (the wave that combines a group sets its word back).
const fn combine_counters(buffers: &RoutedBufferAddresses, layer: &RoutedLayer) -> u64 {
    buffers.counts + (layer.experts * 4) as u64
}

/// **The routed block over `count` rows**, in sub-passes of the buffers' rows: route, sort, gather,
/// gate and up, `SiluHalf`, down, combine into the residual in place. `planes` are the gate, up and
/// down expert tensors (each describing one expert's plane).
pub(super) fn routed_block(
    shape: &ModelShape,
    layer: &RoutedLayer,
    planes: [&Plane; 3],
    buffers: RoutedBufferAddresses,
    at: RoutedAddresses,
    count: usize,
) -> Vec<Dispatch> {
    routed_block_roads(shape, layer, planes, buffers, at, count, true)
}

/// [`routed_block`] with the gathered tile's gate and up fused with their activation where `fuse_tile` and the planes
/// admit it ([`fused_tile_glu`]), else as two products and `SiluHalf`: the second road is kept for the permanent test
/// that holds the first to its bits (`qwen4_experts_device_tests`), never chosen by a caller.
pub(super) fn routed_block_roads(
    shape: &ModelShape,
    layer: &RoutedLayer,
    planes: [&Plane; 3],
    buffers: RoutedBufferAddresses,
    at: RoutedAddresses,
    count: usize,
    fuse_tile: bool,
) -> Vec<Dispatch> {
    let moe = MoeShape {
        expert_count: layer.experts,
        top_k: layer.top_k,
        expert_width: layer.width,
        shared_experts: 0,
        shared_width: 0,
        moe_layers: shape.layers,
        shared_gate: false,
    };
    let hidden = shape.hidden;
    let [gate, up, down] = planes;
    let mut plan = Vec::new();
    let mut first = 0;
    while first < count {
        let rows = buffers.rows.min(count - first);
        let tiles = routed_tiles(&moe, rows);
        let filled = routed_filled_tiles(&moe, rows);
        // **The gather and the activation walk the rows of the tiles a sub-pass can fill**: the
        // sort writes every row of the table, but no product reads a tile past `filled` (their grid
        // ends there), so the rows past it are neither gathered nor activated (no bit moves).
        let sorted = filled * TILE_ROWS;
        let row_at = |base: u64| base + (first * hidden * 4) as u64;
        // **Two router shapes**: OLMoE's 64 experts, and a routed-stream model's 256 with the shared expert's gate
        // logit scored from the router row past the last (`MoeRouteE256Shared`, its sort `MoeGroupE256`)
        let mut route = vec![
            (0, buffers.routes),
            (8, row_at(at.normed)),
            (16, at.router),
            (24, hidden as u64),
            (28, u64::from(layer.normalise)),
            (32, u64::from(layer.scale.to_bits())),
            // no logits read back
            (40, 0),
        ];
        let (route_program, group_program, group_workgroups) = match at.shared_logit {
            Some(router) => {
                // **The router's logits are scored a pass of thirty-two experts a workgroup** (the decode's router
                // was one workgroup walking nine dependent passes over a 2 MB router, 38 us a layer); the route then
                // folds the same partials in the same order, bit for bit
                let partials = router.partials + (first * ROUTE_E256_PARTIAL_BYTES) as u64;
                let (program, workgroups) = route_partials_dispatch(rows);
                plan.push(Dispatch {
                    program,
                    barrier: true,
                    workgroups,
                    arguments: vec![
                        (0, partials),
                        (8, row_at(at.normed)),
                        (16, at.router),
                        (24, hidden as u64),
                        (28, rows as u64),
                    ],
                });
                route.push((48, router.logit + (first * 4) as u64));
                route.push((56, partials));
                (
                    Program::MoeRouteE256Shared,
                    Program::MoeGroupE256,
                    moe_group_e256_workgroups(rows),
                )
            }
            None => (Program::MoeRoute, Program::MoeGroup, 1),
        };
        // **A pass of up to [`PAIR_ROWS`] rows of the stream's router runs its experts a pair a tile**
        // ([`one_row_experts`]): one row reads the flat half its stages wrote, several rows a flat half converted into
        // the gather's buffer (no pair reads another row's)
        let routes_itself =
            route_program == Program::MoeRouteE256Shared && first == 0 && layer.normalise;
        let pair_input = match rows {
            1 => at.flat_half,
            _ if at.pair_tiles => Some(buffers.gathered),
            _ => None,
        };
        let one_row = pair_input.filter(|_| routes_itself).and_then(|flat_half| {
            one_row_experts(
                layer,
                planes,
                &buffers,
                &at,
                flat_half,
                rows,
                (row_at(at.hidden), row_at(at.residual.unwrap_or(at.hidden))),
                hidden,
            )
        });
        // **A one-row pass's route writes its sort** (`kernel-forge`'s `moe::one_row_sort_chosen`): its slots are its
        // experts in ascending index, so the tiles, the places and the padding are the sort's words without it; a pass
        // of several rows a pair a tile has each row's workgroup lay out its own pairs (row-major), and no counts or
        // padding (nothing on that road reads them)
        let sorts_itself = routes_itself && (rows == 1 || one_row.is_some());
        if sorts_itself {
            let several = rows > 1;
            route.extend([
                (0x40, buffers.tiles),
                (0x48, buffers.slots),
                (0x50, buffers.places),
                (0x58, if several { 0 } else { buffers.counts }),
                (0x60, if several { 0 } else { tiles as u64 }),
            ]);
        }
        plan.push(Dispatch {
            program: route_program,
            barrier: true,
            workgroups: rows as u32,
            arguments: route,
        });
        if !sorts_itself {
            plan.push(Dispatch {
                program: group_program,
                barrier: true,
                workgroups: group_workgroups,
                arguments: vec![
                    (0, buffers.routes),
                    (8, buffers.tiles),
                    (16, buffers.slots),
                    (24, buffers.places),
                    (32, rows as u64),
                    (36, tiles as u64),
                    (40, buffers.counts),
                ],
            });
        }
        if one_row.is_some() && rows > 1 {
            // the rows' flat half, as one row's stages write it: `half_flat` over the rows as one row of them all
            let elements = rows * hidden;
            plan.push(Dispatch {
                program: Program::HalfFlat,
                barrier: true,
                workgroups: elements.div_ceil(2_048) as u32,
                arguments: half_arguments(buffers.gathered, row_at(at.normed), elements),
            });
        }
        let gathers = one_row.is_none();
        plan.extend(one_row.into_iter().flatten());
        if gathers {
            let mut gather = half_arguments(buffers.gathered, row_at(at.normed), hidden);
            gather.push((32, buffers.slots));
            gather.push((40, u64::from(layer.top_k.trailing_zeros())));
            plan.push(Dispatch {
                program: Program::MoeGatherHalf,
                barrier: true,
                workgroups: sliced_workgroups(hidden, sorted),
                arguments: gather,
            });
            if fuse_tile && fused_tile_glu(layer, [gate, up, down]) {
                // **The tile's gate and up in one workgroup, `SiluHalf` in its epilogue**: the down product's tile
                // written where the two products wrote their `f32` rows and `SiluHalf` read them back
                let mut fused = experts_dispatch(
                    gate,
                    layer.gate_plane_bytes,
                    at.planes[0],
                    buffers.activated,
                    buffers.gathered,
                    (filled, buffers.tiles),
                    true,
                    false,
                );
                fused.program = Program::Q4GemmF16ExpertsGlu;
                fused.arguments.extend([
                    (144, at.planes[1]),
                    (156, tile_group_bytes(layer.width) as u64),
                ]);
                plan.push(fused);
            } else {
                plan.push(experts_dispatch(
                    gate,
                    layer.gate_plane_bytes,
                    at.planes[0],
                    buffers.gate,
                    buffers.gathered,
                    (filled, buffers.tiles),
                    true,
                    false,
                ));
                // the up product reads the same gathered rows and writes its own buffer
                plan.push(experts_dispatch(
                    up,
                    layer.up_plane_bytes,
                    at.planes[1],
                    buffers.up,
                    buffers.gathered,
                    (filled, buffers.tiles),
                    false,
                    false,
                ));
                plan.push(Dispatch {
                    program: Program::SiluHalf,
                    barrier: true,
                    workgroups: sliced_workgroups(layer.width, sorted),
                    arguments: silu_half_arguments(
                        buffers.activated,
                        buffers.gate,
                        buffers.up,
                        layer.width,
                    ),
                });
            }
            plan.push(experts_dispatch(
                down,
                layer.down_plane_bytes,
                at.planes[2],
                buffers.experts,
                buffers.activated,
                (filled, buffers.tiles),
                true,
                false,
            ));
            plan.push(Dispatch {
                program: Program::MoeCombine,
                barrier: true,
                workgroups: (rows * hidden / 256) as u32,
                arguments: vec![
                    (0, row_at(at.hidden)),
                    (8, row_at(at.residual.unwrap_or(at.hidden))),
                    (16, buffers.experts),
                    (24, buffers.routes),
                    (32, buffers.places),
                    (40, hidden as u64),
                    (44, u64::from((hidden / 256).trailing_zeros())),
                ],
            });
        }
        first += rows;
    }
    plan
}

/// **Bytes of one row's record** the routed decode attention reads: its position and seat (`u32`
/// each) and its block-table row (`u64`).
pub(super) const RECORD_BYTES: usize = 16;

/// **The scratch a row of the routed decode attention folds its slices through**: the dense
/// engine's layout at sixteen query heads, whose counters must start at zero (the slice that
/// closes a head resets its own).
#[must_use]
pub(super) const fn routed_scratch_bytes() -> u64 {
    attention_split_scratch_bytes(16)
}

/// Where a routed decode attention reads and writes, a layer.
#[derive(Clone, Copy, Debug)]
pub(super) struct RoutedDecodeAddresses {
    pub(super) attended: u64,
    pub(super) query: u64,
    pub(super) keys: u64,
    pub(super) values: u64,
    pub(super) scratch: u64,
    pub(super) records: u64,
    /// **The key heads this card attends**: every one of the model's sixteen, or a tensor group's card's share of
    /// four or eight (OLMoE's split cache), compact in its query row and its cache row.
    pub(super) key_heads: usize,
}

/// **The decode or verify-row attention of a layer over `streams`** (one a row, in pass order):
/// [`decode_attention_plan`] at sixteen query heads with the routed readers in place of the share
/// programs it names — the plain step's fused reader a row, or a verify pass's rows reader over
/// each seat's run — and without the append-only dispatch a verify plan begins with (the engine
/// appended every row before). Each row's slices are its own reach's ([`attention_slices`]).
///
/// # Errors
///
/// What the plan refuses (a run past the reader's rows).
pub(super) fn routed_decode_attention(
    streams: &[BatchStream],
    verify: bool,
    at: RoutedDecodeAddresses,
) -> io::Result<Vec<Dispatch>> {
    let addresses = DecodeAttentionAddresses {
        attention: at.attended,
        query: at.query,
        keys: at.keys,
        values: at.values,
        key_stage: 0,
        value_stage: 0,
        scratch: at.scratch,
        positions: at.records,
        cosine: 0,
        sine: 0,
        // sixteen query heads: the scratch, the head groups and the query row the routed readers
        // share with the four-key-head share programs (the routed readers take a key head a query
        // head themselves)
        // (a card's share of `k` routed heads is the dense share of `k / 4` key heads of four query heads each: the
        // same query heads, scratch and head groups)
        heads: DenseHeads {
            first_key: 0,
            key_heads: at.key_heads / 4,
        },
        cache: crate::kernels::catalogue::CacheStreams::HALF,
        // one workgroup a slice: the routed readers' walk is held by no card test
        spread: AttentionSpread::Stated(ATTENTION_DECODE_SPLIT),
    };
    let mut plan = decode_attention_plan(
        streams,
        verify,
        AttentionRoad::Rows,
        // the routed readers' cut stays the whole model's: past four slices is not measured there
        |reach| attention_slices(reach, ATTENTION_DECODE_SPLIT),
        &addresses,
    )?;
    if verify && !plan.is_empty() {
        // the append-only pass of the dense verify plan: the engine appended every row already
        plan.remove(0);
    }
    if !matches!(at.key_heads, 4 | 8 | 16) {
        return Err(io::Error::other(format!(
            "the routed readers attend four, eight or sixteen key heads, and a card holds {}",
            at.key_heads
        )));
    }
    for dispatch in &mut plan {
        dispatch.program = match dispatch.program {
            Program::AttentionDecodeFusedH16 => Program::AttentionDecodeMha128,
            Program::AttentionDecodeRowsH16 => Program::AttentionDecodeRowsMha128,
            Program::AttentionDecodeFusedH8 => Program::AttentionDecodeMha128H8,
            Program::AttentionDecodeRowsH8 => Program::AttentionDecodeRowsMha128H8,
            Program::AttentionDecodeFusedH4 => Program::AttentionDecodeMha128H4,
            Program::AttentionDecodeRowsH4 => Program::AttentionDecodeRowsMha128H4,
            other => {
                return Err(io::Error::other(format!(
                    "the routed decode plan dispatched {other:?}"
                )));
            }
        };
    }
    // **a fused row's stage words name the routed row** (the card's key heads of 128), not the dense share's whose
    // programs the plan named: the routed readers append nothing and read neither stage, and the words say where a
    // row of them stands all the same
    let row_bytes = (at.key_heads * ROUTED_HEAD_DIM * 4) as u64;
    for dispatch in &mut plan {
        if !matches!(
            dispatch.program,
            Program::AttentionDecodeMha128
                | Program::AttentionDecodeMha128H8
                | Program::AttentionDecodeMha128H4
        ) {
            continue;
        }
        let first = dispatch
            .arguments
            .iter()
            .find(|(at_word, _)| *at_word == 8)
            .map_or(0, |(_, query)| (query - at.query) / row_bytes);
        for (word, value) in &mut dispatch.arguments {
            if matches!(*word, 80 | 88) {
                *value = first * row_bytes;
            }
        }
    }
    if let Some(first) = plan.first_mut() {
        first.barrier = true;
    }
    Ok(plan)
}

/// The routed engine's head width (OLMoE's heads of 128).
const ROUTED_HEAD_DIM: usize = 128;

#[cfg(test)]
mod tests {
    use super::*;

    fn olmoe() -> MoeShape {
        MoeShape {
            expert_count: 64,
            top_k: 8,
            expert_width: 1_024,
            shared_experts: 0,
            shared_width: 0,
            moe_layers: 16,
            shared_gate: false,
        }
    }

    /// **The block's buffers are the S6 chain's**: at 256 rows the tile table is 192 tiles rounded
    /// to 256, 4,096 sorted rows, so the gathered inputs are 16 MiB, the gate and up outputs 16 MiB
    /// each, the activations 8 MiB and the expert outputs 32 MiB; the small tables are a page.
    ///
    /// **Mutation caught:** a tile table cut at the pairs alone (no last tile an expert), one not
    /// rounded to a power of two, one that counts a last tile for an expert no pair can reach (one
    /// row: 128 in place of 16), or a buffer cut a pair rather than a sorted row.
    #[test]
    fn the_routed_buffers_are_cut_for_the_sorted_rows() {
        let moe = olmoe();
        assert_eq!(routed_tiles(&moe, 256), 256);
        assert_eq!(routed_tiles(&moe, 64), 128);
        // a few rows route to at most their own pairs' experts: 1 + 8 tiles for one row, 2 + 16
        // for two, 4 + 32 for four; from eight rows every expert may hold a last tile (the grid
        // covers the tiles a pass can fill, the table their power of two)
        assert_eq!(routed_filled_tiles(&moe, 1), 9);
        assert_eq!(routed_filled_tiles(&moe, 8), 68);
        assert_eq!(routed_filled_tiles(&moe, 32), 80);
        assert_eq!(routed_filled_tiles(&moe, 256), 192);
        assert_eq!(routed_tiles(&moe, 1), 16);
        assert_eq!(routed_tiles(&moe, 2), 32);
        assert_eq!(routed_tiles(&moe, 4), 64);
        assert_eq!(routed_tiles(&moe, 8), 128);
        let bytes = routed_working_bytes(&moe, 2_048, 256);
        assert_eq!(
            bytes,
            [
                16_384,
                4_096,
                16_384,
                8_192,
                4_096,
                16 << 20,
                8 << 20,
                32 << 20,
            ]
        );
        // a sub-pass is the chunk, or a step's seats, or a verify pass's rows
        assert_eq!(routed_rows(8_192, 1, false), 256);
        assert_eq!(routed_rows(2_048, 1, true), 2_048);
        assert_eq!(routed_rows(256, 1_024, false), 256);
    }

    /// **A block of 300 rows runs two sub-passes**, each its own route, sort and combine over its
    /// own rows; the grid of every dispatch is a function of the sub-pass's width only.
    #[test]
    fn a_wide_pass_runs_the_block_in_sub_passes_over_its_own_rows() {
        let shape = ModelShape {
            kv_layout: None,
            layers: 16,
            hidden: 2_048,
            feed_forward: 1_024,
            query_heads: 16,
            kv_heads: 16,
            head_dim: 128,
            rotary_dim: 128,
            kv_elements: 2_048,
            rope_base: 10_000.0,
            epsilon: 1e-5,
            context: 4_096,
            vocabulary: 50_304,
            recurrence: None,
            moe: Some(olmoe()),
            stream: None,
        };
        let layer = RoutedLayer {
            router: 0,
            router_bf16: false,
            experts: 64,
            top_k: 8,
            width: 1_024,
            normalise: false,
            scale: 1.0,
            gate_plane_bytes: 1_179_648,
            up_plane_bytes: 1_179_648,
            down_plane_bytes: 1_720_320,
        };
        let plane = |rows: usize, columns: usize, kind: Kind, block: usize| {
            let mut plane = Plane::row_major(0, rows, columns, kind, block);
            plane.group_shift = 5;
            plane
        };
        let (gate, up, down) = (
            plane(1_024, 2_048, Kind::Q4, 144),
            plane(1_024, 2_048, Kind::Q4, 144),
            plane(2_048, 1_024, Kind::Q6, 210),
        );
        admit_routed_layer(&shape, &layer, [&gate, &up, &down]).expect("OLMoE's layer");
        let runner_free = RoutedAddresses {
            shared_logit: None,
            normed: 0x1_0000_0000,
            hidden: 0x2_0000_0000,
            residual: None,
            flat_half: None,
            pair_tiles: false,
            router: 0x3_0000_0000,
            planes: [0x4_0000_0000, 0x5_0000_0000, 0x6_0000_0000],
        };
        let words = |dispatch: &Dispatch, at: usize| {
            dispatch
                .arguments
                .iter()
                .rev()
                .find(|(offset, _)| *offset == at)
                .map(|(_, value)| *value)
        };
        let plan = routed_block_rows(&shape, &layer, [&gate, &up, &down], 256, runner_free, 300);
        let routes: Vec<&Dispatch> = plan
            .iter()
            .filter(|dispatch| dispatch.program == Program::MoeRoute)
            .collect();
        assert_eq!(routes.len(), 2);
        assert_eq!(
            routes
                .iter()
                .map(|route| route.workgroups)
                .collect::<Vec<_>>(),
            [256, 44]
        );
        assert_eq!(words(routes[1], 8), Some(0x1_0000_0000 + 256 * 2_048 * 4));
        let combines: Vec<&Dispatch> = plan
            .iter()
            .filter(|dispatch| dispatch.program == Program::MoeCombine)
            .collect();
        assert_eq!(words(combines[1], 0), Some(0x2_0000_0000 + 256 * 2_048 * 4));
        assert_eq!(words(combines[1], 8), words(combines[1], 0));
        let downs: Vec<&Dispatch> = plan
            .iter()
            .filter(|dispatch| dispatch.program == Program::Q6GemmF16Experts)
            .collect();
        // 64 workgroups of 32 rows (the grid's low bits: shift 6, mask 63), over the tiles each
        // sub-pass can fill: 128 + 64 for 256 rows, 22 + 64 for 44
        assert_eq!(downs[0].workgroups, 64 * 192);
        assert_eq!(downs[1].workgroups, 64 * 86);
        assert_eq!(words(downs[0], 32), Some(6));
        assert_eq!(words(downs[0], 36), Some(63));
        assert_eq!(words(downs[0], 120), Some(5));
        assert_eq!(words(downs[0], 136), Some(1_720_320));
    }

    /// [`routed_block`]'s plan for buffers of `rows` rows at made-up addresses, without a card.
    fn routed_block_rows(
        shape: &ModelShape,
        layer: &RoutedLayer,
        planes: [&Plane; 3],
        rows: usize,
        at: RoutedAddresses,
        count: usize,
    ) -> Vec<Dispatch> {
        let buffers = RoutedBufferAddresses {
            rows,
            routes: 0x10_0000,
            tiles: 0x20_0000,
            slots: 0x30_0000,
            places: 0x40_0000,
            counts: 0x50_0000,
            gathered: 0x60_0000,
            gate: 0x70_0000,
            up: 0x80_0000,
            activated: 0x90_0000,
            experts: 0xa0_0000,
        };
        routed_block(shape, layer, planes, buffers, at, count)
    }
}
