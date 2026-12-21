// =============================================================================
// File: dense_layered.rs
// Description: What the dense engine's layered programs (Gemma 4's, `dense_gemma4.rs`, and Muse Glimmer's,
//              `dense_muse_glimmer.rs`) share, moved out of Gemma 4's program unchanged: the pool's lanes and their step
//              tables and origins (`LayeredLanes`, `LaneBuffers`, `LaneRows`, `lane_table_blocks`, `layer_lanes`), a pool of
//              lane slots and the 64-bit block placement, a packed prompt pass's run groups, the angle tables in mapped host
//              memory, the split attention's kernels of a head width (`layered_flash`), the prompt pass cut at a layer's end
//              (ABI 80: `PromptCut` and the engine's segment roads), the launch and view helpers, and the program interface
//              the engine's shared roads read (`LayeredProgram`).
// Example: let lanes = LayeredLanes::cut(card, (&rows, &lanes), tiles, (&floor, &limits), &mut tails)?;
// =============================================================================

//! **One definition, two programs** (the coordinator's condition of 2026-12-19 on Muse Glimmer's program): every piece
//! here was Gemma 4's and is read by both programs as it was; Gemma 4's bits do not move with it (its digests are held by
//! `tests/gemma4_step.rs`'s `the_decode_digests_match_the_architectures_golden`).

use std::sync::Arc;

use tenta_pool_runtime::{KvLanes, KvRows, ring_blocks};
use tenta_schedule::rotary::rotary_angles;
use tenta_schedule::shared_kv::RowsRead;

use super::{DenseEngine, R, dense_pool, dense_pools};
use crate::driver::{Arg, Card, DeviceBuffer, DeviceView, Function, LoadedModule, Stream};
use crate::emitter::kernels::gemma4_kernels::ActivationBlocks;
use crate::emitter::kernels::{paged_flash_decode, paged_flash_split};
use crate::engine::{
    CUDA_POOL_BLOCK_POSITIONS, EngineError, EngineLimits, FlashDecode, e, fail, flash_decode_plan,
    held, load_kernel, unserved_attention,
};
use crate::kernel::LaunchConfig;

/// Queues `function` at `config` on `stream`.
pub(super) fn launch(
    function: &Function,
    config: LaunchConfig,
    args: &[Arg<'_>],
    stream: &Stream,
) -> R<()> {
    function.launch(
        config.grid,
        config.block,
        config.dynamic_shared_bytes,
        args,
        Some(stream),
    )?;
    Ok(())
}

/// The launch of an element kernel over `n` values (256 a block).
pub(super) const fn elementwise_config(n: u32) -> LaunchConfig {
    LaunchConfig {
        grid: [n.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    }
}

/// The bytes `[at, at + len)` of `buffer`.
pub(super) fn view(buffer: &DeviceBuffer, at: usize, len: usize) -> R<DeviceView<'_>> {
    buffer.view(at, len).map_err(fail)
}

/// The bytes of `buffer` from byte `at` to its end.
pub(super) fn view_from(buffer: &DeviceBuffer, at: usize) -> R<DeviceView<'_>> {
    view(buffer, at, buffer.len().saturating_sub(at))
}

/// **The rows `[from, from + m)` of a pass**: a whole pass's, or a span of them whose exchange runs beside the next
/// span's product (`super::ExchangeOverlap`).
#[derive(Clone, Copy, Debug)]
pub(super) struct RowSpan {
    pub(super) from: u32,
    pub(super) m: u32,
    /// The rows of the whole pass, whose count picks a product's tiling (every tiling answers the same bits).
    pub(super) pass: u32,
}

impl RowSpan {
    /// Every row of a pass of `m`.
    pub(super) const fn whole(m: u32) -> Self {
        Self {
            from: 0,
            m,
            pass: m,
        }
    }

    /// **The spans a pass of `m` rows is cut into**: [`crate::tp::OVERLAP_SPANS`] runs of whole rows, every one but the
    /// last of `m / spans` rows rounded up.
    pub(super) fn cut(m: u32) -> Vec<Self> {
        let each = m.div_ceil(crate::tp::OVERLAP_SPANS as u32);
        (0..m)
            .step_by(each as usize)
            .map(|from| Self {
                from,
                m: each.min(m - from),
                pass: m,
            })
            .collect()
    }
}

/// The rows `[from, from + count)` of `buffer`, `row_bytes` bytes a row.
pub(super) fn rows_view(
    buffer: &DeviceBuffer,
    row_bytes: u32,
    from: u32,
    count: u32,
) -> R<DeviceView<'_>> {
    view(
        buffer,
        from as usize * row_bytes as usize,
        count as usize * row_bytes as usize,
    )
}

/// **Each of `layers` model layers' lane and slot under `lanes`**: the lane and the slot [`KvLanes::of_row`] names for
/// the row of the layer's place in `rows` (its producer's), the slot one of the `lanes.width()` pool pairs the engine
/// holds. One lane is every layer at `(0, row)`.
///
/// # Errors
/// A layer with no place in `rows`, or a row no lane holds, refused by name.
pub(super) fn layer_lanes(rows: &KvRows, lanes: &KvLanes, layers: usize) -> R<Vec<(usize, usize)>> {
    (0..layers)
        .map(|layer| {
            let place = rows.place(layer).ok_or_else(|| {
                EngineError(format!("layer {layer} has no place in the pool's rows"))
            })?;
            lanes.of_row(place.row).ok_or_else(|| {
                EngineError(format!(
                    "layer {layer}: row {} of the pool lies in no lane",
                    place.row
                ))
            })
        })
        .collect()
}

/// **How the layered programs place a pool block** (ADR-0069 amendment of 2026-12-05; Gemma 4's and Muse Glimmer's): their
/// attention (the windowed decode and prompt tile builds) and their owning head preparation take a table entry's bytes as one 64-bit product, so a pool reaches the
/// table's every block whatever its rows' pitch; `the_gemma4_programs_place_a_block_in_64_bits` reads their PTX for it.
pub(crate) const LAYERED_BLOCK_OFFSET: tenta_pool_runtime::BlockOffset =
    tenta_pool_runtime::BlockOffset::Bits64;

/// **A group of a packed prompt pass's runs of one length** (`DenseEngine::step_prompt_runs`): `seats` consecutive runs of
/// `len` rows from the pass's row `row`, the first of them the pass's `seat`-th run. A group takes the attention as a pass
/// of its runs alone would (its own rows, length and first positions), the cut gathers each group's last rows in run
/// order, and every other launch of the pass is a row's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RunGroup {
    pub(super) row: u32,
    pub(super) len: u32,
    pub(super) seats: u32,
    pub(super) seat: u32,
}

impl RunGroup {
    /// The groups of `runs` (each run's rows, in row order): consecutive runs of one length share a group.
    ///
    /// # Errors
    /// A run past `u32`.
    pub(super) fn of_runs(runs: &[usize]) -> R<Vec<Self>> {
        let mut groups: Vec<Self> = Vec::new();
        let (mut row, mut seat) = (0_u32, 0_u32);
        for &run in runs {
            let len = u32::try_from(run).map_err(fail)?;
            match groups.last_mut() {
                Some(group) if group.len == len => group.seats += 1,
                _ => groups.push(Self {
                    row,
                    len,
                    seats: 1,
                    seat,
                }),
            }
            row += len;
            seat += 1;
        }
        Ok(groups)
    }

    /// **The logit row of the pass's row `row`**: its run's place where it is that run's last row, else `None`.
    pub(super) fn logit_row(groups: &[Self], row: usize) -> Option<usize> {
        groups.iter().find_map(|group| {
            let (len, rel) = (group.len as usize, row.checked_sub(group.row as usize)?);
            (rel < group.seats as usize * len && rel % len == len - 1)
                .then_some(group.seat as usize + rel / len)
        })
    }
}

/// **Each lane's table rows and origins for a pass's rows** (one a row: the entry its table row begins at,
/// `WindowedPlace::origins`): lane 0's in `table` and `origins`, a further lane's its [`LaneBuffers`]; before the
/// cut, or past it (`kept`) the rows the cut gathered.
#[derive(Clone, Copy)]
pub(super) struct LaneRows<'a> {
    pub(super) table: &'a DeviceBuffer,
    pub(super) origins: &'a DeviceBuffer,
    pub(super) further: &'a [LaneBuffers],
    pub(super) kept: bool,
}

impl<'a> LaneRows<'a> {
    /// The buffers of lane `lane` past the first.
    fn further(&self, lane: usize) -> R<&'a LaneBuffers> {
        self.further
            .get(lane - 1)
            .ok_or_else(|| EngineError(format!("lane {lane} is past the pool's lanes")))
    }

    /// **Lane `lane`'s table rows.**
    pub(super) fn table(&self, lane: usize) -> R<&'a DeviceBuffer> {
        if lane == 0 {
            return Ok(self.table);
        }
        let buffers = self.further(lane)?;
        Ok(if self.kept {
            &buffers.table_cut
        } else {
            &buffers.table
        })
    }

    /// **Lane `lane`'s origins**, one a row.
    pub(super) fn origins(&self, lane: usize) -> R<&'a DeviceBuffer> {
        if lane == 0 {
            return Ok(self.origins);
        }
        let buffers = self.further(lane)?;
        Ok(if self.kept {
            &buffers.origins_cut
        } else {
            &buffers.origins
        })
    }
}

/// **A lane's own table and origins past the first** ([`KvRows::lanes`]): lane 0 reads the engine's table
/// ([`DenseBuffers::table`]) and its program's cut table and origins (Gemma 4's `table_cut`, `origins` and `origins_cut`);
/// each further lane these, `max_rows` rows each, in [`lane_buffer_sizes`]' order.
pub(super) struct LaneBuffers {
    pub(super) table: DeviceBuffer,
    pub(super) table_cut: DeviceBuffer,
    pub(super) origins: DeviceBuffer,
    pub(super) origins_cut: DeviceBuffer,
}

impl LaneBuffers {
    /// The buffers of `sizes` ([`lane_buffer_sizes`]), in its order, each with its tail past `floor` where it grows, zeroed: a lane's origins are zero until the host
    /// writes them.
    pub(super) fn new(
        card: &Arc<Card>,
        floor: &[u64; LANE_BUFFERS],
        sizes: &[u64; LANE_BUFFERS],
        tails: &mut held::StepTails,
    ) -> R<Self> {
        let mut each = floor
            .iter()
            .zip(sizes)
            .map(|(low, bytes)| tails.zeros(card, *low, *bytes));
        let mut next = || -> R<DeviceBuffer> { each.next().ok_or("a lane buffer past the sizes")? };
        let [table, table_cut, origins, origins_cut] = [next(), next(), next(), next()];
        Ok(Self {
            table: table?,
            table_cut: table_cut?,
            origins: origins?,
            origins_cut: origins_cut?,
        })
    }
}

/// The step buffers of a [`LaneBuffers`], one a field in its order.
pub(super) const LANE_BUFFERS: usize = 4;

/// **The bytes of a [`LaneBuffers`]' buffers for `limits`' rows**, in its fields' order: a table row of
/// `table_blocks` entries a row (the lane's stride, [`lane_table_blocks`]), before and past the cut, and an origin a row,
/// before and past the cut; the one definition the build allocates a lane past the first by and the working set prices
/// it by.
pub(super) const fn lane_buffer_sizes(
    limits: &EngineLimits,
    table_blocks: usize,
) -> [u64; LANE_BUFFERS] {
    let rows = limits.max_rows as u64;
    let table = 4 * rows * table_blocks as u64;
    [table, table, 4 * rows, 4 * rows]
}

/// **The entries a row of lane `lane`'s step table takes on the card under `limits`** (its stride): a full lane's
/// `max_blocks`, a windowed lane's ring bound for a word of `max_rows` rows ([`ring_blocks`]), at most `max_blocks`. A
/// ring's row holds at most its bound for the seat pool's word `W`, which is never wider than the engine's widest pass
/// (`tenta_pool_runtime::ring_word_rows`), so no row it promises is wider. The one definition the build, the working set,
/// the cut's gathers, the layers' launches and the rows' upload read; `None` past the lanes. A lane read in `tiles` tiles of the group's table block (Gemma 4's `Gemma4Layer::tiles`) takes `tiles` entries a
/// table entry, its ring bounded in table blocks of `16 · tiles` positions.
pub(super) fn lane_table_blocks(
    lanes: &KvLanes,
    lane: usize,
    limits: &EngineLimits,
    tiles: u32,
) -> Option<usize> {
    let window = lanes.lanes().get(lane)?.window;
    let tiles = tiles.max(1) as usize;
    Some(
        tiles
            * window.map_or(limits.max_blocks, |window| {
                ring_blocks(
                    window,
                    limits.max_rows,
                    tiles * CUDA_POOL_BLOCK_POSITIONS as usize,
                )
                .min(limits.max_blocks)
            }),
    )
}

/// **The bytes of one angle table** ([`angle_table`]): a row of `head` values (a cosine and a sine of each of its pairs)
/// for each of `positions` positions.
pub(super) const fn angle_table_bytes(head: u32, positions: usize) -> u64 {
    positions as u64 * head as u64 * 4
}

/// **Copies the first `bytes` of `from` into `to`** on `stream` (a cut prompt pass's kept rows, ABI 80).
pub(super) fn copy_rows(
    from: &DeviceBuffer,
    to: &DeviceBuffer,
    bytes: usize,
    stream: &Stream,
) -> R<()> {
    from.view(0, bytes)
        .map_err(fail)?
        .copy_to_async(&to.view(0, bytes).map_err(fail)?, stream)
        .map_err(fail)
}

/// The little-endian bytes of `values`.
pub(super) fn words(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// **An angle table in host memory the card reads in place**: page-locked and mapped into the card's address space at the
/// load (written once, never while serving), so the window's angle rows hold no card memory; a pass gathers its rows'
/// angles over the link at `address`, the same words the card's copy held.
pub(super) struct AngleTable {
    /// The pages, registered for the engine's life.
    _pages: crate::driver::PinnedBuffer,
    /// Their address in the card's address space.
    pub(super) address: u64,
}

impl AngleTable {
    /// The table of `words` in mapped host memory.
    pub(super) fn mapped(card: &Arc<Card>, words: &[u8]) -> R<Self> {
        let (mut pages, address) = card.alloc_pinned_mapped(words.len()).map_err(fail)?;
        pages.copy_in(0, words).map_err(fail)?;
        Ok(Self {
            _pages: pages,
            address,
        })
    }
}

/// The angle rows of `positions` positions for `frequencies`: a row of a cosine and a sine of each, a position a row.
pub(super) fn angle_table(frequencies: &[f64], positions: usize) -> Vec<f32> {
    let width = 2 * frequencies.len();
    let mut table = vec![0.0_f32; positions * width];
    for (position, row) in table.chunks_exact_mut(width.max(1)).enumerate() {
        rotary_angles(frequencies, position, row);
    }
    table
}

/// **The dense engine's view of a layered program** (Gemma 4's, Muse Glimmer's): what the engine's shared roads (the step
/// rows' upload, the staged pass, the decode grid, the prompt cut) read of a program whose pool is laid out by lanes
/// ([`KvRows::lanes`]). A program answers its own figures; the lanes' arithmetic is [`LayeredLanes`]'.
pub(super) trait LayeredProgram {
    /// The pool's figures the engine's shared roads read (a lane's slot a "layer", one key/value head of the row's
    /// elements).
    fn dense_shape(&self) -> &super::DenseShape;
    /// The pool's lanes, their step tables and origins.
    fn layered_lanes(&self) -> &LayeredLanes;
    /// Lane 0's origins of a pass's rows (the program's own step buffer).
    fn step_origins(&self) -> &DeviceBuffer;
    /// The model's layers.
    fn layer_count(&self) -> usize;
    /// The layer the prefill skip starts at, the layer count where none does.
    fn skip_from(&self) -> usize;
    /// The query heads every layer attends.
    fn query_heads(&self) -> u32;
    /// A pool element's bytes: 1 for a pool of E4M3 codes, else 2.
    fn element_bytes(&self) -> usize;
    /// **The full layers' lane and pool pair, their key heads and head width** (the layers that see every position,
    /// whose blocks a store read in place holds past the card); `None` for none.
    fn full_lane(&self) -> Option<(usize, usize, u32, u32)>;
    /// The full layers' attention, the engine's one-row attention for what it reads of a plan's accumulation.
    fn full_attention(&self) -> &FlashDecode;
    /// **The decode grid of a step whose longest row holds `longest` positions**: the widest any layer's plan needs.
    fn decode_grid(&self, longest: u32) -> u32;
    /// The greedy pick over the logits.
    fn greedy_pick(&self) -> &Function;
    /// The copy of a chained step's tokens from the previous ticket's picks.
    fn chain_ids(&self) -> &Function;
    /// The positions a block of the engine's table holds: sixteen, `16 · s` on a rank cut in `s` sequence slices.
    fn table_block_positions(&self) -> usize;
    /// The slices of the widest kind's cut (one on one card and for a group cut by key heads).
    fn widest_slices(&self) -> usize;
    /// Whether the program runs a prompt pass over runs of different lengths (`DenseEngine::step_prompt_runs`).
    fn packs_prompt_runs(&self) -> bool;

    /// **The entries a row of lane `lane`'s step table takes under `limits`** ([`lane_table_blocks`]), as the kernels'
    /// row stride.
    ///
    /// # Errors
    /// A lane past the pool's lanes, or a stride past 32 bits.
    fn table_blocks(&self, lane: usize, limits: &EngineLimits) -> R<u32> {
        self.layered_lanes().table_blocks(lane, limits)
    }

    /// **The tiles of the table block lane `lane` is read in**: one past the lanes.
    fn lane_tile(&self, lane: usize) -> u32 {
        self.layered_lanes().lane_tile(lane)
    }

    /// **The tables and origins a step's rows are written into**, lane 0's table `table` (the engine's own,
    /// [`super::DenseBuffers::table`]).
    fn step_lanes<'a>(&'a self, table: &'a DeviceBuffer) -> LaneRows<'a> {
        self.layered_lanes().step_lanes(table, self.step_origins())
    }
}

/// **A layered pool's lanes** ([`KvRows::lanes`]): what the seat pool cuts a seat's regions by, the tiles of the group's
/// table block each lane is read in (one a lane; its step table rows hold that many entries a table entry,
/// [`lane_table_blocks`]), and each lane's own step table and origins past the first ([`LaneBuffers`]).
pub(super) struct LayeredLanes {
    kv_lanes: KvLanes,
    tiles: Vec<u32>,
    further: Vec<LaneBuffers>,
}

impl LayeredLanes {
    /// **The lanes of `rows`' pool** laid out by `lanes`, read in `tiles` tiles each, with each further lane's step
    /// buffers at `limits`' rows, each with its tail past `floor`'s rows ([`held::StepTails`]).
    ///
    /// # Errors
    /// A tile count a lane, a lane past the pool's lanes, or a driver refusal.
    pub(super) fn cut(
        card: &Arc<Card>,
        lanes: &KvLanes,
        tiles: Vec<u32>,
        (floor, limits): (&EngineLimits, &EngineLimits),
        step_tails: &mut held::StepTails,
    ) -> R<Self> {
        if tiles.len() != lanes.lanes().len() {
            return Err(EngineError(format!(
                "{} tile counts for {} lanes",
                tiles.len(),
                lanes.lanes().len()
            )));
        }
        let stride = |lane: usize| {
            lane_table_blocks(lanes, lane, limits, tiles[lane])
                .ok_or_else(|| EngineError(format!("lane {lane} is past the pool's lanes")))
        };
        let further = (1..lanes.lanes().len())
            .map(|lane| {
                LaneBuffers::new(
                    card,
                    &lane_buffer_sizes(floor, stride(lane)?),
                    &lane_buffer_sizes(limits, stride(lane)?),
                    step_tails,
                )
            })
            .collect::<R<Vec<_>>>()?;
        Ok(Self {
            kv_lanes: lanes.clone(),
            tiles,
            further,
        })
    }

    /// **The lanes the pool is laid out by** ([`KvRows::lanes`]): a seat holds a table region a lane.
    pub(super) fn lanes(&self) -> usize {
        self.kv_lanes.lanes().len()
    }

    /// **The lanes themselves** ([`KvRows::lanes`]), each lane's window and rows.
    pub(super) const fn kv_lanes(&self) -> &KvLanes {
        &self.kv_lanes
    }

    /// **The entries a row of lane `lane`'s step table takes under `limits`** ([`lane_table_blocks`]).
    ///
    /// # Errors
    /// A lane past the pool's lanes, or a stride past 32 bits.
    pub(super) fn table_blocks(&self, lane: usize, limits: &EngineLimits) -> R<u32> {
        let blocks = lane_table_blocks(&self.kv_lanes, lane, limits, self.lane_tile(lane))
            .ok_or_else(|| EngineError(format!("lane {lane} is past the pool's lanes")))?;
        u32::try_from(blocks).map_err(fail)
    }

    /// **The tiles of the table block lane `lane` is read in**: one past the lanes.
    pub(super) fn lane_tile(&self, lane: usize) -> u32 {
        self.tiles.get(lane).copied().unwrap_or(1)
    }

    /// **The tables and origins a step's rows are written into**: lane 0's `table` and `origins`, every further lane's
    /// own.
    pub(super) fn step_lanes<'a>(
        &'a self,
        table: &'a DeviceBuffer,
        origins: &'a DeviceBuffer,
    ) -> LaneRows<'a> {
        LaneRows {
            table,
            origins,
            further: &self.further,
            kept: false,
        }
    }

    /// **The tables and origins of the rows a cut gathered**: lane 0's `table_cut` and `origins_cut`, every further lane's
    /// own kept rows.
    pub(super) fn kept_lanes<'a>(
        &'a self,
        table_cut: &'a DeviceBuffer,
        origins_cut: &'a DeviceBuffer,
    ) -> LaneRows<'a> {
        LaneRows {
            table: table_cut,
            origins: origins_cut,
            further: &self.further,
            kept: true,
        }
    }
}

/// **The pools of a layered program** ([`KvRows::lanes`]' slots, a pair a slot) of `pitch` elements of `element_bytes` a
/// position: `limits.pool_blocks` blocks each, allocated whole or under the one byte budget (`one_budget`), or a tensor
/// group rank's ranges of one allocation (`rank`, priced as the dense group's ranks are). Answers the pools and the rank's
/// arena; `maps` takes each pool's physical mappings.
///
/// # Errors
/// A driver refusal.
pub(super) fn layered_pools(
    card: &Arc<Card>,
    slots: usize,
    (pitch, element_bytes): (usize, usize),
    limits: &EngineLimits,
    (one_budget, rank): (bool, bool),
    maps: &mut Vec<crate::driver::GrowableBuffer>,
) -> R<(Vec<[DeviceBuffer; 2]>, Option<DeviceBuffer>)> {
    let block_bytes = pitch * CUDA_POOL_BLOCK_POSITIONS as usize * element_bytes;
    let pool_bytes = limits.pool_blocks * block_bytes;
    if rank {
        return dense_pools(card, slots, (pool_bytes, block_bytes), false, maps);
    }
    let mut pools = Vec::with_capacity(slots);
    for _ in 0..slots {
        pools.push([
            dense_pool(card, pool_bytes, block_bytes, one_budget, maps)?,
            dense_pool(card, pool_bytes, block_bytes, one_budget, maps)?,
        ]);
    }
    Ok((pools, None))
}

/// **The decode grid of a step whose longest row holds `longest` positions over `attentions`** (each a layer kind's
/// attention and its key/value heads): the widest any kind's plan needs at its own key/value heads.
pub(super) fn decode_grid_of(attentions: [(&FlashDecode, u32); 2], longest: u32) -> u32 {
    attentions
        .into_iter()
        .map(|(fd, kv_heads)| crate::engine::flash_decode_grid(&fd.plan, kv_heads, longest))
        .max()
        .unwrap_or(0)
}

/// **A layered program's attention of heads of `width`** (`q_heads` over `kv_heads`) at `limits` on `card`: the split
/// decode, its combine and the prompt tile, windowed (a layer's place in the pool's rows, a sliding layer's window) or
/// not, over a pool of halves or of E4M3 `codes`, the slice forms on a rank cut in sequence slices (`sliced`); the
/// combine that writes the output product's activation blocks where `attention_blocks` are a product's (a windowed,
/// unsliced place), and the stacked decode of a verify run under `f32` accumulators. Gemma 4's builds, moved unchanged.
///
/// # Errors
/// An attention the one order does not serve, a pool of codes read unwindowed, or a builder or driver refusal.
pub(super) fn layered_flash(
    card: &Arc<Card>,
    (width, q_heads, kv_heads): (u32, u32, u32),
    (windowed, sliced, codes): (bool, bool, bool),
    attention_blocks: ActivationBlocks,
    limits: &EngineLimits,
    keep: &mut Vec<Arc<LoadedModule>>,
) -> R<FlashDecode> {
    let t = crate::engine::target_of(card)?;
    let plan = flash_decode_plan(t, width, q_heads, kv_heads, limits)
        .ok_or_else(|| unserved_attention(width, q_heads, kv_heads))?;
    if codes && !windowed {
        return Err(EngineError(format!(
            "a layered program's E4M3 pool is read by the windowed builds, not heads of {width}"
        )));
    }
    let (decode, combine, tiles) = if windowed && sliced && codes {
        // a sliced rank's forms over its pool of codes
        (
            paged_flash_decode::paged_flash_decode_split_windowed_sliced_fp8(
                t,
                width,
                plan.accumulate,
            ),
            paged_flash_split::paged_flash_combine_records_f32(t, width, plan.accumulate),
            paged_flash_split::paged_flash_prompt_split_windowed_sliced_fp8(
                t,
                width,
                plan.accumulate,
            ),
        )
    } else if windowed && sliced {
        // a sliced rank's forms: every length counted in its own rows, each (row, head)'s splits left as a
        // record of its slice
        (
            paged_flash_decode::paged_flash_decode_split_windowed_sliced_f16(
                t,
                width,
                plan.accumulate,
            ),
            paged_flash_split::paged_flash_combine_records_f32(t, width, plan.accumulate),
            paged_flash_split::paged_flash_prompt_split_windowed_sliced_f16(
                t,
                width,
                plan.accumulate,
            ),
        )
    } else if codes {
        (
            paged_flash_decode::paged_flash_decode_split_windowed_fp8(t, width, plan.accumulate),
            paged_flash_split::paged_flash_combine_windowed_f32(t, width, plan.accumulate),
            paged_flash_split::paged_flash_prompt_split_windowed_fp8(t, width, plan.accumulate),
        )
    } else if windowed {
        (
            paged_flash_decode::paged_flash_decode_split_windowed_f16(t, width, plan.accumulate),
            paged_flash_split::paged_flash_combine_windowed_f32(t, width, plan.accumulate),
            paged_flash_split::paged_flash_prompt_split_windowed_f16(t, width, plan.accumulate),
        )
    } else {
        (
            paged_flash_decode::paged_flash_decode_split_f16(t, width, plan.accumulate),
            paged_flash_split::paged_flash_combine_f32(t, width, plan.accumulate),
            paged_flash_split::paged_flash_prompt_split_f16(t, width, plan.accumulate),
        )
    };
    Ok(FlashDecode {
        decode: load_kernel(card, e(decode)?, keep)?,
        combine: load_kernel(card, e(combine)?, keep)?,
        combine_gated: None,
        // the output product's activations written by the combine (`QuantisedRows::Blocks`), a windowed place's
        combine_quantized: if windowed && !sliced && attention_blocks != ActivationBlocks::F32 {
            Some(load_kernel(
                card,
                e(paged_flash_split::paged_flash_combine_blocks_windowed_f32(
                    t,
                    width,
                    plan.accumulate,
                    attention_blocks,
                ))?,
                keep,
            )?)
        } else {
            None
        },
        prompt_tiles: Some(load_kernel(card, e(tiles)?, keep)?),
        prompt_tiles_powers_in_halves: None,
        // a verify run's rows a stack a block where the accumulation is `f32` (the stacked kernel's only build)
        stacked: if windowed
            && !sliced
            && plan.accumulate == crate::emitter::kernels::paged_flash::AttentionAccumulate::F32
        {
            Some(load_kernel(
                card,
                e(if codes {
                    paged_flash_decode::paged_flash_decode_split_stacked_fp8(
                        t,
                        width,
                        plan.accumulate,
                    )
                } else {
                    paged_flash_decode::paged_flash_decode_split_stacked_f16(
                        t,
                        width,
                        plan.accumulate,
                    )
                })?,
                keep,
            )?)
        } else {
            None
        },
        multiprocessors: card.info().multiprocessors,
        plan,
    })
}

/// **The name a prompt pass cut at a layer's end answers** (ABI 80): the plugin's ordinary `BUSY` is recorded
/// `a step is in flight: a-prompt-pass-cut`, the shared sentence (`tenta_device::plugin::repr::PROMPT_PASS_CUT`), whose
/// name after the step refusal's prefix this is, so the two cannot drift.
pub(crate) const PROMPT_PASS_CUT: &str = tenta_device::plugin::repr::PROMPT_PASS_CUT
    .split_at("a step is in flight: ".len())
    .1;

/// **A lone prompt pass cut at a layer's end** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its
/// layers; AMD's `cut_segment` is the reference): the pass a cut left ([`KeptPass`]), the layers the pass being queued
/// runs, one layer's time on the last cut, and the pass scratch's epoch, which a zeroing or an unmapping of the scratch
/// moves (the kept rows lie in it: Gemma 4's `Gemma4Part::keep_rows`).
#[derive(Default)]
pub(crate) struct PromptCut {
    kept: Option<KeptPass>,
    /// The layers (`from`, `to`) of the prompt pass being queued, `None` for every layer.
    segment: Option<(usize, usize)>,
    layer_time: Option<std::time::Duration>,
    epoch: std::cell::Cell<u64>,
    /// **How often the last cut pass started its first segment again** ([`CutRestarts`]).
    restarts: CutRestarts,
}

/// **How often a cut pass may start its first segment again** before it runs whole ([`CutRestarts`]).
const CUT_RESTARTS: u32 = 2;

/// **The starts of one cut pass from its first layer** (ABI 80): the pass (its seat, first position and tokens) and how
/// often its first segment ran without the pass reaching its end. Past [`CUT_RESTARTS`] that pass runs whole, so a pass
/// given up between its segments over and over still ends; any other pass (another seat's, or a new request's chunk on the
/// same seat) is cut as before, and the tally goes once the pass reaches its end, cut or whole.
#[derive(Default)]
struct CutRestarts {
    pass: Option<(u32, u32, Vec<u32>)>,
    count: u32,
}

impl CutRestarts {
    /// Whether the tally is of the pass of `rows`.
    fn names(&self, rows: &[crate::engine::StepRow]) -> bool {
        self.pass.as_ref().is_some_and(|(slot, first, tokens)| {
            rows.first()
                .is_some_and(|row| row.slot == *slot && row.position == *first)
                && rows.len() == tokens.len()
                && rows
                    .iter()
                    .zip(tokens)
                    .all(|(row, token)| row.token == *token)
        })
    }

    /// Whether the pass of `rows` started its first segment again past [`CUT_RESTARTS`]: it runs whole.
    fn runs_whole(&self, rows: &[crate::engine::StepRow]) -> bool {
        self.count > CUT_RESTARTS && self.names(rows)
    }

    /// The pass of `rows` ran its first segment and stopped.
    fn started(&mut self, rows: &[crate::engine::StepRow]) {
        if self.names(rows) {
            self.count += 1;
        } else if let Some(row) = rows.first() {
            self.pass = Some((
                row.slot,
                row.position,
                rows.iter().map(|row| row.token).collect(),
            ));
            self.count = 1;
        }
    }

    /// The pass of `rows` reached its end: its tally goes.
    fn ended(&mut self, rows: &[crate::engine::StepRow]) {
        if self.names(rows) {
            *self = Self::default();
        }
    }
}

/// **Whether a pass of `rows` gives up the pass a cut kept on seat `kept`** (ABI 80, decision 2 of the amendment): every
/// pass that is not a segment of the kept pass and is a prompt pass, a pass of more than one row a seat, or names the kept
/// seat. A decode or verify row of the kept seat would write its keys and values at the positions the kept pass goes on
/// over; a pass of other seats' single rows writes neither the kept rows nor the kept seat's history.
fn pass_gives_up_cut(
    kept: Option<u32>,
    segment: Option<(usize, usize)>,
    rows: &[crate::engine::StepRow],
    per_seat: usize,
    prompt: bool,
) -> bool {
    kept.is_some_and(|slot| {
        segment.is_none() && (prompt || per_seat != 1 || rows.iter().any(|row| row.slot == slot))
    })
}

impl PromptCut {
    /// The next prompt starts at its first layer.
    pub(super) fn forget_kept(&mut self) {
        self.kept = None;
    }

    /// **The pass scratch was zeroed or unmapped**: a kept pass's rows are gone, so its next call runs from its first layer.
    pub(crate) fn scratch_moved(&self) {
        self.epoch.set(self.epoch.get().wrapping_add(1));
    }
}

/// **A prompt pass a cut left** (ABI 80): its seat's rows (the seat, the first position, the tokens), its reading, the
/// layer it goes on from and the scratch epoch its rows were kept under.
pub(crate) struct KeptPass {
    slot: u32,
    first: u32,
    tokens: Vec<u32>,
    read: RowsRead,
    next: usize,
    epoch: u64,
}

impl DenseEngine {
    /// **The layer a prompt pass of `rows` read as `read` goes on from** (ABI 80): the kept pass's next layer where `rows`
    /// are its rows (the same seat, positions and tokens, the same reading) and the scratch still holds what it kept;
    /// `None` otherwise.
    #[must_use]
    pub(crate) fn kept_layer(
        &self,
        rows: &[crate::engine::StepRow],
        read: RowsRead,
    ) -> Option<usize> {
        let kept = self.prompt_cut.kept.as_ref()?;
        // a pass within the scratch's floor keeps its rows where no zeroing or unmapping of the scratch reaches
        let continues =
            (kept.epoch == self.prompt_cut.epoch.get() || rows.len() <= self.tails.floor_rows())
                && kept.read == read
                && rows.len() == kept.tokens.len()
                && rows.iter().zip(&kept.tokens).zip(kept.first..).all(
                    |((row, token), position)| {
                        row.slot == kept.slot && row.token == *token && row.position == position
                    },
                );
        continues.then_some(kept.next)
    }

    /// **The layers the next segment of a prompt pass of `rows` runs** (ABI 80), `None` to run the pass whole: where the
    /// program cuts its prompt passes by layers ([`super::DenseProgram::cuts_by_layers`]) and the pass is one seat's prompt chunk of more than one row (no row read but its last), not
    /// chained, on an engine that streams no history (no host store, no tier, no staging windows), the layers from where
    /// a cut of the same pass left it (else the first) that fit `budget` by the last cut's time a layer (an eighth of the
    /// layers before one was seen), at least one; a segment that would reach the skip's layer runs to the pass's end, so
    /// no cut lies inside the rows the cut of decision 7 gathers. With no budget, a kept pass runs to its end.
    #[must_use]
    pub(crate) fn cut_segment(
        &self,
        rows: &[crate::engine::StepRow],
        per_seat: usize,
        read: RowsRead,
        budget: Option<std::time::Duration>,
    ) -> Option<(usize, usize)> {
        let program = self
            .program
            .layered()
            .filter(|_| self.program.cuts_by_layers())?;
        if rows.len() != per_seat
            || per_seat < 2
            || read == RowsRead::Every
            || self.chain.is_some()
            || self.kv.streams()
            || self.kv.staged_windows().is_some()
            || self.store_is_the_tier()
        {
            return None;
        }
        let layers = program.layer_count();
        let skip_from = program.skip_from();
        let from = self.kept_layer(rows, read).unwrap_or(0);
        let Some(budget) = budget else {
            return (from > 0).then_some((from, layers));
        };
        if from == 0 && self.prompt_cut.restarts.runs_whole(rows) {
            return None;
        }
        let fit = self.prompt_cut.layer_time.map_or(layers / 8, |layer| {
            usize::try_from(budget.as_nanos() / layer.as_nanos().max(1)).unwrap_or(layers)
        });
        let limit = if skip_from > from && skip_from < layers {
            skip_from
        } else {
            layers
        };
        let to = from.saturating_add(fit.max(1));
        let to = if to >= limit { layers } else { to };
        (from > 0 || to < layers).then_some((from, to))
    }

    /// **Whether this engine may cut a lone prompt pass at a layer's end** (ABI 80): a program that cuts its prompt passes by
    /// layers ([`super::DenseProgram::cuts_by_layers`]) over a pool that streams no history (no host store, no tier, no staging windows); [`Self::cut_segment`] decides each pass.
    #[must_use]
    pub fn cuts_prompt_passes(&self) -> bool {
        self.program.cuts_by_layers()
            && !self.kv.streams()
            && self.kv.staged_windows().is_none()
            && !self.store_is_the_tier()
    }

    /// **A prompt pass under a cut budget** (ABI 80): [`Self::step_prompt_layers`] over the segment
    /// [`Self::cut_segment`] chooses; `true` where the pass ran to its end.
    ///
    /// # Errors
    /// As [`Self::step_prompt_layers`].
    pub fn step_prompt_cut(
        &mut self,
        rows: &[crate::engine::StepRow],
        per_seat: usize,
        read: RowsRead,
        budget: Option<std::time::Duration>,
    ) -> R<bool> {
        let mut segment = self.cut_segment(rows, per_seat, read, budget);
        // (a cut that opens captures past the drafter's first prompt slot, or the pass runs whole)
        if segment.is_some_and(|(from, _)| from == 0)
            && !self.layered_drafter_holds_a_kept_slot()?
        {
            segment = None;
        }
        self.step_prompt_layers(rows, per_seat, read, segment)
    }

    /// **Layers `from..to` of a prompt pass of `rows`** (ABI 80; `None` every layer, as [`Self::step_reading`]): `true`
    /// where the pass ran to its end (its keys and values all written, its logits read), `false` where it stopped at
    /// layer `to`'s start with its rows kept for the next segment, which the same rows go on with. A segment from a layer
    /// past the first that is not the kept pass's continuation ([`Self::kept_layer`]) is refused before any
    /// effect. A cut moves no bit: the segments run the same layers over the same rows in the same order.
    ///
    /// # Errors
    /// A segment outside the program's layers or not one seat's chunk, a continuation of no kept pass, or as
    /// [`Self::step_reading`].
    pub fn step_prompt_layers(
        &mut self,
        rows: &[crate::engine::StepRow],
        per_seat: usize,
        read: RowsRead,
        segment: Option<(usize, usize)>,
    ) -> R<bool> {
        let Some((from, to)) = segment else {
            self.step_reading(rows, per_seat, read)?;
            self.prompt_cut.restarts.ended(rows);
            return Ok(true);
        };
        let Some(program) = self
            .program
            .layered()
            .filter(|_| self.program.cuts_by_layers())
        else {
            return Err("a prompt pass cut by its layers runs a program that cuts its passes by layers alone".into());
        };
        let layers = program.layer_count();
        if from >= to || to > layers || rows.len() != per_seat || read == RowsRead::Every {
            return Err(EngineError(format!(
                "a prompt segment of layers {from}..{to} of {layers} over {} rows of {per_seat} a seat",
                rows.len()
            )));
        }
        if from > 0 && self.kept_layer(rows, read) != Some(from) {
            return Err(EngineError(format!(
                "{PROMPT_PASS_CUT}: a segment from layer {from} that goes on with no pass a cut kept"
            )));
        }
        if self.prompt_cut.kept.is_some() {
            self.begin_rank_pass();
        }
        self.prompt_cut.forget_kept();
        self.prompt_cut.segment = Some((from, to));
        let started = std::time::Instant::now();
        let queued = self.queue_reading(rows, per_seat, true, read);
        self.prompt_cut.segment = None;
        if let Err(error) = queued.and_then(|()| self.settle()) {
            self.give_up_cut();
            return Err(error);
        }
        if to >= layers {
            self.prompt_cut.restarts.ended(rows);
            return Ok(true);
        }
        if from == 0 {
            self.prompt_cut.restarts.started(rows);
        }
        let spent = started.elapsed();
        self.prompt_cut.layer_time = Some(spent / u32::try_from(to - from).unwrap_or(u32::MAX));
        self.prompt_cut.kept = Some(KeptPass {
            slot: rows[0].slot,
            first: rows[0].position,
            tokens: rows.iter().map(|row| row.token).collect(),
            read,
            next: to,
            epoch: self.prompt_cut.epoch.get(),
        });
        Ok(false)
    }

    /// **The segment of the prompt pass being queued** (ABI 80), `None` for every layer.
    pub(super) const fn prompt_segment(&self) -> Option<(usize, usize)> {
        self.prompt_cut.segment
    }

    /// **Whether the prompt pass being queued stops before its last layer** (ABI 80): its rows are kept, and the drafter
    /// follows it only once its last segment ran.
    pub(super) fn segment_stops(&self) -> bool {
        match (self.prompt_cut.segment, self.program.layered()) {
            (Some((_, to)), Some(program)) => to < program.layer_count(),
            _ => false,
        }
    }

    /// **Whether a pass of `rows` gives up the kept pass** ([`pass_gives_up_cut`]) while `prompt` (a prompt pass) of
    /// `per_seat` rows a seat is queued.
    /// The groups of the packed prompt pass in flight, `None` for any other pass.
    pub(super) fn packed_groups(&self) -> Option<&[RunGroup]> {
        (!self.pass_groups.is_empty()).then_some(&self.pass_groups[..])
    }

    pub(super) fn pass_gives_up_cut(
        &self,
        rows: &[crate::engine::StepRow],
        per_seat: usize,
        prompt: bool,
    ) -> bool {
        pass_gives_up_cut(
            self.prompt_cut.kept.as_ref().map(|kept| kept.slot),
            self.prompt_cut.segment,
            rows,
            per_seat,
            prompt,
        )
    }

    /// **Whether a kept pass is `slot`'s** (ABI 80).
    pub(crate) fn cut_holds_seat(&self, slot: usize) -> bool {
        self.prompt_cut
            .kept
            .as_ref()
            .is_some_and(|kept| kept.slot as usize == slot)
    }

    /// **Gives up the kept pass, if any** (ABI 80): its next call runs from its first layer, and the drafter's slot it held
    /// is free again.
    pub(crate) fn give_up_cut(&mut self) {
        if self.prompt_cut.kept.is_some() {
            self.begin_rank_pass();
        }
        self.prompt_cut.forget_kept();
        if let Some(drafter) = self.layered_drafter_mut() {
            drafter.release_kept();
        }
    }

    /// **A word that moves seat `slot` gives up the pass a cut kept on it** (ABI 80); a pass kept on another seat stands.
    pub fn drop_prompt_cut(&mut self, slot: usize) {
        if self.cut_holds_seat(slot) {
            self.give_up_cut();
        }
    }

    /// Whether this engine holds a pass a cut kept (ABI 80), for the card tests.
    #[must_use]
    pub fn holds_prompt_cut(&self) -> bool {
        self.prompt_cut.kept.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(slot: u32, first: u32, tokens: &[u32]) -> Vec<crate::engine::StepRow> {
        tokens
            .iter()
            .zip(first..)
            .map(|(&token, position)| crate::engine::StepRow {
                slot,
                token,
                position,
            })
            .collect()
    }

    /// **A cut pass's refusal is the shared sentence the host matches whole** (ABI 80): the plugin answers
    /// `StepInFlight(PROMPT_PASS_CUT)`, and the host re-offers the chunk only on `tenta_device`'s sentence.
    ///
    /// **Mutation caught:** a name that is not the shared sentence's after the step refusal's prefix.
    #[test]
    fn a_cut_answers_the_shared_sentence() {
        assert_eq!(
            crate::plugin::error::NvidiaRefusal::StepInFlight(super::PROMPT_PASS_CUT).to_string(),
            tenta_device::plugin::repr::PROMPT_PASS_CUT
        );
    }

    /// **Every pass but a segment of the kept pass gives it up where it is a prompt's, of more than one row a seat, or names
    /// the kept seat** (ABI 80, decision 2); other seats' decode rows keep it, and with nothing kept nothing is given up.
    ///
    /// **Mutation caught:** a decode or verify row of the kept seat that keeps the cut (it would write the positions the
    /// kept pass goes on over), a segment of the kept pass that gives it up, or another seat's decode step that does.
    #[test]
    fn a_pass_naming_the_kept_seat_gives_the_cut_up() {
        let others = [rows(1, 40, &[7]), rows(2, 9, &[8])].concat();
        let kept_seat_decode = [rows(1, 40, &[7]), rows(0, 100, &[9])].concat();
        assert!(!pass_gives_up_cut(Some(0), None, &others, 1, false));
        assert!(pass_gives_up_cut(
            Some(0),
            None,
            &kept_seat_decode,
            1,
            false
        ));
        assert!(pass_gives_up_cut(
            Some(0),
            None,
            &rows(0, 100, &[9, 10, 11]),
            1,
            false
        ));
        assert!(pass_gives_up_cut(
            Some(0),
            None,
            &rows(1, 0, &[1, 2, 3]),
            3,
            true
        ));
        assert!(pass_gives_up_cut(
            Some(0),
            None,
            &rows(1, 40, &[7]),
            1,
            true
        ));
        assert!(!pass_gives_up_cut(
            Some(0),
            Some((4, 5)),
            &rows(0, 100, &[9, 10]),
            2,
            true
        ));
        assert!(!pass_gives_up_cut(None, None, &kept_seat_decode, 1, false));
    }

    /// **A pass's restarts are its own** (ABI 80): the pass given up past [`CUT_RESTARTS`] times runs whole, another seat's
    /// chunk and a new chunk at the same seat and position are cut as before, and a pass that reached its end leaves no
    /// tally behind.
    ///
    /// **Mutation caught:** a tally keyed by the seat and position alone (a new request's first chunk on the seat run
    /// whole), one shared by every seat, or one kept after its pass ended.
    #[test]
    fn a_cut_passs_restarts_are_its_own() {
        let pass = rows(0, 0, &[2, 5, 6]);
        let mut restarts = CutRestarts::default();
        for _ in 0..=CUT_RESTARTS {
            assert!(!restarts.runs_whole(&pass));
            restarts.started(&pass);
        }
        assert!(restarts.runs_whole(&pass));
        assert!(!restarts.runs_whole(&rows(1, 0, &[2, 5, 6])));
        assert!(!restarts.runs_whole(&rows(0, 0, &[2, 5, 7])));
        restarts.ended(&rows(1, 0, &[2, 5, 6]));
        assert!(
            restarts.runs_whole(&pass),
            "another pass's end keeps the tally"
        );
        restarts.ended(&pass);
        assert!(!restarts.runs_whole(&pass));
        restarts.started(&rows(1, 0, &[2, 5, 6]));
        restarts.started(&pass);
        assert!(
            !restarts.runs_whole(&pass),
            "another pass started its own tally"
        );
    }
}
