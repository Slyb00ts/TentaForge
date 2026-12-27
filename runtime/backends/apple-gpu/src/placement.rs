// =============================================================================
// File: placement.rs
// Description: What the Metal device is, for placement, before anything is placed on it
//              (ADR-0039, ABI 14 group 18): one tier of unified memory, from the device and the
//              kernel — and a refusal for the two figures only a model engine could give.
// Example: let report = placement::report(&figures)?;
// =============================================================================

//! **One tier, because there is one memory.** An Apple GPU reads the same memory the CPU does;
//! a report of two tiers would describe a bus that is not there. ADR-0039 lets a unified backend
//! say exactly this — one tier, host figures zero.
//!
//! **Every figure is the device's or the kernel's.**
//!
//! | figure | source |
//! | --- | --- |
//! | `device_total` | `recommendedMaxWorkingSetSize` of the `MTLDevice`: the working set Metal recommends for this device, and the total `alloc` enforces |
//! | `device_free` | the device's baseline less everything its ledger has backed or promised now (ADR-0069 step 2a): the baseline is what the device could give at the first asking in the process (the stricter of `device_total` less `currentAllocatedSize` and the operating system's reclaimable room), with the kernel's free target added and never past `device_total`; it moves by exactly what the backend holds |
//! | `allocation_granule`, `alignment` | the page the kernel maps memory in (`getpagesize`): `alloc` makes every buffer whole pages, and Metal charges a whole-page buffer exactly its length |
//! | `driver_headroom` | `vm.vm_page_free_target` pages: the free memory the kernel keeps for itself |
//! | `block_positions` | [`METAL_BLOCK_POSITIONS`]: the block the Metal engine pages its fp16 cache in |
//! | `prefill_chunk_positions` (ABI 19) | [`METAL_PROMPT_PASS`]: the longest prompt pass the engine runs in one command buffer |
//!
//! **What `device_free` does not see.** It is a baseline moved by the device's ledger alone, so that it counts
//! exactly what is placed on the device: memory another process takes or gives back after the baseline does not move
//! it (a figure that moved with every other process could not show what the backend holds, and a Metal buffer just
//! made has touched no page, so the kernel's counters do not show it yet). What another process takes is seen where
//! it matters: every admission reads the device's live room at its own decision and refuses by name past it.
//!
//! **What a pool block costs** is answered in fp16/fp16 and fp8-e4m3/fp8-e4m3 ([`kv_block_bytes`]):
//! for a dense shape every layer is cached, for a recurrent one its attention layers, for a Gemma 4 text shape its
//! `KvRows` rows in fp16/fp16 alone. Every other
//! pair is refused `PlacementUnanswered` (`INVALID`). **The working set of an engine** is every buffer the dense or
//! the hybrid engine allocates for one seat ([`engine_buffers`], [`working_set`]); more seats, or a
//! shape no Metal engine runs, are refused the same way.

use crate::refusal::{AppleRefusal, AppleResult};
pub use tenta_cache::one_budget::PoolMode;
use tenta_device::plugin::repr::{
    CacheEncodingRowRepr, KvBlockBytesRepr, ModelShapeRepr, PlacementCapabilitiesRepr,
    WorkingSetRepr, WorkspacePolicyRepr,
};

/// **Positions one block of the Metal engine's key-value cache holds**: the engine's paging unit
/// (`crate::engine`), answered as `block_positions`.
pub const METAL_BLOCK_POSITIONS: u64 = 16;

/// Checks the whole batch's block demand before any seat or output moves. Decode inside blocks
/// already held needs no trial table; growth uses the shared table's exact promise accounting.
#[cfg(any(all(target_os = "macos", feature = "apple-gpu"), test))]
pub(crate) fn admit_batch_capacity(
    map: &tenta_cache::capacity::BlockTable,
    reaches: &[(usize, usize)],
) -> AppleResult<()> {
    let refused = |error| AppleRefusal::NotComputed(format!("the seat pool refused: {error}"));
    let block = map.geometry().block_positions();
    let mut grows = false;
    for &(seat, positions) in reaches {
        grows |= positions.div_ceil(block) > map.held(seat).map_err(refused)?;
    }
    if grows {
        let mut trial = map.trial_copy(reaches.iter().map(|&(_, reach)| reach));
        for &(seat, positions) in reaches {
            trial.map_through(seat, positions).map_err(refused)?;
        }
    }
    Ok(())
}

/// **Whether a batch the pool cannot take now could ever fit** ([`batch_room`]).
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchRoom {
    /// The pool takes it now.
    Fits,
    /// The pool is short of free blocks: room that a release, a truncation or a dropped prefix gives back.
    Waits,
    /// Refused for another reason (positions past the seat's window, a seat outside the table): no freed block
    /// lands it.
    Never,
}

/// **[`admit_batch_capacity`]'s answer by kind**: an import's miss is a wait only where the pool itself is short
/// (`CapacityRefusal::PoolExhausted`); any other refusal of the table is a miss no room cures, and the host forgets
/// the entry instead of retrying it for ever.
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
pub(crate) fn batch_room(
    map: &tenta_cache::capacity::BlockTable,
    reaches: &[(usize, usize)],
) -> BatchRoom {
    use tenta_cache::capacity::CapacityRefusal;
    let mut trial = map.trial_copy(reaches.iter().map(|&(_, reach)| reach));
    for &(seat, positions) in reaches {
        match trial.map_through(seat, positions) {
            Ok(_) => {}
            Err(CapacityRefusal::PoolExhausted { .. }) => return BatchRoom::Waits,
            Err(_) => return BatchRoom::Never,
        }
    }
    BatchRoom::Fits
}

/// **The longest prompt pass the Metal engine runs in one command buffer** (ABI 19's
/// `prefill_chunk_positions`): a whole number of blocks. macOS stops a command buffer that holds the
/// GPU too long, so a longer prompt is cut into passes of this many positions; the cut is a token
/// count, not a time budget (TF-P02-077, recorded).
pub const METAL_PROMPT_PASS: u64 = 512;

const _: () = assert!(METAL_PROMPT_PASS.is_multiple_of(METAL_BLOCK_POSITIONS));

/// The grid a reused prefix may end on, declared in the effective plan's prompt-pass entry
/// (`parameters[1]`; ADR-0052 amendment). The prompt kernels give the same bits for any cut of a
/// prompt (`chunk_width_does_not_change_the_bits`: 64, 128, 256 and 512, exact and FP8 cache, dense
/// and hybrid), so a hit equals a miss at this grid; below it the residual prefill stops getting
/// cheaper.
pub const METAL_REUSE_GRID: u64 = 128;
const _: () = assert!(METAL_PROMPT_PASS.is_multiple_of(METAL_REUSE_GRID));
const _: () = assert!(METAL_REUSE_GRID.is_multiple_of(METAL_BLOCK_POSITIONS));

/// **The cache a pool is cut in**: the pairs of the ABI 19 row — half precision for both keys and
/// values, and E4M3 for both under a scale a position and key head (ADR-0050 roles 7 and 8).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CacheKind {
    #[default]
    Half,
    Fp8,
}

impl CacheKind {
    /// The ABI 14 tags of the key half and of the value half of the pair.
    pub(crate) const fn encodings(self) -> (u32, u32) {
        match self {
            Self::Half => (
                KvBlockBytesRepr::ENCODING_FP16,
                KvBlockBytesRepr::ENCODING_FP16,
            ),
            Self::Fp8 => (
                KvBlockBytesRepr::ENCODING_FP8_E4M3,
                KvBlockBytesRepr::ENCODING_FP8_E4M3,
            ),
        }
    }

    /// The kind a pair of ABI 14 tags names, or `None` for a pair no pool is cut in.
    pub(crate) const fn of_pair(key: u32, value: u32) -> Option<Self> {
        const FP16: u32 = KvBlockBytesRepr::ENCODING_FP16;
        const FP8: u32 = KvBlockBytesRepr::ENCODING_FP8_E4M3;
        match (key, value) {
            (FP16, FP16) => Some(Self::Half),
            (FP8, FP8) => Some(Self::Fp8),
            _ => None,
        }
    }

    /// Whether a shape's cache row can be held in this kind: FP8 keeps a scale for every key head,
    /// read as eight codes at a time.
    pub(crate) const fn holds(self, shape: &ModelShapeRepr) -> bool {
        match self {
            Self::Half => true,
            Self::Fp8 => {
                shape.head_dim > 0
                    && shape.head_dim.is_multiple_of(8)
                    && shape.kv_elements.is_multiple_of(shape.head_dim)
                    && shape.head_dim <= 256
            }
        }
    }

    /// The paged cache format for key heads of `head_width` elements. Only the seats module asks,
    /// and it exists on Apple Silicon alone; elsewhere this would be dead code.
    #[cfg(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn format(self, head_width: u32) -> crate::shape::KvCacheFormat {
        match self {
            Self::Half => crate::shape::KvCacheFormat::Half,
            Self::Fp8 => crate::shape::KvCacheFormat::Fp8 { head_width },
        }
    }
}

/// **ABI 19's cache-encoding row**: fp16 keys beside fp16 values (bit `(1 - 1) * 3 + (1 - 1)` = 0)
/// and fp8-e4m3 beside fp8-e4m3 (bit `(3 - 1) * 3 + (3 - 1)` = 8): the two pairs the Metal engine's
/// paged cache holds. A shape whose heads cannot hold the FP8 pair is refused its block bytes.
#[must_use]
pub const fn cache_encodings() -> CacheEncodingRowRepr {
    CacheEncodingRowRepr {
        struct_size: std::mem::size_of::<CacheEncodingRowRepr>(),
        pairs: 1 | (1 << 8),
        reserved: 0,
    }
}

/// **Gemma 4's pass widths** (profile kind 16, ADR-0016 amendment of 2026-12-02, slice 7): the elements a row of each
/// of the dense engine's Gemma 4 pass roles holds (`crate::engine` `gemma4`), read from the block alone, so the working
/// set the host is answered before a load and the scratch the engine cuts after it are one figure. The query, key/value
/// and feed-forward roles hold the widest layer's; the per-layer inputs every layer's; the two angle tables a cosine and
/// a sine of every pair of a sliding and of a full head. `None` for a block of no layer or sizes past sixty-four bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gemma4PassWidths {
    pub(crate) hidden: u64,
    pub(crate) queries: u64,
    pub(crate) key_values: u64,
    pub(crate) feed_forward: u64,
    pub(crate) per_layer: u64,
    pub(crate) per_layer_inputs: u64,
    pub(crate) sliding_angles: u64,
    pub(crate) full_angles: u64,
    pub(crate) widest_head: u64,
    pub(crate) vocabulary: u64,
}

impl Gemma4PassWidths {
    pub(crate) fn of(block: &tenta_execution_artifact::Gemma4Metadata) -> Option<Self> {
        let head_of = |full: bool| {
            block
                .layers
                .iter()
                .filter(|layer| {
                    (layer.attention == tenta_execution_artifact::GEMMA4_FULL_ATTENTION) == full
                })
                .map(|layer| u64::from(layer.head_width))
                .max()
        };
        let widest_head = block
            .layers
            .iter()
            .map(|layer| u64::from(layer.head_width))
            .max()?;
        let feed_forward = block
            .layers
            .iter()
            .map(|layer| u64::from(layer.feed_forward))
            .max()?;
        let per_layer = u64::from(block.per_layer_input);
        Some(Self {
            hidden: u64::from(block.hidden),
            queries: u64::from(block.query_heads).checked_mul(widest_head)?,
            key_values: block
                .layers
                .iter()
                .map(|layer| u64::from(layer.kv_heads) * u64::from(layer.head_width))
                .max()?,
            feed_forward,
            per_layer,
            per_layer_inputs: per_layer.checked_mul(block.layers.len() as u64)?,
            sliding_angles: head_of(false).unwrap_or(0),
            full_angles: head_of(true).unwrap_or(0),
            widest_head,
            vocabulary: u64::from(block.vocabulary),
        })
    }

    /// The widest input a product of the pass reads (the half copy's row): the hidden row, the attended heads or the
    /// gated feed-forward.
    pub(crate) fn widest_input(self) -> u64 {
        self.hidden.max(self.queries).max(self.feed_forward)
    }
}

/// **The dense engine's Gemma 4 pass scratch, kept from pass to pass** (the memory contract's C1.3), each role at the
/// widest pass an engine of prompt passes of at most `chunk` rows runs ([`pass_rows`]), in bytes before page rounding,
/// in role order ([`GEMMA4_PASS_SCRATCH_ROLES`]): the hidden row, its spare and the normed rows; the queries (the
/// widest layer's; the keys and values are normed into the pool from the raw rows) and, past them, their half copy the
/// prompt walk reads; the attended heads (the raw queries
/// first); the projected row; the gate (the raw keys and the per-layer gate too), the up (the raw values too) and the
/// activated feed-forward (the gated per-layer input too); the last normed rows and the logits at the widest answer
/// ([`PASS_ANSWER_ROWS`]); the tokens; the sliding layers' angle table; the decode attention's partials at their kept
/// bound; the half copy of the widest product input; the full layers' angle table; the per-layer inputs and the two
/// per-layer rows they are made in; the W8A8 product's three roles (placeholders, or under Muse Glimmer's per-token INT8
/// road, `token_int8`, its codes, scales and run sums at the widest product input, kept from pass to pass) and the
/// placeholder of a drafter's capture. `None` past sixty-four bits.
pub(crate) fn gemma4_pass_scratch_buffers(
    block: &tenta_execution_artifact::Gemma4Metadata,
    chunk: u64,
    token_int8: bool,
) -> Option<Vec<u64>> {
    let widths = Gemma4PassWidths::of(block)?;
    let pass = pass_rows(chunk);
    let rows = |elements: u64| elements.checked_mul(pass)?.checked_mul(4);
    let buffers = vec![
        rows(widths.hidden)?,
        rows(widths.hidden)?,
        rows(widths.hidden)?,
        // the queries' floats and their half copy the prompt walk reads
        widths.queries.checked_mul(pass)?.checked_mul(6)?,
        rows(widths.queries)?,
        rows(widths.hidden)?,
        rows(
            widths
                .feed_forward
                .max(widths.key_values)
                .max(widths.per_layer),
        )?,
        rows(widths.feed_forward.max(widths.key_values))?,
        rows(widths.feed_forward.max(widths.per_layer))?,
        widths
            .hidden
            .checked_mul(PASS_ANSWER_ROWS)?
            .checked_mul(4)?,
        widths
            .vocabulary
            .checked_mul(PASS_ANSWER_ROWS)?
            .checked_mul(4)?,
        pass.checked_mul(4)?,
        rows(widths.sliding_angles)?.max(4),
        PASS_PARTIALS_KEPT_BYTES,
        widths.widest_input().checked_mul(pass)?.checked_mul(2)?,
        rows(widths.full_angles)?.max(4),
        rows(widths.per_layer_inputs)?,
        rows(widths.per_layer_inputs)?,
        rows(widths.per_layer_inputs)?,
    ];
    let mut buffers = buffers;
    // the W8A8 product's activations, scales and sums: placeholders a pass under the plan cuts for itself alone, or
    // Muse Glimmer's per-token INT8 codes, scales and run sums, every pass's
    if token_int8 {
        let widest = usize::try_from(widths.widest_input()).ok()?;
        let pass = usize::try_from(pass).ok()?;
        buffers.extend(token_int8_scratch(widest, pass).map(|bytes| bytes as u64));
    } else {
        buffers.extend([PASS_PLACEHOLDER_BYTES; 3]);
    }
    // the placeholder of a DFlash drafter's capture, which the drafter's charge prices once one is attached
    buffers.push(PASS_PLACEHOLDER_BYTES);
    debug_assert_eq!(buffers.len(), GEMMA4_PASS_SCRATCH_ROLES.len());
    Some(buffers)
}

/// **The rows a Gemma 4 prompt pass cut at a layer's end keeps until its next segment** (ABI 80, ADR-0013 amendment of
/// 2026-12-10 on a prompt pass cut by its layers): the spares the kept rows trade places with in the pass scratch, at the
/// widest pass ([`pass_rows`]), in the order the engine cuts them (`engine::cut::PromptCuts`): the residual rows, their
/// next layer's attention norm and, where the model has them, the per-layer inputs (E2B at a 512-row pass: 3.1, 3.1 and
/// 18.4 MB; the 31B: 11.0 and 11.0 MB). Part of the pass's kept scratch. `None` past sixty-four bits.
pub(crate) fn gemma4_cut_spare_buffers(
    block: &tenta_execution_artifact::Gemma4Metadata,
    chunk: u64,
) -> Option<Vec<u64>> {
    let widths = Gemma4PassWidths::of(block)?;
    let pass = pass_rows(chunk);
    let rows = |elements: u64| elements.checked_mul(pass)?.checked_mul(4);
    let mut buffers = vec![rows(widths.hidden)?, rows(widths.hidden)?];
    if widths.per_layer_inputs > 0 {
        buffers.push(rows(widths.per_layer_inputs)?);
    }
    Some(buffers)
}

/// **The Gemma 4 pass's role of each entry of [`gemma4_pass_scratch_buffers`]**: in the set's order, the decode
/// attention's partials (role `13`) kept up to their bound, every other role whatever a pass asked.
pub(crate) const GEMMA4_PASS_SCRATCH_ROLES: [usize; 23] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
];

/// **The vectors the dense engine uploads for Gemma 4's program**, in elements, in the order it uploads them: each
/// layer's attention norm, query head norm, an owning layer's key head norm, its post-attention, feed-forward,
/// post-feed-forward norms and, where the model has a per-layer input, its post norm; the per-layer projection's norm
/// (a model with a per-layer input), the value norm's weight of ones (the widest head) and the output norm. `None` for a
/// block of no layer.
pub(crate) fn gemma4_vectors(block: &tenta_execution_artifact::Gemma4Metadata) -> Option<Vec<u64>> {
    let widths = Gemma4PassWidths::of(block)?;
    let mut vectors = Vec::with_capacity(7 * block.layers.len() + 3);
    for (index, layer) in block.layers.iter().enumerate() {
        let head = u64::from(layer.head_width);
        vectors.extend([widths.hidden, head]);
        if layer.producer as usize == index {
            vectors.push(head);
        }
        vectors.extend([widths.hidden; 3]);
        if widths.per_layer > 0 {
            vectors.push(widths.hidden);
        }
    }
    if widths.per_layer > 0 {
        vectors.push(widths.per_layer);
    }
    vectors.extend([widths.widest_head, widths.hidden]);
    Some(vectors)
}

/// **Every buffer the dense engine allocates for Gemma 4's program**, for `seats` seats of `positions` positions and
/// passes of at most `chunk` tokens, in bytes before page rounding: the pool cut whole (a keys and a values buffer a
/// `KvRows` row, first, as the engine's caches stand), the uploaded vectors ([`gemma4_vectors`]), the block table, the
/// two pick buffers and the pass's kept scratch ([`gemma4_pass_scratch_buffers`], then the spares of a cut pass's kept
/// rows, [`gemma4_cut_spare_buffers`]). `None` past sixty-four bits.
fn gemma4_engine_buffers(
    shape: &tenta_core_types::ModelShape,
    block: &tenta_execution_artifact::Gemma4Metadata,
    seats: u64,
    positions: u64,
    chunk: u64,
    token_int8: bool,
) -> Option<Vec<u64>> {
    let rows = tenta_pool_runtime::KvRows::of(shape)?;
    // **laid out by lanes** (ADR-0069 amendment of 2026-12-05): a keys and a values buffer a lane slot, each holding the
    // seats' every lane's blocks (`gemma4_lane_blocks`), and a table row a lane of a seat
    let lanes = rows.lanes();
    let lane_count = lanes.lanes().len() as u64;
    let blocks = positions.div_ceil(METAL_BLOCK_POSITIONS).max(1);
    let lane_blocks = gemma4_lane_blocks(blocks.checked_mul(seats)?, lane_count)?;
    let cache = (rows.row_elements() as u64)
        .checked_mul(METAL_BLOCK_POSITIONS)?
        .checked_mul(lane_blocks)?
        .checked_mul(2)?;
    let mut buffers = vec![cache; 2 * lanes.width()];
    for elements in gemma4_vectors(block)? {
        buffers.push(elements.checked_mul(4)?);
    }
    buffers.push(block_table_bytes(
        seats.checked_mul(lane_count)?,
        positions,
    )?);
    buffers.extend(pick_buffers(seats)?);
    buffers.extend(gemma4_pass_scratch_buffers(block, chunk, token_int8)?);
    buffers.extend(gemma4_cut_spare_buffers(block, chunk)?);
    Some(buffers)
}

/// **The block Gemma 4's program reads of a layered shape** (`tenta_pool_runtime::layered_of`, the one recognition before
/// a load): a Gemma 4 size's sizing block, or Muse Glimmer's read as one ([`muse_glimmer_sizing`]); the Metal dense engine
/// runs both by Gemma 4's program, so every road that prices it prices either. `Ok(None)` for a shape with no layout.
///
/// # Errors
///
/// `layered_of`'s sentences: a layout of no size, or a rotary base that is not positive.
pub(crate) fn program_block_of(
    shape: &ModelShapeRepr,
) -> Result<
    Option<(
        tenta_core_types::ModelShape,
        tenta_execution_artifact::Gemma4Metadata,
    )>,
    &'static str,
> {
    Ok(
        tenta_pool_runtime::layered_of(shape)?.map(|found| match found {
            tenta_pool_runtime::LayeredShape::Gemma4 { shape, block } => (shape, block),
            tenta_pool_runtime::LayeredShape::MuseGlimmer { shape, block } => {
                (shape, muse_glimmer_sizing(&block))
            }
        }),
    )
}

/// The passes `token_int8_q4k_native_<S>` runs (`TI8_NATIVE_TOKENS` of the source), in tokens.
pub(crate) const TOKEN_INT8_NATIVE_TOKENS: std::ops::RangeInclusive<u32> = 2..=8;

/// **The bytes of a per-token INT8 pass's codes**: `tokens` rows of `columns`, and behind them the two rows a token of the
/// split codes where the pass is one of [`TOKEN_INT8_NATIVE_TOKENS`].
pub(crate) const fn token_int8_code_bytes(tokens: usize, columns: usize) -> usize {
    let split = tokens >= *TOKEN_INT8_NATIVE_TOKENS.start() as usize
        && tokens <= *TOKEN_INT8_NATIVE_TOKENS.end() as usize;
    tokens * columns * if split { 3 } else { 1 }
}

/// **The scratch Muse Glimmer's per-token INT8 road reads in a pass of `count` rows over inputs of `widest` columns**,
/// in the W8A8 roles' order: the codes, the scales and the run sums (what the pass's pricing keeps before a load admits
/// any plane, and what the engine's pass cuts).
pub(crate) const fn token_int8_scratch(widest: usize, count: usize) -> [usize; 3] {
    // a pass of fewer rows may keep split codes behind its own (`token_int8_code_bytes`): eight rows of three widths
    let few = if count < 8 { count } else { 8 };
    let codes = count * widest;
    let split = token_int8_code_bytes(few, widest);
    [
        if codes > split { codes } else { split },
        count * 4,
        codes / 256 * 4,
    ]
}

/// **Whether a layered shape's loads price Muse Glimmer's per-token INT8 scratch** (its serving default, kept from pass
/// to pass: `engine::TokenInt8Planes`): a Muse Glimmer shape's, whatever road its plan names.
pub(crate) fn takes_token_int8(shape: &ModelShapeRepr) -> bool {
    matches!(
        tenta_pool_runtime::layered_of(shape),
        Ok(Some(tenta_pool_runtime::LayeredShape::MuseGlimmer { .. }))
    )
}

/// **Muse Glimmer's block as the Gemma 4 sizing block the program and its pricing read** (ADR-0016 amendment of
/// 2026-12-19): its widths, one head width and its key/value heads on every layer, every layer owning its keys and values,
/// no per-layer input, both kinds' rotary base the block's one (a full layer turns nothing: the program reads no full
/// table), the embedding scale one (the program norms the embedding instead).
pub(crate) fn muse_glimmer_sizing(
    block: &tenta_execution_artifact::MuseGlimmerMetadata,
) -> tenta_execution_artifact::Gemma4Metadata {
    tenta_execution_artifact::Gemma4Metadata {
        hidden: block.hidden,
        query_heads: block.query_heads,
        vocabulary: block.vocabulary,
        context: block.context,
        sliding_window: block.sliding_window,
        per_layer_input: 0,
        sliding_rope_base_bits: block.rope_base_bits,
        full_rope_base_bits: block.rope_base_bits,
        soft_cap_bits: block.soft_cap_bits,
        embedding_scale_bits: 1.0_f32.to_bits(),
        epsilon_bits: block.epsilon_bits,
        layers: block
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| tenta_execution_artifact::Gemma4Layer {
                attention: if layer.attention
                    == tenta_execution_artifact::MUSE_GLIMMER_FULL_ATTENTION
                {
                    tenta_execution_artifact::GEMMA4_FULL_ATTENTION
                } else {
                    tenta_execution_artifact::GEMMA4_SLIDING_ATTENTION
                },
                producer: u32::try_from(index).unwrap_or(u32::MAX),
                feed_forward: block.feed_forward,
                head_width: block.head_width,
                kv_heads: block.kv_heads,
                values: tenta_execution_artifact::GEMMA4_VALUES_OWN,
            })
            .collect(),
    }
}

/// **The lane blocks a Gemma 4 pool of `blocks` whole-position blocks is cut for** (ADR-0069 amendment of 2026-12-05): a
/// block is one lane's rows, so the same bytes are `lanes` times the blocks, at most the table's ceiling
/// (`BlockTable::MOST_ADDRESSABLE_BLOCKS`); `None` past sixty-four bits.
pub(crate) fn gemma4_lane_blocks(blocks: u64, lanes: u64) -> Option<u64> {
    Some(
        blocks
            .checked_mul(lanes.max(1))?
            .min(tenta_cache::capacity::BlockTable::MOST_ADDRESSABLE_BLOCKS as u64),
    )
}

/// **A Gemma 4 pool's block** (profile kind 16, ADR-0016 amendment of 2026-12-02, slice 7): the
/// `tenta_pool_runtime::KvRows` rows of the closed shape, each of its widest owning layer's width (E2B: 9 rows of 512, a
/// layer at its place in one), half-precision keys and values, [`METAL_BLOCK_POSITIONS`] positions a block and no slack,
/// as Gemma's attention reads them (`KernelSet::gemma4_attention_prompt`). Half precision alone: the narrow pair is
/// refused by name. AMD's `gemma4_block_bytes` and NVIDIA's `engine_shape` price the same rows.
fn gemma4_block_bytes(
    shape: &tenta_core_types::ModelShape,
    key_encoding: u32,
    value_encoding: u32,
) -> AppleResult<KvBlockBytesRepr> {
    use KvBlockBytesRepr as Kv;
    if (key_encoding, value_encoding) != (Kv::ENCODING_FP16, Kv::ENCODING_FP16) {
        return Err(AppleRefusal::PlacementUnanswered(
            "a Gemma 4 pool is cut in half precision alone on the Metal engine: its attention reads fp16 keys beside \
             fp16 values, and no other pair",
        ));
    }
    let rows = tenta_pool_runtime::KvRows::of(shape).ok_or(AppleRefusal::PlacementUnanswered(
        "the Gemma 4 shape states no key/value rows",
    ))?;
    let per_block = (rows.row_elements() as u64)
        .checked_mul(METAL_BLOCK_POSITIONS * 2)
        .ok_or(AppleRefusal::PlacementUnanswered(
            "a block past sixty-four bits",
        ))?;
    Ok(KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding,
        value_encoding,
        block_positions: METAL_BLOCK_POSITIONS,
        cache_layers: rows.rows() as u64,
        key_bytes_per_block: per_block,
        value_bytes_per_block: per_block,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        // a pool of ring lanes (ADR-0069 amendment of 2026-12-05): the table's blocks at a table block's bytes, a lane's
        // block over its slots' both halves; the programs place a block in 64 bits (`ulong(table[..]) * block`)
        most_pool_bytes: tenta_pool_runtime::table_reach(
            tenta_pool_runtime::BlockOffset::Bits64,
            &[per_block],
            2 * per_block * rows.lanes().width() as u64,
        ),
    })
}

/// **What one block of the Metal engine's pool costs**: every cached layer — every layer of a dense
/// shape, the attention layers of a recurrent one — holds a key and a value of `kv_elements`
/// values a position, with no slack past the last block (the engine cuts exactly
/// `blocks × positions` rows). Two bytes a value in half precision; in FP8 one byte a value and a
/// four-byte scale a position and key head.
///
/// # Errors
///
/// `PlacementUnanswered` for any pair but fp16/fp16 and fp8-e4m3/fp8-e4m3, for an FP8 pair on a
/// shape whose heads cannot hold it, and for a recurrent shape with no attention layer. A Gemma 4 text shape is
/// priced by its rows ([`gemma4_block_bytes`]).
pub fn kv_block_bytes(
    shape: &ModelShapeRepr,
    key_encoding: u32,
    value_encoding: u32,
) -> AppleResult<KvBlockBytesRepr> {
    if crate::nano_price::is_nano(shape) {
        return crate::nano_price::kv_block_bytes(key_encoding, value_encoding);
    }
    // a layout of no size is refused by the shared sentence, never priced by its widest figures
    if let Some((shape, _)) =
        crate::placement::program_block_of(shape).map_err(AppleRefusal::PlacementUnanswered)?
    {
        return gemma4_block_bytes(&shape, key_encoding, value_encoding);
    }
    let Some(kind) = CacheKind::of_pair(key_encoding, value_encoding) else {
        return Err(AppleRefusal::PlacementUnanswered(
            "the Metal engine's cache holds fp16 beside fp16 or fp8-e4m3 beside fp8-e4m3, and no \
             other pair",
        ));
    };
    if !kind.holds(shape) {
        return Err(AppleRefusal::PlacementUnanswered(
            "the shape's key heads cannot hold an fp8-e4m3 cache (a head of a multiple of eight \
             elements, at most 256)",
        ));
    }
    // **A recurrent shape caches its attention layers alone** (the hybrid engine, `crate::hybrid`):
    // one in every `full_attention_interval`, as the AMD engine counts them.
    let cache_layers = if shape.recurrence_present != 0 {
        hybrid_widths_of(shape)
            .map(|(_, attention_layers)| attention_layers)
            .filter(|layers| *layers > 0)
            .ok_or(AppleRefusal::PlacementUnanswered(
                "a recurrent shape with no attention layer",
            ))?
    } else {
        shape.layers
    };
    let elements = shape.kv_elements;
    let (key_bytes, value_bytes) = match kind {
        CacheKind::Half => {
            let bytes = elements
                .checked_mul(METAL_BLOCK_POSITIONS)
                .and_then(|elements| elements.checked_mul(2));
            (bytes, bytes)
        }
        CacheKind::Fp8 => {
            let bytes = (elements / shape.head_dim.max(1))
                .checked_mul(4)
                .and_then(|scales| scales.checked_add(elements))
                .and_then(|bytes| bytes.checked_mul(METAL_BLOCK_POSITIONS));
            (bytes, bytes)
        }
    };
    let (Some(key_per_block), Some(value_per_block)) = (
        key_bytes.filter(|bytes| *bytes > 0 && shape.layers > 0),
        value_bytes.filter(|bytes| *bytes > 0 && shape.layers > 0),
    ) else {
        return Err(AppleRefusal::PlacementUnanswered(
            "a shape with no layers, no cache row, or a block past 64 bits",
        ));
    };
    Ok(KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding,
        value_encoding,
        block_positions: METAL_BLOCK_POSITIONS,
        cache_layers,
        key_bytes_per_block: key_per_block,
        value_bytes_per_block: value_per_block,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        most_pool_bytes: 0,
    })
}

/// The figures one report is made of, read at one moment. `None` where the system did not say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MetalPlacementFigures {
    /// `recommendedMaxWorkingSetSize`, in bytes.
    pub(crate) working_set: Option<u64>,
    /// What the report counts as taken of the working set: the working set less the device's free figure, which is
    /// the device's baseline (taken once for the device in the process) less everything its ledger has backed or
    /// promised since (`AppleBackend::figures`).
    pub(crate) allocated: u64,
    /// The page, in bytes.
    pub(crate) page: Option<u64>,
    /// `vm.vm_page_free_target` in bytes.
    pub(crate) kernel_reserve: Option<u64>,
}

impl MetalPlacementFigures {
    /// **The report's free figure** (ADR-0069 step 2a, the CPU's rule): the baseline taken once for the device in the
    /// process, where the device's room and the kernel's reserve were read, less what the device's ledger has backed
    /// and promised since. It moves by exactly what the backend holds, and at the baseline `free - driver_headroom` is what the
    /// next request is held to.
    #[must_use]
    pub(crate) fn free(&self) -> u64 {
        self.working_set.unwrap_or(0).saturating_sub(self.allocated)
    }
}

/// **One reading of the kernel's page counters**, in pages, each read once by name from `sysctl`
/// (ADR-0039 amendment of 2026-10-09). The counters are read one after another, not as one
/// snapshot; [`reclaimable_room`] saturates where they disagree rather than wrapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OsPageCounts {
    /// `vm.page_free_count`: pages on the free list.
    pub(crate) free: u64,
    /// `vm.page_pageable_external_count`: file-backed pages on the pageable queues (active,
    /// inactive and speculative), which the kernel frees, or writes back, without compressing.
    pub(crate) pageable_external: u64,
    /// `vm.page_purgeable_count`: resident unwired pages of volatile purgeable objects, discarded
    /// without writing.
    pub(crate) purgeable: u64,
    /// `vm.page_purgeable_wired_count`: wired pages of such objects, counted separately by the
    /// kernel; [`reclaimable_room`] subtracts it as a deliberate conservative deduction.
    pub(crate) purgeable_wired: u64,
    /// `vm.vm_page_free_target`: the free pages the kernel keeps for itself.
    pub(crate) free_target: u64,
}

/// **The room the operating system has for a new host allocation**, in bytes: free pages, plus
/// pageable file-backed pages, plus unwired volatile purgeable pages, less the kernel's free
/// target. Wired, compressed and anonymous pages (active or inactive) are never counted: none of
/// them can be made room of without compressing or swapping.
///
/// # Errors
///
/// [`AppleRefusal::PlacementUnanswered`] where the page is not a power of two or the counts
/// overflow sixty-four bits, which no real kernel answers.
pub(crate) fn reclaimable_room(counts: &OsPageCounts, page: u64) -> AppleResult<u64> {
    if !page.is_power_of_two() {
        return Err(AppleRefusal::PlacementUnanswered(
            "the operating system does not say what page it maps memory in (getpagesize)",
        ));
    }
    let overflow = || {
        AppleRefusal::PlacementUnanswered(
            "the operating system's page counts overflow sixty-four bits",
        )
    };
    let purgeable = counts.purgeable.saturating_sub(counts.purgeable_wired);
    counts
        .free
        .checked_add(counts.pageable_external)
        .and_then(|pages| pages.checked_add(purgeable))
        .ok_or_else(overflow)?
        .saturating_sub(counts.free_target)
        .checked_mul(page)
        .ok_or_else(overflow)
}

/// **What one buffer costs**: its bytes rounded up to the page.
#[must_use]
pub(crate) fn charged(bytes: u64, page: u64) -> u64 {
    bytes.div_ceil(page.max(1)).saturating_mul(page.max(1))
}

/// **The free figure a report answered before `placed` bytes of the ledger's backing were made** (a load's arena
/// placed whole, in the bytes the ledger charged it: what setting the load's tiers gives back): the baseline less the
/// holdings with those bytes taken out. Not the report plus the bytes: a report the holdings had brought to nothing
/// would answer the bytes alone, more than the host had read (2812885f1's defect, the resident layers past the host's
/// carve).
pub(crate) const fn free_without(baseline: u64, backed: u64, promised: u64, placed: u64) -> u64 {
    baseline.saturating_sub(backed.saturating_add(promised).saturating_sub(placed))
}

/// **Whether `alloc` serves `bytes`, and the length it allocates**: refused when empty, above the
/// device's `maxBufferLength` or the working set, or — charged in whole pages — above `room`, what the device's ledger
/// admits now (`MetalDevice::room_now`: the stricter of the working set's free bytes and the operating system's room for
/// a new allocation, less every promise nothing backs yet). The ledger holds the allocation itself to the same figure
/// where the buffer is made; this is the refusal by name before anything is asked of the device.
///
/// # Errors
///
/// `EmptyAllocation`, `AllocationTooLarge`, `OutOfDeviceMemory`, or `PlacementUnanswered` where
/// the page is unknown.
pub(crate) fn admit_allocation(
    bytes: u64,
    max_buffer_bytes: u64,
    figures: &MetalPlacementFigures,
    room: u64,
) -> AppleResult<usize> {
    if bytes == 0 {
        return Err(AppleRefusal::EmptyAllocation);
    }
    // No single buffer may exceed the working set either: that is a request the device can never
    // serve, `INVALID`, and not a full device that may empty, `BUSY`.
    let maximum = max_buffer_bytes.min(figures.working_set.unwrap_or(0));
    let length = usize::try_from(bytes)
        .ok()
        .filter(|_| bytes <= maximum)
        .ok_or(AppleRefusal::AllocationTooLarge {
            requested: bytes,
            maximum,
        })?;
    let page = figures
        .page
        .ok_or(AppleRefusal::PlacementUnanswered("no page size"))?;
    let charged = charged(bytes, page);
    if charged > room {
        return Err(AppleRefusal::OutOfDeviceMemory {
            charged,
            free: room,
        });
    }
    Ok(length)
}

/// **What this device is, for placement**, from the figures.
///
/// # Errors
///
/// [`AppleRefusal::PlacementUnanswered`], naming the figure the system did not give: no working
/// set, a page that is not a power of two, or no kernel reserve.
pub(crate) fn report(figures: &MetalPlacementFigures) -> AppleResult<PlacementCapabilitiesRepr> {
    let total =
        figures
            .working_set
            .filter(|total| *total > 0)
            .ok_or(AppleRefusal::PlacementUnanswered(
                "the device does not say what working set it recommends \
             (recommendedMaxWorkingSetSize)",
            ))?;
    let page = figures.page.filter(|page| page.is_power_of_two()).ok_or(
        AppleRefusal::PlacementUnanswered(
            "the operating system does not say what page it maps memory in (getpagesize)",
        ),
    )?;
    let reserve = figures
        .kernel_reserve
        .filter(|reserve| *reserve > 0)
        .ok_or(AppleRefusal::PlacementUnanswered(
            "the operating system does not say what memory its kernel keeps free \
             (vm.vm_page_free_target)",
        ))?;
    Ok(PlacementCapabilitiesRepr {
        struct_size: std::mem::size_of::<PlacementCapabilitiesRepr>(),
        tier_count: PlacementCapabilitiesRepr::ONE_TIER,
        reserved: 0,
        device_free: figures.free(),
        device_total: total,
        host_free: 0,
        host_total: 0,
        allocation_granule: page,
        alignment: page,
        driver_headroom: reserve.min(total),
        block_positions: METAL_BLOCK_POSITIONS,
        prefill_chunk_positions: METAL_PROMPT_PASS,
    })
}

/// **Every buffer the Metal engine allocates for one seat of `positions` positions and passes of at
/// most `chunk` tokens**, in bytes before page rounding — for a shape with a recurrence the hybrid
/// engine's list ([`hybrid_engine_buffers`]), otherwise the dense engine's: what `crate::engine::DenseEngine`
/// allocates when it is cut (the key and value caches of every layer, its norms, the block table
/// and the two pick buffers) and what one pass allocates while it runs (its working buffers). The staging slots of a
/// streamed run are the window's, charged with it, and are not here.
///
/// # Errors
///
/// `PlacementUnanswered` for a shape with no layers or no heads, a recurrence with no attention
/// interval, and sizes past sixty-four bits.
pub(crate) fn engine_buffers(
    shape: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk: u64,
) -> AppleResult<Vec<u64>> {
    let unanswered = || {
        AppleRefusal::PlacementUnanswered(
            "a shape no Metal engine runs, or sizes past sixty-four bits",
        )
    };
    if shape.layers == 0 || shape.query_heads == 0 {
        return Err(unanswered());
    }
    if seats == 0 {
        return Err(unanswered());
    }
    // **A Gemma 4 text shape runs Gemma 4's program of the dense engine**: its own list, priced from its honest shape
    // and block (`tenta_pool_runtime::layered_of`, the one recognition)
    if let Some((honest, block)) =
        crate::placement::program_block_of(shape).map_err(AppleRefusal::PlacementUnanswered)?
    {
        return gemma4_engine_buffers(
            &honest,
            &block,
            seats,
            positions,
            chunk,
            takes_token_int8(shape),
        )
        .ok_or_else(unanswered);
    }
    if crate::encoder_layout::EncoderFamily::of(shape).is_some() {
        return crate::encoder_layout::encoder_buffers(shape, seats, positions)
            .ok_or_else(unanswered);
    }
    // **A recurrent shape runs on the hybrid engine** (`crate::hybrid`): its own list.
    if shape.recurrence_present != 0 {
        let (widths, attention_layers) = hybrid_widths_of(shape).ok_or_else(unanswered)?;
        return hybrid_engine_buffers(
            &widths,
            (shape.layers, attention_layers),
            seats,
            positions,
            chunk,
        )
        .ok_or_else(unanswered);
    }
    let (layers, hidden, kv) = (shape.layers, shape.hidden, shape.kv_elements);
    let blocks = positions.div_ceil(METAL_BLOCK_POSITIONS).max(1);
    let words = |elements: u64| elements.checked_mul(4).ok_or_else(unanswered);
    // **The pool cut whole**: every seat's window, shared by the seats (`crate::seats`).
    let cache = kv
        .checked_mul(METAL_BLOCK_POSITIONS)
        .and_then(|bytes| bytes.checked_mul(blocks))
        .and_then(|bytes| bytes.checked_mul(seats))
        .and_then(|bytes| bytes.checked_mul(2))
        .ok_or_else(unanswered)?;
    let mut buffers = Vec::new();
    for _ in 0..layers {
        buffers.extend([cache, cache, words(hidden)?, words(hidden)?]);
    }
    buffers.push(words(hidden)?);
    // Every id's row of the block table, one entry of slack each.
    buffers.push(block_table_bytes(seats, positions).ok_or_else(unanswered)?);
    buffers.extend(pick_buffers(seats).ok_or_else(unanswered)?);
    buffers.extend(dense_pass_scratch_buffers(shape, chunk).ok_or_else(unanswered)?);
    buffers.extend(dense_cut_spare_buffers(hidden, chunk).ok_or_else(unanswered)?);
    Ok(buffers)
}

/// **The rows a prompt pass of the Llama-family program cut at a layer's end keeps until its next segment** (ABI 80): the one
/// spare its residual rows trade places with in the pass scratch, at the widest pass ([`pass_rows`]). The next layer's
/// norm is made again from them. `None` past sixty-four bits.
pub(crate) fn dense_cut_spare_buffers(hidden: u64, chunk: u64) -> Option<Vec<u64>> {
    let rows = hidden.checked_mul(pass_rows(chunk))?.checked_mul(4)?;
    Some(vec![rows])
}

/// **The bytes of the split attention's partials an engine keeps from pass to pass with no drafter** (the memory contract's
/// C1.3, 2026-11-19): the partials grow with the rows' context (a record a row, query head and chunk of 64 positions), not
/// with the pass. Kept up to this bound they cover a decode step of one row to about 21,000 positions of the Qwen 3.8 27B
/// (12,480 B a chunk) and every batch whose rows' contexts sum to that. A start that can verify keeps a verify's partials
/// at the window ([`verify_partials_kept_bytes`]), the growth charged with its drafter. A pass that needs more than its
/// engine keeps cuts its own for the pass alone, where a step is long enough that an allocation is no part of it.
pub(crate) const PASS_PARTIALS_KEPT_BYTES: u64 = 4 << 20;

/// **The split attention's partials an engine of `shape` keeps over a window of `positions` where a drafter is placed**: a
/// verify's ([`verify_partials_bytes`]; Gemma 4's over its widest head; the hybrid engine's over its attention heads),
/// [`PASS_PARTIALS_KEPT_BYTES`] for an encoder.
///
/// # Errors
///
/// A layout of no Gemma 4 size by the shared sentence (`tenta_pool_runtime::LAYOUT_OF_NO_SIZE`), and
/// `OutOfRange` past sixty-four bits.
pub(crate) fn verify_partials_kept_bytes(
    shape: &ModelShapeRepr,
    positions: u64,
) -> AppleResult<u64> {
    let gemma =
        crate::placement::program_block_of(shape).map_err(AppleRefusal::PlacementUnanswered)?;
    let kept = (|| {
        if let Some((_, block)) = gemma {
            let widths = Gemma4PassWidths::of(&block)?;
            return verify_partials_bytes(
                u64::from(block.query_heads),
                widths.widest_head,
                positions,
            );
        }
        // a Metal Stream program's attention (QSA) sizes its partials by the pass's own runs over the indexer's
        // selection, in the program's scratch, never by the window: its engine keeps the target's own figure
        // (`hybrid::stream`'s pass scratch cut, TF-P02-140)
        if crate::encoder_layout::EncoderFamily::of(shape).is_some()
            || shape.stream.stream_present == 1
        {
            return Some(PASS_PARTIALS_KEPT_BYTES);
        }
        if shape.recurrence_present != 0 {
            let (widths, _) = hybrid_widths_of(shape)?;
            return verify_partials_bytes(
                u64::try_from(widths.query_heads).ok()?,
                u64::try_from(widths.head_dim).ok()?,
                positions,
            );
        }
        verify_partials_bytes(
            shape.query_heads,
            shape.hidden.checked_div(shape.query_heads)?,
            positions,
        )
    })();
    kept.ok_or(AppleRefusal::OutOfRange)
}

/// **What a drafter's verifies grow the target's kept partials by** over a window of `positions`, in whole pages of
/// `page` bytes: [`verify_partials_kept_bytes`] less [`PASS_PARTIALS_KEPT_BYTES`], charged with the drafter's fixed part
/// (the coordinator's ruling of 2026-12-04: a start that cannot verify keeps none). `None` past sixty-four bits.
pub(crate) fn verify_partials_growth_bytes(
    shape: &ModelShapeRepr,
    positions: u64,
    page: u64,
) -> Option<u64> {
    // (a shape its placement words refused never reaches a drafter's growth)
    let kept = verify_partials_kept_bytes(shape, positions).ok()?;
    Some(charged(kept, page).saturating_sub(charged(PASS_PARTIALS_KEPT_BYTES, page)))
}

/// The positions a partials record covers (the kernels' `ATTENTION_CHUNK_POSITIONS`, the Gemma 4 shape's chunk; a
/// host test holds them equal), here where the placement is priced on every target.
pub(crate) const PARTIALS_CHUNK_POSITIONS: u64 = 64;

/// **A verify's split-attention partials, priced** (the coordinator's rulings of 2026-12-04): the partials of a verify of
/// [`VERIFY_MAX_ROWS`] rows side by side at the end of a window of `positions` (a record a row, query head of `width` and
/// chunk of 64 positions, `query_heads` heads, one run's alignment of 256 bytes), or [`PASS_PARTIALS_KEPT_BYTES`] where
/// that is more. A verify keeps its rows side by side (cut into pieces in turn, a 32-row verify of Bielik 7B at 32K took
/// 3.95 times as long), so an engine that serves a drafter keeps them from pass to pass; a pass that needs more (several
/// seats' runs deep in their windows) cuts its own for the pass alone. `None` past sixty-four bits.
pub(crate) fn verify_partials_bytes(query_heads: u64, width: u64, positions: u64) -> Option<u64> {
    let chunks = positions.div_ceil(PARTIALS_CHUNK_POSITIONS);
    let verify = (VERIFY_MAX_ROWS as u64)
        .checked_mul(query_heads)?
        .checked_mul(chunks)?
        .checked_mul(width.checked_add(2)?)?
        .checked_mul(4)?
        .checked_add(256)?;
    Some(verify.max(PASS_PARTIALS_KEPT_BYTES))
}

/// **A role a pass does not use still takes a buffer of one word** (a slot of the pass's set every kernel table
/// counts by): kept from pass to pass, one page each.
pub(crate) const PASS_PLACEHOLDER_BYTES: u64 = 4;

/// **The dense pass's scratch, kept from pass to pass** (`crate::engine` `scratch`, the memory contract's C1.3), each role at
/// the widest pass an engine of prompt passes of at most `chunk` rows runs, in bytes before page rounding: the row roles at
/// the widest pass ([`pass_rows`]: the prompt pass, or a batched step or verify call wider than it); the last normed rows and
/// the logits at the widest answer ([`PASS_ANSWER_ROWS`], a function of no seat count: under ABI 50 the word has no slope in
/// the seats); the tokens and the rotary table; the half copy of the widest product input. Entry `i` is the engine's role `i` up to the rotary table (`14`), then the half copy (`16`), then the split
/// attention's partials at their kept bound and a placeholder for the W8A8 scratch and the capture
/// ([`DENSE_PASS_SCRATCH_ROLES`]), each of which a pass that needs it wider cuts for itself alone. `None` for a shape with no heads or
/// sizes past sixty-four bits.
pub(crate) fn dense_pass_scratch_buffers(shape: &ModelShapeRepr, chunk: u64) -> Option<Vec<u64>> {
    let (hidden, ff, kv) = (shape.hidden, shape.feed_forward, shape.kv_elements);
    let head_width = hidden.checked_div(shape.query_heads)?;
    let pass = pass_rows(chunk);
    let rows = |elements: u64| elements.checked_mul(pass)?.checked_mul(4);
    let mut buffers = Vec::with_capacity(DENSE_PASS_SCRATCH_ROLES.len());
    for elements in [
        hidden, hidden, hidden, hidden, kv, kv, hidden, hidden, ff, ff, ff,
    ] {
        buffers.push(rows(elements)?);
    }
    buffers.push(hidden.checked_mul(PASS_ANSWER_ROWS)?.checked_mul(4)?);
    buffers.push(
        shape
            .vocabulary
            .checked_mul(PASS_ANSWER_ROWS)?
            .checked_mul(4)?,
    );
    buffers.push(pass.checked_mul(4)?);
    buffers.push(rows(head_width)?);
    buffers.push(hidden.max(ff).checked_mul(pass)?.checked_mul(2)?);
    // the split attention's partials at their kept bound, then the placeholders of the W8A8 scratch and the capture
    buffers.push(PASS_PARTIALS_KEPT_BYTES);
    buffers.extend([PASS_PLACEHOLDER_BYTES; 4]);
    debug_assert_eq!(buffers.len(), DENSE_PASS_SCRATCH_ROLES.len());
    Some(buffers)
}

/// **The dense engine's role of each entry of [`dense_pass_scratch_buffers`]**: the eleven row roles, the last normed rows,
/// the logits, the tokens, the rotary table, the half copy, then the partials (role `15`) and the placeholders of the
/// W8A8 scratch (`17` to `19`) and the capture (`20`).
pub(crate) const DENSE_PASS_SCRATCH_ROLES: [usize; 21] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 15, 17, 18, 19, 20,
];

/// **The block table's bytes for an id bound of `seats`** over a window of `positions`: a row of
/// the window's blocks and one slack entry an id, a `u32` an entry. One of the two terms of the
/// working set that grow with the id bound under one budget ([`PoolMode::OneBudget`]).
pub(crate) fn block_table_bytes(seats: u64, positions: u64) -> Option<u64> {
    positions
        .div_ceil(METAL_BLOCK_POSITIONS)
        .max(1)
        .checked_add(1)?
        .checked_mul(seats)?
        .checked_mul(4)
}

/// **The bytes of the two tables an id holds, for an id bound of `seats`**, each buffer in whole
/// `page`s: the block table over a window of `positions` ([`block_table_bytes`]) and the pick
/// buffers ([`pick_buffers`]). Under one budget ([`PoolMode::OneBudget`]) the dense and hybrid
/// engines' working set's only term that grows with the id bound: its answer at `seats` ids is its answer at one plus this at
/// `seats` less this at one.
#[cfg(test)]
pub(crate) fn id_bound_table_bytes(seats: u64, positions: u64, page: u64) -> Option<u64> {
    let picks: u64 = pick_buffers(seats)?
        .iter()
        .map(|bytes| charged(*bytes, page))
        .sum();
    Some(charged(block_table_bytes(seats, positions)?, page) + picks)
}

/// **The most rows one pass of an engine cut for `seats` seats picks on the device** (ABI group
/// 33): a batched step names each seat once, and a verify call holds at most
/// `SPECULATIVE_VERIFY_DEFAULT_ROWS` rows; a prompt chunk decides one row.
pub(crate) fn pick_rows_capacity(seats: u64) -> u64 {
    seats.max(tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS)
}

/// **The engine's two persistent pick buffers** (`pick_rows_f32`, `sample_rows_f32`, `judge_rows_f32`), allocated at
/// the cut: the list of the rows a pass picks (a word a row, then, from an eight-byte boundary, a
/// `SAMPLE_PARAMS_BYTES` record a row for the drawn ones and a `JUDGED_DRAFT_BYTES` one for the judged) and their records
/// (`PICK_RECORD_BYTES` a row).
pub(crate) fn pick_buffers(seats: u64) -> Option<[u64; 2]> {
    let rows = pick_rows_capacity(seats);
    let words = rows.checked_mul(4)?.checked_next_multiple_of(8)?;
    Some([
        words.checked_add(rows.checked_mul(
            (crate::shape::SAMPLE_PARAMS_BYTES + crate::shape::JUDGED_DRAFT_BYTES) as u64,
        )?)?,
        rows.checked_mul(crate::shape::PICK_RECORD_BYTES as u64)?,
    ])
}

/// **The placement ledger of a model on this backend's one memory** (group 16): the device's free
/// figure when it was opened and now, the arena and the bytes of it a disk tier streams, the
/// pool's caches, and everything this backend holds on the device. One memory holds the weights and
/// the cache, so nothing of either is in host memory; the derived figures follow the rules
/// `PlacementLedgerRepr::admit` holds them to, and there are no queues to retire, park or
/// freeze.
#[must_use]
pub(crate) fn ledger(
    card_before: u64,
    card_now: u64,
    (weights, weights_on_disk): (u64, u64),
    cache: u64,
    on_card_total: u64,
) -> tenta_device::plugin::repr::PlacementLedgerRepr {
    use tenta_device::plugin::repr::PlacementLedgerRepr as Ledger;
    let weights_on_card = weights.saturating_sub(weights_on_disk);
    let card_says = i64::try_from(i128::from(card_before) - i128::from(card_now)).unwrap_or(0);
    let unaccounted = i64::try_from(i128::from(card_says) - i128::from(on_card_total)).unwrap_or(0);
    let consistent = weights_on_card
        .checked_add(cache)
        .is_some_and(|named| named <= on_card_total);
    Ledger {
        struct_size: std::mem::size_of::<Ledger>(),
        card_before,
        card_now,
        weights,
        weights_on_card,
        weights_in_host: 0,
        cache,
        cache_on_card: cache,
        cache_in_host: 0,
        working: on_card_total
            .saturating_sub(weights_on_card)
            .saturating_sub(cache),
        host: 0,
        on_card_total,
        card_says,
        unaccounted,
        consistent: u32::from(consistent),
        reserved: 0,
        live_card: on_card_total,
        live_host: 0,
        parked_card: 0,
        parked_host: 0,
        parked_units: 0,
        quarantined_card: 0,
        quarantined_host: 0,
        quarantined_units: 0,
        kernel_owned_card: 0,
        kernel_owned_host: 0,
        retired_units: 0,
        blocking_queues: 0,
        queue_create_failures: 0,
        unrung_destroy_failures: 0,
        frozen_queues: 0,
        queue_quarantine_kind: Ledger::QUARANTINE_NONE,
        queue_quarantine_errno: 0,
        freeze_kind: Ledger::FREEZE_NONE,
        freeze_errno: 0,
        freeze_phase: 0,
        freeze_reserved: 0,
    }
}

/// **What a workspace's policy cut** (group 15, TF-P02-077 slice S2): how many seats, how many
/// positions each may reach, and how many blocks of [`METAL_BLOCK_POSITIONS`] the pool they share
/// holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SeatPlan {
    pub(crate) seats: usize,
    pub(crate) window: usize,
    pub(crate) pool_blocks: usize,
    /// The format the pool's key and value caches are cut in.
    pub(crate) cache: CacheKind,
    /// **A recurrent state of heads of 128 kept in `f32`, not half** (the Metal Stream program's bf16 activation road,
    /// ADR-0050 amendment of 2026-12-13: oMLX's state): every seat's record is cut, priced and stepped so; `false` keeps
    /// the half state every other road holds.
    pub(crate) recurrent_state_f32: bool,
    /// **`OneBudget(P)`**: the bytes of one budget over everything a request holds (ABI 50's
    /// `POOL_ONE_BUDGET`, [`pool_mode`]); `pool_blocks` is then the address range, not memory.
    /// `None` is every other pool kind's pool.
    pub(crate) budget: Option<u64>,
    /// **The cap on the model's own account of the device's budget** (ABI 52, `pool-accounting`'s `parameters[1]`, the
    /// model's `@budget`): its mapped bytes, pending grants and hold ahead never pass it; zero for none.
    pub(crate) account_cap: u64,
    /// **Who the pool's account of the device's ledger is** (the workspace, as the device numbers it): the owner key
    /// the account is opened with under one budget; zero names none (a test's pool, a pool of seats).
    pub(crate) owner: u64,
}

/// **A placement shape from the shape a manifest's metadata carries**, so the working-set words
/// are asked of the engine's own figures after a load as they were before it.
#[must_use]
pub(crate) fn shape_repr(shape: &tenta_core_types::ModelShape) -> ModelShapeRepr {
    let recurrence = shape.recurrence;
    ModelShapeRepr {
        struct_size: std::mem::size_of::<ModelShapeRepr>(),
        layers: shape.layers as u64,
        hidden: shape.hidden as u64,
        feed_forward: shape.feed_forward as u64,
        query_heads: shape.query_heads as u64,
        kv_heads: shape.kv_heads as u64,
        head_dim: shape.head_dim as u64,
        kv_elements: shape.kv_elements as u64,
        rotary_dim: shape.rotary_dim as u64,
        rope_base_bits: shape.rope_base.to_bits(),
        epsilon_bits: shape.epsilon.to_bits(),
        context: shape.context as u64,
        vocabulary: shape.vocabulary as u64,
        recurrence_present: u32::from(recurrence.is_some()),
        recurrence_reserved: 0,
        gdp: recurrence.and_then(|r| r.gdp).map_or([0; 4], |g| g.words()),
        recurrence_state: recurrence.map_or(0, |it| it.state as u64),
        recurrence_key_heads: recurrence.map_or(0, |it| it.key_heads as u64),
        recurrence_value_heads: recurrence.map_or(0, |it| it.value_heads as u64),
        recurrence_conv_kernel: recurrence.map_or(0, |it| it.conv_kernel as u64),
        recurrence_full_attention_interval: recurrence
            .map_or(0, |it| it.full_attention_interval as u64),
        moe: ::tenta_device::plugin::repr::MoeShapeRepr::of(shape.moe.as_ref()),
        stream: ::tenta_device::plugin::repr::StreamShapeRepr::of(shape.stream.as_ref()),
        kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::of(shape.kv_layout.as_ref()),
        suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
    }
}

/// **What a sealed model's workspace is cut into** (group 15, TF-P02-077 slice S2): the policy's
/// seats and window, and a pool sized by its kind —
///
/// - `whole`: every seat's whole window;
/// - `positions`: that many positions, in whole blocks, at most the whole;
/// - `fit to the device` or `fit to a budget`: what the one memory has left after the arena, less
///   the report's headroom and the engine's own buffers with every seat at one block (`working_set`
///   at [`METAL_BLOCK_POSITIONS`] positions: every seat's recurrent state among them, and those
///   blocks counted twice, which errs by a block a seat towards a smaller pool), in whole blocks,
///   at most the whole;
/// - `one budget` (ABI 50): the whole as an address range, under one budget of `pool_value` bytes
///   ([`SeatPlan::budget`]) that the dense and hybrid engines cut their caches within and draw every
///   record from. An encoder cuts its one input from the range (`encoder_layout::pass_pool_blocks`);
///   the speech, vision and voice engines keep their own seats' buffers as under every other kind.
///
/// `free` is the device's free figure read after the arena was placed; `None` refuses a fitted
/// pool rather than guessing it.
///
/// # Errors
///
/// `PlacementUnanswered` for a fitted pool with no free figure, a pool that fits no block, or
/// figures past sixty-four bits.
pub(crate) fn seat_plan(
    policy: &WorkspacePolicyRepr,
    shape: &ModelShapeRepr,
    free: Option<u64>,
    headroom: u64,
    page: u64,
    cache: CacheKind,
) -> AppleResult<SeatPlan> {
    let unanswered = AppleRefusal::PlacementUnanswered;
    let seats = u64::from(policy.seats).max(1);
    let window = policy.selected_context.max(1);
    let window_blocks = window.div_ceil(METAL_BLOCK_POSITIONS);
    let whole = seats
        .checked_mul(window_blocks)
        .ok_or(unanswered("a pool past sixty-four bits"))?;
    let (key_encoding, value_encoding) = cache.encodings();
    let blocks = kv_block_bytes(shape, key_encoding, value_encoding)?;
    let per_block = blocks
        .key_bytes_per_block
        .checked_add(blocks.value_bytes_per_block)
        .and_then(|bytes| bytes.checked_mul(blocks.cache_layers))
        .ok_or(unanswered("a pool block past sixty-four bits"))?;
    let fitted = |budget: u64| -> AppleResult<u64> {
        if crate::nano_price::is_nano(shape) {
            let room = budget.saturating_sub(headroom);
            return crate::nano_price::fitted_blocks(room, seats, page, window_blocks);
        }
        if let Some(family) = crate::encoder_layout::EncoderFamily::of(shape) {
            // **An encoder's caches hold one input whatever the seats** (`pass_pool_blocks`): the
            // budget holds its whole list, caches included, or no pool fits.
            // The positions of one input: the whole window where long inputs run as several passes and the budget
            // holds it, else one pass. It is one road either way: the engine runs the same passes over the pool it
            // is given, and the longest input it takes is what that pool holds (`EncoderEngine::longest_input`).
            let held = |positions: u64| -> AppleResult<bool> {
                let engine = engine_buffers(shape, seats, positions, policy.prefill_chunk_tokens)?
                    .into_iter()
                    .try_fold(0_u64, |total, bytes| {
                        total.checked_add(charged(bytes, page))
                    })
                    .ok_or(unanswered("encoder working size overflow"))?;
                Ok(budget.saturating_sub(headroom) >= engine)
            };
            let one_pass = window.min(crate::encoder_layout::MAX_ENCODER_POSITIONS as u64);
            return Ok(if held(window)? {
                crate::encoder_layout::pass_pool_blocks(family, window).min(whole)
            } else if held(one_pass)? {
                crate::encoder_layout::pass_pool_blocks(family, one_pass).min(whole)
            } else {
                0
            });
        }
        let engine = engine_buffers(
            shape,
            seats,
            METAL_BLOCK_POSITIONS,
            policy.prefill_chunk_tokens,
        )?
        .into_iter()
        .try_fold(0_u64, |sum, bytes| sum.checked_add(charged(bytes, page)))
        .ok_or(unanswered("working size overflow"))?;
        let room = budget.saturating_sub(headroom).saturating_sub(engine);
        Ok((room / per_block.max(1)).min(whole))
    };
    let pool = match policy.pool_kind {
        WorkspacePolicyRepr::POOL_WHOLE => whole,
        WorkspacePolicyRepr::POOL_POSITIONS => {
            policy.pool_value.div_ceil(METAL_BLOCK_POSITIONS).min(whole)
        }
        WorkspacePolicyRepr::POOL_FIT_DEVICE => {
            fitted(free.ok_or(unanswered("a fitted pool with no free figure"))?)?
        }
        WorkspacePolicyRepr::POOL_FIT_BUDGET => fitted(
            policy
                .pool_value
                .min(free.ok_or(unanswered("a fitted pool with no free figure"))?),
        )?,
        // **One budget `P`** (ABI 50): the pool's blocks are an address range, the whole window of
        // every id, and `P` is what backs them and every record a sequence holds (`budget` below).
        WorkspacePolicyRepr::POOL_ONE_BUDGET => whole,
        _ => {
            return Err(AppleRefusal::MalformedStruct(
                "WorkspacePolicyRepr: pool kind",
            ));
        }
    };
    // **A table past the shared ceiling is refused by `BlockTable::pooled`** (an entry the kernels
    // turn into a 32-bit offset): a fitted pool on a big-memory device (a 0.8B hybrid over half of
    // 128 GiB is 291,915 blocks) is cut to the largest pool the table can address, 2^17 blocks, two
    // million positions, in place of refusing the seal.
    let pool = pool.min(tenta_cache::capacity::BlockTable::MOST_ADDRESSABLE_BLOCKS as u64);
    if pool == 0 {
        return Err(unanswered(
            "the workspace's pool holds no block: the device has no room for one",
        ));
    }
    let size = |value: u64| usize::try_from(value).map_err(|_| AppleRefusal::OutOfRange);
    Ok(SeatPlan {
        seats: size(seats)?,
        window: size(window)?,
        pool_blocks: size(pool)?,
        cache,
        budget: (pool_mode(policy) == PoolMode::OneBudget).then_some(policy.pool_value),
        account_cap: 0,
        owner: 0,
        recurrent_state_f32: false,
    })
}

/// **The pool mode a workspace's policy names** (ABI 50): `POOL_ONE_BUDGET` is
/// [`PoolMode::OneBudget`], every other pool kind [`PoolMode::Seats`], whose answers are byte for
/// byte what they were.
#[must_use]
pub(crate) const fn pool_mode(policy: &WorkspacePolicyRepr) -> PoolMode {
    if policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET {
        PoolMode::OneBudget
    } else {
        PoolMode::Seats
    }
}

/// **A load's accounting is its workspace's** (ABI 50): the plan names `pool-accounting`
/// (`planned`, [`crate::precision::LoadPrecision::pool_mode`]) exactly when the policy's pool kind
/// is `POOL_ONE_BUDGET`. Checked where a plan is set and again when the engine is cut, so a load
/// that set no plan cannot be cut under one budget with the other accounting.
///
/// # Errors
///
/// `PrecisionRefused` (`INVALID`) for either mismatch.
pub(crate) fn accounting_is_the_workspaces(
    planned: PoolMode,
    policy: &WorkspacePolicyRepr,
) -> AppleResult<()> {
    if planned == pool_mode(policy) {
        return Ok(());
    }
    Err(AppleRefusal::PrecisionRefused(format!(
        "the plan {} the one-budget accounting (pool-accounting) and the workspace's pool kind is {}",
        if planned == PoolMode::OneBudget {
            "names"
        } else {
            "does not name"
        },
        policy.pool_kind
    )))
}

/// **One seat's figures and its pool's, read at one instant** (group 15's `get_seat_capacity`
/// and group 16's words): what the engine answers the executor with, on every platform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SeatFigures {
    /// Positions the seat holds: where its next step stands.
    pub(crate) held_positions: u64,
    pub(crate) held_blocks: u64,
    pub(crate) pool_blocks: u64,
    pub(crate) free_blocks: u64,
    /// What the pool's key and value caches occupy, over every layer.
    pub(crate) cache_bytes: u64,
    /// The device time of the seat's last step in nanoseconds, or `u64::MAX` before its first.
    pub(crate) occupancy: u64,
    /// Whether a step may start before where the seat stands: a dense seat rewinds; a recurrent
    /// one starts at zero or where it stands.
    pub(crate) rewinds: bool,
}

/// **The widths one pass of the hybrid engine (`crate::hybrid`) is sized by**, read from a plan's
/// shape when the engine is cut, or from the placement word's shape before any load. One type for
/// both, so the working set this module predicts is the engine's own arithmetic.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HybridWidths {
    pub(crate) hidden: usize,
    pub(crate) feed_forward: usize,
    pub(crate) query_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) rotary_dim: usize,
    /// Whether `attn_q` answers `[query | gate]` per head (the hybrids) or the query alone.
    pub(crate) gated: bool,
    pub(crate) key_heads: usize,
    pub(crate) value_heads: usize,
    pub(crate) state: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) vocabulary: usize,
}

impl HybridWidths {
    pub(crate) const fn query_rows(&self) -> usize {
        let rows = self.query_heads * self.head_dim;
        if self.gated { 2 * rows } else { rows }
    }

    pub(crate) const fn kv(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub(crate) const fn attended(&self) -> usize {
        self.query_heads * self.head_dim
    }

    /// Query, key and value blocks of one recurrent row: the convolution's channels.
    pub(crate) const fn channels(&self) -> usize {
        (2 * self.key_heads + self.value_heads) * self.state
    }

    /// Value heads by the state width: the recurrence's output row.
    pub(crate) const fn inner(&self) -> usize {
        self.value_heads * self.state
    }

    /// One recurrent layer's state: a square of the state width per value head.
    pub(crate) const fn state_elements(&self) -> usize {
        self.value_heads * self.state * self.state
    }

    /// The convolution window carried across calls: `conv_kernel - 1` rows of every channel.
    pub(crate) const fn window_elements(&self) -> usize {
        self.conv_kernel.saturating_sub(1) * self.channels()
    }
}

/// Whether a recurrent state of heads this wide is kept in half: the one rule the kernels and the
/// placement figures share.
#[must_use]
pub(crate) const fn recurrent_state_is_half(width: u32) -> bool {
    width == 128
}

/// The buffers one hybrid pass allocates by role, each `elements * tokens` of its row.
pub(crate) const HYBRID_PASS_ROLES: usize = 21;

/// **Elements per token of each hybrid pass buffer**, in the slot order `crate::hybrid` names them:
/// the hidden state and its spare, the normed row, the projected row; the attention's query
/// projection, key, value, normalised query and key, and its output; the recurrence's mixed and
/// convolved rows, `z`, alpha, beta, the rule's output, its norm and its gated form; the
/// feed-forward's gate, up and activation.
pub(crate) const fn hybrid_pass_rows(widths: &HybridWidths) -> [usize; HYBRID_PASS_ROLES] {
    let (hidden, ff, inner, channels) = (
        widths.hidden,
        widths.feed_forward,
        widths.inner(),
        widths.channels(),
    );
    [
        hidden,
        hidden,
        hidden,
        hidden,
        widths.query_rows(),
        widths.kv(),
        widths.kv(),
        widths.attended(),
        widths.kv(),
        widths.attended(),
        channels,
        channels,
        inner,
        widths.value_heads,
        widths.value_heads,
        inner,
        inner,
        inner,
        ff,
        ff,
        ff,
    ]
}

/// **The hybrid's vector arena length for a shape**: per attention layer its two norms and the
/// query and key head norms; per recurrent layer its two norms, the head norm, the convolution taps
/// of every channel, the decay scales and step biases; and the output norm. The AMD engine's
/// `mixed_vector_elements`, the same count.
pub(crate) const fn hybrid_vector_elements(
    widths: &HybridWidths,
    layers: usize,
    attention_layers: usize,
) -> usize {
    let full = 2 * widths.hidden + 2 * widths.head_dim;
    let recurrent = 2 * widths.hidden
        + widths.state
        + widths.conv_kernel * widths.channels()
        + 2 * widths.value_heads;
    attention_layers * full + layers.saturating_sub(attention_layers) * recurrent + widths.hidden
}

/// **The recurrent buffers one seat's state is made of**: per recurrent layer its state (in half
/// where the kernels keep it so, `recurrent_state_is_half`, and `f32` under `state_f32`) and its convolution window, in
/// bytes.
/// The hybrid engine holds one resident set from the cut and cuts one set a seat at `acquire_seat`
/// for every seat past the first that owns state (81,395,712 bytes a seat on the Qwen 3.8 27B).
pub(crate) fn hybrid_seat_state_buffers(
    widths: &HybridWidths,
    recurrent_layers: u64,
    state_f32: bool,
) -> Option<Vec<u64>> {
    let word = |elements: usize| u64::try_from(elements).ok()?.checked_mul(4);
    let state_bytes = if !state_f32 && recurrent_state_is_half(u32::try_from(widths.state).ok()?) {
        u64::try_from(widths.state_elements())
            .ok()?
            .checked_mul(2)?
    } else {
        word(widths.state_elements())?
    };
    let window = word(widths.window_elements())?;
    let mut buffers = Vec::new();
    for _ in 0..recurrent_layers {
        buffers.extend([state_bytes, window]);
    }
    Some(buffers)
}

/// The most rows one seat's verify pass takes on the dense and the hybrid engine (ABI 20
/// `SPECULATIVE_VERIFY_MAX_TOKENS`).
pub(crate) const VERIFY_MAX_ROWS: usize = 32;

/// **The most rows one batched step carries**: the serving driver's pass bound, its internal slot ceiling (ADR-0057, 128;
/// `tenta serve ... pass_bound=128 pass_bound_stop=internal-ceiling`), the widest answer a step reads back.
pub(crate) const BATCHED_STEP_MOST_ROWS: u64 = 128;

/// **The widest answer a pass reads back**: a batched step of every seat it carries ([`BATCHED_STEP_MOST_ROWS`]) or a verify
/// call's rows, whatever the prompt pass, a function of no seat count (ABI 50: under one budget the word has no slope in the
/// seats). The pass scratch's last normed rows and logits are cut for it.
pub(crate) const PASS_ANSWER_ROWS: u64 = {
    let verify_rows = tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS;
    if BATCHED_STEP_MOST_ROWS > verify_rows {
        BATCHED_STEP_MOST_ROWS
    } else {
        verify_rows
    }
};

/// **The most rows a pass of an engine whose prompt passes are at most `chunk` rows carries**: a prompt pass, or a batched
/// step or verify call of up to [`PASS_ANSWER_ROWS`] rows, which the serving driver bounds by its slot ceiling and not by
/// the prompt pass (an operator choice, multiples of 16 up to 512). The pass scratch's row roles are cut for it.
pub(crate) const fn pass_rows(chunk: u64) -> u64 {
    if chunk > PASS_ANSWER_ROWS {
        chunk
    } else {
        PASS_ANSWER_ROWS
    }
}

/// **What a seat's verify pass takes on the hybrid engine, at most**: a checkpoint of its recurrent state and window
/// (`crate::hybrid::HybridEngine::verify_buffers`, the shadow, kept as a spare after its commit), then for each recurrent
/// layer the pass's convolution input rows and its two gate rows, `VERIFY_MAX_ROWS` rows of each. Those replay rows are
/// one verify call's, cut for its rows and given back with its last commit (`crate::hybrid` `VerifySaves`); priced here a
/// seat at the most a seat verifies, a bound the seats' pool kind keeps (under one budget both are records of `P`).
pub(crate) fn hybrid_verify_buffers(
    widths: &HybridWidths,
    recurrent_layers: u64,
    state_f32: bool,
) -> Option<Vec<u64>> {
    let rows = |elements: usize| {
        u64::try_from(VERIFY_MAX_ROWS.checked_mul(elements)?)
            .ok()?
            .checked_mul(4)
    };
    let mut buffers = hybrid_seat_state_buffers(widths, recurrent_layers, state_f32)?;
    for _ in 0..recurrent_layers {
        buffers.extend([
            rows(widths.channels())?,
            rows(widths.value_heads)?,
            rows(widths.value_heads)?,
        ]);
    }
    Some(buffers)
}

/// **The records one seat takes from the one byte budget `P` on the hybrid engine, as the engine cuts them** (the host's floor
/// of one budget reads them, the coordinator's ruling of 2026-11-21: a backend's own figure in place of the host's f32
/// estimate, which priced the 27B's 226 MB at 379 MB): the seat's state (in half where the kernels keep it so, in `f32`
/// under `state_f32`, the Stream program's bf16 road, ADR-0050 amendment of 2026-12-13) and window, and on a routed-stream
/// shape the Stream program's own recurrent places (each sparse-attention layer's ring and the n-gram history,
/// [`stream_seat_places`]); then where the model `verifies` its checkpoint (a copy of that whole set) and replay rows
/// ([`hybrid_verify_buffers`], and the Stream program's index and n-gram rows), each buffer in bytes before the
/// allocator's rounding. `None` for a shape without a recurrence.
#[must_use]
pub fn one_budget_seat_record_buffers(
    shape: &ModelShapeRepr,
    verifies: bool,
    state_f32: bool,
) -> Option<Vec<u64>> {
    // NemoChonk Nano's engine verifies nothing, and its state has one width
    if crate::nano_price::is_nano(shape) {
        return Some(crate::nano_price::state_buffers());
    }
    let (widths, attention_layers) = hybrid_widths_of(shape)?;
    let recurrent_layers = shape.layers.checked_sub(attention_layers)?;
    let (places, replay) = stream_seat_places(shape, attention_layers)?;
    let mut buffers = hybrid_seat_state_buffers(&widths, recurrent_layers, state_f32)?;
    buffers.extend(places.iter().copied());
    if verifies {
        buffers.extend(hybrid_verify_buffers(&widths, recurrent_layers, state_f32)?);
        buffers.extend(places);
        buffers.extend(replay);
    }
    Some(buffers)
}

/// **A routed-stream seat's own recurrent places and replay rows** (the Metal Stream program, `crate::hybrid::stream`), each
/// buffer in bytes: the places, each sparse-attention layer's ring of its open indexer block's raw keys (`index_block`
/// keys of `index_head_dim` `f32` values) and the n-gram convolution's history (`(table_conv_kernel - 1) ·
/// table_conv_dilation` stream rows of `branches · hidden` `f32` values), which the engine cuts in a seat's state record
/// and copies into its checkpoint; and the replay rows of a verify call of [`VERIFY_MAX_ROWS`] rows, each attention layer's
/// projected index row (`(index_heads + 1) · index_head_dim` values) and the n-gram layer's normed stream row. Both empty
/// for a shape without a stream.
fn stream_seat_places(
    shape: &ModelShapeRepr,
    attention_layers: u64,
) -> Option<(Vec<u64>, Vec<u64>)> {
    let stream = &shape.stream;
    if stream.stream_present == 0 {
        return Some((Vec::new(), Vec::new()));
    }
    let layers = usize::try_from(attention_layers).ok()?;
    let rows = u64::try_from(VERIFY_MAX_ROWS).ok()?;
    let stream_row = stream.branches.checked_mul(shape.hidden)?.checked_mul(4)?;
    let ring = stream
        .index_block
        .checked_mul(stream.index_head_dim)?
        .checked_mul(4)?;
    let history = stream
        .table_conv_kernel
        .checked_sub(1)?
        .checked_mul(stream.table_conv_dilation)?
        .checked_mul(stream_row)?;
    let projected = stream
        .index_heads
        .checked_add(1)?
        .checked_mul(stream.index_head_dim)?
        .checked_mul(4)?
        .checked_mul(rows)?;
    let mut places = vec![ring; layers];
    places.push(history);
    let mut replay = vec![projected; layers];
    replay.push(stream_row.checked_mul(rows)?);
    Some((places, replay))
}

/// **Every buffer the hybrid engine allocates for `seats` seats of `positions` positions and passes
/// of at most `chunk` tokens**, in bytes before page rounding: what `crate::hybrid::HybridEngine`
/// allocates when it is cut (per attention layer a key and a value cache over the pool cut whole,
/// per recurrent layer one resident state and window, the others cut as seats are taken; the vector
/// arena; every seat's row of the block table; the two pick buffers) and what one pass allocates
/// while it runs. A role the shape does not have still
/// takes the allocator's floor of one word.
pub(crate) fn hybrid_engine_buffers(
    widths: &HybridWidths,
    (layers, attention_layers): (u64, u64),
    seats: u64,
    positions: u64,
    chunk: u64,
) -> Option<Vec<u64>> {
    let word = |elements: usize| u64::try_from(elements).ok()?.checked_mul(4);
    let recurrent_layers = layers.checked_sub(attention_layers)?;
    let blocks = positions.div_ceil(METAL_BLOCK_POSITIONS).max(1);
    let cache = u64::try_from(widths.kv())
        .ok()?
        .checked_mul(METAL_BLOCK_POSITIONS)?
        .checked_mul(blocks)?
        .checked_mul(seats)?
        .checked_mul(2)?;
    let mut buffers = Vec::new();
    for _ in 0..attention_layers {
        buffers.extend([cache, cache]);
    }
    // **One resident set of recurrent buffers**: the engine cuts a seat's own state when the seat is
    // taken (`acquire_seat`, `crate::hybrid::HybridEngine::own_state`); the working set prices the
    // other seats' states apart ([`hybrid_seat_state_buffers`], [`working_set`]).
    buffers.extend(hybrid_seat_state_buffers(widths, recurrent_layers, false)?);
    buffers.push(word(hybrid_vector_elements(
        widths,
        usize::try_from(layers).ok()?,
        usize::try_from(attention_layers).ok()?,
    ))?);
    // Every id's row of the block table, one entry of slack each (`tenta_cache::BlockTable`).
    buffers.push(block_table_bytes(seats, positions)?);
    buffers.extend(pick_buffers(seats)?);
    buffers.extend(hybrid_pass_scratch_buffers(widths, chunk)?);
    buffers.extend(hybrid_cut_buffers(widths, recurrent_layers, chunk)?);
    Some(buffers)
}

/// **The bytes of the rows a cut prompt pass keeps between two of its segments** (ABI 80): one row role of the hidden width
/// at the widest pass an engine of prompt passes of at most `chunk` rows runs.
pub(crate) fn cut_rows_bytes(widths: &HybridWidths, chunk: u64) -> Option<u64> {
    u64::try_from(widths.hidden)
        .ok()?
        .checked_mul(4)?
        .checked_mul(pass_rows(chunk))
}

/// **What a prompt pass cut at a layer's end keeps beside the pass scratch** (ABI 80, `crate::hybrid::cut::PassCuts`), in
/// bytes before page rounding: the two spares its kept rows trade places with and the one record a lone chunk's pass walks
/// in place of its seat's own ([`hybrid_seat_state_buffers`]).
pub(crate) fn hybrid_cut_buffers(
    widths: &HybridWidths,
    recurrent_layers: u64,
    chunk: u64,
) -> Option<Vec<u64>> {
    let rows = cut_rows_bytes(widths, chunk)?;
    let mut buffers = vec![rows, rows];
    buffers.extend(hybrid_seat_state_buffers(widths, recurrent_layers, false)?);
    Some(buffers)
}

/// **The hybrid pass's scratch, kept from pass to pass** (`crate::hybrid` `scratch`, the memory contract's C1.3), each role
/// at the widest pass an engine of prompt passes of at most `chunk` rows runs ([`pass_rows`], [`PASS_ANSWER_ROWS`]), in bytes
/// before page rounding: what [`hybrid_engine_buffers`] prices for it. A drafter that borrows a role and needs it wider is charged the difference with its own part
/// (`crate::dspine::dspine_lent_growth_bytes`).
pub(crate) fn hybrid_pass_scratch_buffers(widths: &HybridWidths, chunk: u64) -> Option<Vec<u64>> {
    // the row roles at the widest pass; the last normed rows and the logits at the widest answer, a verify
    // call's rows or a batched step of every seat; the tokens and the rotary table; the half copy of the widest product
    // input; the post-norm rows the MTP head follows; the split attention's partials up to their kept bound; a placeholder
    // for the capture, the W8A8 scratch and the image rows, each of which a pass that uses it cuts for itself alone.
    let word = |elements: usize| u64::try_from(elements).ok()?.checked_mul(4);
    let pass = pass_rows(chunk);
    let mut buffers = Vec::new();
    for elements in hybrid_pass_rows(widths) {
        buffers.push(word(elements)?.checked_mul(pass)?.max(4));
    }
    buffers.push(word(widths.hidden)?.checked_mul(PASS_ANSWER_ROWS)?);
    buffers.push(word(widths.vocabulary)?.checked_mul(PASS_ANSWER_ROWS)?);
    buffers.push(pass.checked_mul(4)?);
    buffers.push(word(widths.rotary_dim)?.checked_mul(pass)?);
    let widest = widths
        .hidden
        .max(widths.feed_forward)
        .max(widths.inner())
        .max(widths.query_heads * widths.head_dim);
    buffers.push(
        u64::try_from(widest)
            .ok()?
            .checked_mul(2)?
            .checked_mul(pass)?,
    );
    buffers.push(word(widths.hidden)?.checked_mul(pass)?);
    // the split attention's partials at their kept bound, then the placeholders of the capture, the W8A8 scratch and
    // the image rows
    buffers.push(PASS_PARTIALS_KEPT_BYTES);
    buffers.extend([PASS_PLACEHOLDER_BYTES; 6]);
    Some(buffers)
}

/// **The hybrid widths of a placement shape that declares a recurrence**, with the attention
/// layers its interval implies; `None` for a shape without one or with widths past a word.
fn hybrid_widths_of(shape: &ModelShapeRepr) -> Option<(HybridWidths, u64)> {
    if shape.gdp != [0; 4] {
        return None;
    }
    if shape.recurrence_present == 0 || shape.recurrence_full_attention_interval == 0 {
        return None;
    }
    let size = |value: u64| usize::try_from(value).ok();
    Some((
        HybridWidths {
            hidden: size(shape.hidden)?,
            feed_forward: size(shape.feed_forward)?,
            query_heads: size(shape.query_heads)?,
            kv_heads: size(shape.kv_heads)?,
            head_dim: size(shape.head_dim)?,
            rotary_dim: size(shape.rotary_dim)?,
            gated: true,
            key_heads: size(shape.recurrence_key_heads)?,
            value_heads: size(shape.recurrence_value_heads)?,
            state: size(shape.recurrence_state)?,
            conv_kernel: size(shape.recurrence_conv_kernel)?,
            vocabulary: size(shape.vocabulary)?,
        },
        shape.layers / shape.recurrence_full_attention_interval,
    ))
}

/// **The working set of the Metal engine for a shape under `mode`** (ADR-0039 group 18; ABI 50's
/// accounting: [`PoolMode::Seats`] for every pool kind but `POOL_ONE_BUDGET`): `seats` ids of `positions`
/// positions over a pool cut whole, passes of at most `chunk` tokens, every buffer
/// [`engine_buffers`] names outside its KV cache, charged in whole pages, as `alloc` charges it.
/// Under [`PoolMode::Seats`] the hybrid engine also prices the states of the seats past the first
/// ([`hybrid_seat_state_buffers`]) and every seat's verify checkpoint ([`hybrid_verify_buffers`]),
/// a slope a seat. Under [`PoolMode::OneBudget`] both are records of the pool's one budget (a
/// state charged at `acquire_seat`, `get_seat_supply`'s `seat_acquire_bytes`; a checkpoint held
/// from a seat's verify to its commit), and so is the one resident set of recurrent buffers the engine
/// cuts with its caches (`crate::hybrid::HybridEngine::new`), so nothing grows with `seats` but the two
/// tables an id holds, priced by name (`id_bound_table_bytes`: the block table and the pick buffers).
///
/// **Its parts** (ABI 51, the memory contract's C6): `pass_scratch_bytes` is the pass's kept scratch (the
/// engine's [`dense_pass_scratch_buffers`], [`hybrid_pass_scratch_buffers`], an encoder's pass buffers),
/// which the engine cuts with its caches; `code_bytes` the tables (the block table and the pick buffers, an
/// id bound's) and the vector arena or norms the engine uploads from the plan; no graph or exchange. Under
/// [`PoolMode::OneBudget`] the parts are the whole charge; under [`PoolMode::Seats`] the hybrid engine's
/// states and checkpoints, which are no part, are what the host prints as `unattributed`.
///
/// # Errors
///
/// What [`engine_buffers`] refuses: no seat, and sizes past sixty-four bits.
pub fn working_set(
    mode: PoolMode,
    shape: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk: u64,
    page: u64,
) -> AppleResult<WorkingSetRepr> {
    working_set_and_parts(mode, shape, seats, positions, chunk, page).map(|(priced, _)| priced)
}

/// **The buffers of the post-norm encoder** (profile kind 15, `crate::post_norm`), in the order it allocates them: the
/// sixteen bytes that stand in for the arena, the vectors it copies out of the constants (`(layers (9 hidden +
/// feed_forward) + 2 hidden)` values: each layer's four attention biases, its two norms, its two feed-forward biases,
/// and the embedding norm), and one pass's rows: `rows` and the 32 a sequence's last attention tile reads past them
/// (query, key and value rows the pass never writes, which the kernel leaves out of every live sum), rounded up to the
/// product's tile of 64, for the residual stream, the sum a norm reads, the query, key and value rows and the
/// attention's context (six of `hidden` values) and the feed-forward's wide rows (`feed_forward` values); the row map of
/// two words a row; and the attention's tiles, at most one a row, of four words. `None` past sixty-four bits.
#[must_use]
pub fn post_norm_buffers(
    hidden: u64,
    feed_forward: u64,
    layers: u64,
    rows: u64,
) -> Option<[u64; 11]> {
    let vectors = layers
        .checked_mul(hidden.checked_mul(9)?.checked_add(feed_forward)?)?
        .checked_add(hidden.checked_mul(2)?)?
        .checked_mul(4)?;
    let tiled = rows.checked_add(32)?.checked_next_multiple_of(64)?;
    let narrow = tiled.checked_mul(hidden)?.checked_mul(4)?;
    let wide = tiled.checked_mul(feed_forward)?.checked_mul(4)?;
    let map = rows.checked_mul(8)?;
    let tiles = rows.checked_mul(16)?;
    Some([
        16, vectors, narrow, narrow, narrow, narrow, narrow, narrow, wide, map, tiles,
    ])
}

/// **The working set of the post-norm encoder at a window of `window` tokens, for `seats` seats**:
/// [`post_norm_buffers`] at `tenta_execution_artifact::post_norm_pass_rows`, the vectors and the seats' table (a seat holds no position:
/// [`block_table_bytes`] at one) as code, the rest as the pass's kept scratch, each buffer charged in whole pages; the
/// same under either accounting.
///
/// # Errors
///
/// Sizes past sixty-four bits.
pub fn post_norm_working_set(
    shape: &ModelShapeRepr,
    seats: u64,
    window: u64,
    page: u64,
) -> AppleResult<WorkingSetRepr> {
    let past = || AppleRefusal::PlacementUnanswered("a working set past sixty-four bits");
    let rows = tenta_execution_artifact::post_norm_pass_rows(
        usize::try_from(window)
            .map_err(|_| AppleRefusal::PlacementUnanswered("a window past the host's width"))?,
    ) as u64;
    let buffers =
        post_norm_buffers(shape.hidden, shape.feed_forward, shape.layers, rows).ok_or_else(past)?;
    let table = block_table_bytes(seats, 1).ok_or_else(past)?.max(4);
    let parts = tenta_pool_runtime::WorkingParts {
        code: vec![buffers[1], table],
        pass_scratch: [&buffers[..1], &buffers[2..]].concat(),
        ..tenta_pool_runtime::WorkingParts::default()
    };
    let mut priced = tenta_pool_runtime::price(
        &parts,
        tenta_pool_runtime::Pricing::charge(&ApplePricing::at_page(page)),
    )?;
    priced.bytes = buffers
        .iter()
        .try_fold(table, |sum, bytes| sum.checked_add(*bytes))
        .ok_or_else(past)?;
    Ok(priced)
}

/// **What the Metal Stream program holds in place of the hybrid list's vector arena and pass scratch** (schedule class 5,
/// `crate::hybrid::stream`): its landed vector arena (the plan's values, `f32`), its kernels' code
/// ([`crate::stream_program::STREAM_KERNEL_CODE_BYTES`]) and its pass's kept scratch, each role a buffer
/// ([`crate::stream_program::stream_pass_scratch_buffers`]). The engine cuts no hybrid pass scratch beside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StreamHeld {
    pub(crate) vector_bytes: u64,
    pub(crate) kernel_code_bytes: u64,
    pub(crate) pass_scratch: Vec<u64>,
}

/// **The working set of a routed-stream image** (schedule class 5): [`working_set`]'s hybrid list for its shape with
/// `held`'s vector arena and pass scratch in place of the hybrid engine's, priced into the same parts.
///
/// # Errors
///
/// What [`working_set`] refuses, and a shape that is not a recurrent one.
pub(crate) fn stream_working_set(
    mode: PoolMode,
    shape: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk: u64,
    page: u64,
    held: &StreamHeld,
) -> AppleResult<WorkingSetRepr> {
    working_set_and_parts_of(mode, shape, seats, positions, chunk, page, Some(held))
        .map(|(priced, _)| priced)
}

/// [`working_set`] and the parts the shared model priced it from (the whole charge under [`PoolMode::OneBudget`]).
fn working_set_and_parts(
    mode: PoolMode,
    shape: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk: u64,
    page: u64,
) -> AppleResult<(WorkingSetRepr, tenta_pool_runtime::WorkingParts)> {
    working_set_and_parts_of(mode, shape, seats, positions, chunk, page, None)
}

/// [`working_set_and_parts`], a routed-stream image's [`StreamHeld`] in place of the hybrid list's vector arena and pass
/// scratch where one is given.
fn working_set_and_parts_of(
    mode: PoolMode,
    shape: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk: u64,
    page: u64,
    stream: Option<&StreamHeld>,
) -> AppleResult<(WorkingSetRepr, tenta_pool_runtime::WorkingParts)> {
    if crate::nano_price::is_nano(shape) {
        return crate::nano_price::working_set(
            mode,
            seats,
            page,
            crate::nano_price::PromptUnits::Exact,
        );
    }
    let past_sixty_four =
        || AppleRefusal::PlacementUnanswered("a working set past sixty-four bits");
    let mut buffers = engine_buffers(shape, seats, positions, chunk)?;
    let cache_layers = kv_block_bytes(
        shape,
        KvBlockBytesRepr::ENCODING_FP16,
        KvBlockBytesRepr::ENCODING_FP16,
    )?
    .cache_layers;
    // a Gemma 4 text shape's list holds its caches first, a keys and a values buffer a lane slot (its pool laid out by
    // lanes, `gemma4_engine_buffers`)
    let gemma_of =
        crate::placement::program_block_of(shape).map_err(AppleRefusal::PlacementUnanswered)?;
    let gemma_slots = gemma_of.as_ref().map(|(honest, _)| {
        tenta_pool_runtime::KvRows::of(honest).map_or(0, |rows| rows.lanes().width() as u64)
    });
    let gemma = gemma_of.map(|(_, block)| block);
    let encoder = crate::encoder_layout::EncoderFamily::of(shape);
    let hybrid = shape.recurrence_present != 0 && encoder.is_none();
    let dense = shape.recurrence_present == 0 && encoder.is_none() && gemma.is_none();
    let hybrid_widths = if hybrid {
        Some(hybrid_widths_of(shape).ok_or_else(past_sixty_four)?)
    } else {
        None
    };
    // the one resident set of recurrent buffers, after the attention caches in the hybrid list
    let resident = hybrid_widths.as_ref().map_or(0, |(_, attention_layers)| {
        2 * shape.layers.saturating_sub(*attention_layers)
    });
    // **a routed-stream image's own vector arena and pass scratch** in place of the hybrid list's (its vector arena right
    // after the resident set, its pass scratch closing the list)
    let hybrid_scratch_len = |(widths, attention_layers): &(HybridWidths, u64)| {
        let recurrent = shape.layers.checked_sub(*attention_layers);
        hybrid_pass_scratch_buffers(widths, chunk)
            .zip(recurrent.and_then(|layers| hybrid_cut_buffers(widths, layers, chunk)))
            .map(|(scratch, cut)| scratch.len() + cut.len())
            .ok_or_else(past_sixty_four)
    };
    if let Some(held) = stream {
        let hybrid = hybrid_widths
            .as_ref()
            .ok_or(AppleRefusal::PlacementUnanswered(
                "a routed-stream image of no recurrence",
            ))?;
        let vector_at =
            usize::try_from(cache_layers * 2 + resident).map_err(|_| past_sixty_four())?;
        let scratch_at = buffers
            .len()
            .checked_sub(hybrid_scratch_len(hybrid)?)
            .filter(|at| *at > vector_at)
            .ok_or_else(past_sixty_four)?;
        buffers.truncate(scratch_at);
        buffers[vector_at] = held.vector_bytes;
        // the kernels' code is code, the last entry before the pass's kept scratch
        buffers.push(held.kernel_code_bytes);
        buffers.extend(held.pass_scratch.iter().copied());
    }
    let working: Vec<u64> = buffers
        .into_iter()
        .enumerate()
        .filter_map(|(index, bytes)| {
            let index = index as u64;
            let cache = if dense {
                index < cache_layers * 4 && index % 4 < 2
            } else if let Some(slots) = gemma_slots {
                index < slots * 2
            } else {
                index < cache_layers * 2
            };
            // under one budget the resident set is a record of `P`, as every seat's own is
            let record = mode == PoolMode::OneBudget
                && hybrid
                && (cache_layers * 2..cache_layers * 2 + resident).contains(&index);
            (!cache && !record).then_some(bytes)
        })
        .collect();
    // what the buffers take on the device, each in whole pages as Metal allocates it, and their bytes
    let sum = |buffers: &[u64]| {
        buffers
            .iter()
            .try_fold(0_u64, |sum, bytes| sum.checked_add(charged(*bytes, page)))
            .ok_or_else(past_sixty_four)
    };
    let raw = |buffers: &[u64]| {
        buffers
            .iter()
            .try_fold(0_u64, |sum, bytes| sum.checked_add(*bytes))
            .ok_or_else(past_sixty_four)
    };
    let gemma_spares = match &gemma {
        Some(block) => gemma4_cut_spare_buffers(block, chunk)
            .ok_or_else(past_sixty_four)?
            .len(),
        None => 0,
    };
    // the pass's kept scratch closes every engine's list
    let pass_len = match (&hybrid_widths, encoder) {
        (Some(_), _) if stream.is_some() => stream.map_or(0, |held| held.pass_scratch.len()),
        (Some(hybrid), _) => hybrid_scratch_len(hybrid)?,
        (None, Some(family)) => family
            .pass_bytes(
                usize::try_from(positions.min(crate::encoder_layout::MAX_ENCODER_POSITIONS as u64))
                    .map_err(|_| past_sixty_four())?,
            )
            .ok_or_else(past_sixty_four)?
            .len(),
        // (with the spares of a cut pass's kept rows after the roles)
        (None, None) if gemma.is_some() => GEMMA4_PASS_SCRATCH_ROLES.len() + gemma_spares,
        (None, None) => {
            let spares =
                dense_cut_spare_buffers(shape.hidden, chunk).ok_or_else(past_sixty_four)?;
            DENSE_PASS_SCRATCH_ROLES.len() + spares.len()
        }
    };
    let tables_from = if mode == PoolMode::Seats && hybrid {
        usize::try_from(resident).map_err(|_| past_sixty_four())?
    } else {
        0
    };
    let tables_to = working
        .len()
        .checked_sub(pass_len)
        .filter(|end| *end >= tables_from)
        .ok_or_else(past_sixty_four)?;
    // **the parts the one shared model prices** (ADR-0069 step 7, `tenta_pool_runtime::price`): the tables and the
    // uploaded vectors or norms as code, the pass's kept scratch, every allocation its own entry, charged in whole pages
    let parts = tenta_pool_runtime::WorkingParts {
        code: working[tables_from..tables_to].to_vec(),
        pass_scratch: working[tables_to..].to_vec(),
        ..tenta_pool_runtime::WorkingParts::default()
    };
    let mut priced = tenta_pool_runtime::price(
        &parts,
        tenta_pool_runtime::Pricing::charge(&ApplePricing::at_page(page)),
    )?;
    // **`bytes` is what the buffers hold, unrounded** (the shared model's is each part page-aligned, which with no
    // granule past the page is `budgeted` itself, and the host would then charge `bytes` and a granule an allocation
    // where this backend's charge is `budgeted`, the C6 rule: the review of the adoption)
    priced.bytes = raw(&working)?;
    if mode == PoolMode::OneBudget {
        return Ok((priced, parts));
    }
    // **under a pool of seats the hybrid engine's resident set and its seats' states and checkpoints are no part** (the
    // host prints them as `unattributed`): charged beside the parts, as before
    let resident = &working[..tables_from];
    let mut budgeted = priced
        .budgeted
        .checked_add(sum(resident)?)
        .ok_or_else(past_sixty_four)?;
    let mut bytes = priced.bytes;
    let mut allocations = priced
        .allocations
        .checked_add(resident.len() as u64)
        .ok_or_else(past_sixty_four)?;
    // **Every seat past the first cuts its own recurrent state at `acquire_seat`** (TF-P02-104, the
    // ABI 41 audit of 2026-11-12): the working set prices `seats - 1` of them, a slope a seat, so the
    // pool is cut beside them and the host's seat probe charges nothing twice (it subtracts what one
    // more slot's working set already prices).
    if mode == PoolMode::Seats
        && let Some((widths, attention_layers)) = &hybrid_widths
    {
        let recurrent_layers = shape
            .layers
            .checked_sub(*attention_layers)
            .ok_or_else(past_sixty_four)?;
        let states = hybrid_seat_state_buffers(widths, recurrent_layers, false)
            .ok_or_else(past_sixty_four)?;
        // **Every seat that verifies keeps a checkpoint of its own** (`hybrid_verify_buffers`), the
        // first included, priced as a slope a seat as AMD prices its verify shadows: the bytes are
        // held from a seat's first verify until it is retired.
        let verify =
            hybrid_verify_buffers(widths, recurrent_layers, false).ok_or_else(past_sixty_four)?;
        let slope = |total: u64, a_seat: u64, a_verify: u64| {
            a_seat
                .checked_mul(seats.saturating_sub(1))
                .and_then(|states| total.checked_add(states))
                .and_then(|total| a_verify.checked_mul(seats)?.checked_add(total))
                .ok_or_else(past_sixty_four)
        };
        budgeted = slope(budgeted, sum(&states)?, sum(&verify)?)?;
        bytes = slope(bytes, raw(&states)?, raw(&verify)?)?;
        // the seats' buffers are allocations too: each is charged in whole pages, and the host holds the charge to
        // the bytes and a granule an allocation
        allocations = slope(allocations, states.len() as u64, verify.len() as u64)?;
    }
    // **`budgeted` is what the allocations take on the device**, every buffer in whole pages as Metal allocates it
    // (`currentAllocatedSize` grows by exactly that, the C6 card test), so the host charges it and adds no granule an
    // allocation
    priced.allocations = allocations;
    priced.bytes = bytes;
    priced.budgeted = budgeted;
    Ok((priced, parts))
}

/// **The Apple GPU's pricing** (ADR-0069 step 7, `tenta_pool_runtime::Pricing`): every allocation charged in whole
/// pages (`page`, the system's; Metal allocates a shared buffer in whole pages and `currentAllocatedSize` grows by
/// exactly that, so the granule is the page too).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApplePricing {
    pub page: u64,
    /// **Whether a Stream program's recurrent state is `f32`** (the bf16 activation road the load's plan asks,
    /// `LoadPrecision::stream_state_f32`): its seats' records priced at that width. No other engine reads it.
    pub stream_state_f32: bool,
}

impl ApplePricing {
    /// **The pricing at `page`** of every engine's half recurrent state.
    #[must_use]
    pub const fn at_page(page: u64) -> Self {
        Self {
            page,
            stream_state_f32: false,
        }
    }

    /// **A seat's records of `P` as the host charges them** (`tenta_pool_runtime::Pricing::seat_records`): the state set,
    /// and with `verifies` its checkpoint and replay rows; `None` for a model without a recurrence.
    #[must_use]
    pub fn seat_record_bytes(&self, shape: &ModelShapeRepr, verifies: bool) -> Option<u64> {
        tenta_pool_runtime::Pricing::seat_records(self, shape).map(|records| records.of(verifies))
    }
}

/// **What a working set is asked for** ([`working_set`]'s arguments past the shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppleQuery {
    pub mode: PoolMode,
    pub seats: u64,
    pub positions: u64,
    pub chunk: u64,
}

impl tenta_pool_runtime::Pricing for ApplePricing {
    type Shape = ModelShapeRepr;
    type Query = AppleQuery;
    type Error = AppleRefusal;

    fn charge(&self) -> tenta_pool_runtime::AllocationCharge {
        tenta_pool_runtime::AllocationCharge {
            page: self.page.max(1),
            granule: 1,
        }
    }

    /// The parts of [`working_set`] under the one byte budget, where they are the whole charge (`query.mode` is not
    /// read: under a pool of seats the hybrid engine's states and checkpoints are charged beside the parts).
    fn parts(
        &self,
        shape: &ModelShapeRepr,
        query: &AppleQuery,
    ) -> AppleResult<tenta_pool_runtime::WorkingParts> {
        working_set_and_parts(
            PoolMode::OneBudget,
            shape,
            query.seats,
            query.positions,
            query.chunk,
            self.page,
        )
        .map(|(_, parts)| parts)
    }

    /// **This backend's working set** ([`working_set`]: the shared model's charge, its `bytes` what the buffers hold,
    /// and under a pool of seats the hybrid engine's states and checkpoints beside the parts).
    fn working_set(
        &self,
        shape: &ModelShapeRepr,
        query: &AppleQuery,
    ) -> AppleResult<WorkingSetRepr> {
        working_set(
            query.mode,
            shape,
            query.seats,
            query.positions,
            query.chunk,
            self.page,
        )
    }

    /// **A hybrid seat's records of `P`** ([`one_budget_seat_record_buffers`], each buffer in whole pages): its state set,
    /// and a verify checkpoint with its replay rows; `None` for a model without a recurrence.
    fn seat_records(&self, shape: &ModelShapeRepr) -> Option<tenta_pool_runtime::SeatRecords> {
        let page = self.page.max(1);
        let charged = |verifies: bool| {
            // the state's width the load resolved: `f32` on a Stream program's bf16 road, else as the kernels keep it
            let state_f32 = self.stream_state_f32 && shape.stream.stream_present != 0;
            one_budget_seat_record_buffers(shape, verifies, state_f32).map(|buffers| {
                buffers.iter().fold(0_u64, |sum, bytes| {
                    sum.saturating_add(bytes.div_ceil(page).saturating_mul(page))
                })
            })
        };
        let state = charged(false)?;
        let with_verify = charged(true)?;
        Some(tenta_pool_runtime::SeatRecords {
            state,
            verify: with_verify.saturating_sub(state),
        })
    }
}

#[cfg(test)]
mod seat_record_tests {
    use super::*;
    #[test]
    fn periodic_placement_refuses_gdp_even_with_a_forged_interval() {
        let mut shape = ModelShapeRepr::nemochonk_nano();
        assert!(hybrid_widths_of(&shape).is_none());
        shape.recurrence_full_attention_interval = 4;
        assert!(hybrid_widths_of(&shape).is_none());
    }

    fn qwen38_27b() -> ModelShapeRepr {
        ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: 64,
            hidden: 5120,
            feed_forward: 17408,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            kv_elements: 1024,
            rotary_dim: 64,
            rope_base_bits: 10_000_000.0_f32.to_bits(),
            epsilon_bits: 1.0e-6_f32.to_bits(),
            context: 262_144,
            vocabulary: 248_320,
            recurrence_present: 1,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 128,
            recurrence_key_heads: 16,
            recurrence_value_heads: 48,
            recurrence_conv_kernel: 4,
            recurrence_full_attention_interval: 4,
            moe: tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        }
    }

    /// **The shared pricing model answers this backend's working set and seat records** (ADR-0069 step 7): under one
    /// budget the trait's working set is `working_set`'s, its parts add up to the charge exactly, and the seat records
    /// are the state set and the checkpoint with its replay rows, each buffer in whole pages, as the host summed them.
    ///
    /// **Mutation.** Lump a part's allocations into one entry, or leave the replay rows out of `verify`: this fails.
    #[test]
    fn the_shared_pricing_answers_the_working_set_and_the_seat_records() {
        use tenta_pool_runtime::Pricing as _;
        let shape = qwen38_27b();
        let pricing = ApplePricing::at_page(16_384);
        let query = AppleQuery {
            mode: PoolMode::OneBudget,
            seats: 128,
            positions: 262_144,
            chunk: 256,
        };
        let priced = pricing.working_set(&shape, &query).expect("priced");
        assert_eq!(
            priced,
            working_set(PoolMode::OneBudget, &shape, 128, 262_144, 256, 16_384).expect("a set")
        );
        assert_eq!(
            priced.budgeted,
            priced.code_bytes + priced.pass_scratch_bytes
        );
        // the parts priced by the shared model are the charge; `bytes` stays what the buffers hold, below it
        let parts = pricing.parts(&shape, &query).expect("parts");
        let shared = tenta_pool_runtime::price(&parts, pricing.charge()).expect("priced");
        assert_eq!(
            (shared.budgeted, shared.allocations),
            (priced.budgeted, priced.allocations)
        );
        assert!(priced.bytes < priced.budgeted, "{priced:?}");
        let summed = |verifies: bool| {
            one_budget_seat_record_buffers(&shape, verifies, false)
                .expect("buffers")
                .iter()
                .map(|bytes| bytes.div_ceil(16_384) * 16_384)
                .sum::<u64>()
        };
        let records = pricing.seat_records(&shape).expect("records");
        assert_eq!(
            (records.of(false), records.of(true)),
            (summed(false), summed(true))
        );
    }

    /// **A seat's records are the engine's own buffers** (the host's floor of one budget reads them): on the 27B the state set
    /// of 48 recurrent layers is 81,395,712 B (a half state of 1,572,864 B and a window of 122,880 B a layer), and a verifying
    /// seat adds its checkpoint (the same set) and its replay rows (32 rows of 10,240 channels and of the two 48-wide gates, 63,504,384
    /// B): 226,295,808 B. A dense shape has none.
    ///
    /// **Mutation (run).** Leave the checkpoint out, or price the state in `f32`: a figure moves.
    #[test]
    fn a_seats_records_are_the_engines_buffers() {
        let shape = qwen38_27b();
        let sum = |verifies| -> u64 {
            one_budget_seat_record_buffers(&shape, verifies, false)
                .expect("a hybrid shape")
                .iter()
                .sum()
        };
        assert_eq!(sum(false), 81_395_712);
        assert_eq!(sum(true), 81_395_712 * 2 + 63_504_384);
        let dense = ModelShapeRepr {
            recurrence_present: 0,
            ..shape
        };
        assert_eq!(one_budget_seat_record_buffers(&dense, true, false), None);
    }
}

#[cfg(test)]
mod gemma4_text_tests {
    use super::*;

    /// **A Gemma 4 text shape's pool block is its rows'** (ADR-0016 amendment of 2026-12-02, slice 7): the block word
    /// answers E2B's 9 rows of 512 half-precision elements (`KvRows`), 16 positions a block (294,912 bytes a block, the
    /// figure NVIDIA's word answers), never the wire shape's 35 layers of 512, and refuses the narrow pair by name; the
    /// working set is the program's own list: its caches first (a keys and a values buffer a row, each the pool cut whole),
    /// then the vectors, the table, the picks and Gemma 4's pass scratch, of which the working set holds everything but
    /// the caches; Bielik's shape still answers as it did.
    ///
    /// **Mutation caught:** the block word reading the wire shape's figures (35 cache layers), a narrow pair answered, the
    /// list priced as the Llama-family engine's (four buffers a layer), or the caches counted in the working set.
    #[test]
    fn a_gemma4_text_shapes_block_is_its_rows() {
        for (shape, _) in tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes")
        {
            let repr = shape_repr(&shape);
            let rows = tenta_pool_runtime::KvRows::of(&shape).expect("the rows");
            let e2b = shape.layers == 35;
            if e2b {
                assert_eq!((rows.rows(), rows.row_elements()), (9, 512));
            }
            let side = 16 * rows.row_elements() as u64 * 2;
            let block = kv_block_bytes(
                &repr,
                KvBlockBytesRepr::ENCODING_FP16,
                KvBlockBytesRepr::ENCODING_FP16,
            )
            .expect("the block");
            assert_eq!(block.block_positions, 16);
            assert_eq!(block.cache_layers, rows.rows() as u64);
            assert_eq!(block.key_bytes_per_block, side);
            assert_eq!(block.value_bytes_per_block, side);
            if e2b {
                assert_eq!(
                    block.cache_layers * (block.key_bytes_per_block + block.value_bytes_per_block),
                    294_912
                );
            }
            assert_eq!((block.key_slack_bytes, block.value_slack_bytes), (0, 0));
            assert!(matches!(
                kv_block_bytes(
                    &repr,
                    KvBlockBytesRepr::ENCODING_FP8_E4M3,
                    KvBlockBytesRepr::ENCODING_FP8_E4M3,
                ),
                Err(AppleRefusal::PlacementUnanswered(why)) if why.contains("half precision alone")
            ));
            // the reach of a pool of ring lanes: the table's blocks at a lane's block over its slots' both halves
            let lanes = rows.lanes();
            assert_eq!(
                block.most_pool_bytes,
                (1 << 17) * 2 * side * lanes.width() as u64
            );
            // laid out by lanes: a keys and a values buffer a lane slot, each every lane's blocks of the seat
            let buffers = engine_buffers(&repr, 1, 4096, 256).expect("the program's buffers");
            let cache = rows.row_elements() as u64 * 4096 * 2 * lanes.lanes().len() as u64;
            assert!(
                buffers[..2 * lanes.width()]
                    .iter()
                    .all(|bytes| *bytes == cache)
            );
            assert_eq!(
                2 * lanes.width() as u64 * cache,
                2 * rows.rows() as u64 * rows.row_elements() as u64 * 4096 * 2,
                "a pool of lanes holds the bytes of its rows"
            );
            let (_, block) = crate::placement::program_block_of(&repr)
                .expect("a size")
                .expect("a Gemma 4 shape");
            let mut scratch = gemma4_pass_scratch_buffers(&block, 256, takes_token_int8(&repr))
                .expect("the scratch");
            assert_eq!(scratch.len(), GEMMA4_PASS_SCRATCH_ROLES.len());
            // the spares of a cut pass's kept rows close the list: the residual and its norm, and the per-layer inputs
            // where the model has them
            let spares = gemma4_cut_spare_buffers(&block, 256).expect("the spares");
            assert_eq!(spares.len(), if block.per_layer_input > 0 { 3 } else { 2 });
            scratch.extend(spares);
            assert_eq!(buffers[buffers.len() - scratch.len()..], scratch[..]);
            let held: u64 = buffers[2 * lanes.width()..]
                .iter()
                .map(|bytes| charged(*bytes, 16_384))
                .sum();
            let priced =
                working_set(PoolMode::Seats, &repr, 1, 4096, 256, 16_384).expect("the working set");
            assert_eq!(priced.budgeted, held, "{priced:?}");
        }
        let bielik = shape_repr(&tenta_execution_artifact::dense_native_shapes()[0]);
        kv_block_bytes(
            &bielik,
            KvBlockBytesRepr::ENCODING_FP16,
            KvBlockBytesRepr::ENCODING_FP16,
        )
        .expect("Bielik's block answers");
    }
}

/// **The table entries a ring's walk reads below the ring's head** (ADR-0069 amendment of 2026-12-05, decision 3): every
/// Apple attention kernel walks whole chunks of `ATTENTION_CHUNK_POSITIONS` (64) positions and begins at the chunk that
/// holds its lowest position, and a ring's head is the block of that lowest position (`SeatLanes::first_read`), so a walk
/// reads at most the chunk's three blocks below the head: their entries name the head block (a live block, its keys
/// masked out by the window), never an unmapped mark or a block the ring gave back.
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
pub(crate) const RING_FILL_ENTRIES: usize = 64 / METAL_BLOCK_POSITIONS as usize - 1;

/// **The writes of a shared row's bytes into the kernels' row of a lane, by absolute position** (ADR-0069 amendment of
/// 2026-12-05, decision 2: device entry `origin + i` is the shared row's entry `i`): `offset` the bytes' place in the
/// shared row, `row_bytes` a row's bytes, `origin` the lane's blocks dropped. Answers `(offset in the device row,
/// bytes)`, clipped to the row: the bytes shifted by the origin and, where the write begins at the shared row's head
/// and the lane dropped blocks, its head entry (a mapped one) written into the [`RING_FILL_ENTRIES`] entries below the
/// origin. A lane of origin zero is written where the shared row names, byte for byte.
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
pub(crate) fn ring_row_writes(
    offset: usize,
    bytes: &[u8],
    row_bytes: usize,
    origin: usize,
) -> Vec<(usize, Vec<u8>)> {
    let mut writes = Vec::new();
    let shift = origin.saturating_mul(4);
    let start = offset.saturating_add(shift);
    if start < row_bytes {
        let end = start.saturating_add(bytes.len()).min(row_bytes);
        writes.push((start, bytes[..end - start].to_vec()));
    }
    if origin > 0 && offset == 0 && bytes.len() >= 4 {
        let head = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if u32::from_le_bytes(head) != tenta_cache::capacity::UNMAPPED {
            let from = origin.saturating_sub(RING_FILL_ENTRIES);
            let fill: Vec<u8> = (from..origin).flat_map(|_| head).collect();
            if !fill.is_empty() && origin * 4 <= row_bytes {
                writes.push((from * 4, fill));
            }
        }
    }
    writes
}

#[cfg(test)]
mod ring_row_tests {
    //! The kernels' row of a ring lane, written by absolute position from the shared row (ADR-0069 amendment of
    //! 2026-12-05, decisions 2 and 3).

    use super::{RING_FILL_ENTRIES, ring_row_writes};
    use tenta_cache::capacity::UNMAPPED;

    fn bytes(entries: &[u32]) -> Vec<u8> {
        entries
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect()
    }

    /// A device row of `entries` entries after `writes`, starting from `before`.
    fn applied(before: &[u32], writes: &[(usize, Vec<u8>)]) -> Vec<u32> {
        let mut row = bytes(before);
        for (at, data) in writes {
            row[*at..*at + data.len()].copy_from_slice(data);
        }
        row.as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    }

    /// **A walk reads at most three blocks below a ring's head**: a 64-position chunk is four blocks.
    #[test]
    fn a_walk_reads_three_entries_below_the_head() {
        assert_eq!(RING_FILL_ENTRIES, 3);
    }

    /// **A lane of origin zero is the shared row, byte for byte** (every pool of one lane, a full lane).
    #[test]
    fn a_lane_at_origin_zero_is_written_as_the_shared_row() {
        let shared = bytes(&[7, 8, 9, UNMAPPED]);
        let writes = ring_row_writes(0, &shared, 32, 0);
        assert_eq!(writes, vec![(0, shared.clone())]);
        let tail = ring_row_writes(8, &shared[8..], 32, 0);
        assert_eq!(tail, vec![(8, shared[8..].to_vec())]);
    }

    /// **Device entry `origin + i` is the shared row's entry `i`**, and the three entries below the origin name the head:
    /// no entry a walk reads names an unmapped mark or a block the ring gave back.
    #[test]
    fn rows_are_written_by_absolute_position_with_the_head_below_the_origin() {
        let freed = 40;
        let before = [freed; 12];
        // a ring that dropped five blocks holds 50, 51, 52, then the row's slack
        let shared = bytes(&[50, 51, 52, UNMAPPED, UNMAPPED]);
        let row = applied(&before, &ring_row_writes(0, &shared, 48, 5));
        assert_eq!(&row[5..10], &[50, 51, 52, UNMAPPED, UNMAPPED]);
        assert_eq!(
            &row[2..5],
            &[50, 50, 50],
            "the entries below the origin name the head"
        );
        // a walk from the chunk of the head's block reads entries 4 to 7: every one a live block
        let walk_from = 4;
        assert!(
            row[walk_from..8]
                .iter()
                .all(|entry| (50..=52).contains(entry))
        );
    }

    /// **An origin below three fills from entry zero**, and a write past the row is clipped to it.
    #[test]
    fn a_low_origin_fills_from_zero_and_a_long_row_is_clipped() {
        let shared = bytes(&[60, 61, 62, 63]);
        let row = applied(&[0; 4], &ring_row_writes(0, &shared, 16, 1));
        assert_eq!(row, vec![60, 60, 61, 62]);
    }

    /// **A write that does not begin at the head fills nothing**, and an emptied lane's unmapped head is never copied
    /// below its origin.
    #[test]
    fn only_a_mapped_head_is_copied_below_the_origin() {
        let shared = bytes(&[70, 71]);
        assert_eq!(
            ring_row_writes(4, &shared[4..], 40, 4),
            vec![(20, shared[4..].to_vec())]
        );
        let empty = bytes(&[UNMAPPED, UNMAPPED]);
        assert_eq!(ring_row_writes(0, &empty, 40, 4), vec![(16, empty.clone())]);
    }
}
