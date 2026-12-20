// =============================================================================
// File: paged_flash_split.rs
// Description: The half-probability tensor-core prompt attention of `paged_flash_prompt_f16` with the key range cut
//              into fixed absolute splits, one block each, and a combine kernel: a tensor-parallel rank holds few
//              query heads (6 of 24), so the 64-row tiles of one pass fill a fraction of the card; the splits fill it.
// Example: paged_flash_prompt_split_f16(Target::Sm86, 256, AttentionAccumulate::F16)?
// =============================================================================

//! **Arithmetic.** Block `(head, tile, z)` runs `paged_flash_prompt_f16`'s tiles over the positions `z * split ..
//! min(len, (z + 1) * split)` of its rows (key tiles stay the absolute tiles of 32 or 64, `split` is a multiple of both) and
//! stores each row's `[max, sum, unnormalised output]` for the split (the maximum in the base-2 domain, the sum over
//! the quad of lanes). `paged_flash_combine_f32` then folds a row's `ceil(len / split)` records in ascending order:
//! `M = max m_z`, `w_z = ex2(m_z - M)`, `out = (sum w_z o_z) * rcp(sum w_z l_z)`. A row with one split gives the
//! bits of the unsplit kernel; with more, its bits are a function of its own length, `split`, its query, keys and
//! values, nothing else (the splits are absolute, not the pass's), so a row's bits do not depend on the chunk it sits in.
//! A block of heads of 512 may walk several consecutive splits ([`prompt_walk`]), each split's state set at its start and
//! its record written at its end: the records, their slots and the combine are those of a block a split.
//!
//! **Workspace.** `[row][head][split]` records of [`split_record_floats`] floats (`m`, `l`, two spare, the output's
//! columns, `f32` or half by the accumulation's [`RecordColumns`]), `splits` records a (row, head).

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

use super::gemma4_kernels::ActivationBlocks;
use super::paged_flash::{
    AttentionAccumulate, PAGED_FLASH_ROWS, PAGED_FLASH_WIDE_HEAD, RecordColumns, emit_half_rescale,
    emit_half_saturate, emit_half_to_f32, emit_half_widen, emit_half_zero, emit_mma_half,
    emit_piece_split, half_output_saturates, key_tile, paged_flash_split_supports,
    paged_flash_supports,
};
use super::paged_flash_decode::flash_split_rule;
#[cfg(any(target_os = "linux", target_os = "windows", test))]
use super::paged_flash_decode::paged_flash_decode_effective_split;
use super::paged_flash_decode::{
    PAGED_FLASH_DECODE_FINE_SPLIT, PAGED_FLASH_DECODE_LONG_ROW, PAGED_FLASH_DECODE_SHORT_SPLITS,
};

/// Positions a split covers: a multiple of every key tile (a tile never straddles two splits). The size is part of the
/// numerics of a row.
pub const PAGED_FLASH_SPLIT_POSITIONS: u32 = 4096;
const _: () = assert!(PAGED_FLASH_SPLIT_POSITIONS.is_multiple_of(64));

/// Positions in a pool block.
const FLASH_BLOCK_POSITIONS: u32 = 16;
/// The Q fragments the prompt tile's cold path (a ragged tile whose values hold one that is not finite) keeps in local
/// memory while it runs, by the accumulators' width (half, `f32`): the registers its per-row products take beside the
/// plain tile's. Measured by `ptxas -v` on the head widths of 256 and 512: half accumulators on sm_86 spill nothing from
/// eight, `f32` accumulators on sm_121a spill least at two to four (12 bytes at 256, less than the tile held before the
/// cold path, 24 to 44).
const PV_STASHED_FRAGMENTS: [usize; 2] = [8, 4];

/// **Whether the scaled pool's prompt tile widens its codes in registers** beside the products, by target (heads whose
/// rows are whole 64 columns, no window, no selection; [`paged_flash_prompt_split_e4m3`]): where it does not, the codes
/// are staged and widened once a tile into the half tiles by the threads that copied them. Both roads are the half tiles'
/// products in their order, so a row's bits are one. The register road widens a code in every warp that reads it, which
/// pays only where one instruction widens two codes: sm_121a (`cvt.rn.f16x2.e4m3x2`) takes it. sm_86 and sm_89 (one text,
/// the portable widening `emit_portable_code_halves`) keep the staged road: measured by `ptxas -v` and the SASS of one
/// inner tile at heads of 256 (2026-12-17), half accumulators 1,480 instructions staged against 3,580 in registers (spills
/// 32/40 against 16/16 bytes, none in either inner tile), `f32` accumulators 1,692 against 3,644 (spills 448/476 against
/// 40/40 bytes, 30 and 29 local loads and stores in the staged inner tile against 2 and 2), and about half the
/// instructions at heads of 64 and 128 too; the 3090 had measured the 27B's prompt over codes 4.8 % slower at 8K and 18.9
/// % at 128K on the register road.
const fn codes_widened_in_registers(target: Target) -> bool {
    matches!(target, Target::Sm121a)
}

/// **Where the scaled pool's prompt tile takes its planes' powers** (the `2^e` of each of a layer's scales,
/// [`super::paged_flash::ScaleFold`]). Every reader multiplies them into the widened half pairs; the tile whose codes
/// are widened in registers under `f32` accumulators ([`code_powers_ride_the_scales`]) may instead take the keys' into
/// the score scale (`k_scale` itself) and the values' into the record (`v_scale`), a product a fragment fewer, with the
/// same bits only where the score scale's product with `k_scale` is exact ([`Self::of_layer`]). A layer's scales
/// choose, on the host, never a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodePowers {
    /// `2^e` multiplies every widened half pair.
    Halves,
    /// The keys' `2^e` rides the score scale and the values' the record.
    Scales,
}

impl CodePowers {
    /// **The road a layer takes** under the scores' scale `scale` (the launch's `scale`) and its keys' `k_scale` (a
    /// positive normal number, `engine::layer_cache_scales`): [`Self::Scales`] where the score multiplier that road
    /// forms, `scale2 * k_scale` (`scale2 = scale * log2 e`, each product rounded in `f32` as the kernel rounds it), is
    /// finite and exactly `2^e` times `scale2 * fold`, the multiplier of the halves' road (`2^e` and `fold` the keys'
    /// split): then each score is one rounding of the same real number on both roads. Else [`Self::Halves`]: where
    /// `scale2 * k_scale` falls among `f32`'s subnormals (a `k_scale` near the least normal: at 2^-126 and heads of 256
    /// the scores' road had rounded a record's maximum a unit past the decode attention's) or past its largest. The values need no choice: `v_scale` is its `2^e` times its fold exactly for every positive
    /// normal scale, so a record times `v_scale` and the record of the halves' road (`2^e` times it) times the fold are
    /// one rounding of one product.
    #[must_use]
    pub fn of_layer(scale: f32, k_scale: f32) -> Self {
        let scale2 = scale * f32::from_bits(0x3FB8_AA3B);
        let (power, fold) = super::paged_flash::ScaleFold::split(k_scale);
        let ridden = scale2 * k_scale;
        if ridden.is_finite() && f64::from(ridden) == f64::from(scale2 * fold) * f64::from(power) {
            Self::Scales
        } else {
            Self::Halves
        }
    }
}

/// **Whether [`paged_flash_prompt_split_e4m3`] builds two roads of its planes' powers** ([`CodePowers`]) at heads of
/// `head_dim` under `accumulate` on `target`: the codes widened in registers ([`codes_widened_in_registers`], heads of
/// whole 64 columns below 512) under `f32` accumulators (a half sum's range is not a power's, so half accumulators keep
/// `2^e` in the halves). Every other build is one, whichever road it is asked.
#[must_use]
pub const fn code_powers_ride_the_scales(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> bool {
    codes_widened_in_registers(target)
        && head_dim.is_multiple_of(64)
        && head_dim != PAGED_FLASH_WIDE_HEAD
        && matches!(accumulate, AttentionAccumulate::F32)
}

/// **The Q fragments a lane of the prompt tile reads from shared memory** at each tile's scores, right before their
/// products, rather than holding them across the tile (heads of 256 without a window, a selection or the ring; the f16
/// pool's tile and the E4M3 pool's codes widened in registers): the registers its `f32` output accumulators and the
/// scores leave too few of. The same fragments in the same products, so no bit moves. A row of the table by target
/// (sm_121a, the others), pool and accumulation, measured by `ptxas -v` and the hot inner tile's local loads and stores
/// (2026-12-17): `f32` accumulators over the f16 pool 4 on sm_121a (spills 60/80 bytes to 16/16, none in the inner tile)
/// and 8 elsewhere (sm_86 104/168 to 32/36, none in the inner tile; its 48 KiB of shared memory still leave two blocks an
/// SM), over codes widened in registers 3 on sm_121a under either accumulation (none in the half inner tile); the f16
/// pool's half tile spills nothing without them. The staged codes' road ([`codes_widened_in_registers`], sm_86 and sm_89)
/// reads none: its two half tiles and staging take 48 KiB, and a fragment more would leave one block an SM.
const fn q_shared_fragments(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
    scaled: bool,
) -> u32 {
    // (sm_121a, the others) a row
    let [sm121a, other] = match (head_dim, accumulate, scaled) {
        (256, AttentionAccumulate::F32, false) => [4, 8],
        (256, AttentionAccumulate::F32 | AttentionAccumulate::F16, true) => [3, 0],
        _ => [0, 0],
    };
    if matches!(target, Target::Sm121a) {
        sm121a
    } else {
        other
    }
}

/// Floats (4-byte words) of the workspace one record of heads of `head_dim` takes under `accumulate`: the maximum, the
/// sum and two spare words, then the output's columns as [`RecordColumns::of`] the accumulation stores them.
#[must_use]
pub const fn split_record_floats(head_dim: u32, accumulate: AttentionAccumulate) -> u32 {
    record_floats(head_dim, RecordColumns::of(accumulate))
}

/// [`split_record_floats`] of records of `columns`.
pub(super) const fn record_floats(head_dim: u32, columns: RecordColumns) -> u32 {
    4 + head_dim * columns.bytes() / 4
}

/// Floats of the workspace for `rows` rows of `q_heads` heads over `splits` splits under `accumulate`.
#[must_use]
pub const fn split_workspace_floats(
    rows: usize,
    q_heads: u32,
    head_dim: u32,
    splits: u32,
    accumulate: AttentionAccumulate,
) -> usize {
    rows * q_heads as usize * splits as usize * split_record_floats(head_dim, accumulate) as usize
}

/// Splits that cover `positions` positions of `split` each.
#[must_use]
pub const fn split_count(positions: u32, split: u32) -> u32 {
    positions.div_ceil(split)
}

/// The threads of a block of `paged_flash_split_f16` for heads of `head_dim`: four warps of 16 rows, or eight for heads
/// of [`PAGED_FLASH_WIDE_HEAD`] (two warps a 16 rows, one a half of the head width).
#[must_use]
pub const fn paged_flash_split_threads(head_dim: u32) -> u32 {
    if head_dim == PAGED_FLASH_WIDE_HEAD {
        256
    } else {
        128
    }
}

/// The area past the ring through which a warp pair exchanges its halves of the scores at heads of
/// [`PAGED_FLASH_WIDE_HEAD`]: eight warps of 32 lanes, eight `f32` each (8 KiB; half accumulators fill the first half).
const SPLIT_EXCHANGE_BYTES: u32 = 8 * 32 * 8 * 4;

/// The dynamic shared memory of a block of `paged_flash_split_f16` at heads of `head_dim`: at heads of
/// [`PAGED_FLASH_WIDE_HEAD`] a ring of two stages, each a key tile and a value tile of 16 positions (rows of 1,024 bytes),
/// then the 8 KiB through which a warp pair exchanges its halves of the scores (72 KiB, past the 48 KiB a static array
/// may take); zero below, where the tiles are a static array, but for a pool of codes whose two tiles and staging pass
/// those 48 KiB (heads of 144: rows of 304 bytes, 64 keys a tile), which takes them as dynamic memory.
#[must_use]
pub(crate) const fn split_ring_bytes(head_dim: u32, element_bytes: u32) -> u32 {
    if head_dim == PAGED_FLASH_WIDE_HEAD {
        // a pool of codes (a byte an element) stages a key tile's and a value tile's codes past the exchange
        let staging = if element_bytes == 1 {
            key_tile(head_dim) * head_dim * 2
        } else {
            0
        };
        4 * key_tile(head_dim) * head_dim * 2 + SPLIT_EXCHANGE_BYTES + staging
    } else if element_bytes == 1 {
        // the key and value tiles' rows (swizzled where a row is whole 128 bytes, else padded by 16) and the staging of
        // their codes, a tile's bytes
        let pitch = if (head_dim * 2).is_multiple_of(128) {
            head_dim * 2
        } else {
            head_dim * 2 + 16
        };
        let codes = 3 * key_tile(head_dim) * pitch;
        if codes > 48 * 1024 { codes } else { 0 }
    } else {
        0
    }
}

/// **The dynamic shared memory of a selected prompt tile** (heads below 512): over a half pool none (the two tiles and
/// the rows' union are a static array), over codes the two tiles, the staging of their codes (a tile's bytes) and the
/// rows' union past it, dynamic where they pass the 48 KiB a static array may take.
pub(crate) const fn split_selected_bytes(head_dim: u32, element_bytes: u32) -> u32 {
    if element_bytes == 1 && head_dim != PAGED_FLASH_WIDE_HEAD {
        let pitch = if (head_dim * 2).is_multiple_of(128) {
            head_dim * 2
        } else {
            head_dim * 2 + 16
        };
        let bytes = 3 * key_tile(head_dim) * pitch + 4 * SELECTION_UNION_WORDS;
        if bytes > 48 * 1024 { bytes } else { 0 }
    } else {
        0
    }
}

/// The splits one launch of `paged_flash_split_f16` covers: `first..first + count` of the rows' `splits` records,
/// `split` positions a split (the kernel's `first_split`, its grid's splits, its `splits` and its `split`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptSplitSpan {
    pub first: u32,
    pub count: u32,
    pub splits: u32,
    pub split: u32,
}

/// A launch of `paged_flash_split_f16`: its grid and block, its `walk` word, the splits a block walks
/// ([`paged_flash_split_walk`]), its `walkers` word, the blocks along the grid's splits that walk them (a block past them
/// takes one split, [`paged_flash_split_walkers`]), and the span's splits (`count`), which the grid's third extent covers:
/// `walkers + count - min(walkers * walk, count)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptSplitLaunch {
    pub config: LaunchConfig,
    pub walk: u32,
    pub walkers: u32,
    pub count: u32,
}

impl PromptSplitLaunch {
    /// This launch reading a pool of `element_bytes` an element: a pool of codes (one byte) stages its tiles' codes past
    /// the ring at heads of 512 ([`split_ring_bytes`]), so its dynamic shared memory is the codes build's.
    #[must_use]
    pub fn over_elements(mut self, head_dim: u32, element_bytes: u32) -> Self {
        self.config.dynamic_shared_bytes = split_ring_bytes(head_dim, element_bytes);
        self
    }

    /// [`Self::over_elements`] for a build that reads a selection where `selected` ([`split_selected_bytes`]: a
    /// selected tile over codes keeps its rows' union past their staging).
    #[must_use]
    pub fn over_elements_selected(
        mut self,
        head_dim: u32,
        element_bytes: u32,
        selected: bool,
    ) -> Self {
        self.config.dynamic_shared_bytes = if selected {
            split_selected_bytes(head_dim, element_bytes)
        } else {
            split_ring_bytes(head_dim, element_bytes)
        };
        self
    }

    /// This launch over `heads` heads and `tiles` tiles (its grid's first two extents) on a card of `multiprocessors`
    /// SMs, its walkers [`paged_flash_split_walkers`]'s for them.
    #[must_use]
    pub fn spread(self, heads: u32, tiles: u32, multiprocessors: u32) -> Self {
        let walkers = paged_flash_split_walkers(
            self.walk,
            self.count,
            u64::from(heads) * u64::from(tiles),
            multiprocessors,
        );
        self.walked_by(walkers, heads, tiles)
    }

    /// This launch over `heads` heads and `tiles` tiles with `walkers` walking blocks along the splits (at most the
    /// walks that cover the span): the grid `(heads, tiles, walkers + the splits past their walks)`.
    #[must_use]
    pub fn walked_by(self, walkers: u32, heads: u32, tiles: u32) -> Self {
        let walkers = walkers.min(self.count.div_ceil(self.walk));
        let walked = walkers.saturating_mul(self.walk).min(self.count);
        let mut launch = self;
        launch.config.grid = [heads, tiles, walkers + self.count - walked];
        launch.walkers = walkers;
        launch
    }
}

/// The cost of a split's tiles and of a block's start and end in [`paged_flash_split_walkers`]'s estimate, in sixteenths
/// of a split (the 3090's split of 512 positions against the start a block walking three of them saves: a walk of three
/// was measured 2.4 % faster than a block a split over 1,984 blocks).
const SPLIT_COST: u64 = 16;
const BLOCK_COST: u64 = 1;

/// The blocks of a launch of heads of 512 that walk `walk` splits each over a span of `count` splits, `blocks_a_split`
/// blocks a split (heads times tiles) on a card of `multiprocessors` SMs that each hold one block: the blocks past them take
/// one split each and are in practice scheduled after them (the grid's splits are its slowest extent), so they fill the
/// last wave the walkers leave uneven. The count whose estimated finish is earliest (the walkers' whole waves against the
/// work spread evenly plus one single block), the most walkers among equals; every walk where `walk` is one. Which block
/// writes a split moves no bit: every split's record is the one a block of that split alone writes.
#[must_use]
pub fn paged_flash_split_walkers(
    walk: u32,
    count: u32,
    blocks_a_split: u64,
    multiprocessors: u32,
) -> u32 {
    let all = count.div_ceil(walk.max(1));
    if walk <= 1 || multiprocessors == 0 || blocks_a_split == 0 {
        return all;
    }
    let sms = u64::from(multiprocessors);
    // a walker covers at most the span's splits
    let (walker, single) = (
        u64::from(walk.min(count)) * SPLIT_COST + BLOCK_COST,
        SPLIT_COST + BLOCK_COST,
    );
    let finish = |walkers: u32| {
        let walked = (u64::from(walkers) * u64::from(walk)).min(u64::from(count));
        let (blocks, singles) = (
            blocks_a_split * u64::from(walkers),
            blocks_a_split * (u64::from(count) - walked),
        );
        let waves = blocks.div_ceil(sms) * walker;
        if singles == 0 {
            waves
        } else {
            waves.max((blocks * walker + singles * single).div_ceil(sms) + single)
        }
    };
    (0..=all)
        .rev()
        .min_by_key(|&walkers| finish(walkers))
        .unwrap_or(all)
}

/// The splits a block of `paged_flash_split_f16` walks over `span` at heads of `head_dim`, where at most `most` may be
/// walked (the architecture's [`prompt_walk`], or a measurement's figure): `most` where the heads are 512 wide, the span
/// runs to the rows' last split and a split is a whole number of key tiles; one elsewhere. The kernel ends a walk at the
/// rows' last split (`splits`), never at the span's end, so a span that stops before it would let a block's walk run into
/// splits past the span; and a walk's next split starts at the tile its last one's loop ended at, which is the split's
/// first position only where the split is a whole number of tiles.
#[must_use]
pub fn paged_flash_split_walk(head_dim: u32, span: PromptSplitSpan, most: u32) -> u32 {
    let to_the_last = span.first.checked_add(span.count) == Some(span.splits);
    let whole_tiles = span.split > 0 && span.split.is_multiple_of(key_tile(head_dim));
    if most > 1 && head_dim == PAGED_FLASH_WIDE_HEAD && to_the_last && whole_tiles {
        most
    } else {
        1
    }
}

/// The launch of `paged_flash_split_f16` for `m` rows of `per_seat` a seat, `q_heads` heads of `head_dim` over `span`,
/// at most `most` splits a block: grid `(q_heads, seats * ceil(per_seat / 64), ceil(span.count / walk))`, every block
/// along the splits a walker, block `(paged_flash_split_threads(head_dim), 1, 1)`, the walk [`paged_flash_split_walk`]'s
/// (every caller's `walk` word is the one this answers), and the ring's dynamic shared memory at heads of 512 (72 KiB;
/// none below). A caller that launches it over other heads or tiles takes [`PromptSplitLaunch::spread`]. `None` for an
/// empty span, a span past the rows' splits or a `most` of zero.
#[must_use]
pub fn paged_flash_split_launch_config(
    m: u32,
    per_seat: u32,
    q_heads: u32,
    head_dim: u32,
    span: PromptSplitSpan,
    most: u32,
) -> Option<PromptSplitLaunch> {
    if m == 0
        || per_seat == 0
        || q_heads == 0
        || span.count == 0
        || most == 0
        || span.first.checked_add(span.count)? > span.splits
        || !m.is_multiple_of(per_seat)
    {
        return None;
    }
    let walk = paged_flash_split_walk(head_dim, span, most);
    let tiles = u64::from(m / per_seat) * u64::from(per_seat.div_ceil(PAGED_FLASH_ROWS));
    (tiles <= 65_535).then_some(PromptSplitLaunch {
        config: LaunchConfig {
            grid: [
                q_heads,
                u32::try_from(tiles).ok()?,
                span.count.div_ceil(walk),
            ],
            block: [paged_flash_split_threads(head_dim), 1, 1],
            dynamic_shared_bytes: split_ring_bytes(head_dim, 2),
        },
        walk,
        walkers: span.count.div_ceil(walk),
        count: span.count,
    })
}

/// The launch of `paged_flash_combine_f32` for `m` rows of `q_heads` heads of `head_dim`: grid `(q_heads, m, 1)`, block
/// `(head_dim, 1, 1)`.
#[must_use]
pub fn paged_flash_combine_launch_config(
    m: u32,
    q_heads: u32,
    head_dim: u32,
) -> Option<LaunchConfig> {
    (m != 0 && q_heads != 0 && head_dim != 0 && m <= 65_535).then_some(LaunchConfig {
        grid: [q_heads, m, 1],
        block: [head_dim, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// One launch of a prompt pass's attention over rows that each meet the keys of their own seat up to their own length.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PromptAttentionRun {
    /// `paged_flash_split_f16` over tiles `first_tile..first_tile + tiles` of the pass (tiles of the pass's
    /// [`PromptTile`], [`prompt_runs`]; rows `first_row..first_row + rows`) cut into `splits` splits of the decode
    /// attention's base split, then `paged_flash_combine_f32` over the same rows.
    Tiles {
        first_tile: u32,
        tiles: u32,
        first_row: u32,
        rows: u32,
        splits: u32,
        /// The positions a split covers in every row of the run: the decode attention's effective split.
        split: u32,
        /// The split holding the least first visible position of the run's rows under a sliding window (0 without
        /// one): the splits below it hold no position a row of the run sees, so the windowed kernels are launched from
        /// it and keep the records of the splits `first_split..splits` alone.
        first_split: u32,
    },
    /// The one-row decode attention over rows `first_row..first_row + rows`: tiles whose longest row is cut by the
    /// decode attention into splits larger than the base split.
    Rows { first_row: u32, rows: u32 },
}

/// Bytes the records of a prompt tile of one head may take at the most (`64 * splits` records of
/// [`split_record_floats`]): a tile run is launched in groups of heads that fit the workspace, so the cap applies to the
/// records of one launch, never to the window. The engine's working set charges this much at the most.
pub const PROMPT_TILE_RECORD_BYTES: u64 = 256 << 20;

/// The most splits a prompt tile of one head of `head_dim` holds in a window of `window_splits` splits under `accumulate`.
#[must_use]
pub const fn prompt_tile_splits(
    head_dim: u32,
    window_splits: u32,
    accumulate: AttentionAccumulate,
) -> u32 {
    let per_split = PAGED_FLASH_ROWS as u64 * split_record_floats(head_dim, accumulate) as u64 * 4;
    let held = PROMPT_TILE_RECORD_BYTES / per_split;
    let held = if held == 0 { 1 } else { held };
    if (window_splits as u64) < held {
        window_splits
    } else {
        held as u32
    }
}

/// Floats of workspace a prompt pass keeps for the records of one tile of one head over `splits` splits (the most a row of
/// the window is cut into): a tile run is launched in groups of heads that fit the workspace, so no length of row needs
/// more, and a row past any number of splits still takes the tile kernel.
#[must_use]
pub const fn prompt_workspace_floats(
    head_dim: u32,
    splits: u32,
    accumulate: AttentionAccumulate,
) -> usize {
    split_workspace_floats(PAGED_FLASH_ROWS as usize, 1, head_dim, splits, accumulate)
}

/// Bytes of records a 64-row tile over all `q_heads` heads would take at `window_splits` splits, within
/// [`PROMPT_TILE_RECORD_BYTES`] (the whole-tile figure the prompt pass was once sized by). A prompt run here is launched
/// in groups of heads, so it keeps one head's records; this figure is what the decode launch's budget is sized from
/// (`engine::flash_decode_plan`), so a launch carries the rows it always did.
#[must_use]
pub const fn prompt_tile_all_heads_bytes(
    q_heads: u32,
    head_dim: u32,
    window_splits: u32,
    accumulate: AttentionAccumulate,
) -> u64 {
    let per_split = PAGED_FLASH_ROWS as u64 * split_record_floats(head_dim, accumulate) as u64 * 4;
    let held = PROMPT_TILE_RECORD_BYTES / (per_split * q_heads as u64);
    let held = if held == 0 { 1 } else { held };
    let splits = if (window_splits as u64) < held {
        window_splits as u64
    } else {
        held
    };
    per_split * q_heads as u64 * splits
}

/// Floats of records one launch of a tile run holds on `target`: the pass's workspace, within the records the card's L2
/// holds between the two kernels where the architecture's row names them
/// ([`super::paged_flash_decode::FlashSplitRule::prompt_records_in_flight`]). A run of more records is launched in groups
/// of heads; the order of every row's sum is unchanged.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
fn prompt_launch_floats(target: Target, workspace_floats: usize) -> usize {
    match flash_split_rule(target).prompt_records_in_flight {
        0 => workspace_floats,
        bytes => workspace_floats.min(usize::try_from(bytes / 4).unwrap_or(usize::MAX)),
    }
}

/// Heads a launch of a tile run of `rows` rows in `splits` splits takes on `target`, so that its records (`rows * heads *
/// splits` of [`split_record_floats`] under `accumulate`) stay within what one launch holds ([`prompt_launch_floats`]); at
/// least one head, at most `q_heads`.
#[must_use]
#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(crate) fn prompt_head_group(
    target: Target,
    rows: u32,
    splits: u32,
    q_heads: u32,
    head_dim: u32,
    accumulate: AttentionAccumulate,
    workspace_floats: usize,
) -> u32 {
    let per_head = split_workspace_floats(rows as usize, 1, head_dim, splits, accumulate).max(1);
    u32::try_from(prompt_launch_floats(target, workspace_floats) / per_head)
        .unwrap_or(q_heads)
        .clamp(1, q_heads)
}

/// The most splits a block of the prompt tile kernel walks on `target` over heads of `head_dim`: the architecture's row for
/// heads of 512 ([`super::paged_flash_decode::FlashSplitRule::wide_prompt_walk`], at least one), one below them (a walk's
/// loop moves a narrower kernel's registers past what its blocks an SM leave). A launch walks it only over a span
/// [`paged_flash_split_walk`] admits. A function of the architecture and the head width alone, never of the batch, and it
/// moves no bit: every split's record is the one a block of that split alone writes.
#[must_use]
#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(crate) const fn prompt_walk(target: Target, head_dim: u32) -> u32 {
    let walk = flash_split_rule(target).wide_prompt_walk;
    if head_dim == PAGED_FLASH_WIDE_HEAD && walk > 1 {
        walk
    } else {
        1
    }
}

/// The first position a row of `len` positions sees through a sliding window of `window` positions (every position
/// at `window` 0): `max(0, len - window)`, the windowed kernels' rule.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
const fn window_low(len: u32, window: u32) -> u32 {
    if window != 0 && len > window {
        len - window
    } else {
        0
    }
}

/// **The first position from which a selecting pass's prompt rows run the one-row attention under the 64-row tile**
/// (Qwen4-35B-A3B's QSA, [`paged_flash_prompt_split_selected_f16`] over [`PromptTile::Rows`]): that tile walks the union
/// of its 64 rows' selections, nearly every key tile at depth, where the one-row kernel skips each tile its own row does
/// not attend. Both answer a row the one-row attention's bits of its own length, so the cut moves no bit. Measured over
/// HTTP on the GB10: rows from 8,192 made a 32K prompt 3 to 5 % slower; from 32,768 a 122K prompt took 54.4 to 54.6 s
/// where it took 57.9 to 58.2 (`evidence/TF-P02-140/gb10-qwen4-deep-rows-20261211.md`).
pub(crate) const SELECTED_ROWS_FROM: u32 = 32_768;

/// Consecutive rows (tokens) of a seat a block of the folded tile holds ([`PromptTile::Folded`]).
pub const FOLDED_TOKENS: u32 = 8;

/// Query heads of one key head a block of the folded tile holds ([`PromptTile::Folded`]): the tile serves a model whose
/// key heads each answer exactly this many query heads.
pub const FOLDED_HEADS: u32 = PAGED_FLASH_ROWS / FOLDED_TOKENS;

/// **The rows a block of the selected prompt tile kernel holds** ([`paged_flash_prompt_split_selected_f16`]), as the 64
/// rows of the matrix unit. A row's instructions are the same in both, so a row answers the one-row attention's bits of
/// its own length in either; they differ in what the block shares: its key and value tiles, and the union of its rows'
/// selections it walks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PromptTile {
    /// [`PAGED_FLASH_ROWS`] consecutive rows of a seat, one query head: the plain kernels' tile.
    Rows,
    /// [`FOLDED_TOKENS`] consecutive rows of a seat, each with the [`FOLDED_HEADS`] query heads of one key head (warp `w`
    /// holds heads `2 w` and `2 w + 1` of the key head, a lane's two matrix rows one row of the seat): a selection is a
    /// row's, shared by its heads, so the block walks the union of eight rows' selections where the 64-row tile walks
    /// sixty-four, and each key and value tile it copies serves eight heads.
    Folded,
}

impl PromptTile {
    /// The rows of the pass a block holds.
    #[must_use]
    pub const fn rows(self) -> u32 {
        match self {
            Self::Rows => PAGED_FLASH_ROWS,
            Self::Folded => FOLDED_TOKENS,
        }
    }

    /// The query heads a block holds: a launch's heads are a whole number of them, and its grid's first extent is
    /// its heads over this.
    #[cfg(any(target_os = "linux", target_os = "windows", test))]
    #[must_use]
    pub const fn heads(self) -> u32 {
        match self {
            Self::Rows => 1,
            Self::Folded => FOLDED_HEADS,
        }
    }

    /// `group` heads (a launch's, [`prompt_head_group`]) cut down to a whole number of the tile's heads, at least one
    /// tile's: [`prompt_runs`] sizes a run so that one tile's heads of its records fit a launch.
    #[cfg(any(target_os = "linux", target_os = "windows", test))]
    #[must_use]
    pub const fn head_group(self, group: u32) -> u32 {
        let whole = group / self.heads();
        (if whole == 0 { 1 } else { whole }) * self.heads()
    }
}

/// **How a selecting pass's prompt rows run on an architecture** (Qwen4-35B-A3B's sparse attention): the selected tile
/// kernel's [`PromptTile`], and the first position from which a row runs the one-row attention instead (`u32::MAX`:
/// none). A row of either answers the one-row attention's bits of its own length, so the choice moves no bit. The
/// architecture's row is [`super::paged_flash_decode::FlashSplitRule::selected_prompt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SelectedPrompt {
    pub(crate) tile: PromptTile,
    pub(crate) rows_from: u32,
}

/// A tile run [`prompt_runs`] is still growing.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
#[derive(Clone, Copy)]
struct OpenRun {
    /// The run's split, or 0 for a run of decode rows.
    split: u32,
    first_tile: u32,
    tiles: u32,
    first_row: u32,
    rows: u32,
    /// The longest key range of the run's rows.
    longest: u32,
    /// The split holding the least first visible position of the run's rows.
    first_split: u32,
}

/// The launches of a prompt pass of seats whose chunks start at positions `firsts` (`per_seat` rows each), so that every
/// row gets the bits of the one-row decode attention of its own length over `kv_heads` key heads: a tile whose longest row keeps the
/// effective split ([`paged_flash_decode_effective_split`]) runs the tile kernel, in groups of tiles whose records of one head
/// of `head_dim` (of [`split_record_floats`] under `accumulate`) fit what one launch holds on `target`
/// ([`prompt_launch_floats`] of `workspace_floats`); a tile across a doubling of the
/// split runs the decode attention row by row.
/// Under a sliding window of `window` positions (0: none) a tile run starts at the split holding the least first visible
/// position of its rows (`first_split`) and its records are those of its splits from there, so a row far past the window
/// launches and keeps the splits of its window alone, whatever its length. A selecting pass (`selected`, the
/// architecture's [`SelectedPrompt`]) runs its tiles of [`SelectedPrompt::tile`] (a run's tiles and records counted in
/// them, its records sized for one tile's heads) and a tile whose shortest row stands at or past position
/// [`SelectedPrompt::rows_from`] (its length past it) row by row; every other pass runs tiles of [`PromptTile::Rows`].
/// On a card of a layer cut in sequence slices (`slice`, the card's slice and the slices) every length, split and window
/// start is counted in the card's own rows, as the slice forms count them.
#[must_use]
#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(crate) fn prompt_runs(
    target: Target,
    per_seat: u32,
    firsts: &[u32],
    kv_heads: u32,
    (head_dim, accumulate): (u32, AttentionAccumulate),
    (window, selected, slice): (u32, Option<SelectedPrompt>, Option<(u32, u32)>),
    workspace_floats: usize,
) -> Vec<PromptAttentionRun> {
    // a card of a layer cut in sequence slices (`slice`: the card's slice and the slices) counts every length and window
    // start in its own rows, as its slice form does on the card (`partition::slice_positions`)
    let count = |positions: u32| {
        slice.map_or(positions, |(slice, slices)| {
            tenta_tensor_parallel::partition::slice_positions(
                positions as usize,
                slice as usize,
                slices as usize,
            ) as u32
        })
    };
    let SelectedPrompt { tile, rows_from } = selected.unwrap_or(SelectedPrompt {
        tile: PromptTile::Rows,
        rows_from: u32::MAX,
    });
    let tile_rows = tile.rows();
    let tps = per_seat.div_ceil(tile_rows);
    let mut runs: Vec<PromptAttentionRun> = Vec::new();
    let mut open: Option<OpenRun> = None;
    let close = |runs: &mut Vec<PromptAttentionRun>, run: OpenRun| {
        runs.push(if run.split != 0 {
            PromptAttentionRun::Tiles {
                first_tile: run.first_tile,
                tiles: run.tiles,
                first_row: run.first_row,
                rows: run.rows,
                splits: run.longest.div_ceil(run.split),
                split: run.split,
                first_split: run.first_split,
            }
        } else {
            PromptAttentionRun::Rows {
                first_row: run.first_row,
                rows: run.rows,
            }
        });
    };
    let fits = |tiles: u32, split: u32, longest: u32, first_split: u32| {
        split_workspace_floats(
            (tiles * tile_rows) as usize,
            tile.heads(),
            head_dim,
            longest.div_ceil(split) - first_split,
            accumulate,
        ) <= prompt_launch_floats(target, workspace_floats)
    };
    for (seat, &first) in firsts.iter().enumerate() {
        for t in 0..tps {
            let seat = seat as u32;
            let row = seat * per_seat + t * tile_rows;
            let valid = (per_seat - t * tile_rows).min(tile_rows);
            let longest = count(first + t * tile_rows + valid);
            // a tile is a tile run where every row of it has the decode attention's one effective split and the
            // tile's splits fit; a tile across a doubling of the split runs the decode attention row by row
            let true_shortest = first + t * tile_rows + 1;
            let shortest = count(true_shortest);
            let split = paged_flash_decode_effective_split(target, kv_heads, longest);
            let split = if split == paged_flash_decode_effective_split(target, kv_heads, shortest)
                && shortest <= rows_from
            {
                split
            } else {
                0
            };
            // the tile's shortest row sees the least first position of its rows
            let first_split = count(window_low(true_shortest, window))
                .checked_div(split)
                .unwrap_or(0);
            let tile = seat * tps + t;
            open = match open {
                Some(run)
                    if run.split == split
                        && (split == 0
                            || fits(
                                run.tiles + 1,
                                split,
                                run.longest.max(longest),
                                run.first_split.min(first_split),
                            )) =>
                {
                    Some(OpenRun {
                        tiles: run.tiles + 1,
                        rows: run.rows + valid,
                        longest: run.longest.max(longest),
                        first_split: run.first_split.min(first_split),
                        ..run
                    })
                }
                other => {
                    if let Some(run) = other {
                        close(&mut runs, run);
                    }
                    Some(OpenRun {
                        split,
                        first_tile: tile,
                        tiles: 1,
                        first_row: row,
                        rows: valid,
                        longest,
                        first_split,
                    })
                }
            };
        }
    }
    if let Some(run) = open {
        close(&mut runs, run);
    }
    runs
}

/// Emits the positions a row's split covers: `split` doubled until the row's `len` positions fit in the row's cap of
/// splits (`ceil(len / eff) <= cap`). The cap is `splits`, except for a row of at most
/// [`PAGED_FLASH_DECODE_LONG_ROW`] positions that starts at the finest split ([`PAGED_FLASH_DECODE_FINE_SPLIT`], the
/// base of a rank of one or two key heads): its cap is at most [`PAGED_FLASH_DECODE_SHORT_SPLITS`]. A row of at most
/// `cap * split` positions keeps `split`, so the rule changes nothing for a launch whose `splits` cover its window; a
/// longer row's split is a function of its own length and the base split. `splits` is at least one; `label` names the
/// loop (unique in the kernel).
pub(super) fn emit_effective_split(
    k: &mut KernelBuilder,
    len: Reg,
    split: Reg,
    splits: Reg,
    label: &str,
) -> Result<Reg, EmitError> {
    let (eff, n, cap) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (fits, fine, short) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    k.line(format!("mov.u32 {cap}, {splits};"));
    k.line(format!(
        "setp.eq.u32 {fine}, {split}, {PAGED_FLASH_DECODE_FINE_SPLIT};"
    ));
    k.line(format!(
        "setp.le.u32 {short}, {len}, {PAGED_FLASH_DECODE_LONG_ROW};"
    ));
    k.line(format!("and.pred {fine}, {fine}, {short};"));
    k.line(format!(
        "@{fine} min.u32 {cap}, {cap}, {PAGED_FLASH_DECODE_SHORT_SPLITS};"
    ));
    k.line(format!("mov.u32 {eff}, {split};"));
    k.label(&format!("{label}_LOOP"))?;
    k.line(format!("add.u32 {n}, {len}, {eff};"));
    k.line(format!("sub.u32 {n}, {n}, 1;"));
    k.line(format!("div.u32 {n}, {n}, {eff};"));
    k.line(format!("setp.le.u32 {fits}, {n}, {cap};"));
    k.line(format!("@{fits} bra {label}_DONE;"));
    k.line(format!("shl.b32 {eff}, {eff}, 1;"));
    k.line(format!("bra {label}_LOOP;"));
    k.label(&format!("{label}_DONE"))?;
    Ok(eff)
}

/// **Positions a selection's bit covers** (Qwen4-35B-A3B's sparse attention, `tenta_reference::qwen4_exp`): a row reads
/// `select[row * select_words + (q / 4) / 32]`, bit `(q / 4) % 32`, for key position `q`.
pub const SELECTION_BLOCK_POSITIONS: u32 = 4;

/// Words of the union of a prompt tile's rows' selections a block of the selection-reading tile kernel keeps in shared
/// memory (1 KiB): the union covers a split of up to `32 * 256 * 4` = 32,768 positions from its start, and a key tile
/// past it is taken as attended (walked, each row masked by its own selection), so the bound moves no bit.
const SELECTION_UNION_WORDS: u32 = 256;

/// **What a selection-reading kernel reads one row's attended blocks from**: `select`, `select_words`, the row's index
/// (its selection is `select + row * select_words` words) and its length (its complete blocks `len / 4`, the tail past
/// them always attended). Registers the kernel keeps anyway, so a selection holds no address across the tiles.
#[derive(Clone, Copy)]
pub(super) struct SelectedRow {
    pub(super) select: Reg,
    pub(super) words: Reg,
    pub(super) row: Reg,
    pub(super) len: Reg,
}

/// The scratch registers of [`emit_row_tile_bits`] and [`emit_next_attended`].
#[derive(Clone, Copy)]
pub(super) struct SelectionScratch {
    pub(super) block: Reg,
    pub(super) word: Reg,
    pub(super) shift: Reg,
    pub(super) address: Reg,
    pub(super) flag: Reg,
}

impl SelectionScratch {
    pub(super) fn new(k: &mut KernelBuilder) -> Self {
        Self {
            block: k.reg(RegClass::B32),
            word: k.reg(RegClass::B32),
            shift: k.reg(RegClass::B32),
            address: k.reg(RegClass::B64),
            flag: k.reg(RegClass::Pred),
        }
    }
}

/// The low `bits` bits set.
const fn low_bits(bits: u32) -> u32 {
    if bits >= 32 {
        u32::MAX
    } else {
        (1 << bits) - 1
    }
}

/// Emits into `out` the blocks of the key tile at `tile` (a multiple of the key tile, so its `tile_blocks` blocks lie in
/// one selection word) that `row` attends: bit `j` for block `tile / 4 + j`, set where the row's selection sets it (a
/// word past `select_words` reads none) or where the block lies in the row's tail (`tile / 4 + j >= len / 4`).
pub(super) fn emit_row_tile_bits(
    k: &mut KernelBuilder,
    row: SelectedRow,
    s: SelectionScratch,
    tile: Reg,
    out: Reg,
    tile_blocks: u32,
) {
    let SelectionScratch {
        block,
        word,
        address,
        flag,
        ..
    } = s;
    k.line(format!("shr.u32 {block}, {tile}, 2;"));
    k.line(format!("shr.u32 {word}, {block}, 5;"));
    k.line(format!("setp.lt.u32 {flag}, {word}, {};", row.words));
    k.line(format!("mov.u32 {out}, 0;"));
    k.line(format!(
        "@{flag} mad.lo.u32 {word}, {}, {}, {word};",
        row.row, row.words
    ));
    k.line(format!(
        "@{flag} mad.wide.u32 {address}, {word}, 4, {};",
        row.select
    ));
    k.line(format!("@{flag} ld.global.nc.u32 {out}, [{address}];"));
    emit_tail_bits(k, s, out, row.len, tile_blocks);
}

/// Shifts the selection word in `out` to the tile's first block (`s.block`) and adds the blocks at or past `len / 4` (the
/// tail of a row of `len` positions), keeping the tile's `tile_blocks` bits.
fn emit_tail_bits(
    k: &mut KernelBuilder,
    s: SelectionScratch,
    out: Reg,
    len: Reg,
    tile_blocks: u32,
) {
    let SelectionScratch {
        block, word, shift, ..
    } = s;
    k.line(format!("and.b32 {shift}, {block}, 31;"));
    k.line(format!("shr.b32 {out}, {out}, {shift};"));
    // the tail: blocks from `max(len / 4, block) - block` on (a shift of 32 or more leaves none)
    k.line(format!(
        "shr.u32 {shift}, {len}, {};",
        SELECTION_BLOCK_POSITIONS.trailing_zeros()
    ));
    k.line(format!("max.u32 {shift}, {shift}, {block};"));
    k.line(format!("sub.u32 {shift}, {shift}, {block};"));
    k.line(format!("mov.b32 {word}, 0xFFFFFFFF;"));
    k.line(format!("shl.b32 {word}, {word}, {shift};"));
    k.line(format!("or.b32 {out}, {out}, {word};"));
    k.line(format!("and.b32 {out}, {out}, {};", low_bits(tile_blocks)));
}

/// Emits the advance of `cand` (a key tile) to the first tile at or past it, before `end`, whose `bits` (`tile_bits`'s
/// answer for it) are not zero, or to the first tile at or past `end`; `bits` is that tile's (zero past `end`). Every
/// thread of the block takes the same branches where `tile_bits` answers the same for all of them.
pub(super) fn emit_next_attended(
    k: &mut KernelBuilder,
    (cand, end, key_tile): (Reg, Reg, u32),
    (bits, more): (Reg, Reg),
    label: &str,
    tile_bits: impl Fn(&mut KernelBuilder, Reg, Reg),
) -> Result<(), EmitError> {
    k.line(format!("mov.u32 {bits}, 0;"));
    k.label(&format!("{label}_LOOP"))?;
    k.line(format!("setp.ge.u32 {more}, {cand}, {end};"));
    k.line(format!("@{more} bra {label}_DONE;"));
    tile_bits(k, cand, bits);
    k.line(format!("setp.ne.u32 {more}, {bits}, 0;"));
    k.line(format!("@{more} bra {label}_DONE;"));
    k.line(format!("add.u32 {cand}, {cand}, {key_tile};"));
    k.line(format!("bra {label}_LOOP;"));
    k.label(&format!("{label}_DONE"))?;
    Ok(())
}

/// Emits the zero-fill of a copied piece whose key (`key`, its index in the tile) lies in a block that `bits` (the tile's
/// attended blocks) leaves out: `inside` cleared, so its copy reads nothing. `scratch` is free.
pub(super) fn emit_unattended_piece(
    k: &mut KernelBuilder,
    (key, bits, scratch, inside): (Reg, Reg, Reg, Reg),
) {
    k.line(format!("shr.u32 {scratch}, {key}, 2;"));
    k.line(format!("shr.b32 {scratch}, {bits}, {scratch};"));
    k.line(format!("and.b32 {scratch}, {scratch}, 1;"));
    k.line(format!("setp.ne.and.u32 {inside}, {scratch}, 0, {inside};"));
}

/// Emits the selection's mask of a lane's scores `s` (the key tile's columns `nt * 8 + 2 t + (i & 1)`, rows `i < 2` and
/// `i >= 2`, block `2 nt + t / 2` of the tile): a score whose position's block the row's tile bits (`rows`, shifted here by
/// the lane's `t / 2`) leave out is `-inf`, so its probability is an exact zero and the row's maximum does not move. `x`
/// and `off` are scratch.
pub(super) fn emit_selection_mask(
    k: &mut KernelBuilder,
    s: &[[Reg; 4]],
    (rows, t): ([Reg; 2], Reg),
    (x, off): (Reg, Reg),
) {
    k.line(format!("shr.u32 {x}, {t}, 1;"));
    if rows[0] == rows[1] {
        k.line(format!("shr.b32 {}, {}, {x};", rows[0], rows[0]));
    } else {
        for row in rows {
            k.line(format!("shr.b32 {row}, {row}, {x};"));
        }
    }
    for (nt, c) in s.iter().enumerate() {
        for (half, row) in rows.iter().enumerate() {
            k.line(format!("and.b32 {x}, {row}, {};", 1u32 << (2 * nt)));
            k.line(format!("setp.eq.u32 {off}, {x}, 0;"));
            for reg in &c[2 * half..2 * half + 2] {
                k.line(format!("@{off} mov.b32 {reg}, 0fFF800000;"));
            }
        }
    }
}

/// **What a block of the selection-reading tile kernel keeps**: its lane's two rows' selections, the union of the block's
/// rows' selections in shared memory (`union`, from the split's first word `first_word`), the shortest of its rows'
/// lengths (`shortest`, its first row's: the tail of the union), the attended blocks of the tile walked (`cur`, the
/// union's) and of the next (`next`), and the scratch of the reads and of the mask.
struct TileSelection {
    row0: SelectedRow,
    row1: SelectedRow,
    union: Reg,
    first_word: Reg,
    shortest: Reg,
    cur: Reg,
    next: Reg,
    lane_bits: [Reg; 2],
    scratch: SelectionScratch,
    x: Reg,
    off: Reg,
    /// Whether one of the lane's rows leaves out a block of the tile its block's union takes (the guard's `ragged`).
    differs: Reg,
}

/// The registers [`emit_selection_union`] reads: the block's threads, its rows of the pass and thread, the lane's two rows
/// (`gr0`, `gr1`) and their lengths, the block's first row and valid rows, `lens`, the split's positions and where the union
/// lies (the shared base and the bytes past it).
struct UnionInputs {
    threads: u32,
    block_rows: u32,
    tid: Reg,
    rows: (Reg, Reg, Reg, Reg),
    tile_rows: (Reg, Reg),
    lens: Reg,
    split_at: (Reg, Reg),
    union_at: (Reg, u32),
}

/// Emits a selection-reading tile block's start: the lane's rows' selections, and the union of the block's rows'
/// selections over the split's words (at most [`SELECTION_UNION_WORDS`] from its first) ORed into shared memory, every
/// thread a row's words (the rows past the block's valid ones are its last), then the block's meeting.
fn emit_selection_union(
    k: &mut KernelBuilder,
    inputs: UnionInputs,
) -> Result<TileSelection, EmitError> {
    let UnionInputs {
        threads,
        block_rows,
        tid,
        rows: (gr0, gr1, len0, len1),
        tile_rows: (base_row, valid),
        lens,
        split_at: (start, end),
        union_at: (sbase, past),
    } = inputs;
    let (select, words) = (k.ld_param("select")?, k.ld_param("select_words")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let row_of = |gr: Reg, len: Reg| SelectedRow {
        select,
        words,
        row: gr,
        len,
    };
    let (row0, row1) = (row_of(gr0, len0), row_of(gr1, len1));
    let (union, first_word, shortest) = (r(k), r(k), r(k));
    k.line(format!("add.u32 {union}, {sbase}, {past};"));
    // the split's first word (a split starts at a multiple of 128 positions) and the shortest row, the first
    k.line(format!("shr.u32 {first_word}, {start}, 7;"));
    let at = rd(k);
    k.line(format!("mad.wide.u32 {at}, {base_row}, 4, {lens};"));
    k.line(format!("ld.global.u32 {shortest}, [{at}];"));
    // the union from zero
    let (slot, zero, word, last, row) = (r(k), r(k), r(k), r(k), r(k));
    let (more, any) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {zero}, 0;"));
    k.line(format!("mad.lo.u32 {slot}, {tid}, 4, {union};"));
    for j in 0..SELECTION_UNION_WORDS.div_ceil(threads) {
        if (j + 1) * threads > SELECTION_UNION_WORDS {
            k.line(format!(
                "setp.lt.u32 {more}, {tid}, {};",
                SELECTION_UNION_WORDS - j * threads
            ));
            k.line(format!(
                "@{more} st.shared.u32 [{slot}+{}], {zero};",
                4 * j * threads
            ));
        } else {
            k.line(format!(
                "st.shared.u32 [{slot}+{}], {zero};",
                4 * j * threads
            ));
        }
    }
    k.line("bar.sync 0;");
    // a thread's row (`tid % block_rows`, the last valid one past them) and its words from `first_word + tid /
    // block_rows`, a step of `threads / block_rows`, to the split's last (at most the union's)
    let rows_a_step = threads / block_rows;
    k.line(format!("and.b32 {row}, {tid}, {};", block_rows - 1));
    k.line(format!("sub.u32 {word}, {valid}, 1;"));
    k.line(format!("min.u32 {row}, {row}, {word};"));
    k.line(format!("add.u32 {row}, {row}, {base_row};"));
    let words_at = rd(k);
    k.line(format!("mul.lo.u32 {word}, {row}, {words};"));
    k.line(format!("mad.wide.u32 {words_at}, {word}, 4, {select};"));
    k.line(format!("sub.u32 {last}, {end}, 1;"));
    k.line(format!("shr.u32 {last}, {last}, 7;"));
    k.line(format!(
        "add.u32 {word}, {first_word}, {};",
        SELECTION_UNION_WORDS - 1
    ));
    k.line(format!("min.u32 {last}, {last}, {word};"));
    k.line(format!(
        "shr.u32 {word}, {tid}, {};",
        block_rows.trailing_zeros()
    ));
    k.line(format!("add.u32 {word}, {word}, {first_word};"));
    let (value, address) = (r(k), rd(k));
    k.label("UNION_LOOP")?;
    k.line(format!("setp.gt.u32 {more}, {word}, {last};"));
    k.line(format!("@{more} bra UNION_DONE;"));
    k.line(format!("setp.lt.u32 {any}, {word}, {words};"));
    k.line(format!("mov.u32 {value}, 0;"));
    k.line(format!(
        "@{any} mad.wide.u32 {address}, {word}, 4, {words_at};"
    ));
    k.line(format!("@{any} ld.global.nc.u32 {value}, [{address}];"));
    k.line(format!("setp.ne.u32 {any}, {value}, 0;"));
    k.line(format!("sub.u32 {slot}, {word}, {first_word};"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 4, {union};"));
    k.line(format!("@{any} red.shared.or.b32 [{slot}], {value};"));
    k.line(format!("add.u32 {word}, {word}, {rows_a_step};"));
    k.line("bra UNION_LOOP;");
    k.label("UNION_DONE")?;
    k.line("bar.sync 0;");
    Ok(TileSelection {
        row0,
        row1,
        union,
        first_word,
        shortest,
        cur: r(k),
        next: r(k),
        lane_bits: [r(k), r(k)],
        scratch: SelectionScratch::new(k),
        x: r(k),
        off: k.reg(RegClass::Pred),
        differs: k.reg(RegClass::Pred),
    })
}

/// Builds `paged_flash_split_f16_d{head_dim}`. Parameters `q, k_pool, v_pool, table, lens, partial`, `q_heads`,
/// `kv_heads`, `max_blocks`, `per_seat`, `splits` (records a (row, head) of `partial`), `split` (positions a split), `row_base` (added, wrapping, to a
/// row's index to give its record row: the launch's records start at its first row when this is the negated index of it),
/// `scale` (`f32`), `tile_first` (the pass's tile the grid's first row of blocks takes), `head_first`, `heads`,
/// `first_split` (the split the launch's first block of splits is: 0 for a launch over every split of the rows), `walk`
/// and `walkers` (the splits a block walks at heads of 512: block `z < walkers` of the grid's third axis takes the splits
/// from `first_split + z * walk`, at most `walk` of them, a block past them the one split `first_split + walkers * walk +
/// z - walkers`, each to `splits` and to its longest row's length, its query fragments loaded once and each split's state
/// and record its own, as a block of that split alone would write it; the kernel bounds a walk by `splits`, not by the
/// launch's span, so the words are [`paged_flash_split_launch_config`]'s and [`PromptSplitLaunch::spread`]'s, which walk
/// one over a span that ends before `splits` or over splits that are not whole key tiles; below heads of 512 a block takes
/// one split whatever the words say, [`prompt_walk`]). At heads of 512 a block keeps its key and value tiles in a ring of
/// two stages (the launch's 72 KiB of dynamic shared memory): a tile's copies are issued a tile ahead into the stage the
/// tile before it was read from, and a tile meets the whole block once (its copies landed, the other stage free) and its
/// warp pair once (the two halves of the scores). The ring is pipelined: a tile's keys land two tiles ahead and its
/// values one, so that a tile's scores are formed before the tile's meeting, from the other stage, while the tile before
/// it runs its softmax and meets its values (under `f32` accumulators into a score set of their own, emitted beside the
/// value products so the two interleave; a warp whose rows' maxima all stood still skips its output's rescale by one).
/// Every product and sum keeps its operands and order, so a row's bits are those of the tiles copied one at a time. Under
/// single-precision accumulators a visible `-inf` score is NaN, so an infinite key makes its head NaN; half accumulators
/// saturate an infinite score (`emit_half_to_f32`), but at heads of 512 (eight warps, two a 16 rows,
/// [`paged_flash_split_threads`]) they widen exactly and take the rule as well. A key or value at or past the length of
/// the block's last row is never read: its copy is zero-filled (a select, never a product with a zero weight), and a
/// chunk is one seat's consecutive positions, so that length is at most the seat's and an earlier request's NaN or
/// infinity left in a recycled block reaches no row. A non-finite value of the sequence between a row's length and the
/// block's last row's meets that row's zero weights and reaches it (the sequence holds it). A record keeps its output's
/// columns as the accumulation says ([`RecordColumns::of`]): half accumulators store their halves as they stand, and the
/// combine built for the same accumulation widens them as this kernel would have.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width [`paged_flash_split_supports`] refuses, or a builder error.
pub fn paged_flash_prompt_split_f16(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    paged_flash_split(
        target,
        head_dim,
        false,
        accumulate,
        false,
        RecordColumns::of(accumulate),
        None,
    )
}

/// Builds `paged_flash_split_f16_d{head_dim}{_acc16}_win`: [`paged_flash_prompt_split_f16`] over a sliding window. Its
/// parameters are that kernel's, then `window` and `pitch` (`u32`) and `origins` (one `u32` a row: a seat's rows read
/// position `p` at table entry `(p >> 4) - origins[row]`), then `tier_k`, `tier_v`, `tier_from` and `tier_pitch`: an entry
/// at or past `tier_from` names slot `entry - tier_from` over those bases (`u32::MAX` for none), its 16 rows `tier_pitch`
/// elements apart (a host store read in place: the pool's `pitch`, its bases at the layer's offset; a staged pass's
/// window, `tenta_pool_runtime::staged_pass`: the layer's key heads alone, its bases at the window), then `records_from`,
/// the first split the records hold (the run's `first_split`; a staged part launches a span of the run's splits from a
/// later one and writes their records in the run's slots), the offset arithmetic after the base the same, so a block's bits do not depend on where it lies: a row of length `len` sees the positions
/// `max(0, len - window) .. len` (`tenta_schedule::shared_kv::first_visible` of its position), every position at
/// `window` 0. Its pools are position-major, as the windowed decode kernel's
/// ([`super::paged_flash_decode::paged_flash_decode_split_windowed_f16`], whose bases, alignment and 64-bit placement it
/// shares).
/// The tiles and splits stay absolute: a position below a row's first visible one scores `-inf`, a position
/// below the block's first row's is never read (its copy is zero-filled; a seat's rows hold consecutive positions, so
/// that row's is the least), and a block whose split lies wholly below it returns at once. **The walk covers the
/// window**: a block walks its split's key tiles from the one holding its first row's first visible position (that
/// position rounded down to the key tile, 32 positions at heads of 256) to its last row's length, and the host
/// launches a run's splits from `first_split`, the split holding the least first visible position of the run's rows
/// ([`PromptAttentionRun::Tiles`]), so a row far past the window launches, walks and keeps the splits of its window
/// alone. Its records are the run's splits only: a (row, head) holds `splits - records_from` of them, split `z` in
/// slot `z - records_from` ([`paged_flash_combine_windowed_f32`] reads them so). A split below `first_split` holds no
/// position a row of the launch sees, so its block would have returned at once and its record is never read: the
/// launch's grid, not a row's bits, is what the bound changes. A visible score that is not
/// finite makes the head's outputs NaN, as in the decode kernel. A tile wholly below a row's
/// window leaves its state as it was, so a row's bits are those of [`super::paged_flash_decode::paged_flash_decode_split_windowed_f16`]
/// at its length, whatever rows share its block, while its sequence's values its tiles hold are finite: a tile's weights
/// of zero still multiply the values of the sequence's positions the row does not see (from the block's first row's
/// window to its own, and from its length to the block's last row's, as in the kernels without a window), so a
/// non-finite value of the sequence there reaches the row. A position at or past the block's last row's length is never
/// read, as in [`paged_flash_prompt_split_f16`].
///
/// Heads of 512 are built too (Gemma 4's full layers read at their place, `window` 0): the ring's copies read a pool
/// block's 16 rows at `pitch` elements a row from the key head's place in them, and a block that walks several splits
/// (`walk`, `walkers`) starts at the split holding its first row's first visible position where its walk starts below
/// it, the splits it passes keeping their records unwritten as blocks of one of them alone would. Their kernel without a
/// window widens exactly already, so a window that reaches every row's start answers its bits over the head-major copy
/// of the same keys and values whatever the scores.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width the kernel is not built for, or a builder error.
pub fn paged_flash_prompt_split_windowed_f16(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    paged_flash_split(
        target,
        head_dim,
        false,
        accumulate,
        true,
        RecordColumns::of(accumulate),
        None,
    )
}

/// Builds `paged_flash_split_e4m3_d{head_dim}` (`_ph` the road of `powers` [`CodePowers::Halves`] where the two differ,
/// [`code_powers_ride_the_scales`]): [`paged_flash_prompt_split_f16`] over an E4M3 pool (a pool row is `head_dim` code
/// bytes read under the layer's static `k_scale` and `v_scale`, the launch's last words, folded as every reader of the
/// pool folds them, [`super::paged_flash::ScaleFold`]).
///
/// **At heads whose rows are whole 64 columns (64, 128, 192, 256), on a target whose row says so
/// ([`codes_widened_in_registers`]: sm_121a), its codes are widened in registers**: a tile's key and value codes are
/// copied a tile ahead into one of two stages (rows of `head_dim + 16` bytes, a static array: 20 KiB at heads of 64, 36
/// KiB at 128, 26 KiB at 192, 34 KiB at 256, where the half tiles and one staging took 24, 48, 36 and 48 KiB), and each
/// warp builds its matrix fragments from them right before its products, `value(code) * 2^e` as
/// [`super::paged_flash::CodePiece::scaled`] widens them (under `f32` accumulators `2^e` rides the score scale and the
/// record instead where `powers` says so, [`CodePowers`]): a key fragment's four codes one word (a step of keys
/// permuted in place at the tile's meeting), a value fragment's codes of a row and the row after it paired (the
/// output's columns permuted inside a 64-column group, each column summing the same products in the same key order, its
/// record the same). No half tile is written and a tile has one block-wide meeting; the products, their order and a
/// row's bits are those of the half tiles. Other widths and targets widen a staged tile into half tiles at the tile's
/// start. At heads of 256 the register road reads some of a lane's Q fragments from shared memory past the stages at
/// each tile's scores ([`q_shared_fragments`]: 6 KiB on sm_121a).
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width other than 64, 128 or 256, or a builder error.
pub fn paged_flash_prompt_split_e4m3(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
    powers: CodePowers,
) -> Result<PtxKernel, EmitError> {
    paged_flash_split_built(
        target,
        head_dim,
        (Some(powers), false),
        accumulate,
        (false, false),
        RecordColumns::of(accumulate),
        None,
    )
}

/// Builds `paged_flash_split_f16_d{head_dim}{_acc16}{_hrec}_sel` (`_sel_fold` for [`PromptTile::Folded`]):
/// [`paged_flash_prompt_split_f16`] reading a selection of each row's key blocks (Qwen4-35B-A3B's sparse attention).
/// Its parameters are that kernel's, then `select` (one `u32` a bit of 32 blocks of [`SELECTION_BLOCK_POSITIONS`]
/// positions, `select_words` words a row, indexed by the pass's row as `lens` is) and `select_words`, then `tier_k`,
/// `tier_v` and `tier_from`: an entry at or past `tier_from` names slot `entry - tier_from` of a host store read in
/// place, laid out as the pools (a slot a block, its key heads head-major), over those bases (`u32::MAX` for none);
/// only the base moves, so a block's bits do not depend on where it lies. A row of length `len` attends key position `q
/// < len` iff `q >= 4 * (len / 4)` (the tail) or bit `(q / 4) % 32` of `select[row * select_words + (q / 4) / 32]` is
/// set (a word past `select_words` sets none): a position it leaves out scores `-inf`, so its probability is an exact
/// zero and the row's maximum does not move, as [`super::paged_flash_decode::paged_flash_decode_split_selected_f16`]
/// masks it. A block first ORs its rows' words over its split into shared memory (the union, [`SELECTION_UNION_WORDS`]
/// words from the split's start, a tile past them taken as attended): a key tile no row of the block attends a position
/// of is skipped, and a position no row attends is zero-filled in the copies. A row the tile walks but does not attend
/// keeps its state (an all `-inf` tile multiplies its sums by one, or leaves the empty state empty), so a row's bits do
/// not depend on the rows beside it (while the sequence's values are finite: a value of a position another row attends
/// meets the row's zero weight, as past a row's length in the kernel without a selection). Every other instruction is
/// the kernel's own, in its order, so a row whose selection sets every block below `len / 4` has that kernel's bits.
/// Built over an f16 pool without a window, below heads of 512.
///
/// **The tile** (`tile`): a block holds 64 rows of one query head ([`PromptTile::Rows`], grid `(heads, tiles of 64 rows,
/// splits)`), or 8 rows each with the 8 query heads of one key head ([`PromptTile::Folded`], grid `(heads / 8, tiles of 8
/// rows, splits)`, block `x` the key head of the launch's heads `head_first + 8 x ..`; the launch's heads are a whole
/// number of key heads, and a model's key head answers exactly [`FOLDED_HEADS`] query heads). A folded block's union is
/// its 8 rows' selections; a row's record is the same `(row, head, split)` slot in both, so the combine is one.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width the kernel is not built for, or a builder error.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(crate) fn paged_flash_prompt_split_selected_f16(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
    tile: PromptTile,
) -> Result<PtxKernel, EmitError> {
    paged_flash_split(
        target,
        head_dim,
        false,
        accumulate,
        false,
        RecordColumns::of(accumulate),
        Some(tile),
    )
}

/// Builds `paged_flash_split_e4m3_d{head_dim}{_acc16}{_hrec}_sel` (`_sel_fold` for [`PromptTile::Folded`]):
/// [`paged_flash_prompt_split_selected_f16`] over the scaled E4M3 pool, its codes copied a tile ahead and widened as
/// [`paged_flash_prompt_split_e4m3`] widens them, the layer's `k_scale` and `v_scale` its last parameters and folded out of
/// the tile (decision A of 2026-12-17). The `Stream` engine's `--kv-cache fp8`.
///
/// # Errors
/// As [`paged_flash_prompt_split_selected_f16`].
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
pub(crate) fn paged_flash_prompt_split_selected_e4m3(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
    tile: PromptTile,
) -> Result<PtxKernel, EmitError> {
    paged_flash_split(
        target,
        head_dim,
        true,
        accumulate,
        false,
        RecordColumns::of(accumulate),
        Some(tile),
    )
}

/// The split kernel whose records keep their output's columns as `columns` says: the builders pass the accumulation's
/// own ([`RecordColumns::of`]); `f32` columns under half accumulators (the widened values, as the combine of half columns
/// widens them) are built for the test that holds the two to the same bits alone. `selected` reads each row's selection
/// over its tile ([`paged_flash_prompt_split_selected_f16`]); `None` builds the 64-row tile without one.
#[allow(clippy::fn_params_excessive_bools)]
fn paged_flash_split(
    target: Target,
    head_dim: u32,
    e4m3: bool,
    accumulate: AttentionAccumulate,
    windowed: bool,
    record: RecordColumns,
    selected: Option<PromptTile>,
) -> Result<PtxKernel, EmitError> {
    paged_flash_split_built(
        target,
        head_dim,
        (e4m3.then_some(CodePowers::Scales), false),
        accumulate,
        (windowed, false),
        record,
        selected,
    )
}

/// Builds `paged_flash_split_fp8_d{head_dim}_win`: [`paged_flash_prompt_split_windowed_f16`] over the plain E4M3 pool
/// (`paged_flash::CodePiece`: a byte an element, no scale, a key stored as the code of 16 times it), its pitch, offsets
/// and tier pitch in elements, which are bytes here. A row answers the half-precision kernel's bits over a cache holding
/// the widened numbers, under `accumulate` (its records the accumulation's own columns), on every target.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width the kernel is not built for, or a builder error.
pub fn paged_flash_prompt_split_windowed_fp8(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    paged_flash_split_built(
        target,
        head_dim,
        (None, true),
        accumulate,
        (true, false),
        RecordColumns::of(accumulate),
        None,
    )
}

/// [`paged_flash_split`], and (`codes`) its reads of the plain E4M3 pool ([`paged_flash_prompt_split_windowed_fp8`]);
/// `e4m3` the scaled pool's road of its planes' powers ([`CodePowers`]), `None` no scaled pool.
#[allow(clippy::too_many_lines, clippy::fn_params_excessive_bools)]
fn paged_flash_split_built(
    target: Target,
    head_dim: u32,
    (e4m3, codes): (Option<CodePowers>, bool),
    accumulate: AttentionAccumulate,
    (windowed, sliced): (bool, bool),
    record: RecordColumns,
    selected: Option<PromptTile>,
) -> Result<PtxKernel, EmitError> {
    let powers = e4m3;
    let e4m3 = powers.is_some();
    if codes && (e4m3 || !windowed || selected.is_some()) {
        return Err(EmitError::BadOperand(
            "the plain E4M3 pool is read under a window, without a selection",
        ));
    }
    // **the scaled pool** (`e4m3`, ADR-0050 amendment of 2026-12-16) is a pool of codes read under its layer's static
    // scales: its copies, stagings and widening points are the plain pool's, a tile's codes copied a tile ahead of their
    // widening, and only its widening differs ([`super::paged_flash::CodePiece::scaled`])
    let scaled = e4m3;
    let codes = codes || scaled;
    // a pool element's bytes: a half, or an E4M3 code
    let element_bytes: u32 = if codes { 1 } else { 2 };
    let folded = selected == Some(PromptTile::Folded);
    let tile_rows = selected.map_or(PAGED_FLASH_ROWS, PromptTile::rows);
    let selected = selected.is_some();
    if sliced && (!windowed || e4m3 || selected) {
        return Err(EmitError::BadOperand(
            "a slice form is built over an f16 pool or plain codes under a window, without a selection",
        ));
    }
    if record == RecordColumns::Half && accumulate == AttentionAccumulate::F32 {
        return Err(EmitError::BadOperand(
            "records of half columns hold half accumulators only",
        ));
    }
    if e4m3 && windowed {
        return Err(EmitError::BadOperand(
            "a sliding window over an E4M3 pool is not built",
        ));
    }
    if !paged_flash_split_supports(head_dim) {
        return Err(EmitError::BadOperand(
            "head_dim must be a multiple of 16 from 64 to 256, a multiple of 32 past 144, or 512",
        ));
    }
    // heads of 512: eight warps, two a 16 rows; the even one forms the scores over the first half of the head width, the
    // odd one over the second, each sums the two halves in `f32` (so both hold the same scores) and owns its half of the
    // output columns
    let wide_head = head_dim == PAGED_FLASH_WIDE_HEAD;
    if wide_head && e4m3 {
        return Err(EmitError::BadOperand(
            "heads of 512 are built over an f16 pool",
        ));
    }
    if selected && (windowed || wide_head) {
        return Err(EmitError::BadOperand(
            "a selection is read over an f16 or E4M3 pool without a window, below heads of 512",
        ));
    }
    let threads = paged_flash_split_threads(head_dim);
    let d = head_dim;
    let key_tile = key_tile(d);
    let ksteps = d / 16;
    // the 16-wide steps of the head width a warp's scores take, and the output columns a warp owns
    let qsteps = if wide_head { ksteps / 2 } else { ksteps };
    let columns = if wide_head { d / 2 } else { d };
    let ntiles_d = columns / 8;
    // unpadded rows with their 16-byte pieces swizzled by the row (piece ^ row % 8) where a row is a multiple of 128 bytes
    let swizzled = (d * 2).is_multiple_of(128);
    let pitch = if swizzled { d * 2 } else { d * 2 + 16 };
    let tile_bytes = key_tile * pitch;
    // heads of 512 keep a ring of two stages, each a key tile then a value tile: the copies of a tile land in one stage
    // while the tile before it is read from the other ([`split_ring_bytes`])
    let ring = wide_head;
    // **the scaled pool's codes widened beside the products** (`in_registers`: heads below 512 whose rows are whole 64
    // columns, no window, no selection): a tile's codes stay where their copies land, two stages of a key tile's and a
    // value tile's codes (rows of `d + 16` bytes, unswizzled), and each warp widens its matrix fragments from them right
    // before their products ([`RegisterCodes`]); no half tile is written, and a tile has one block-wide meeting
    let in_registers = scaled
        && !selected
        && !windowed
        && !ring
        && d.is_multiple_of(64)
        && codes_widened_in_registers(target);
    // **the register road's powers ride the `f32` scales** where the build is asked so ([`CodePowers`]): a fragment's
    // halves are the codes' values, not times `2^e`, and the keys' `2^e` multiplies the score scale and the values' the
    // record's, so each scale is the layer's own (`fold * 2^e`, exactly `s`). Bit for bit the products of `2^e` times
    // the halves: a half times a half is exact in the tensor cores' `f32` sums, which align each sum to its largest
    // term (so a power of two on one operand moves every sum by that power and rounds it alike: no term reaches `f32`'s
    // subnormals, the least `2^-24 * 2^-9`), and a score or an output times `fold` then `2^e` is the one rounding of it
    // times `s` while the score multiplier `scale2 * k_scale` is exact, which the host holds a layer to
    // ([`CodePowers::of_layer`]). Half accumulators keep `2^e` in the halves (a half sum's range is not a power's).
    let two_roads = in_registers && code_powers_ride_the_scales(target, d, accumulate);
    let powers_in_scales = two_roads && powers == Some(CodePowers::Scales);
    // (the build that keeps them in the halves where the two differ, named apart)
    let powers_in_halves = two_roads && powers == Some(CodePowers::Halves);
    let code_pitch = d + 16;
    let code_plane = key_tile * code_pitch;
    let code_stage = 2 * code_plane;
    // the Q fragments read from shared memory (a lane's 16 bytes each, a fragment's lanes together), past the tiles
    let q_shared = if !ring && !selected && !windowed && (!codes || in_registers) {
        q_shared_fragments(target, d, accumulate, scaled)
    } else {
        0
    };
    let q_shared_at = if in_registers {
        2 * code_stage
    } else {
        2 * tile_bytes
    };
    let q_shared_bytes = q_shared * threads * 16;
    let parts = d * 2 / 16; // pieces a key: 16 bytes of halves, eight elements
    let per_thread = key_tile * parts / threads;
    let mut k = KernelBuilder::new(
        target,
        &format!(
            "paged_flash_split_{}_d{d}{}{}{}{}{}",
            if e4m3 {
                "e4m3"
            } else if codes {
                "fp8"
            } else {
                "f16"
            },
            accumulate.suffix(),
            record.suffix(),
            if windowed { "_win" } else { "" },
            if sliced { "_slc" } else { "" },
            if folded {
                "_sel_fold"
            } else if selected {
                "_sel"
            } else if powers_in_halves {
                "_ph"
            } else {
                ""
            }
        ),
    )?;
    k.exact_block([threads, 1, 1])?;
    let blocks = flash_split_rule(target).tile_blocks_per_sm;
    // a block of heads of 512 takes an SM's registers
    k.min_ctas(if wide_head {
        1
    } else if matches!(d, 64 | 112 | 128) {
        blocks[0]
    } else {
        blocks[1]
    });
    // a pool of codes: the staging of a tile's key and value codes (half a tile's halves each) past the tiles, and past
    // the ring's exchange
    let staging_at = if ring {
        4 * tile_bytes + SPLIT_EXCHANGE_BYTES
    } else {
        2 * tile_bytes
    };
    if in_registers {
        // the two stages of codes, a static array (the launch's dynamic bytes are zero: [`split_ring_bytes`])
        debug_assert!(
            2 * code_stage + q_shared_bytes <= 48 * 1024 && split_ring_bytes(d, element_bytes) == 0
        );
        k.shared(2 * code_stage + q_shared_bytes, 0);
    } else if ring {
        debug_assert_eq!(
            4 * tile_bytes + SPLIT_EXCHANGE_BYTES + if codes { tile_bytes } else { 0 },
            split_ring_bytes(d, element_bytes)
        );
        k.shared(0, split_ring_bytes(d, element_bytes));
    } else if selected && codes {
        // the key and value tiles, the staging of their codes, then the union of the rows' selections over the split
        match split_selected_bytes(d, element_bytes) {
            0 => {
                k.shared(3 * tile_bytes + 4 * SELECTION_UNION_WORDS, 0);
            }
            dynamic => {
                debug_assert_eq!(dynamic, 3 * tile_bytes + 4 * SELECTION_UNION_WORDS);
                k.shared(0, dynamic);
            }
        }
    } else if selected {
        // the key and value tiles, then the union of the rows' selections over the split
        k.shared(2 * tile_bytes + 4 * SELECTION_UNION_WORDS, 0);
    } else if codes {
        // the two tiles and the staging of their codes, as dynamic memory past the 48 KiB a static array may take
        match split_ring_bytes(d, element_bytes) {
            0 => {
                k.shared(3 * tile_bytes, 0);
            }
            dynamic => {
                debug_assert_eq!(dynamic, 3 * tile_bytes);
                k.shared(0, dynamic);
            }
        }
    } else {
        debug_assert!(2 * tile_bytes + q_shared_bytes <= 48 * 1024);
        k.shared(2 * tile_bytes + q_shared_bytes, 0);
    }
    for name in ["q", "k_pool", "v_pool", "table", "lens", "partial"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "q_heads",
        "kv_heads",
        "max_blocks",
        "per_seat",
        "splits",
        "split",
        "row_base",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    k.param("tile_first", ArgKind::U32)?;
    k.param("head_first", ArgKind::U32)?;
    k.param("heads", ArgKind::U32)?;
    k.param("first_split", ArgKind::U32)?;
    k.param("walk", ArgKind::U32)?;
    k.param("walkers", ArgKind::U32)?;
    if selected {
        k.param("select", ArgKind::Ptr)?;
        k.param("select_words", ArgKind::U32)?;
        // **the store's bases** (a host store read in place, head-major as the pools): an entry at or past `tier_from`
        // names slot `entry - tier_from` over `tier_k`/`tier_v`; `tier_from` `u32::MAX` reads every entry over the pools
        for name in ["tier_k", "tier_v"] {
            k.param(name, ArgKind::Ptr)?;
        }
        k.param("tier_from", ArgKind::U32)?;
    }
    if windowed {
        k.param("window", ArgKind::U32)?;
        k.param("pitch", ArgKind::U32)?;
        // **a row's table begins at its lane's origin** (ADR-0069 amendment of 2026-12-05, NVIDIA's form): a seat's rows
        // read position `p` at entry `(p >> 4) - origins[seat_row]`
        k.param("origins", ArgKind::Ptr)?;
        // **the store's bases** (a host store read in place): an entry at or past `tier_from` names slot `entry -
        // tier_from` over `tier_k`/`tier_v`; `tier_from` `u32::MAX` reads every entry over the pools
        for name in ["tier_k", "tier_v"] {
            k.param(name, ArgKind::Ptr)?;
        }
        k.param("tier_from", ArgKind::U32)?;
        k.param("tier_pitch", ArgKind::U32)?;
        // **the first split the records hold** (a part of a staged pass launches some of the run's splits, its records in
        // the run's slots): the run's own first split for a launch over the run
        k.param("records_from", ArgKind::U32)?;
    }
    if sliced {
        slice_params(&mut k)?;
    }
    if e4m3 {
        // the layer's static scales ([`super::paged_flash::CodePiece::scaled`])
        k.param("k_scale", ArgKind::F32)?;
        k.param("v_scale", ArgKind::F32)?;
    }
    let (q, kp, vp, table, lens, partial) = (
        k.ld_param("q")?,
        k.ld_param("k_pool")?,
        k.ld_param("v_pool")?,
        k.ld_param("table")?,
        k.ld_param("lens")?,
        k.ld_param("partial")?,
    );
    let (q_heads, kv_heads, max_blocks, per_seat, splits, split, row_base) = (
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("max_blocks")?,
        k.ld_param("per_seat")?,
        k.ld_param("splits")?,
        k.ld_param("split")?,
        k.ld_param("row_base")?,
    );
    let scale = k.ld_param("scale")?;
    let tile_first = k.ld_param("tile_first")?;
    let (head_first, heads) = (k.ld_param("head_first")?, k.ld_param("heads")?);
    let first_split = k.ld_param("first_split")?;
    // a block of heads of 512 among the launch's first `walkers` walks `walk` consecutive splits (one such block holds an
    // SM, so its fixed cost is worth amortising) and a block past them one ([`paged_flash_split_walkers`]); a narrower
    // kernel's block keeps one split, whatever the words say (a walk's loop around the tiles moves its registers past what
    // its blocks an SM leave), and the launch refuses any other walk for it
    let walks = wide_head;
    let walk = if walks {
        Some((k.ld_param("walk")?, k.ld_param("walkers")?))
    } else {
        None
    };
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, lane, wid, g, t) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (head, tile, tps, seat, first, valid, seat_row, base_row) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (group, kvh, tmp, tmp2) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    // the head of the lane's first row and of its second: the block's one head, or (folded) the key head's heads `2 wid`
    // and `2 wid + 1` of block `x`'s key head
    let head1 = if folded { r(&mut k) } else { head };
    if folded {
        k.line(format!(
            "shr.u32 {tmp}, {head_first}, {};",
            FOLDED_HEADS.trailing_zeros()
        ));
        k.line(format!("mov.u32 {kvh}, %ctaid.x;"));
        k.line(format!("add.u32 {kvh}, {kvh}, {tmp};"));
        k.line(format!(
            "shl.b32 {head}, {kvh}, {};",
            FOLDED_HEADS.trailing_zeros()
        ));
        k.line(format!("mad.lo.u32 {head}, {wid}, 2, {head};"));
        k.line(format!("add.u32 {head1}, {head}, 1;"));
    } else {
        k.line(format!("mov.u32 {head}, %ctaid.x;"));
        k.line(format!("add.u32 {head}, {head}, {head_first};"));
    }
    k.line(format!("mov.u32 {tile}, %ctaid.y;"));
    k.line(format!("add.u32 {tile}, {tile}, {tile_first};"));
    k.line(format!("add.u32 {tps}, {per_seat}, {};", tile_rows - 1));
    k.line(format!(
        "shr.u32 {tps}, {tps}, {};",
        tile_rows.trailing_zeros()
    ));
    k.line(format!("div.u32 {seat}, {tile}, {tps};"));
    k.line(format!("mul.lo.u32 {tmp}, {seat}, {tps};"));
    k.line(format!("sub.u32 {first}, {tile}, {tmp};"));
    k.line(format!(
        "shl.b32 {first}, {first}, {};",
        tile_rows.trailing_zeros()
    ));
    k.line(format!("sub.u32 {valid}, {per_seat}, {first};"));
    k.line(format!("min.u32 {valid}, {valid}, {tile_rows};"));
    k.line(format!("mul.lo.u32 {seat_row}, {seat}, {per_seat};"));
    k.line(format!("add.u32 {base_row}, {seat_row}, {first};"));
    if !folded {
        k.line(format!("div.u32 {group}, {q_heads}, {kv_heads};"));
        k.line(format!("div.u32 {kvh}, {head}, {group};"));
    }

    // this lane's two rows (clamped into the tile), their lengths and validity
    let (lr0, lr1, gr0, gr1, len0, len1, kmax) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (ok0, ok1) = (p(&mut k), p(&mut k));
    let (la, lb) = (rd(&mut k), rd(&mut k));
    // heads of 512: the warp's 16 rows (`wid / 2`) and its half of the head width (`wid % 2`)
    let half_of = if wide_head {
        let (h, rows) = (r(&mut k), r(&mut k));
        k.line(format!("and.b32 {h}, {wid}, 1;"));
        k.line(format!("shr.u32 {rows}, {wid}, 1;"));
        k.line(format!("mad.lo.u32 {lr0}, {rows}, 16, {g};"));
        Some(h)
    } else if folded {
        // a lane's two matrix rows are one row of the block, of two heads
        k.line(format!("mov.u32 {lr0}, {g};"));
        None
    } else {
        k.line(format!("mad.lo.u32 {lr0}, {wid}, 16, {g};"));
        None
    };
    if folded {
        k.line(format!("mov.u32 {lr1}, {lr0};"));
    } else {
        k.line(format!("add.u32 {lr1}, {lr0}, 8;"));
    }
    k.line(format!("setp.lt.u32 {ok0}, {lr0}, {valid};"));
    k.line(format!("setp.lt.u32 {ok1}, {lr1}, {valid};"));
    k.line(format!("sub.u32 {tmp}, {valid}, 1;"));
    k.line(format!("min.u32 {gr0}, {lr0}, {tmp};"));
    k.line(format!("min.u32 {gr1}, {lr1}, {tmp};"));
    k.line(format!("add.u32 {gr0}, {gr0}, {base_row};"));
    k.line(format!("add.u32 {gr1}, {gr1}, {base_row};"));
    k.line(format!("mad.wide.u32 {la}, {gr0}, 4, {lens};"));
    k.line(format!("ld.global.u32 {len0}, [{la}];"));
    k.line(format!("mad.wide.u32 {lb}, {gr1}, 4, {lens};"));
    k.line(format!("ld.global.u32 {len1}, [{lb}];"));
    // the block's longest row is its last valid one
    k.line(format!("add.u32 {tmp}, {base_row}, {valid};"));
    k.line(format!("sub.u32 {tmp}, {tmp}, 1;"));
    k.line(format!("mad.wide.u32 {la}, {tmp}, 4, {lens};"));
    k.line(format!("ld.global.u32 {kmax}, [{la}];"));
    // a slice form: the rows' true lengths kept for their windows, then every length counted in the card's rows
    let slice = if sliced {
        Some(slice_count(&mut k)?)
    } else {
        None
    };
    let true_lens = slice.map(|slice| {
        let (true0, true1) = (r(&mut k), r(&mut k));
        k.line(format!("mov.u32 {true0}, {len0};"));
        k.line(format!("mov.u32 {true1}, {len1};"));
        for len in [len0, len1, kmax] {
            emit_slice_positions(&mut k, len, slice);
        }
        (true0, true1)
    });
    // the split's positions: a block whose (first) split starts past its longest row has nothing to add
    let (z, start, end) = (r(&mut k), r(&mut k), r(&mut k));
    let idle = p(&mut k);
    // a launch may cover a span of the rows' splits: its first block is split `first_split`, so every record lands in its
    // own slot and the combine folds them all in ascending order; a walking block `b` starts at split `first_split + b *
    // walk` and walks at most to the rows' last record (`splits`)
    k.line(format!("mov.u32 {z}, %ctaid.z;"));
    if let Some((walk, walkers)) = walk {
        // the first `walkers` blocks walk `walk` splits each; a block past them takes the one split past the walkers'
        k.line(format!("min.u32 {tmp}, {z}, {walkers};"));
        k.line(format!("sub.u32 {tmp2}, {z}, {tmp};"));
        k.line(format!("mad.lo.u32 {z}, {tmp}, {walk}, {first_split};"));
        k.line(format!("add.u32 {z}, {z}, {tmp2};"));
    } else {
        k.line(format!("add.u32 {z}, {z}, {first_split};"));
    }
    k.line(format!("mul.lo.u32 {start}, {z}, {split};"));
    k.line(format!("setp.ge.u32 {idle}, {start}, {kmax};"));
    k.line(format!("@{idle} ret;"));
    if !walks {
        k.line(format!("add.u32 {end}, {start}, {split};"));
        k.line(format!("min.u32 {end}, {end}, {kmax};"));
    }
    // under a window: each of this lane's rows' first visible position (`len - window` where the window is shorter
    // than the row, else 0) and the block's least, its first row's; a split that ends at or below the least has nothing
    // to add
    // under a window the pool is position-major (`tenta_pool_runtime::KvRows`): a position's row holds `pitch` elements,
    // the layer's from the pool's base (the host passes the base at the layer's offset), its key heads side by side
    let row_pitch = if windowed {
        Some(k.ld_param("pitch")?)
    } else {
        None
    };
    // a block's bytes under a window (`16` positions of `pitch` halves, [`block_pitch`]): a block is placed by a 64-bit
    // product of its entry, so a pool reaches the table's every block whatever its pitch
    // a copied block's own pitch and bytes: the tier's where its id names a tier slot (`tier_pitch`), else the pool's
    let block_pitch = if windowed {
        Some((k.ld_param("tier_pitch")?, r(&mut k), r(&mut k)))
    } else {
        None
    };
    let lows = if windowed {
        let window = k.ld_param("window")?;
        let (low0, low1, lowest, short) = (r(&mut k), r(&mut k), r(&mut k), p(&mut k));
        k.line(format!("mad.wide.u32 {la}, {base_row}, 4, {lens};"));
        k.line(format!("ld.global.u32 {lowest}, [{la}];"));
        let (true0, true1) = true_lens.unwrap_or((len0, len1));
        for (low, len) in [(low0, true0), (low1, true1), (lowest, lowest)] {
            k.line(format!("setp.ne.u32 {short}, {window}, 0;"));
            k.line(format!(
                "setp.gt.and.u32 {short}, {len}, {window}, {short};"
            ));
            k.line(format!("sub.u32 {tmp}, {len}, {window};"));
            k.line(format!("selp.b32 {low}, {tmp}, 0, {short};"));
        }
        if let Some(slice) = slice {
            for low in [low0, low1, lowest] {
                emit_slice_positions(&mut k, low, slice);
            }
        }
        if let Some((walk, walkers)) = walk {
            // a walking block (heads of 512) starts at the split holding the block's least visible position where its
            // walk starts below it: the splits it passes hold no position its rows see, and their records stay
            // unwritten, as a block of one of them alone returns at once. Its walk's end (the continuation's, below)
            // stays; a walk wholly below the position returns.
            k.line(format!("mov.u32 {tmp}, %ctaid.z;"));
            k.line(format!("setp.lt.u32 {short}, {tmp}, {walkers};"));
            k.line(format!("min.u32 {tmp2}, {tmp}, {walkers};"));
            k.line(format!("sub.u32 {tmp}, {tmp}, {tmp2};"));
            k.line(format!("mad.lo.u32 {tmp2}, {tmp2}, {walk}, {first_split};"));
            k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
            k.line(format!("selp.b32 {tmp2}, {walk}, 1, {short};"));
            k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
            k.line(format!("min.u32 {tmp}, {tmp}, {splits};"));
            k.line(format!("div.u32 {tmp2}, {lowest}, {split};"));
            k.line(format!("max.u32 {z}, {z}, {tmp2};"));
            k.line(format!("setp.ge.u32 {idle}, {z}, {tmp};"));
            k.line(format!("@{idle} ret;"));
            k.line(format!("mul.lo.u32 {start}, {z}, {split};"));
            k.line(format!("setp.ge.u32 {idle}, {start}, {kmax};"));
            k.line(format!("@{idle} ret;"));
        } else {
            k.line(format!("setp.le.u32 {idle}, {end}, {lowest};"));
            k.line(format!("@{idle} ret;"));
        }
        Some((low0, low1, lowest))
    } else {
        None
    };

    // Q fragments: the f32 rows rounded to half, or (a windowed build, Gemma 4's) the half rows the head preparation
    // rounded by the same `cvt.rn`, element by element, read as they are
    let q_bytes: u32 = if windowed { 2 } else { 4 };
    let afr: Vec<[Reg; 4]> = (0..qsteps)
        .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
        .collect();
    {
        let (a0, a1) = (rd(&mut k), rd(&mut k));
        let (lo, hi) = (fr(&mut k), fr(&mut k));
        for (gr, a, head) in [(gr0, a0, head), (gr1, a1, head1)] {
            k.line(format!("mad.lo.u32 {tmp}, {gr}, {q_heads}, {head};"));
            k.line(format!("mul.lo.u32 {tmp}, {tmp}, {d};"));
            k.line(format!("mad.lo.u32 {tmp}, {t}, 2, {tmp};"));
            k.line(format!("mad.wide.u32 {a}, {tmp}, {q_bytes}, {q};"));
            if let Some(h) = half_of {
                k.line(format!(
                    "mad.wide.u32 {a}, {h}, {}, {a};",
                    qsteps * 16 * q_bytes
                ));
            }
        }
        for (ks, f) in afr.iter().enumerate() {
            let off = ks as u32 * 16 * q_bytes;
            for (slot, (a, extra)) in [(a0, 0u32), (a1, 0), (a0, 8), (a1, 8)]
                .into_iter()
                .enumerate()
            {
                if windowed {
                    // the pair's two halves, the lower element in the low half: `cvt.rn.f16x2.f32`'s packing
                    k.line(format!(
                        "ld.global.b32 {}, [{a}+{}];",
                        f[slot],
                        off + extra * q_bytes
                    ));
                } else {
                    k.line(format!(
                        "ld.global.v2.f32 {{{lo},{hi}}}, [{a}+{}];",
                        off + extra * q_bytes
                    ));
                    k.line(format!("cvt.rn.f16x2.f32 {}, {hi}, {lo};", f[slot]));
                }
            }
        }
    }
    // the table row of the seat, and where its lane's row begins
    let tbase = rd(&mut k);
    k.line(format!("mul.lo.u32 {tmp}, {seat_row}, {max_blocks};"));
    k.line(format!("mad.wide.u32 {tbase}, {tmp}, 4, {table};"));
    let origin = if windowed {
        let (origins, at, origin) = (k.ld_param("origins")?, rd(&mut k), r(&mut k));
        k.line(format!("mad.wide.u32 {at}, {seat_row}, 4, {origins};"));
        k.line(format!("ld.global.u32 {origin}, [{at}];"));
        Some(origin)
    } else {
        None
    };
    // a windowed or selected build's store read in place: its bases, its first id, and the predicate and base a copy
    // selects by
    let tier = if windowed || selected {
        Some((
            k.ld_param("tier_k")?,
            k.ld_param("tier_v")?,
            k.ld_param("tier_from")?,
            p(&mut k),
            rd(&mut k),
        ))
    } else {
        None
    };
    // the base a copy of block id `block` reads over: the store's where the id names a store slot (the id made the
    // slot's), else the pool's
    // (and, under a window, the block's pitch and bytes: [`block_pitch`]'s registers)
    let tier_base = |k: &mut KernelBuilder, block: Reg, values: bool| -> Reg {
        let pool = if values { vp } else { kp };
        match tier {
            Some((tier_k, tier_v, tier_from, deep, base)) => {
                super::paged_flash_decode::emit_tier_select(
                    k,
                    (block, deep, base),
                    tier_from,
                    if values {
                        (tier_v, pool)
                    } else {
                        (tier_k, pool)
                    },
                );
                if let (Some((tier_pitch, pitch_now, bytes_now)), Some(row_pitch)) =
                    (block_pitch, row_pitch)
                {
                    k.line(format!(
                        "selp.b32 {pitch_now}, {tier_pitch}, {row_pitch}, {deep};"
                    ));
                    k.line(format!(
                        "mul.lo.u32 {bytes_now}, {pitch_now}, {};",
                        FLASH_BLOCK_POSITIONS * element_bytes
                    ));
                }
                base
            }
            None => pool,
        }
    };

    // state (a walking block sets it again at each split's start)
    let half = accumulate == AttentionAccumulate::F16;
    let o: Vec<[Reg; 4]> = (0..ntiles_d)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    let o16: Vec<[Reg; 2]> = if half {
        (0..ntiles_d).map(|_| [r(&mut k), r(&mut k)]).collect()
    } else {
        Vec::new()
    };
    let (m0, m1, l0, l1) = (fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k));
    let zero_state = |k: &mut KernelBuilder| {
        for h in &o16 {
            emit_half_zero(k, *h);
        }
        if !half {
            for c in &o {
                for reg in c {
                    k.line(format!("mov.b32 {reg}, 0f00000000;"));
                }
            }
        }
        k.line(format!("mov.b32 {m0}, 0fFF800000;"));
        k.line(format!("mov.b32 {m1}, 0fFF800000;"));
        k.line(format!("mov.b32 {l0}, 0f00000000;"));
        k.line(format!("mov.b32 {l1}, 0f00000000;"));
    };
    if !walks {
        zero_state(&mut k);
    }
    let (sbase, vbase) = (r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("add.u32 {vbase}, {sbase}, {tile_bytes};"));
    // the lane's slot of the Q fragments read from shared memory: written once, each read back by its own lane
    let q_lane = (q_shared > 0).then(|| {
        let at = r(&mut k);
        k.line(format!("mad.lo.u32 {at}, {tid}, 16, {sbase};"));
        k.line(format!("add.u32 {at}, {at}, {q_shared_at};"));
        for (i, f) in afr.iter().take(q_shared as usize).enumerate() {
            k.line(format!(
                "st.shared.v4.b32 [{at}+{}], {{{},{},{},{}}};",
                i as u32 * threads * 16,
                f[0],
                f[1],
                f[2],
                f[3]
            ));
        }
        at
    });
    // a step's Q fragment, read from shared memory where it is kept there
    let q_fragment = |k: &mut KernelBuilder, ks: u32| {
        if let Some(at) = q_lane.filter(|_| ks < q_shared) {
            let f = afr[ks as usize];
            k.line(format!(
                "ld.shared.v4.b32 {{{},{},{},{}}}, [{at}+{}];",
                f[0],
                f[1],
                f[2],
                f[3],
                ks * threads * 16
            ));
        }
    };
    let scale2 = fr(&mut k);
    k.line(format!("mul.rn.f32 {scale2}, {scale}, 0f3FB8AA3B;"));
    // the scaled pool's folded scales ([`super::paged_flash::ScaleFold`]): the keys' in the score scale
    let fold = if scaled {
        Some(super::paged_flash::ScaleFold::load(&mut k, target)?)
    } else {
        None
    };
    // the register road's powers riding the `f32` scales (`powers_in_scales`): the keys' scale is `k_scale` itself
    if let Some(fold) = fold {
        if powers_in_scales {
            let k_scale = k.ld_param("k_scale")?;
            k.line(format!("mul.rn.f32 {scale2}, {scale2}, {k_scale};"));
        } else {
            k.line(format!("mul.rn.f32 {scale2}, {scale2}, {};", fold.folds[0]));
        }
    }
    // the stages, a lane's places in them and the widening's registers of the codes widened in registers
    let codes_in_registers = match fold {
        Some(fold) if in_registers => {
            let regs = RegisterCodes {
                read: r(&mut k),
                fill: r(&mut k),
                key_lane: r(&mut k),
                value_lane: r(&mut k),
                step_lane: r(&mut k),
                ahead: r(&mut k),
                keys_at: r(&mut k),
                values_at: r(&mut k),
                words: [
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                ],
                pairs: [r(&mut k), r(&mut k)],
                codes: [k.reg(RegClass::B16), k.reg(RegClass::B16)],
                magnitude: r(&mut k),
                powers: fold.powers,
                portable: target != Target::Sm121a,
            };
            k.line(format!("mov.u32 {}, {sbase};", regs.read));
            k.line(format!("add.u32 {}, {sbase}, {code_stage};", regs.fill));
            // the key step a thread copies first (16 codes; its others a whole number of rows on where the threads are a
            // whole number of a row's steps), past a stage's start
            let steps = d / 16;
            if threads.is_multiple_of(steps) {
                emit_piece_split(&mut k, tmp, tmp2, tid, steps);
                k.line(format!(
                    "mul.lo.u32 {}, {tmp}, {code_pitch};",
                    regs.step_lane
                ));
                k.line(format!(
                    "mad.lo.u32 {}, {tmp2}, 16, {};",
                    regs.step_lane, regs.step_lane
                ));
            }
            // a key fragment's codes: key `lane / 4` of an eight-key tile, at `2 (lane % 4)` of a 16-wide step
            k.line(format!("mul.lo.u32 {}, {g}, {code_pitch};", regs.key_lane));
            k.line(format!(
                "mad.lo.u32 {}, {t}, 4, {};",
                regs.key_lane, regs.key_lane
            ));
            // a value fragment's codes: the rows `2 (lane % 4)` of a 16-key step, the eight codes at `8 (lane / 4)` of a
            // 64-column group, in the value plane
            k.line(format!(
                "mul.lo.u32 {}, {t}, {};",
                regs.value_lane,
                2 * code_pitch
            ));
            k.line(format!(
                "mad.lo.u32 {}, {g}, 8, {};",
                regs.value_lane, regs.value_lane
            ));
            k.line(format!(
                "add.u32 {}, {}, {code_plane};",
                regs.value_lane, regs.value_lane
            ));
            Some(regs)
        }
        _ => None,
    };
    // a pool of codes under `f32` scores: a key is its code over 16, and the 16 is taken out of the scale instead of out
    // of every widened key. A power of two moves no bit: every product of the scores and every partial sum is the same
    // number over 16 (no `f32` sum of them comes near a subnormal or past the largest), and the scaled score is the same
    // real number, so it rounds alike. Half accumulators keep the division on the keys (a code's products may pass
    // half's range). The fold holds only while `scale2 / 16` is a normal `f32`: the host refuses any other scale over a
    // pool of codes before a launch (`pass_attention::CODE_POOL_SCALE_BELOW_THE_FOLD`), and the 16-byte code copies
    // below take a pool whose offset and pitch are whole 16 bytes (`CODE_POOL_OFF_16_BYTES`).
    let keys_folded = codes && !scaled && accumulate != AttentionAccumulate::F16;
    if keys_folded {
        k.line(format!("mul.rn.f32 {scale2}, {scale2}, 0f3D800000;"));
    }
    let s: Vec<[Reg; 4]> = (0..key_tile / 8)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    let pfr: Vec<[Reg; 4]> = (0..key_tile / 16)
        .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
        .collect();
    // under the pipelined ring (heads of 512) the scores' half accumulators of this tile and of the next: the next
    // tile's scores are formed while this tile's softmax runs (`f32` accumulators take `s_next` below)
    let pipelined = ring;
    let (early16, s16n): (Vec<[Reg; 2]>, Vec<[Reg; 2]>) = if pipelined && half {
        (
            s.iter().map(|_| [r(&mut k), r(&mut k)]).collect(),
            s.iter().map(|_| [r(&mut k), r(&mut k)]).collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    // under `f32` accumulators the pipelined ring forms the next tile's scores into a set of their own
    let s_next: Vec<[Reg; 4]> = if pipelined && !half {
        s.iter()
            .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
            .collect()
    } else {
        Vec::new()
    };
    let more = p(&mut k);
    let bfr = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let (bits, other_bits, other) = (r(&mut k), r(&mut k), fr(&mut k));
    // S = Q K^T of the key tile at `keys_at` into the half accumulators `acc16` (or the `f32` ones `acc32`), from zero: the
    // key fragments by matrix loads, one load a pair of eight-key tiles and a 16-wide step (the same bytes the word
    // loads read, in the same fragments)
    let scores = |k: &mut KernelBuilder,
                  keys_at: Reg,
                  acc16: &[[Reg; 2]],
                  acc32: &[[Reg; 4]]|
     -> Result<(), EmitError> {
        for h in acc16 {
            emit_half_zero(k, *h);
        }
        if !half {
            for c in acc32 {
                for reg in c {
                    k.line(format!("mov.b32 {reg}, 0f00000000;"));
                }
            }
        }
        let (kbase, kxor, rr, hi) = (
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
        );
        k.line(format!("and.b32 {rr}, {lane}, 7;"));
        k.line(format!("shr.u32 {hi}, {lane}, 4;"));
        k.line(format!("and.b32 {hi}, {hi}, 1;"));
        k.line(format!("mad.lo.u32 {kbase}, {hi}, 8, {rr};"));
        k.line(format!("mad.lo.u32 {kbase}, {kbase}, {pitch}, {keys_at};"));
        k.line(format!("shr.u32 {hi}, {lane}, 3;"));
        k.line(format!("and.b32 {hi}, {hi}, 1;"));
        if swizzled {
            k.line(format!("xor.b32 {kxor}, {hi}, {rr};"));
        } else {
            k.line(format!("mad.lo.u32 {kbase}, {hi}, 16, {kbase};"));
        }
        if let Some(h) = half_of {
            // the warp's half of the key row: its 16-byte pieces past the swizzle's reach
            k.line(format!(
                "mad.lo.u32 {kbase}, {h}, {}, {kbase};",
                qsteps * 32
            ));
        }
        let kaddr = k.reg(RegClass::B32);
        for ks in 0..qsteps {
            q_fragment(k, ks);
            if swizzled {
                k.line(format!("xor.b32 {kaddr}, {kxor}, {};", 2 * ks));
                k.line(format!("mad.lo.u32 {kaddr}, {kaddr}, 16, {kbase};"));
            } else {
                k.line(format!("add.u32 {kaddr}, {kbase}, {};", ks * 32));
            }
            for ntp in 0..acc32.len() / 2 {
                k.line(format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{},{},{},{}}}, [{kaddr}+{}];",
                    bfr[0],
                    bfr[1],
                    bfr[2],
                    bfr[3],
                    ntp as u32 * 16 * pitch
                ));
                if half {
                    emit_mma_half(k, acc16[2 * ntp], afr[ks as usize], [bfr[0], bfr[1]]);
                    emit_mma_half(k, acc16[2 * ntp + 1], afr[ks as usize], [bfr[2], bfr[3]]);
                } else {
                    k.mma_f16_m16n8k16_to(
                        acc32[2 * ntp],
                        afr[ks as usize],
                        [bfr[0], bfr[1]],
                        acc32[2 * ntp],
                    )?;
                    k.mma_f16_m16n8k16_to(
                        acc32[2 * ntp + 1],
                        afr[ks as usize],
                        [bfr[2], bfr[3]],
                        acc32[2 * ntp + 1],
                    )?;
                }
            }
        }
        Ok(())
    };
    // two adjacent codes of the stage at `at` widened into the half pair `out` under the plane's power, as
    // [`super::paged_flash::CodePiece::scaled`] widens them
    // **S = Q K^T from the codes** (`codes_in_registers`): a lane's B fragment of the eight-key tile `nt` and the step `ks`
    // is key `8 nt + lane / 4` at `16 ks + 2 (lane % 4)` and eight on, two adjacent codes a register, widened right before
    // its product: the halves `ldmatrix` reads from the half tile, in the same products in the same order. The step's
    // codes were permuted at the tile's meeting so that a lane's four (the pair and the pair eight on) are one word at
    // `16 ks + 4 (lane % 4)`: one 32-bit load a fragment, its halves the two registers
    let scores_codes =
        |k: &mut KernelBuilder, acc16: &[[Reg; 2]], acc32: &[[Reg; 4]]| -> Result<(), EmitError> {
            let Some(regs) = codes_in_registers else {
                return Ok(());
            };
            for h in acc16 {
                emit_half_zero(k, *h);
            }
            if !half {
                for c in acc32 {
                    for reg in c {
                        k.line(format!("mov.b32 {reg}, 0f00000000;"));
                    }
                }
            }
            k.line(format!(
                "add.u32 {}, {}, {};",
                regs.keys_at, regs.read, regs.key_lane
            ));
            for ks in 0..qsteps {
                q_fragment(k, ks);
                for nt in 0..key_tile / 8 {
                    let word = regs.pairs[0];
                    k.line(format!(
                        "ld.shared.u32 {word}, [{}+{}];",
                        regs.keys_at,
                        nt * 8 * code_pitch + 16 * ks
                    ));
                    if regs.portable {
                        for (b, upper) in [(bfr[0], false), (bfr[1], true)] {
                            super::paged_flash::emit_portable_code_halves(
                                k,
                                (word, upper),
                                (b, regs.magnitude),
                            );
                        }
                    } else {
                        let [lo, hi] = regs.codes;
                        k.line(format!("mov.b32 {{{lo}, {hi}}}, {word};"));
                        k.line(format!("cvt.rn.f16x2.e4m3x2 {}, {lo};", bfr[0]));
                        k.line(format!("cvt.rn.f16x2.e4m3x2 {}, {hi};", bfr[1]));
                    }
                    for b in bfr[..2].iter().filter(|_| !powers_in_scales) {
                        k.line(format!("mul.rn.f16x2 {b}, {b}, {};", regs.powers[0]));
                    }
                    let nt = nt as usize;
                    if half {
                        emit_mma_half(k, acc16[nt], afr[ks as usize], [bfr[0], bfr[1]]);
                    } else {
                        k.mma_f16_m16n8k16_to(
                            acc32[nt],
                            afr[ks as usize],
                            [bfr[0], bfr[1]],
                            acc32[nt],
                        )?;
                    }
                }
            }
            Ok(())
        };
    // a lane's value codes of the 16-key step `kk` and the 64-column group `group`: its rows `2 (lane % 4)`, one on,
    // eight on and nine on, eight codes each (two words a row)
    let value_codes = |k: &mut KernelBuilder, regs: RegisterCodes, kk: usize, group: u32| {
        for (w, row) in [(0usize, 0u32), (2, 1), (4, 8), (6, 9)] {
            k.line(format!(
                "ld.shared.v2.u32 {{{}, {}}}, [{}+{}];",
                regs.words[w],
                regs.words[w + 1],
                regs.values_at,
                (16 * kk as u32 + row) * code_pitch + 64 * group
            ));
        }
    };
    // **O += P V's B fragments from the codes**: the output columns are permuted (a sum per column, its products in the
    // same key order, so no bit moves): the eight-column tile `8 group + i` holds at its column `n` the head's column
    // `64 group + 8 n + i`, so a lane's fragments of the tiles `2 pair` and `2 pair + 1` of a group are its two codes `2
    // pair`, `2 pair + 1` of the eight it read of each row, a row and the row after it paired into a register (`bfr[0]`,
    // `bfr[1]` the first tile's keys and eight on, `bfr[2]`, `bfr[3]` the second's). The words are read at a group's
    // first pair.
    let widen_values = |k: &mut KernelBuilder, regs: RegisterCodes, kk: usize, pairs: u32| {
        let (group, pair) = (pairs / 4, pairs % 4);
        if pair == 0 {
            value_codes(k, regs, kk, group);
        }
        let high = usize::from(pair >= 2);
        // bytes `c` of the row's word and of the next row's, then `c + 1` of both
        let selector = if pair % 2 == 0 { "0x5140" } else { "0x7362" };
        for (placed, (row, next), outs) in [
            (regs.pairs[0], (0, 2), [bfr[0], bfr[2]]),
            (regs.pairs[1], (4, 6), [bfr[1], bfr[3]]),
        ] {
            k.line(format!(
                "prmt.b32 {placed}, {}, {}, {selector};",
                regs.words[row + high],
                regs.words[next + high]
            ));
            if regs.portable {
                for (out, upper) in outs.into_iter().zip([false, true]) {
                    super::paged_flash::emit_portable_code_halves(
                        k,
                        (placed, upper),
                        (out, regs.magnitude),
                    );
                }
            } else {
                let [lo, hi] = regs.codes;
                k.line(format!("mov.b32 {{{lo}, {hi}}}, {placed};"));
                k.line(format!("cvt.rn.f16x2.e4m3x2 {}, {lo};", outs[0]));
                k.line(format!("cvt.rn.f16x2.e4m3x2 {}, {hi};", outs[1]));
            }
            for out in outs.into_iter().filter(|_| !powers_in_scales) {
                k.line(format!("mul.rn.f16x2 {out}, {out}, {};", regs.powers[1]));
            }
        }
    };
    let ts = r(&mut k);
    k.line(format!("mov.u32 {ts}, {start};"));
    if let Some((_, _, lowest)) = lows {
        // the first tile holding a position the block's rows see
        k.line(format!("and.b32 {tmp}, {lowest}, {};", !(key_tile - 1)));
        k.line(format!("max.u32 {ts}, {ts}, {tmp};"));
    }
    let tile_blocks = key_tile / SELECTION_BLOCK_POSITIONS;
    let selection = if selected {
        Some(emit_selection_union(
            &mut k,
            UnionInputs {
                threads,
                block_rows: tile_rows,
                tid,
                rows: (gr0, gr1, len0, len1),
                tile_rows: (base_row, valid),
                lens,
                split_at: (start, end),
                // (past the staging of a pool of codes)
                union_at: (
                    sbase,
                    if codes {
                        3 * tile_bytes
                    } else {
                        2 * tile_bytes
                    },
                ),
            },
        )?)
    } else {
        None
    };
    // the tile's attended blocks of any row of the block: the union's, past its words every block
    let union_bits = |k: &mut KernelBuilder, sel: &TileSelection, tile: Reg, out: Reg| {
        let s = sel.scratch;
        k.line(format!("shr.u32 {}, {tile}, 2;", s.block));
        k.line(format!("shr.u32 {}, {tile}, 7;", s.word));
        k.line(format!(
            "sub.u32 {}, {}, {};",
            s.word, s.word, sel.first_word
        ));
        k.line(format!(
            "setp.lt.u32 {}, {}, {SELECTION_UNION_WORDS};",
            s.flag, s.word
        ));
        k.line(format!("mov.b32 {out}, 0xFFFFFFFF;"));
        k.line(format!(
            "@{} mad.lo.u32 {}, {}, 4, {};",
            s.flag, s.word, s.word, sel.union
        ));
        k.line(format!("@{} ld.shared.u32 {out}, [{}];", s.flag, s.word));
        emit_tail_bits(k, s, out, sel.shortest, tile_blocks);
    };
    let advance =
        |k: &mut KernelBuilder, sel: &TileSelection, cand: Reg, bits: Reg, label: &str| {
            emit_next_attended(
                k,
                (cand, end, key_tile),
                (bits, sel.scratch.flag),
                label,
                |k, tile, out| union_bits(k, sel, tile, out),
            )
        };
    if let Some(sel) = &selection {
        // the walk starts at the split's first tile a row of the block attends a position of
        advance(&mut k, sel, ts, sel.cur, "SKIP_FIRST")?;
    }

    // the staging registers
    let (piece, key, part, pos, blk, dst, size) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (inside, wide) = (p(&mut k), rd(&mut k));
    let (src_k, src_v, ta) = (rd(&mut k), rd(&mut k), rd(&mut k));
    // (the register road's keys at heads of 64: which of a step's two blocks a piece lies in)
    let chunk_high = in_registers.then(|| p(&mut k));
    // The block table entries of a tile (its 16-position blocks; a block past the row's last is the last): loaded once a
    // tile, a tile ahead, and shared by the tile's key and value copies. Widths whose pieces a key divide 128 take this
    // road (a thread's pieces then fall in blocks known at build time); the others look the block up a piece.
    let hoisted = parts.is_power_of_two();
    let nblk = (key_tile / FLASH_BLOCK_POSITIONS) as usize;
    let cur: Vec<Reg> = (0..nblk).map(|_| r(&mut k)).collect();
    let nxt: Vec<Reg> = (0..nblk).map(|_| r(&mut k)).collect();
    let last_blk = r(&mut k);
    k.line(format!("sub.u32 {last_blk}, {kmax}, 1;"));
    k.line(format!("shr.u32 {last_blk}, {last_blk}, 4;"));
    // under a window, the block of the block's least visible position: a block below it is never named
    let first_blk = lows.map(|(_, _, lowest)| {
        let first_blk = r(&mut k);
        k.line(format!("shr.u32 {first_blk}, {lowest}, 4;"));
        first_blk
    });
    let load_blocks = |k: &mut KernelBuilder, tile: Reg, into: &[Reg]| {
        for (bi, reg) in into.iter().enumerate() {
            k.line(format!("shr.u32 {tmp}, {tile}, 4;"));
            k.line(format!("add.u32 {tmp}, {tmp}, {bi};"));
            k.line(format!("min.u32 {tmp}, {tmp}, {last_blk};"));
            if let Some(first_blk) = first_blk {
                k.line(format!("max.u32 {tmp}, {tmp}, {first_blk};"));
            }
            if let Some(origin) = origin {
                k.line(format!("sub.u32 {tmp}, {tmp}, {origin};"));
            }
            k.line(format!("mad.wide.u32 {ta}, {tmp}, 4, {tbase};"));
            k.line(format!("ld.global.nc.u32 {reg}, [{ta}];"));
        }
    };
    // A half-precision tile's copies: the keys (`values` false) or the values of the positions `tile ..` through the
    // block table, a position past `kmax` zero-filled (its copy names a held position and reads nothing), into the key
    // tile at `stage` (the value tile follows it).
    // Under a selection a position in a block no row of the block attends (`bits`, the tile's union) is zero-filled too.
    // the E4M3 pool's widening (its copies are loads, widened in registers, and stores into the same places)
    let code_piece = if let Some(fold) = fold {
        Some(super::paged_flash::CodePiece::scaled(&mut k, target, fold))
    } else {
        codes.then(|| super::paged_flash::CodePiece::new(&mut k, target))
    };
    let copy_f16 = |k: &mut KernelBuilder,
                    tile: Reg,
                    values: bool,
                    blocks: &[Reg],
                    stage: Reg,
                    bits: Option<Reg>| {
        let keys_a_step = threads / parts;
        // **a thread's pieces from its first** (the hoisted half copies): piece `j` is key `key0 + step j` at the first
        // piece's part, so its slot is the first's `step j` rows on (the swizzle's third bit flipped where a step is four
        // rows) and its source the first's `(step j) % 16` rows on in its own block; a block's base, pitch and bytes are
        // read once for its pieces. No address of a piece is held across the tile loop: held there, ptxas computed them
        // again in every tile beside the NaN guard's cold path (sm_86, heads of 256: 65 instructions more a tile, 32K
        // prompts 1.2 to 1.6 % slower on the 3090). The same bytes land in the same places.
        let pool_plain = tier.is_none() && row_pitch.is_none() && block_pitch.is_none();
        let pool_rows = tier.is_some() && row_pitch.is_some() && block_pitch.is_some();
        // (the ring, heads of 512, copies in the loop by its own road: its first tile keeps this road as it stood)
        let from_first = hoisted
            && !ring
            && bits.is_none()
            && code_piece.is_none()
            && (pool_plain || pool_rows)
            && threads.is_multiple_of(parts)
            && keys_a_step.is_multiple_of(4)
            && FLASH_BLOCK_POSITIONS.is_multiple_of(keys_a_step);
        if from_first {
            // the first piece's key and part, its slot (and the odd pieces' where the swizzle flips)
            let (slot_odd, inner, first) = (
                k.reg(RegClass::B32),
                k.reg(RegClass::B32),
                k.reg(RegClass::B32),
            );
            k.line(format!("mov.u32 {piece}, {tid};"));
            emit_piece_split(k, key, part, piece, parts);
            k.line(format!("mad.lo.u32 {pos}, {key}, {pitch}, {stage};"));
            if values {
                k.line(format!("add.u32 {pos}, {pos}, {tile_bytes};"));
            }
            let flips = swizzled && keys_a_step % 8 == 4;
            if swizzled {
                k.line(format!("and.b32 {tmp2}, {key}, 7;"));
                k.line(format!("xor.b32 {tmp2}, {tmp2}, {part};"));
                k.line(format!("mad.lo.u32 {dst}, {tmp2}, 16, {pos};"));
                if flips {
                    k.line(format!("xor.b32 {tmp2}, {tmp2}, 4;"));
                    k.line(format!("mad.lo.u32 {slot_odd}, {tmp2}, 16, {pos};"));
                }
            } else {
                k.line(format!("mad.lo.u32 {dst}, {part}, 16, {pos};"));
            }
            // the first piece's position, and its elements inside its block's row past the row's start (the plain pool:
            // its row too, the pool's head-major rows of `d`)
            k.line(format!("add.u32 {first}, {tile}, {key};"));
            k.line(format!("mul.lo.u32 {tmp2}, {part}, 8;"));
            if pool_plain {
                k.line(format!("mad.lo.u32 {inner}, {key}, {d}, {tmp2};"));
            } else {
                k.line(format!("mad.lo.u32 {inner}, {kvh}, {d}, {tmp2};"));
            }
            for j in 0..per_thread {
                let ahead = keys_a_step * j;
                let row = ahead % FLASH_BLOCK_POSITIONS;
                let block = blocks[(ahead / FLASH_BLOCK_POSITIONS) as usize];
                let base = if pool_plain {
                    k.line(format!("mad.lo.u32 {tmp}, {block}, {kv_heads}, {kvh};"));
                    k.line(format!(
                        "mad.lo.u32 {tmp}, {tmp}, {}, {inner};",
                        FLASH_BLOCK_POSITIONS * d
                    ));
                    k.line(format!("mul.wide.u32 {wide}, {tmp}, 2;"));
                    if values { vp } else { kp }
                } else {
                    let Some((_, pitch_now, bytes_now)) = block_pitch else {
                        unreachable!("a pool of rows has a block pitch")
                    };
                    if row == 0 {
                        // the block's base, pitch and bytes, and where its first piece's row begins
                        k.line(format!("mov.b32 {blk}, {block};"));
                        let base = tier_base(k, blk, values);
                        k.line(format!("mul.wide.u32 {src_v}, {blk}, {bytes_now};"));
                        k.line(format!("add.u64 {src_v}, {src_v}, {base};"));
                    }
                    k.line(format!("add.u32 {tmp}, {key}, {row};"));
                    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {pitch_now}, {inner};"));
                    k.line(format!("mul.wide.u32 {wide}, {tmp}, {element_bytes};"));
                    src_v
                };
                k.line(format!("add.u32 {pos}, {first}, {ahead};"));
                k.line(format!("setp.lt.u32 {inside}, {pos}, {kmax};"));
                if let Some((_, _, lowest)) = lows {
                    k.line(format!(
                        "setp.ge.and.u32 {inside}, {pos}, {lowest}, {inside};"
                    ));
                }
                k.line(format!("selp.b32 {size}, 16, 0, {inside};"));
                k.line(format!("add.u64 {src_k}, {wide}, {base};"));
                let slot = if flips && j % 2 == 1 { slot_odd } else { dst };
                let past = if pool_plain { row * d * 2 } else { 0 };
                k.line(format!(
                    "cp.async.cg.shared.global [{slot}+{}], [{src_k}+{past}], 16, {size};",
                    ahead * pitch
                ));
            }
            k.line("cp.async.commit_group;");
            return;
        }
        // **the register road's keys are copied a 16-wide step of a key's row a copy** (16 codes), so the thread that
        // copied a step permutes it in place at the tile's meeting ([`RegisterCodes`]: a lane's two code pairs of a step
        // one word)
        let key_steps = in_registers && !values;
        let (parts, per_thread, piece_bytes) = if key_steps {
            (d / 16, key_tile * (d / 16) / threads, 16)
        } else {
            (parts, per_thread, 8 * element_bytes)
        };
        let keys_a_step = threads / parts;
        for j in 0..per_thread {
            k.line(format!("add.u32 {piece}, {tid}, {};", threads * j));
            emit_piece_split(k, key, part, piece, parts);
            k.line(format!("add.u32 {pos}, {tile}, {key};"));
            k.line(format!("setp.lt.u32 {inside}, {pos}, {kmax};"));
            if let Some((_, _, lowest)) = lows {
                k.line(format!(
                    "setp.ge.and.u32 {inside}, {pos}, {lowest}, {inside};"
                ));
            }
            if let Some(bits) = bits {
                emit_unattended_piece(k, (key, bits, tmp, inside));
            }
            k.line(format!("selp.b32 {size}, 16, 0, {inside};"));
            if hoisted {
                k.line(format!(
                    "and.b32 {tmp2}, {pos}, {};",
                    FLASH_BLOCK_POSITIONS - 1
                ));
                let first_block = ((keys_a_step * j) / FLASH_BLOCK_POSITIONS) as usize;
                let block = if keys_a_step > FLASH_BLOCK_POSITIONS {
                    // a step of keys past a block (the register road's keys at heads of 64, 32 keys a step): the
                    // piece's own block of the step's two
                    debug_assert_eq!(keys_a_step, 2 * FLASH_BLOCK_POSITIONS);
                    k.line(format!("and.b32 {tmp}, {key}, {FLASH_BLOCK_POSITIONS};"));
                    let chunk_high = chunk_high.expect("the register road's keys");
                    k.line(format!("setp.ne.u32 {chunk_high}, {tmp}, 0;"));
                    k.line(format!(
                        "selp.b32 {blk}, {}, {}, {chunk_high};",
                        blocks[first_block + 1],
                        blocks[first_block]
                    ));
                    blk
                } else {
                    blocks[first_block]
                };
                if row_pitch.is_some() || tier.is_some() {
                    k.line(format!("mov.b32 {tmp}, {block};"));
                } else {
                    k.line(format!("mad.lo.u32 {tmp}, {block}, {kv_heads}, {kvh};"));
                }
            } else {
                k.line(format!("sub.u32 {tmp}, {kmax}, 1;"));
                k.line(format!("min.u32 {pos}, {pos}, {tmp};"));
                if let Some((_, _, lowest)) = lows {
                    k.line(format!("max.u32 {pos}, {pos}, {lowest};"));
                }
                k.line(format!("shr.u32 {tmp2}, {pos}, 4;"));
                if let Some(origin) = origin {
                    k.line(format!("sub.u32 {tmp2}, {tmp2}, {origin};"));
                }
                k.line(format!("mad.wide.u32 {ta}, {tmp2}, 4, {tbase};"));
                k.line(format!("ld.global.nc.u32 {blk}, [{ta}];"));
                if row_pitch.is_some() || tier.is_some() {
                    k.line(format!("mov.b32 {tmp}, {blk};"));
                } else {
                    k.line(format!("mad.lo.u32 {tmp}, {blk}, {kv_heads}, {kvh};"));
                }
                k.line(format!(
                    "and.b32 {tmp2}, {pos}, {};",
                    FLASH_BLOCK_POSITIONS - 1
                ));
            }
            let base = if let Some((_, row_pitch, block_bytes)) = block_pitch {
                let base = tier_base(k, tmp, values);
                // the block's bytes in 64 bits, then the piece's elements inside it, at the block's own pitch
                k.line(format!("mul.wide.u32 {wide}, {tmp}, {block_bytes};"));
                k.line(format!("mul.lo.u32 {tmp}, {tmp2}, {row_pitch};"));
                k.line(format!("mad.lo.u32 {tmp}, {kvh}, {d}, {tmp};"));
                k.line(format!(
                    "mad.lo.u32 {tmp}, {part}, {}, {tmp};",
                    piece_bytes / element_bytes
                ));
                k.line(format!(
                    "mad.wide.u32 {wide}, {tmp}, {element_bytes}, {wide};"
                ));
                base
            } else {
                // a selected build's id: a store slot's over the store's bases (the id made the slot's), then the
                // head-major offset of the pools'
                let base = if tier.is_some() {
                    let base = tier_base(k, tmp, values);
                    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {kv_heads}, {kvh};"));
                    base
                } else if values {
                    vp
                } else {
                    kp
                };
                k.line(format!("shl.b32 {tmp}, {tmp}, 4;"));
                k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
                // the row's bytes widened in the product (a store slot's row times a head's bytes passes 32 bits from
                // slot 2^32 / (16 kv_heads d element_bytes) on), then the piece's in 64 bits, as the decode kernel reads
                k.line(format!(
                    "mul.wide.u32 {wide}, {tmp}, {};",
                    d * element_bytes
                ));
                k.line(format!(
                    "mad.wide.u32 {wide}, {part}, {piece_bytes}, {wide};"
                ));
                base
            };
            k.line(format!("add.u64 {src_k}, {wide}, {base};"));
            if let Some(widen) = code_piece.filter(|_| in_registers) {
                // the codes widened in registers: the key's row of codes in the stage at `stage`, the piece's eight
                // bytes, the value plane past the keys
                k.line(format!("mad.lo.u32 {tmp2}, {key}, {code_pitch}, {stage};"));
                k.line(format!("mad.lo.u32 {tmp2}, {part}, {piece_bytes}, {tmp2};"));
                if values {
                    k.line(format!("add.u32 {tmp2}, {tmp2}, {code_plane};"));
                }
                if key_steps {
                    k.line(format!(
                        "cp.async.cg.shared.global [{tmp2}], [{src_k}], 16, {size};"
                    ));
                } else {
                    widen.stage(k, (tmp2, src_k, inside));
                }
                continue;
            }
            k.line(format!("mad.lo.u32 {dst}, {key}, {pitch}, {stage};"));
            if swizzled {
                k.line(format!("and.b32 {tmp2}, {key}, 7;"));
                k.line(format!("xor.b32 {tmp2}, {tmp2}, {part};"));
                k.line(format!("mad.lo.u32 {dst}, {tmp2}, 16, {dst};"));
            } else {
                k.line(format!("mad.lo.u32 {dst}, {part}, 16, {dst};"));
            }
            if values {
                k.line(format!("add.u32 {dst}, {dst}, {tile_bytes};"));
            }
            if let Some(widen) = code_piece {
                // the piece's slot: half its place in the stage's tiles, past the tiles
                k.line(format!("sub.u32 {tmp2}, {dst}, {stage};"));
                k.line(format!("shr.u32 {tmp2}, {tmp2}, 1;"));
                k.line(format!("add.u32 {tmp2}, {tmp2}, {sbase};"));
                k.line(format!("add.u32 {tmp2}, {tmp2}, {staging_at};"));
                widen.stage(k, (tmp2, src_k, inside));
            } else {
                k.line(format!(
                    "cp.async.cg.shared.global [{dst}], [{src_k}], 16, {size};"
                ));
            }
        }
        k.line("cp.async.commit_group;");
    };
    // The ring's copies (heads of 512): a tile is one pool block of one key head, 16 rows of 1,024 bytes, and thread `tid`
    // copies the 16-byte piece `tid % 64` of the keys `tid / 64 + 4 j` (j < 4), the pieces [`copy_f16`] gives it. Its
    // sources lie 4,096 bytes apart from the block's base and its destinations alternate between two swizzled columns
    // (`(key % 8) ^ piece` takes `key0 ^ piece` and its flip by 4), so the addresses are a thread's constants and a
    // tile's base: the same bytes into the same places as [`copy_f16`], a position past `kmax` zero-filled.
    let ring_thread = if pipelined {
        debug_assert!(
            threads == 256 && parts == 64 && per_thread == 4 && key_tile == 16 && swizzled,
            "the ring's copies are laid out for heads of 512"
        );
        let (key0, column, even, odd, src) =
            (r(&mut k), r(&mut k), r(&mut k), r(&mut k), rd(&mut k));
        k.line(format!("shr.u32 {key0}, {tid}, 6;"));
        k.line(format!("and.b32 {column}, {tid}, 63;"));
        if row_pitch.is_some() {
            // position-major: the key head's place in a row, then the piece (the key's row, at the copied block's own
            // pitch, is added by each copy)
            k.line(format!("mul.lo.u32 {tmp}, {kvh}, {};", d * element_bytes));
        } else {
            // the source's offset in a block: the key's row, then the piece
            k.line(format!("mul.lo.u32 {tmp}, {key0}, {};", d * 2));
        }
        // a piece is eight elements
        k.line(format!(
            "mad.lo.u32 {tmp}, {column}, {}, {tmp};",
            8 * element_bytes
        ));
        k.line(format!("cvt.u64.u32 {src}, {tmp};"));
        // the destination's offsets: the key's row and its swizzled column, for even and odd `j`
        k.line(format!("mul.lo.u32 {tmp}, {key0}, {pitch};"));
        k.line(format!("xor.b32 {column}, {column}, {key0};"));
        k.line(format!("mad.lo.u32 {even}, {column}, 16, {tmp};"));
        k.line(format!("xor.b32 {column}, {column}, 4;"));
        k.line(format!("mad.lo.u32 {odd}, {column}, 16, {tmp};"));
        Some((key0, even, odd, src))
    } else {
        None
    };
    // **A pool of codes copies 16 codes a copy** (under `f32` scores, the keys' 16 in the scale; hoisted blocks under a
    // window, no selection): thread `tid` copies chunk `tid % (d / 16)` of the keys `tid / (d / 16) + step j` (`step`
    // the threads over a row's chunks, eight at heads of 256 and 512) in one 16-byte copy each, into a staging laid out
    // as the pool's rows (a key's `d` codes, unswizzled), and widens them into the two 16-byte pieces `2 c` and `2 c + 1`
    // of the key's half row, swizzled by the key as [`copy_f16`] places them (`piece ^ key % 8`; a thread's keys share
    // `key % 8`). The same halves in the same places as eight codes a copy, in half the copies and their address
    // arithmetic, and a block's base read once for its chunks.
    let chunks_a_key = d / 16;
    let code_keys_a_step = threads / chunks_a_key;
    let code_chunks = if code_piece.is_some()
        && keys_folded
        && hoisted
        && !selected
        && swizzled
        && block_pitch.is_some()
        && threads.is_multiple_of(chunks_a_key)
        && code_keys_a_step.is_multiple_of(8)
        && FLASH_BLOCK_POSITIONS.is_multiple_of(code_keys_a_step)
        && key_tile.is_multiple_of(code_keys_a_step)
    {
        let (ckey0, chunk, slot, half0, half1, csrc) = (
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            rd(&mut k),
        );
        k.line(format!(
            "shr.u32 {ckey0}, {tid}, {};",
            chunks_a_key.trailing_zeros()
        ));
        k.line(format!("and.b32 {chunk}, {tid}, {};", chunks_a_key - 1));
        // the source: the key head's place in a row, then the chunk (the key's row added by each copy)
        k.line(format!("mul.lo.u32 {tmp}, {kvh}, {d};"));
        k.line(format!("mad.lo.u32 {tmp}, {chunk}, 16, {tmp};"));
        k.line(format!("cvt.u64.u32 {csrc}, {tmp};"));
        // the staging slot, a shared address: the key's row of codes, then the chunk
        k.line(format!("mul.lo.u32 {tmp}, {ckey0}, {d};"));
        k.line(format!("mad.lo.u32 {tmp}, {chunk}, 16, {tmp};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {staging_at};"));
        k.line(format!("add.u32 {slot}, {tmp}, {sbase};"));
        // the two half pieces' offsets in a stage: the key's row, then `2 c ^ key % 8` and `(2 c + 1) ^ key % 8`
        k.line(format!("mul.lo.u32 {tmp}, {ckey0}, {pitch};"));
        k.line(format!("shl.b32 {chunk}, {chunk}, 1;"));
        k.line(format!("and.b32 {tmp2}, {ckey0}, 7;"));
        k.line(format!("xor.b32 {tmp2}, {chunk}, {tmp2};"));
        k.line(format!("mad.lo.u32 {half0}, {tmp2}, 16, {tmp};"));
        k.line(format!("xor.b32 {tmp2}, {tmp2}, 1;"));
        k.line(format!("mad.lo.u32 {half1}, {tmp2}, 16, {tmp};"));
        let words = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
        let halves = [
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
        ];
        let pair = [k.reg(RegClass::B16), k.reg(RegClass::B16)];
        Some((ckey0, slot, half0, half1, csrc, words, halves, pair))
    } else {
        None
    };
    // the portable profile's widening of a chunk (sm_86 and sm_89 have no E4M3 conversion): a code placed as its value
    // over 2^8, then multiplied by 2^8 (exact), the conversion's halves
    let chunk_portable = (code_chunks.is_some() && target != Target::Sm121a).then(|| {
        let (whole, magnitude) = (r(&mut k), r(&mut k));
        k.line(format!("mov.b32 {whole}, 0x5C005C00;"));
        (whole, magnitude)
    });
    // a tile's code copies: the keys `step j` on of a thread's chunk, each in the block that holds it
    let copy_codes = |k: &mut KernelBuilder, tile: Reg, values: bool, blocks: &[Reg]| {
        let (Some((ckey0, slot, _, _, csrc, ..)), Some((_, row_pitch, block_bytes))) =
            (code_chunks, block_pitch)
        else {
            return;
        };
        k.line(format!("add.u32 {pos}, {tile}, {ckey0};"));
        let past = if values { tile_bytes / 2 } else { 0 };
        let a_block = FLASH_BLOCK_POSITIONS / code_keys_a_step;
        for (bi, block) in blocks.iter().enumerate() {
            // the block's first row, placed in 64 bits as the half copies place it (a tier slot's over the tier's base, at
            // the tier's pitch), then the thread's key's row
            k.line(format!("mov.b32 {tmp}, {block};"));
            let base = tier_base(k, tmp, values);
            k.line(format!("mul.wide.u32 {src_k}, {tmp}, {block_bytes};"));
            k.line(format!("add.u64 {src_k}, {src_k}, {csrc};"));
            k.line(format!("mul.lo.u32 {tmp}, {ckey0}, {row_pitch};"));
            k.line(format!("cvt.u64.u32 {src_v}, {tmp};"));
            k.line(format!("add.u64 {src_k}, {src_k}, {src_v};"));
            k.line(format!("add.u64 {src_k}, {src_k}, {base};"));
            for i in 0..a_block {
                let keys = FLASH_BLOCK_POSITIONS * bi as u32 + code_keys_a_step * i;
                k.line(format!("add.u32 {tmp2}, {pos}, {keys};"));
                k.line(format!("setp.lt.u32 {inside}, {tmp2}, {kmax};"));
                if let Some((_, _, lowest)) = lows {
                    // under a window a position below the block's least visible one is zero-filled, as in `copy_f16`
                    k.line(format!(
                        "setp.ge.and.u32 {inside}, {tmp2}, {lowest}, {inside};"
                    ));
                }
                k.line(format!("selp.b32 {size}, 16, 0, {inside};"));
                if i > 0 {
                    k.line(format!(
                        "mad.wide.u32 {src_v}, {row_pitch}, {}, {src_k};",
                        code_keys_a_step * i
                    ));
                }
                k.line(format!(
                    "cp.async.cg.shared.global [{slot}+{}], [{}], 16, {size};",
                    keys * d + past,
                    if i > 0 { src_v } else { src_k }
                ));
            }
        }
        k.line("cp.async.commit_group;");
    };
    // a thread's chunks of 16 codes into their two half pieces each (the keys' 16 is in the scale): step `j` of its keys,
    // its half piece `h` (the first loads the chunk's codes, so the two run in order)
    let code_steps = key_tile / code_keys_a_step;
    let widen_code_half = |k: &mut KernelBuilder, values: bool, stage: Reg, j: u32, h: usize| {
        let Some((_, slot, half0, half1, _, words, halves, [lo, hi])) = code_chunks else {
            return;
        };
        let past = if values { tile_bytes } else { 0 };
        {
            let keys = code_keys_a_step * j;
            if h == 0 {
                k.line(format!(
                    "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{slot}+{}];",
                    words[0],
                    words[1],
                    words[2],
                    words[3],
                    keys * d + past / 2
                ));
            }
            for (i, word) in words.into_iter().enumerate().skip(2 * h).take(2) {
                if let Some((whole, magnitude)) = chunk_portable {
                    for (j, high) in [false, true].into_iter().enumerate() {
                        let half = halves[2 * i + j];
                        super::paged_flash::emit_portable_code_halves(
                            k,
                            (word, high),
                            (half, magnitude),
                        );
                        k.line(format!("mul.rn.f16x2 {half}, {half}, {whole};"));
                    }
                } else {
                    k.line(format!("mov.b32 {{{lo}, {hi}}}, {word};"));
                    k.line(format!("cvt.rn.f16x2.e4m3x2 {}, {lo};", halves[2 * i]));
                    k.line(format!("cvt.rn.f16x2.e4m3x2 {}, {hi};", halves[2 * i + 1]));
                }
            }
            for (half, four) in [half0, half1]
                .into_iter()
                .zip(halves.chunks(4))
                .skip(h)
                .take(1)
            {
                k.line(format!("add.u32 {tmp2}, {stage}, {half};"));
                k.line(format!(
                    "st.shared.v4.b32 [{tmp2}+{}], {{{}, {}, {}, {}}};",
                    keys * pitch + past,
                    four[0],
                    four[1],
                    four[2],
                    four[3]
                ));
            }
        }
    };
    let widen_codes = |k: &mut KernelBuilder, values: bool, stage: Reg| {
        for j in 0..code_steps {
            widen_code_half(k, values, stage, j, 0);
            widen_code_half(k, values, stage, j, 1);
        }
    };
    let ring_copy = |k: &mut KernelBuilder, tile: Reg, values: bool, block: Reg, stage: Reg| {
        if code_chunks.is_some() {
            copy_codes(k, tile, values, &[block]);
            return;
        }
        let Some((key0, even, odd, src)) = ring_thread else {
            return;
        };
        let row_step = block_pitch.map(|(_, row_pitch, _)| row_pitch);
        let base = if let Some((_, row_pitch, block_bytes)) = block_pitch {
            // position-major: the block's first row, `16 * pitch` elements a block, placed in 64 bits as in [`copy_f16`]
            // (a tier slot's over the tier's base, at the tier's pitch), then the key's row
            k.line(format!("mov.b32 {tmp}, {block};"));
            let base = tier_base(k, tmp, values);
            k.line(format!("mul.wide.u32 {src_k}, {tmp}, {block_bytes};"));
            k.line(format!("add.u64 {src_k}, {src_k}, {src};"));
            k.line(format!("mul.lo.u32 {tmp}, {key0}, {row_pitch};"));
            k.line(format!(
                "mad.wide.u32 {src_k}, {tmp}, {element_bytes}, {src_k};"
            ));
            base
        } else {
            let block_bytes = FLASH_BLOCK_POSITIONS * d * 2;
            k.line(format!("mad.lo.u32 {tmp}, {block}, {kv_heads}, {kvh};"));
            k.line(format!(
                "mad.wide.u32 {src_k}, {tmp}, {block_bytes}, {src};"
            ));
            if values { vp } else { kp }
        };
        k.line(format!("add.u64 {src_k}, {src_k}, {base};"));
        k.line(format!("add.u32 {dst}, {stage}, {even};"));
        k.line(format!("add.u32 {piece}, {stage}, {odd};"));
        k.line(format!("add.u32 {pos}, {tile}, {key0};"));
        let past = if values { tile_bytes } else { 0 };
        let keys_a_step = threads / parts;
        for j in 0..per_thread {
            let keys = keys_a_step * j;
            k.line(format!("add.u32 {tmp2}, {pos}, {keys};"));
            k.line(format!("setp.lt.u32 {inside}, {tmp2}, {kmax};"));
            if let Some((_, _, lowest)) = lows {
                // under a window a position below the block's least visible one is zero-filled, as in `copy_f16`
                k.line(format!(
                    "setp.ge.and.u32 {inside}, {tmp2}, {lowest}, {inside};"
                ));
            }
            k.line(format!("selp.b32 {size}, 16, 0, {inside};"));
            if let Some(row_pitch) = row_step {
                // the source of the keys `keys` rows on: `pitch` elements a row, so the step is a register's
                if j > 0 {
                    k.line(format!(
                        "mad.wide.u32 {src_v}, {row_pitch}, {}, {src_k};",
                        keys * element_bytes
                    ));
                }
                if let Some(widen) = code_piece {
                    // the piece's slot: half its place in the stage, past the ring and its exchange
                    k.line(format!(
                        "add.u32 {tmp}, {}, {};",
                        if j % 2 == 0 { even } else { odd },
                        keys * pitch + past
                    ));
                    k.line(format!("shr.u32 {tmp}, {tmp}, 1;"));
                    k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
                    k.line(format!("add.u32 {tmp}, {tmp}, {staging_at};"));
                    widen.stage(k, (tmp, if j > 0 { src_v } else { src_k }, inside));
                    continue;
                }
                k.line(format!(
                    "cp.async.cg.shared.global [{}+{}], [{}], 16, {size};",
                    if j % 2 == 0 { dst } else { piece },
                    keys * pitch + past,
                    if j > 0 { src_v } else { src_k }
                ));
            } else {
                k.line(format!(
                    "cp.async.cg.shared.global [{}+{}], [{src_k}+{}], 16, {size};",
                    if j % 2 == 0 { dst } else { piece },
                    keys * pitch + past,
                    keys * d * 2
                ));
            }
        }
        k.line("cp.async.commit_group;");
    };
    let copy = |k: &mut KernelBuilder,
                tile: Reg,
                values: bool,
                blocks: &[Reg],
                stage: Reg,
                bits: Option<Reg>| {
        if pipelined {
            ring_copy(k, tile, values, blocks[0], stage);
        } else if code_chunks.is_some() {
            copy_codes(k, tile, values, blocks);
        } else {
            copy_f16(k, tile, values, blocks, stage, bits);
        }
    };
    // A pool of codes widens what its copies staged, each thread its own pieces (so no meeting stands between its wait and
    // its widening): the keys or values of the stage at `stage`, in the places the half copies fill.
    let widen_tile = |k: &mut KernelBuilder, values: bool, stage: Reg| {
        if code_chunks.is_some() {
            widen_codes(k, values, stage);
            return;
        }
        let Some(widen) = code_piece else {
            return;
        };
        for j in 0..per_thread {
            k.line(format!("add.u32 {piece}, {tid}, {};", threads * j));
            emit_piece_split(k, key, part, piece, parts);
            k.line(format!("mul.lo.u32 {dst}, {key}, {pitch};"));
            if swizzled {
                k.line(format!("and.b32 {tmp2}, {key}, 7;"));
                k.line(format!("xor.b32 {tmp2}, {tmp2}, {part};"));
                k.line(format!("mad.lo.u32 {dst}, {tmp2}, 16, {dst};"));
            } else {
                k.line(format!("mad.lo.u32 {dst}, {part}, 16, {dst};"));
            }
            if values {
                k.line(format!("add.u32 {dst}, {dst}, {tile_bytes};"));
            }
            k.line(format!("shr.u32 {tmp2}, {dst}, 1;"));
            k.line(format!("add.u32 {tmp2}, {tmp2}, {sbase};"));
            k.line(format!("add.u32 {tmp2}, {tmp2}, {staging_at};"));
            k.line(format!("add.u32 {dst}, {dst}, {stage};"));
            widen.widen_staged(k, (dst, tmp2), (!values && !keys_folded, values));
        }
    };
    let widen_ring = |k: &mut KernelBuilder, values: bool, stage: Reg| {
        if code_chunks.is_some() {
            widen_codes(k, values, stage);
            return;
        }
        let (Some(widen), Some((_, even, odd, _))) = (code_piece, ring_thread) else {
            return;
        };
        let past = if values { tile_bytes } else { 0 };
        let keys_a_step = threads / parts;
        for j in 0..per_thread {
            k.line(format!(
                "add.u32 {tmp2}, {}, {};",
                if j % 2 == 0 { even } else { odd },
                keys_a_step * j * pitch + past
            ));
            k.line(format!("add.u32 {dst}, {tmp2}, {stage};"));
            k.line(format!("shr.u32 {tmp2}, {tmp2}, 1;"));
            k.line(format!("add.u32 {tmp2}, {tmp2}, {sbase};"));
            k.line(format!("add.u32 {tmp2}, {tmp2}, {staging_at};"));
            widen.widen_staged(k, (dst, tmp2), (!values && !keys_folded, values));
        }
    };
    let cur_bits = selection.as_ref().map(|sel| sel.cur);
    let next_bits = selection.as_ref().map(|sel| sel.next);
    // **The pipelined ring widens its codes a tile early** (16 codes a copy): a thread's copies are its own staging slots'
    // and only it widens them, so no meeting stands between its wait and its widening. Its codes are copied a tile ahead
    // of their widening, and widened in the tile's body, beside the other warps' products, into the areas the half ring's
    // body copies fill at the same point (the next tile's values into the stage filled, the keys of the tile after it
    // into the stage read: neither is read in that body); the meeting is a barrier alone. The same codes widen into the
    // same places, so a row's bits are the widening-at-the-meeting ring's.
    let early_codes = pipelined && code_chunks.is_some();
    // A half-precision cache overlaps the copies with the arithmetic: the first keys before the loop, a tile's values
    // while its scores are formed, the next tile's keys while its probabilities meet the values. The ring (heads of
    // 512) copies a whole tile a tile ahead instead: the first tile's keys and values before the loop, the next tile's
    // into the other stage while this one is read.
    if hoisted {
        load_blocks(&mut k, ts, &cur);
    }
    // (the codes widened in registers land in the stage read first)
    let first_stage = codes_in_registers.map_or(sbase, |regs| regs.read);
    copy(&mut k, ts, false, &cur, first_stage, cur_bits);
    if codes && ring {
        // the first keys widened at once: the next tile's keys stage into the same slots before the loop
        k.line("cp.async.wait_group 0;");
        widen_ring(&mut k, false, sbase);
    } else if codes {
        // a pool of codes stages a tile's keys and values together, a tile ahead
        copy(&mut k, ts, true, &cur, first_stage, cur_bits);
    }
    let next_ts = r(&mut k);
    if codes_in_registers.is_some() {
        // the next tile's blocks, a tile ahead of its copies
        k.line(format!("add.u32 {next_ts}, {ts}, {key_tile};"));
        load_blocks(&mut k, next_ts, &nxt);
    }
    // the ring's stages (the one read, the one filled), the warp pair's barrier (1 to 4, 64 threads) and the tile whose
    // blocks are looked up a tile ahead of its copies
    let ring_regs = if ring {
        let (read, fill, pair, ahead) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        debug_assert!(hoisted && nblk == 1, "the ring copies a tile of one block");
        k.line(format!("mov.u32 {read}, {sbase};"));
        k.line(format!("add.u32 {fill}, {sbase}, {};", 2 * tile_bytes));
        k.line(format!("shr.u32 {pair}, {wid}, 1;"));
        k.line(format!("add.u32 {pair}, {pair}, 1;"));
        copy(&mut k, ts, true, &cur, read, None);
        // `cur` now holds the next tile's block, the one the loop's first copies name
        k.line(format!("add.u32 {next_ts}, {ts}, {key_tile};"));
        load_blocks(&mut k, next_ts, &cur);
        if pipelined {
            // the next tile's keys into the other stage and the block of the tile after it (`nxt`), then this tile's
            // scores once its keys have landed (its values and the next keys may still be on their way)
            copy(&mut k, next_ts, false, &cur, fill, None);
            k.line(format!("add.u32 {ahead}, {ts}, {};", 2 * key_tile));
            load_blocks(&mut k, ahead, &nxt);
            if early_codes {
                // the first tile's values and the next keys widened before the loop, then the codes the first body widens
                // (the next tile's values, the keys of the tile after it) on their way
                k.line("cp.async.wait_group 0;");
                widen_ring(&mut k, true, read);
                widen_ring(&mut k, false, fill);
                copy(&mut k, next_ts, true, &cur, fill, None);
                copy(&mut k, ahead, false, &nxt, read, None);
            }
            k.line("cp.async.wait_group 2;");
            k.line("bar.sync 0;");
            scores(&mut k, read, &early16, &s)?;
        }
        Some((read, fill, pair, ahead))
    } else {
        None
    };
    // the pipelined ring's position of the tile after the next (whose keys a tile's copies fetch) and the block of the
    // tile after that, looked up a tile ahead of its copies
    let (after_next, far): (Reg, Vec<Reg>) = if pipelined {
        (r(&mut k), (0..nblk).map(|_| r(&mut k)).collect())
    } else {
        (next_ts, Vec::new())
    };

    // the block's inner tiles: its rows ascend (its longest row is its last valid one, its least visible position its
    // first row's), so a tile every row sees whole ends within the first row's length and starts at or past the last
    // row's first visible position
    // (on a slice form both counted in the card's rows, as the rows' own lengths and first visible positions are)
    let (inner_len, inner, inner_end) = (r(&mut k), p(&mut k), r(&mut k));
    k.line(format!("mad.wide.u32 {la}, {base_row}, 4, {lens};"));
    k.line(format!("ld.global.u32 {inner_len}, [{la}];"));
    if let Some(slice) = slice {
        emit_slice_positions(&mut k, inner_len, slice);
    }
    let inner_low = if windowed {
        let (low, short) = (r(&mut k), p(&mut k));
        let window = k.ld_param("window")?;
        // the last row's own length: `kmax` off a slice form, read again on one (whose `kmax` is counted)
        let last = if slice.is_some() {
            let last = r(&mut k);
            k.line(format!("add.u32 {tmp}, {base_row}, {valid};"));
            k.line(format!("sub.u32 {tmp}, {tmp}, 1;"));
            k.line(format!("mad.wide.u32 {la}, {tmp}, 4, {lens};"));
            k.line(format!("ld.global.u32 {last}, [{la}];"));
            last
        } else {
            kmax
        };
        k.line(format!("setp.ne.u32 {short}, {window}, 0;"));
        k.line(format!(
            "setp.gt.and.u32 {short}, {last}, {window}, {short};"
        ));
        k.line(format!("sub.u32 {tmp}, {last}, {window};"));
        k.line(format!("selp.b32 {low}, {tmp}, 0, {short};"));
        if let Some(slice) = slice {
            emit_slice_positions(&mut k, low, slice);
        }
        Some(low)
    } else {
        None
    };

    // ---- a split of the walk: its positions to the longest row's length, and its state from the start; its first tile
    // is `ts` (the walk's first, or the tile the split before it ended at, whose keys are on their way) ----
    if walks {
        k.label("SPLIT")?;
        k.line(format!("mad.lo.u32 {end}, {z}, {split}, {split};"));
        k.line(format!("min.u32 {end}, {end}, {kmax};"));
        zero_state(&mut k);
    }

    k.label("TILES")?;
    k.line(format!("setp.ge.u32 {more}, {ts}, {end};"));
    k.line(format!("@{more} bra FINISH;"));
    // the inner walk's one bound: a tile `ts` is inner while `ts < end` and `ts + key_tile <= inner_len`, that is `ts <
    // min(end, inner_len - (key_tile - 1))` (none where the first row is shorter than a tile), so the inner loop holds
    // one register for its bound rather than the split's end and the first row's length
    k.line(format!(
        "max.u32 {inner_end}, {inner_len}, {};",
        key_tile - 1
    ));
    k.line(format!(
        "sub.u32 {inner_end}, {inner_end}, {};",
        key_tile - 1
    ));
    k.line(format!("min.u32 {inner_end}, {inner_end}, {end};"));
    k.line(format!("add.u32 {tmp}, {ts}, {key_tile};"));
    k.line(format!("setp.le.u32 {inner}, {tmp}, {inner_len};"));
    if let Some(inner_low) = inner_low {
        k.line(format!(
            "setp.ge.and.u32 {inner}, {ts}, {inner_low}, {inner};"
        ));
    }
    // under a selection every tile walks the guarded copy: a tile its rows see whole by their lengths may still hold a
    // position one row's selection leaves out and another's takes
    if !selected {
        k.line(format!("@{inner} bra TILES_INNER;"));
    }
    // the tile walk's two copies of a tile: the guarded one (a tile some row of the block leaves a position of) and the
    // inner one (a tile every row of the block sees whole), the same tiles in the same ascending order, so a row's bits
    // are those of one walk; the inner copy walks on by itself while its tiles stay inner, so its loop holds none of the
    // guard's registers
    for guarded in [true, false] {
        if !guarded && selected {
            break;
        }
        let tag = if guarded { "" } else { "_INNER" };
        if !guarded {
            k.label("TILES_INNER")?;
        }
        // ---- the key and value tiles through the block table, positions past `kmax` zero-filled ----
        if let Some((.., ahead)) = ring_regs {
            // the block of the tile after the next, for the next tile's copies (pipelined: the next tile's values and the keys
            // of the tile after it, so the block of the tile after that)
            k.line(format!("add.u32 {next_ts}, {ts}, {key_tile};"));
            if pipelined {
                k.line(format!("add.u32 {after_next}, {ts}, {};", 2 * key_tile));
                k.line(format!("add.u32 {ahead}, {ts}, {};", 3 * key_tile));
                load_blocks(&mut k, ahead, &far);
            } else {
                k.line(format!("add.u32 {ahead}, {ts}, {};", 2 * key_tile));
                load_blocks(&mut k, ahead, &nxt);
            }
            // the one block-wide meeting of a tile: every copy of this tile has landed (the early ring's codes were widened
            // in the body before, by the threads that copied them), and every warp has finished the tile before it, so the
            // stage it read (and the exchange it wrote) may be written again
            if !early_codes {
                k.line("cp.async.wait_group 0;");
            }
            if let (true, false, Some((read, fill, ..))) = (codes, early_codes, ring_regs) {
                // the copies landed: this tile's values (into the stage read) and the next tile's keys (the stage filled)
                widen_ring(&mut k, true, read);
                widen_ring(&mut k, false, fill);
            }
            k.line("bar.sync 0;");
        } else if let Some(regs) = codes_in_registers {
            // the one block-wide meeting of a tile: this tile's codes have landed, and every warp has finished the tile
            // before it, so the stage it read may be filled. Before it each thread permutes the key steps it copied (its
            // own copies, landed for it): the step's word `t` becomes its codes `2 t`, `2 t + 1`, `2 t + 8` and `2 t + 9`,
            // the lane `t`'s two pairs of the step
            k.line("cp.async.wait_group 0;");
            let steps = d / 16;
            let whole = threads.is_multiple_of(steps);
            if whole {
                k.line(format!("add.u32 {dst}, {}, {};", regs.read, regs.step_lane));
            }
            for j in 0..key_tile * steps / threads {
                let at = if whole {
                    (threads / steps) * j * code_pitch
                } else {
                    k.line(format!("add.u32 {piece}, {tid}, {};", threads * j));
                    emit_piece_split(&mut k, key, part, piece, steps);
                    k.line(format!(
                        "mad.lo.u32 {dst}, {key}, {code_pitch}, {};",
                        regs.read
                    ));
                    k.line(format!("mad.lo.u32 {dst}, {part}, 16, {dst};"));
                    0
                };
                let [w0, w1, w2, w3, o0, o1, o2, o3] = regs.words;
                k.line(format!(
                    "ld.shared.v4.u32 {{{w0}, {w1}, {w2}, {w3}}}, [{dst}+{at}];"
                ));
                for (out, (first, next), selector) in [
                    (o0, (w0, w2), "0x5410"),
                    (o1, (w0, w2), "0x7632"),
                    (o2, (w1, w3), "0x5410"),
                    (o3, (w1, w3), "0x7632"),
                ] {
                    k.line(format!("prmt.b32 {out}, {first}, {next}, {selector};"));
                }
                k.line(format!(
                    "st.shared.v4.u32 [{dst}+{at}], {{{o0}, {o1}, {o2}, {o3}}};"
                ));
            }
            k.line("bar.sync 0;");
        } else {
            // under a selection the next tile is the next one a row of the block attends a position of
            if hoisted || selection.is_some() {
                k.line(format!("add.u32 {next_ts}, {ts}, {key_tile};"));
            }
            if let Some(sel) = &selection {
                advance(&mut k, sel, next_ts, sel.next, &format!("SKIP_NEXT{tag}"))?;
            }
            if hoisted {
                load_blocks(&mut k, next_ts, &nxt);
            }
            if codes {
                // a pool of codes: the tile's keys and values, staged a tile ago, widened into their tiles (free since the
                // last tile's meeting)
                k.line("cp.async.wait_group 0;");
                widen_tile(&mut k, false, sbase);
                widen_tile(&mut k, true, sbase);
            } else {
                copy(&mut k, ts, true, &cur, sbase, cur_bits);
                // the tile's keys are in (its values may still be on their way)
                k.line("cp.async.wait_group 1;");
            }
            k.line("bar.sync 0;");
        }
        // ---- S = Q K^T ----
        let s16: Vec<[Reg; 2]> = if pipelined {
            early16.clone()
        } else if half {
            s.iter().map(|_| [r(&mut k), r(&mut k)]).collect()
        } else {
            Vec::new()
        };
        // pipelined, this tile's scores were formed a tile ago (or before the loop) and its softmax below runs beside the next
        // tile's products
        if codes_in_registers.is_some() {
            scores_codes(&mut k, &s16, &s)?;
        } else if !pipelined {
            let keys_at = ring_regs.map_or(sbase, |(read, ..)| read);
            scores(&mut k, keys_at, &s16, &s)?;
        }
        if let Some((read, fill, ..)) = ring_regs.filter(|_| pipelined) {
            // the next tile's scores from the other stage's keys (landed at the meeting) while this tile's softmax waits on
            // its exchange (the two share no register: the compiler interleaves them), then the next tile's values into the
            // other stage and the keys of the tile after it into this stage's keys, which the meeting freed (the tile before
            // read them)
            if half {
                scores(&mut k, fill, &s16n, &s)?;
            }
            // (a pool of codes widens and copies inside the tile's values product below)
            if !early_codes {
                copy(&mut k, next_ts, true, &cur, fill, None);
                copy(&mut k, after_next, false, &nxt, read, None);
            }
        } else if let Some((_, fill, ..)) = ring_regs {
            // the next tile's keys and values into the stage the meeting freed, issued behind the scores' products so
            // that their address arithmetic fills the products' latency rather than delaying the first of them
            copy(&mut k, next_ts, false, &cur, fill, None);
            copy(&mut k, next_ts, true, &cur, fill, None);
        }
        for (c, h) in s.iter().zip(&s16) {
            if windowed || wide_head {
                emit_half_widen(&mut k, *h, *c);
            } else {
                emit_half_to_f32(&mut k, *h, *c);
            }
        }
        if wide_head {
            // the two halves of the head width: each warp's scores through shared memory, then its partner's (warp `wid ^ 1`)
            // added in `f32`, the same sum in both warps; the exchange lies past the ring's two stages, and only the pair
            // meets over it (a warp writes its slot again after the next tile's block-wide meeting, which its partner reaches
            // only once it has read the slot). Half accumulators cross as they stand (16 bytes a lane) and the partner's are
            // widened exactly on arrival, the same `f32` values the partner adds; `f32` accumulators cross as they are.
            let exchange_at = 4 * tile_bytes;
            let (_, _, pair, _) = ring_regs.ok_or(EmitError::BadOperand(
                "heads of 512 exchange their halves past the ring",
            ))?;
            let (xoff, xaddr) = (r(&mut k), r(&mut k));
            let other_half = [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)];
            // a lane's bytes of the exchange: the four words of its half accumulators, or its eight `f32`
            let lane_bytes: u32 = if half { 16 } else { 32 };
            k.line(format!("mad.lo.u32 {xoff}, {wid}, 32, {lane};"));
            k.line(format!(
                "shl.b32 {xoff}, {xoff}, {};",
                lane_bytes.trailing_zeros()
            ));
            k.line(format!("add.u32 {xaddr}, {xoff}, {sbase};"));
            k.line(format!("add.u32 {xaddr}, {xaddr}, {exchange_at};"));
            if half {
                debug_assert_eq!(s16.len(), 2, "a lane exchanges one 16-byte piece");
                k.line(format!(
                    "st.shared.v4.b32 [{xaddr}], {{{},{},{},{}}};",
                    s16[0][0], s16[0][1], s16[1][0], s16[1][1]
                ));
            } else {
                for (nt, c) in s.iter().enumerate() {
                    k.line(format!(
                        "st.shared.v4.f32 [{xaddr}+{}], {{{},{},{},{}}};",
                        nt * 16,
                        c[0],
                        c[1],
                        c[2],
                        c[3]
                    ));
                }
            }
            k.line(format!("bar.sync {pair}, 64;"));
            // the partner's slot: a warp's 32 lanes away
            k.line(format!("xor.b32 {xoff}, {xoff}, {};", 32 * lane_bytes));
            k.line(format!("add.u32 {xaddr}, {xoff}, {sbase};"));
            k.line(format!("add.u32 {xaddr}, {xaddr}, {exchange_at};"));
            if half {
                let other16 = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
                k.line(format!(
                    "ld.shared.v4.b32 {{{},{},{},{}}}, [{xaddr}];",
                    other16[0], other16[1], other16[2], other16[3]
                ));
                for (c, pairs) in s
                    .iter()
                    .zip([[other16[0], other16[1]], [other16[2], other16[3]]])
                {
                    emit_half_widen(&mut k, pairs, other_half);
                    for (reg, other) in c.iter().zip(&other_half) {
                        k.line(format!("add.rn.f32 {reg}, {reg}, {other};"));
                    }
                }
            } else {
                for (nt, c) in s.iter().enumerate() {
                    k.line(format!(
                        "ld.shared.v4.f32 {{{},{},{},{}}}, [{xaddr}+{}];",
                        other_half[0],
                        other_half[1],
                        other_half[2],
                        other_half[3],
                        nt * 16
                    ));
                    for (reg, other) in c.iter().zip(&other_half) {
                        k.line(format!("add.rn.f32 {reg}, {reg}, {other};"));
                    }
                }
            }
        }
        for c in &s {
            for reg in c {
                k.line(format!("mul.rn.f32 {reg}, {reg}, {scale2};"));
            }
        }
        if let Some(regs) = codes_in_registers {
            // the next tile's codes into the stage the meeting freed, issued behind the scores' products, and the blocks
            // of the tile after it
            k.line(format!("add.u32 {next_ts}, {ts}, {key_tile};"));
            copy(&mut k, next_ts, false, &nxt, regs.fill, None);
            copy(&mut k, next_ts, true, &nxt, regs.fill, None);
            k.line(format!("add.u32 {}, {ts}, {};", regs.ahead, 2 * key_tile));
            load_blocks(&mut k, regs.ahead, &nxt);
        } else if !ring {
            // every warp has read the keys: the next tile's go in their place (under a selection `next_ts` is the next
            // tile a row attends a position of, formed at the tile's start)
            k.line("bar.sync 0;");
            if selection.is_none() {
                k.line(format!("add.u32 {next_ts}, {ts}, {key_tile};"));
            }
            copy(
                &mut k,
                next_ts,
                false,
                if hoisted { &nxt } else { &cur },
                sbase,
                next_bits,
            );
            if codes {
                // a pool of codes stages the next tile's values beside its keys (this tile's were widened at its start)
                copy(
                    &mut k,
                    next_ts,
                    true,
                    if hoisted { &nxt } else { &cur },
                    sbase,
                    next_bits,
                );
            }
        }
        // ---- the mask: a key at or past the row's length scores -inf (the keys left before the length, per row) ----
        // An inner tile (every row of the block sees it whole: it ends within the first row's length and starts at or past
        // the last row's first visible position, and a lane's rows lie between them) masks no key, so its copy of the walk
        // emits no mask and holds no row's length or first visible position: those stay out of its loop's registers
        {
            let (key, bad, rem0, rem1) = (r(&mut k), p(&mut k), r(&mut k), r(&mut k));
            if guarded {
                k.line(format!("mad.lo.u32 {key}, {t}, 2, {ts};"));
                for (rem, len) in [(rem0, len0), (rem1, len1)] {
                    k.line(format!("sub.s32 {rem}, {len}, {key};"));
                    k.line(format!("max.s32 {rem}, {rem}, 0;"));
                }
            }
            // under a window, the keys before each row's first visible position (negative where there are none)
            let before = lows.filter(|_| guarded).map(|(low0, low1, _)| {
                let (before0, before1) = (r(&mut k), r(&mut k));
                k.line(format!("sub.s32 {before0}, {low0}, {key};"));
                k.line(format!("sub.s32 {before1}, {low1}, {key};"));
                (before0, before1)
            });
            for (nt, c) in s.iter().enumerate() {
                for (i, reg) in c.iter().enumerate() {
                    // a visible -inf score is NaN first (half accumulators without a window saturated it already): a
                    // non-finite input reaches the output, a masked key is excluded
                    if windowed || wide_head || !half {
                        k.line(format!("setp.eq.f32 {bad}, {reg}, 0fFF800000;"));
                        k.line(format!("@{bad} mov.b32 {reg}, 0f7FFFFFFF;"));
                    }
                    if !guarded {
                        continue;
                    }
                    let offset = nt as u32 * 8 + (i as u32 & 1);
                    k.line(format!(
                        "setp.ge.u32 {bad}, {offset}, {};",
                        if i < 2 { rem0 } else { rem1 }
                    ));
                    if let Some((before0, before1)) = before {
                        k.line(format!(
                            "setp.gt.or.s32 {bad}, {}, {offset}, {bad};",
                            if i < 2 { before0 } else { before1 }
                        ));
                    }
                    k.line(format!("@{bad} mov.b32 {reg}, 0fFF800000;"));
                }
            }
            // a position a row's selection leaves out scores -inf: each of the lane's two rows by its own bits
            if let Some(sel) = &selection {
                // a folded lane's two matrix rows are one row of the pass: its one selection masks both
                let lane_bits = if folded {
                    emit_row_tile_bits(
                        &mut k,
                        sel.row0,
                        sel.scratch,
                        ts,
                        sel.lane_bits[0],
                        tile_blocks,
                    );
                    [sel.lane_bits[0]; 2]
                } else {
                    for (row, bits) in [sel.row0, sel.row1].into_iter().zip(sel.lane_bits) {
                        emit_row_tile_bits(&mut k, row, sel.scratch, ts, bits, tile_blocks);
                    }
                    sel.lane_bits
                };
                // a row that leaves out a block the tile holds (the union's, `cur`) makes the tile ragged: its values
                // product is guarded as a row past its length is ([`Self`]'s guard below)
                k.line(format!(
                    "setp.ne.u32 {}, {}, {};",
                    sel.differs, lane_bits[0], sel.cur
                ));
                k.line(format!(
                    "setp.ne.or.u32 {}, {}, {}, {};",
                    sel.differs, lane_bits[1], sel.cur, sel.differs
                ));
                emit_selection_mask(&mut k, &s, (lane_bits, t), (sel.x, sel.off));
            }
        }
        // ---- online softmax ----
        let (tmax0, tmax1, mnew0, mnew1, alpha0, alpha1, msafe0, msafe1) = (
            fr(&mut k),
            fr(&mut k),
            fr(&mut k),
            fr(&mut k),
            fr(&mut k),
            fr(&mut k),
            fr(&mut k),
            fr(&mut k),
        );
        k.line(format!("mov.b32 {tmax0}, 0fFF800000;"));
        k.line(format!("mov.b32 {tmax1}, 0fFF800000;"));
        for c in &s {
            k.line(format!("max.f32 {tmax0}, {tmax0}, {};", c[0]));
            k.line(format!("max.f32 {tmax0}, {tmax0}, {};", c[1]));
            k.line(format!("max.f32 {tmax1}, {tmax1}, {};", c[2]));
            k.line(format!("max.f32 {tmax1}, {tmax1}, {};", c[3]));
        }
        for tm in [tmax0, tmax1] {
            for offset in [1u32, 2] {
                k.line(format!("mov.b32 {bits}, {tm};"));
                k.line(format!(
                    "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
                ));
                k.line(format!("mov.b32 {other}, {other_bits};"));
                k.line(format!("max.f32 {tm}, {tm}, {other};"));
            }
        }
        let neg_inf = p(&mut k);
        for (tmax, m, mnew, msafe, alpha) in [
            (tmax0, m0, mnew0, msafe0, alpha0),
            (tmax1, m1, mnew1, msafe1, alpha1),
        ] {
            k.line(format!("max.f32 {mnew}, {m}, {tmax};"));
            k.line(format!("setp.eq.f32 {neg_inf}, {mnew}, 0fFF800000;"));
            k.line(format!("selp.f32 {msafe}, 0f00000000, {mnew}, {neg_inf};"));
            k.line(format!("sub.rn.f32 {alpha}, {m}, {msafe};"));
            k.line(format!("ex2.approx.ftz.f32 {alpha}, {alpha};"));
            k.line(format!("mov.b32 {m}, {mnew};"));
        }
        for c in &s {
            for (i, reg) in c.iter().enumerate() {
                let msafe = if i < 2 { msafe0 } else { msafe1 };
                k.line(format!("sub.rn.f32 {reg}, {reg}, {msafe};"));
                k.line(format!("ex2.approx.ftz.f32 {reg}, {reg};"));
            }
        }
        k.line(format!("mul.rn.f32 {l0}, {l0}, {alpha0};"));
        k.line(format!("mul.rn.f32 {l1}, {l1}, {alpha1};"));
        for c in &s {
            k.line(format!("add.rn.f32 {l0}, {l0}, {};", c[0]));
            k.line(format!("add.rn.f32 {l0}, {l0}, {};", c[1]));
            k.line(format!("add.rn.f32 {l1}, {l1}, {};", c[2]));
            k.line(format!("add.rn.f32 {l1}, {l1}, {};", c[3]));
        }
        if half {
            emit_half_rescale(&mut k, &o16, alpha0, alpha1);
        } else {
            // at heads of 512 a warp whose rows' maxima all stood still (every factor exactly one) leaves its outputs as they
            // stand: a product by one is the value itself, so no bit moves (a NaN output keeps the payload the products gave
            // it, as the device's own NaN does on NVIDIA)
            let still = if wide_head {
                let (one0, one1) = (p(&mut k), p(&mut k));
                k.line(format!("setp.eq.f32 {one0}, {alpha0}, 0f3F800000;"));
                k.line(format!("setp.eq.f32 {one1}, {alpha1}, 0f3F800000;"));
                k.line(format!("and.pred {one0}, {one0}, {one1};"));
                k.line(format!("vote.sync.all.pred {one0}, {one0}, 0xffffffff;"));
                k.line(format!("@{one0} bra RESCALED{tag};"));
                true
            } else {
                false
            };
            for c in &o {
                k.line(format!("mul.rn.f32 {}, {}, {alpha0};", c[0], c[0]));
                k.line(format!("mul.rn.f32 {}, {}, {alpha0};", c[1], c[1]));
                k.line(format!("mul.rn.f32 {}, {}, {alpha1};", c[2], c[2]));
                k.line(format!("mul.rn.f32 {}, {}, {alpha1};", c[3], c[3]));
            }
            if still {
                k.label(&format!("RESCALED{tag}"))?;
            }
        }
        // ---- P as half A fragments ----
        for (kk, frag) in pfr.iter().enumerate() {
            let (lo, hi) = (&s[2 * kk], &s[2 * kk + 1]);
            k.line(format!(
                "cvt.rn.f16x2.f32 {}, {}, {};",
                frag[0], lo[1], lo[0]
            ));
            k.line(format!(
                "cvt.rn.f16x2.f32 {}, {}, {};",
                frag[1], lo[3], lo[2]
            ));
            k.line(format!(
                "cvt.rn.f16x2.f32 {}, {}, {};",
                frag[2], hi[1], hi[0]
            ));
            k.line(format!(
                "cvt.rn.f16x2.f32 {}, {}, {};",
                frag[3], hi[3], hi[2]
            ));
        }
        if !ring && !codes {
            // the tile's values are in (the next keys may still be on their way)
            k.line("cp.async.wait_group 1;");
            k.line("bar.sync 0;");
        }
        // under `f32` accumulators the next tile's scores are formed beside this tile's value products: the two share no
        // register, so their products interleave. They are emitted in each road of the products below, so the plain tile's
        // scores and products stay one block (a branch between them would part them)
        let next_scores = ring_regs
            .filter(|_| pipelined && !half)
            .map(|(_, fill, ..)| fill);
        // ---- O += P V ----
        {
            // the ring's value tile follows the key tile of the stage read: its distance rides on each load's offset
            let (values_at, values_past) =
                ring_regs.map_or((vbase, 0), |(read, ..)| (read, tile_bytes));
            let (m, rr, vaddr, base) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
            let vcol: Vec<Reg> = if let Some(regs) = codes_in_registers {
                // the lane's value codes in the stage read
                k.line(format!(
                    "add.u32 {}, {}, {};",
                    regs.values_at, regs.read, regs.value_lane
                ));
                Vec::new()
            } else {
                k.line(format!("shr.u32 {m}, {lane}, 3;"));
                k.line(format!("and.b32 {rr}, {lane}, 7;"));
                k.line(format!("and.b32 {tmp}, {m}, 1;"));
                k.line(format!("mad.lo.u32 {tmp}, {tmp}, 8, {rr};"));
                k.line(format!("mad.lo.u32 {base}, {tmp}, {pitch}, {values_at};"));
                k.line(format!("shr.u32 {m}, {m}, 1;"));
                if let Some(h) = half_of {
                    // the warp's half of the value columns: its 16-byte pieces past the swizzle's reach
                    k.line(format!("mad.lo.u32 {base}, {h}, {}, {base};", columns * 2));
                }
                let vcol: Vec<Reg> = (0..columns / 16).map(|_| r(&mut k)).collect();
                for (ndp, col) in vcol.iter().enumerate() {
                    k.line(format!("add.u32 {tmp}, {m}, {};", 2 * ndp));
                    if swizzled {
                        k.line(format!("xor.b32 {tmp}, {tmp}, {rr};"));
                    }
                    k.line(format!("mad.lo.u32 {col}, {tmp}, 16, {base};"));
                }
                vcol
            };
            let load_values = |k: &mut KernelBuilder, kk: usize, ndp: u32| {
                if let Some(regs) = codes_in_registers {
                    widen_values(k, regs, kk, ndp);
                    return;
                }
                let off = kk as u32 * 16 * pitch + values_past;
                k.line(format!("add.u32 {vaddr}, {}, {off};", vcol[ndp as usize]));
                k.line(format!(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{},{},{},{}}}, [{vaddr}];",
                    bfr[0], bfr[1], bfr[2], bfr[3]
                ));
            };
            // the early ring's widening (this thread's codes copied a tile ago: the next tile's values into the stage
            // filled, the keys of the tile after it into the stage read), a piece at a time between the value products so
            // that the conversions run beside the warps' products rather than all at once, then the codes the next body
            // widens on their way
            let pieces: Vec<(bool, Reg, u32, usize)> = match ring_regs {
                Some((read, fill, ..)) if early_codes => [(true, fill), (false, read)]
                    .into_iter()
                    .flat_map(|(values, stage)| {
                        (0..code_steps).flat_map(move |j| [0, 1].map(|h| (values, stage, j, h)))
                    })
                    .collect(),
                _ => Vec::new(),
            };
            let steps = pfr.len() as u32 * (columns / 16);
            // piece `i` before step `(i + 1) steps / (n + 1)`, every piece at a step of the product
            let pieces_at = |step: u32| -> Vec<usize> {
                let n = pieces.len() as u32;
                (0..n)
                    .filter(|i| (i + 1) * steps / (n + 1) == step)
                    .map(|i| i as usize)
                    .collect()
            };
            let widen_early = |k: &mut KernelBuilder, step: Option<u32>| {
                if pieces.is_empty() {
                    return;
                }
                let at = match step {
                    Some(step) => pieces_at(step),
                    None => (0..pieces.len()).collect(),
                };
                for i in at {
                    if i == 0 {
                        k.line("cp.async.wait_group 0;");
                    }
                    let (values, stage, j, h) = pieces[i];
                    widen_code_half(k, values, stage, j, h);
                }
            };
            let copy_early = |k: &mut KernelBuilder| {
                if let Some((read, fill, _, ahead)) = ring_regs.filter(|_| early_codes) {
                    copy(k, after_next, true, &nxt, fill, None);
                    copy(k, ahead, false, &far, read, None);
                }
            };
            // the tile's product: every row of the mma tile reads the tile's values as they are
            let plain = |k: &mut KernelBuilder| -> Result<(), EmitError> {
                for (kk, frag) in pfr.iter().enumerate() {
                    for ndp in 0..columns / 16 {
                        widen_early(k, Some(kk as u32 * (columns / 16) + ndp));
                        load_values(k, kk, ndp);
                        if half {
                            emit_mma_half(k, o16[2 * ndp as usize], *frag, [bfr[0], bfr[1]]);
                            emit_mma_half(k, o16[2 * ndp as usize + 1], *frag, [bfr[2], bfr[3]]);
                        } else {
                            k.mma_f16_m16n8k16_to(
                                o[2 * ndp as usize],
                                *frag,
                                [bfr[0], bfr[1]],
                                o[2 * ndp as usize],
                            )?;
                            k.mma_f16_m16n8k16_to(
                                o[2 * ndp as usize + 1],
                                *frag,
                                [bfr[2], bfr[3]],
                                o[2 * ndp as usize + 1],
                            )?;
                        }
                    }
                }
                copy_early(k);
                Ok(())
            };
            // **a row never multiplies a value it leaves out** (a zero weight times a value that is not a number is not a
            // number): a tile holding a position some row of the warp leaves out (past the warp's first row's length, or
            // below its last row's first visible position) whose values the warp reads hold one that is not finite takes
            // one product a row of the warp, each over the values that row's own block holds (a position it leaves out
            // zero, as a block of that row alone zero-fills it) and kept only in that row's accumulators; a row that sees no
            // position of the tile adds zero products, so its accumulators are what they were. Every other tile is the one
            // product. Under a selection the block looks through a tile's values once, its warps sharing the pieces, and a
            // warp keeps its Q fragments in registers unless a value is not finite (2026-12-18: every warp looking through
            // every ragged tile, nearly every selected one, with its fragments stashed first, had cost Qwen4-35B-A3B's
            // one-card 32K and 128K prompts 6 and 9 % on the 3090).
            if guarded {
                let lbase = r(&mut k);
                let (ragged, bad, any, inside, more_rows, short, sel0, sel1) = (
                    p(&mut k),
                    p(&mut k),
                    p(&mut k),
                    p(&mut k),
                    p(&mut k),
                    p(&mut k),
                    p(&mut k),
                    p(&mut k),
                );
                let (e, part, pass, own, ln, lw, pos, mlo, mhi) = (
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                    r(&mut k),
                );
                let at = rd(&mut k);
                let tq = [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)];
                let tq16 = [r(&mut k), r(&mut k)];
                // the test reads only what every tile holds (each lane's two rows' lengths and first visible positions, the
                // warp's rows between them): nothing of it stays live past the tile
                k.line(format!("add.u32 {tmp}, {ts}, {key_tile};"));
                k.line(format!("setp.gt.u32 {ragged}, {tmp}, {len0};"));
                k.line(format!("setp.gt.or.u32 {ragged}, {tmp}, {len1}, {ragged};"));
                if let Some(sel) = &selection {
                    k.line(format!("or.pred {ragged}, {ragged}, {};", sel.differs));
                }
                if let Some((low0, low1, _)) = lows {
                    k.line(format!("setp.lt.or.u32 {ragged}, {ts}, {low0}, {ragged};"));
                    k.line(format!("setp.lt.or.u32 {ragged}, {ts}, {low1}, {ragged};"));
                }
                k.line(format!(
                    "vote.sync.any.pred {ragged}, {ragged}, 0xffffffff;"
                ));
                // under a selection nearly every tile is ragged (a row's selection leaves out blocks another's takes), so
                // the block looks through the tile's values once: its warps share the pieces (the tile's values are one
                // stage every warp reads) and one barrier ORs what they found into `any`, every warp's, ragged or not. A
                // warp's road is then 627fc3fac's: ragged and a value of the tile not finite, its rows' own products
                let shared_look = selection.is_some();
                if shared_look {
                    // a selected build widens no codes in registers ([`codes_widened_in_registers`]'s road takes no
                    // selection): its values are halves in the stage, 16 columns a piece
                    debug_assert!(codes_in_registers.is_none());
                    let (me, skip) = (r(&mut k), p(&mut k));
                    k.line(format!("mov.u32 {me}, %tid.x;"));
                    k.line(format!("shr.u32 {me}, {me}, 5;"));
                    // `e` sums every half of the thread's pieces times zero: a finite half adds a zero, an infinite or
                    // NaN one a NaN, so it ends a NaN in a lane exactly where a piece held a value that is not finite
                    k.line(format!("mov.b32 {part}, 0;"));
                    k.line(format!("mov.b32 {e}, 0;"));
                    let pieces: Vec<(usize, u32)> = (0..pfr.len())
                        .flat_map(|kk| (0..columns / 16).map(move |j| (kk, j)))
                        .collect();
                    let warps = threads / 32;
                    for w in 0..warps {
                        k.line(format!("setp.ne.u32 {skip}, {me}, {w};"));
                        k.line(format!("@{skip} bra PV_LOOKED_{w};"));
                        for &(kk, j) in pieces.iter().skip(w as usize).step_by(warps as usize) {
                            load_values(&mut k, kk, j);
                            for b in bfr {
                                k.line(format!("fma.rn.f16x2 {e}, {b}, {part}, {e};"));
                            }
                        }
                        k.label(&format!("PV_LOOKED_{w}"))?;
                    }
                    k.line(format!("and.b32 {e}, {e}, 0x7FFF7FFF;"));
                    k.line(format!("setp.ne.u32 {bad}, {e}, 0;"));
                    k.line(format!("bar.red.or.pred {any}, 0, {bad};"));
                }
                k.line(format!("@!{ragged} bra PV_PLAIN;"));
                if let Some(fill) = next_scores {
                    scores(&mut k, fill, &[], &s_next)?;
                }
                // the cold path's registers: Q fragments it does not read wait in the thread's local memory until it ends, so
                // the plain tile's register budget is the kernel's (ptxas holds the tile under its 255 registers, no spill)
                // (those read from shared memory at the scores are not held here)
                let held = &afr[q_shared as usize..];
                let stashed = held.len().min(PV_STASHED_FRAGMENTS[usize::from(!half)]);
                k.line(format!(".local .align 16 .b8 pv_stash[{}];", stashed * 16));
                let stash = |k: &mut KernelBuilder, load: bool| {
                    for (i, f) in held.iter().take(stashed).enumerate() {
                        let regs = format!("{{{},{},{},{}}}", f[0], f[1], f[2], f[3]);
                        if load {
                            k.line(format!("ld.local.v4.b32 {regs}, [pv_stash+{}];", i * 16));
                        } else {
                            k.line(format!("st.local.v4.b32 [pv_stash+{}], {regs};", i * 16));
                        }
                    }
                };
                if !shared_look {
                    stash(&mut k, false);
                    k.line(format!("setp.ne.u32 {bad}, 0, 0;"));
                    if let Some(regs) = codes_in_registers {
                        // the codes themselves: a widened code is not finite exactly where it is E4M3's NaN (magnitude
                        // 0x7f; no code times its power passes half's largest), and a byte's magnitude plus one reaches its
                        // bit 7 there alone
                        for kk in 0..pfr.len() {
                            for group in 0..columns / 64 {
                                value_codes(&mut k, regs, kk, group);
                                for word in regs.words {
                                    k.line(format!("and.b32 {e}, {word}, 0x7F7F7F7F;"));
                                    k.line(format!("add.u32 {e}, {e}, 0x01010101;"));
                                    k.line(format!("and.b32 {e}, {e}, 0x80808080;"));
                                    k.line(format!("setp.ne.or.u32 {bad}, {e}, 0, {bad};"));
                                }
                            }
                        }
                    } else {
                        for kk in 0..pfr.len() {
                            for ndp in 0..columns / 16 {
                                load_values(&mut k, kk, ndp);
                                for b in bfr {
                                    k.line(format!("and.b32 {e}, {b}, 0x7C007C00;"));
                                    k.line(format!("and.b32 {part}, {e}, 0xFFFF;"));
                                    k.line(format!("setp.eq.or.u32 {bad}, {part}, 0x7C00, {bad};"));
                                    k.line(format!("and.b32 {part}, {e}, 0xFFFF0000;"));
                                    k.line(format!(
                                        "setp.eq.or.u32 {bad}, {part}, 0x7C000000, {bad};"
                                    ));
                                }
                            }
                        }
                    }
                    k.line(format!("vote.sync.any.pred {any}, {bad}, 0xffffffff;"));
                }
                k.line(format!("@{any} bra PV_ROWS;"));
                // a selected build keeps its Q fragments in registers unless the look found a value that is not finite
                if !shared_look {
                    stash(&mut k, true);
                }
                plain(&mut k)?;
                k.line("bra PV_DONE;");
                k.label("PV_ROWS")?;
                if shared_look {
                    stash(&mut k, false);
                }
                k.line(format!("mov.u32 {lbase}, %laneid;"));
                k.line(format!("shr.u32 {lbase}, {lbase}, 2;"));
                k.line(format!("sub.u32 {lbase}, {lr0}, {lbase};"));
                k.line(format!("mov.u32 {pass}, 0;"));
                k.label("PV_ROW")?;
                k.line(format!("add.u32 {pass}, {pass}, {lbase};"));
                k.line(format!("sub.u32 {tmp}, {valid}, 1;"));
                k.line(format!("min.u32 {own}, {pass}, {tmp};"));
                k.line(format!("add.u32 {own}, {own}, {base_row};"));
                k.line(format!("mad.wide.u32 {at}, {own}, 4, {lens};"));
                k.line(format!("ld.global.u32 {ln}, [{at}];"));
                if windowed {
                    let window = k.ld_param("window")?;
                    k.line(format!("setp.ne.u32 {short}, {window}, 0;"));
                    k.line(format!("setp.gt.and.u32 {short}, {ln}, {window}, {short};"));
                    k.line(format!("sub.u32 {tmp}, {ln}, {window};"));
                    k.line(format!("selp.b32 {lw}, {tmp}, 0, {short};"));
                    if let Some(slice) = slice {
                        emit_slice_positions(&mut k, ln, slice);
                        emit_slice_positions(&mut k, lw, slice);
                    }
                } else {
                    k.line(format!("mov.u32 {lw}, 0;"));
                }
                k.line(format!("setp.eq.u32 {sel0}, {lr0}, {pass};"));
                k.line(format!("setp.eq.u32 {sel1}, {lr1}, {pass};"));
                k.line(format!("sub.u32 {pass}, {pass}, {lbase};"));
                // under a selection the blocks of the tile this row attends (`own`, of length `ln`): a position of a block
                // it leaves out is a zero of its values, as its own decode zero-fills it
                if let Some(sel) = &selection {
                    let row = SelectedRow {
                        row: own,
                        len: ln,
                        ..sel.row0
                    };
                    emit_row_tile_bits(&mut k, row, sel.scratch, ts, sel.x, tile_blocks);
                }
                // a position is inside where the row's tile bits (`sel.x`) take its block
                let attended = |k: &mut KernelBuilder, pos: Reg, inside: Reg| {
                    if selection.is_some() {
                        let x = selection.as_ref().map_or(e, |sel| sel.x);
                        k.line(format!("sub.u32 {e}, {pos}, {ts};"));
                        k.line(format!("shr.u32 {e}, {e}, 2;"));
                        k.line(format!("shr.b32 {e}, {x}, {e};"));
                        k.line(format!("and.b32 {e}, {e}, 1;"));
                        k.line(format!("setp.ne.and.u32 {inside}, {e}, 0, {inside};"));
                    }
                };
                for (kk, frag) in pfr.iter().enumerate() {
                    // the lane's two pairs of positions (`2t`, `2t + 1` and eight on), each half kept where the row sees it
                    for (past, mask) in [(0u32, mlo), (8, mhi)] {
                        k.line(format!("mad.lo.u32 {pos}, {t}, 2, {ts};"));
                        k.line(format!("add.u32 {pos}, {pos}, {};", kk as u32 * 16 + past));
                        k.line(format!("setp.ge.u32 {inside}, {pos}, {lw};"));
                        k.line(format!("setp.lt.and.u32 {inside}, {pos}, {ln}, {inside};"));
                        attended(&mut k, pos, inside);
                        k.line(format!("selp.b32 {mask}, 0xFFFF, 0, {inside};"));
                        k.line(format!("add.u32 {pos}, {pos}, 1;"));
                        k.line(format!("setp.ge.u32 {inside}, {pos}, {lw};"));
                        k.line(format!("setp.lt.and.u32 {inside}, {pos}, {ln}, {inside};"));
                        attended(&mut k, pos, inside);
                        k.line(format!("selp.b32 {part}, 0xFFFF0000, 0, {inside};"));
                        k.line(format!("or.b32 {mask}, {mask}, {part};"));
                    }
                    for ndp in 0..columns / 16 {
                        load_values(&mut k, kk, ndp);
                        for (b, mask) in bfr.iter().zip([mlo, mhi, mlo, mhi]) {
                            k.line(format!("and.b32 {b}, {b}, {mask};"));
                        }
                        for (f, b) in [
                            (2 * ndp as usize, [bfr[0], bfr[1]]),
                            (2 * ndp as usize + 1, [bfr[2], bfr[3]]),
                        ] {
                            if half {
                                k.line(format!("mov.b32 {}, {};", tq16[0], o16[f][0]));
                                k.line(format!("mov.b32 {}, {};", tq16[1], o16[f][1]));
                                emit_mma_half(&mut k, tq16, *frag, b);
                                for (i, sel) in [sel0, sel1].into_iter().enumerate() {
                                    k.line(format!(
                                        "selp.b32 {}, {}, {}, {sel};",
                                        o16[f][i], tq16[i], o16[f][i]
                                    ));
                                }
                            } else {
                                k.mma_f16_m16n8k16_to(tq, *frag, b, o[f])?;
                                for (i, (dst, src)) in o[f].iter().zip(tq).enumerate() {
                                    let sel = if i < 2 { sel0 } else { sel1 };
                                    k.line(format!("selp.f32 {dst}, {src}, {dst}, {sel};"));
                                }
                            }
                        }
                    }
                }
                k.line(format!("add.u32 {pass}, {pass}, 1;"));
                k.line(format!(
                    "setp.lt.u32 {more_rows}, {pass}, {};",
                    if folded { 8 } else { 16 }
                ));
                k.line(format!("@{more_rows} bra PV_ROW;"));
                stash(&mut k, true);
                widen_early(&mut k, None);
                copy_early(&mut k);
                k.line("bra PV_DONE;");
                k.label("PV_PLAIN")?;
                if let Some(fill) = next_scores {
                    scores(&mut k, fill, &[], &s_next)?;
                }
                plain(&mut k)?;
                k.label("PV_DONE")?;
            } else {
                // a tile inside every row of the block: the one product, no guard
                if let Some(fill) = next_scores {
                    scores(&mut k, fill, &[], &s_next)?;
                }
                plain(&mut k)?;
            }
        }
        if let Some(regs) = codes_in_registers {
            // the stage filled becomes the one read; the next tile's meeting guards the one read before it is filled
            k.line(format!("mov.u32 {tmp}, {};", regs.read));
            k.line(format!("mov.u32 {}, {};", regs.read, regs.fill));
            k.line(format!("mov.u32 {}, {tmp};", regs.fill));
        } else if let Some((read, fill, ..)) = ring_regs {
            // the stage filled becomes the one read; the next tile's meeting guards the one read before it is filled
            k.line(format!("mov.u32 {tmp}, {read};"));
            k.line(format!("mov.u32 {read}, {fill};"));
            k.line(format!("mov.u32 {fill}, {tmp};"));
        } else {
            k.line("bar.sync 0;");
        }
        if hoisted && codes_in_registers.is_none() {
            for (c, n) in cur.iter().zip(&nxt) {
                k.line(format!("mov.b32 {c}, {n};"));
            }
        }
        if pipelined {
            // the next tile's scores and the block of the tile after the next move up
            for (c, n) in s16.iter().zip(&s16n) {
                k.line(format!("mov.b32 {}, {};", c[0], n[0]));
                k.line(format!("mov.b32 {}, {};", c[1], n[1]));
            }
            for (c, n) in s.iter().zip(&s_next) {
                for (c, n) in c.iter().zip(n) {
                    k.line(format!("mov.b32 {c}, {n};"));
                }
            }
            for (n, f) in nxt.iter().zip(&far) {
                k.line(format!("mov.b32 {n}, {f};"));
            }
        }
        if let Some(sel) = &selection {
            // the next tile a row attends a position of, whose keys are on their way
            k.line(format!("mov.u32 {ts}, {next_ts};"));
            k.line(format!("mov.b32 {}, {};", sel.cur, sel.next));
        } else {
            k.line(format!("add.u32 {ts}, {ts}, {key_tile};"));
        }
        if guarded {
            k.line("bra TILES;");
        } else {
            // the next tile is inner where it starts before the split's end and ends within the block's first row (it
            // starts past the last row's first visible position, as this one did)
            k.line(format!("setp.lt.u32 {inner}, {ts}, {inner_end};"));
            k.line(format!("@{inner} bra TILES_INNER;"));
            k.line("bra TILES;");
        }
    }

    // ---- the split's sums over the quad, stored with its maximum and output for the rows the tile holds ----
    k.label("FINISH")?;
    if !walks {
        // the copy of the keys past the last tile, never read
        k.line("cp.async.wait_all;");
    }
    for l in [l0, l1] {
        for offset in [1u32, 2] {
            k.line(format!("mov.b32 {bits}, {l};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {other_bits};"));
            k.line(format!("add.rn.f32 {l}, {l}, {other};"));
        }
    }
    // the values' fold, once a record ([`super::paged_flash::ScaleFold`]): half accumulators are folded as halves
    // whatever columns store them, so `f32` columns over half accumulators (built only for the test that holds the two
    // records to one answer) carry the half columns' bits
    if let Some(fold) = fold {
        let folded = if o16.is_empty() {
            record
        } else {
            RecordColumns::Half
        };
        let values_fold = if powers_in_scales {
            k.ld_param("v_scale")?
        } else {
            fold.folds[1]
        };
        emit_record_fold(&mut k, folded, (&o, &o16), values_fold);
    }
    // half accumulators stored in `f32` columns are widened here; half columns keep them as they stand
    if record == RecordColumns::F32 {
        for (c, h) in o.iter().zip(&o16) {
            if half_output_saturates(d, windowed) {
                emit_half_to_f32(&mut k, *h, *c);
            } else {
                emit_half_widen(&mut k, *h, *c);
            }
        }
    }
    // the record of (row, head, split): [m, l, -, -, o ...]; the quad's first lane stores m and l, each lane its columns
    // (heads of 512: the even warp of a pair alone stores m and l, each warp its half of the columns)
    let column = record.bytes();
    {
        let (a0, a1, o0, o1) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
        let first_lane = p(&mut k);
        k.line(format!("setp.eq.u32 {first_lane}, {t}, 0;"));
        if let Some(h) = half_of {
            k.line(format!(
                "setp.eq.and.u32 {first_lane}, {h}, 0, {first_lane};"
            ));
        }
        // under a window a (row, head) holds the records of the splits `records_from..splits` alone: `splits -
        // records_from` of them, split `z` in slot `z - records_from`
        let (held, slot) = if windowed {
            let (held, slot, records_from) = (r(&mut k), r(&mut k), k.ld_param("records_from")?);
            k.line(format!("sub.u32 {held}, {splits}, {records_from};"));
            k.line(format!("sub.u32 {slot}, {z}, {records_from};"));
            (held, slot)
        } else {
            (splits, z)
        };
        // (the codes widened in registers: a lane's 16 columns of a group from `16 t`)
        k.line(format!(
            "mad.lo.u32 {tmp2}, {t}, {}, 16;",
            (if in_registers { 16 } else { 2 }) * column
        ));
        for (gr, a, oa, head) in [(gr0, a0, o0, head), (gr1, a1, o1, head1)] {
            k.line(format!("add.u32 {tmp}, {gr}, {row_base};"));
            k.line(format!("mad.lo.u32 {tmp}, {tmp}, {heads}, {head};"));
            k.line(format!("sub.u32 {tmp}, {tmp}, {head_first};"));
            k.line(format!("mad.lo.u32 {tmp}, {tmp}, {held}, {slot};"));
            k.line(format!(
                "mul.lo.u32 {tmp}, {tmp}, {};",
                record_floats(d, record)
            ));
            k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {partial};"));
            k.line(format!("mad.wide.u32 {oa}, {tmp2}, 1, {a};"));
            if let Some(h) = half_of {
                k.line(format!(
                    "mad.wide.u32 {oa}, {h}, {}, {oa};",
                    columns * column
                ));
            }
        }
        let both = p(&mut k);
        for (ok, a, m, l) in [(ok0, a0, m0, l0), (ok1, a1, m1, l1)] {
            k.line(format!("and.pred {both}, {ok}, {first_lane};"));
            k.line(format!("@{both} st.global.v2.f32 [{a}], {{{m},{l}}};"));
        }
        if in_registers {
            emit_record_columns_grouped(&mut k, record, (&o, &o16), [(ok0, o0), (ok1, o1)]);
        } else {
            emit_record_columns(&mut k, record, (&o, &o16), [(ok0, o0), (ok1, o1)]);
        }
    }
    if let Some((walk, walkers)) = walk {
        // the walk's next split, while the block has one and it starts before the longest row's length: its first tile
        // is the one the last tile ended at (a split is a whole number of key tiles, `paged_flash_split_walk`), its keys
        // already on their way. The walk's end is formed again here from `%ctaid.z` and the launch's words rather than
        // kept in a register of its own; `walk`, `walkers`, `first_split` and `splits` are parameter registers loaded at
        // the start and live across the tiles. The end is `splits`, not the span's: the launch walks one over a span short
        // of it.
        k.line(format!("add.u32 {z}, {z}, 1;"));
        k.line(format!("mov.u32 {tmp}, %ctaid.z;"));
        k.line(format!("setp.lt.u32 {more}, {tmp}, {walkers};"));
        k.line(format!("min.u32 {tmp2}, {tmp}, {walkers};"));
        k.line(format!("sub.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("mad.lo.u32 {tmp2}, {tmp2}, {walk}, {first_split};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("selp.b32 {tmp2}, {walk}, 1, {more};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("min.u32 {tmp}, {tmp}, {splits};"));
        k.line(format!("setp.lt.u32 {more}, {z}, {tmp};"));
        k.line(format!("mul.lo.u32 {tmp}, {z}, {split};"));
        k.line(format!("setp.lt.and.u32 {more}, {tmp}, {kmax}, {more};"));
        k.line(format!("@{more} bra SPLIT;"));
        // the copy of the keys past the last tile, never read
        k.line("cp.async.wait_all;");
    }
    k.line("ret;");
    k.finish()
}

/// **The values' fold** of a scaled pool ([`super::paged_flash::ScaleFold`]): a lane's output columns times the values'
/// `s / 2^e` before they are stored, each product in `f32` rounded once (half columns widened, multiplied and rounded
/// back to half), the same in every reader of the pool.
pub(super) fn emit_record_fold(
    k: &mut KernelBuilder,
    record: RecordColumns,
    (o, o16): (&[[Reg; 4]], &[[Reg; 2]]),
    fold: Reg,
) {
    match record {
        RecordColumns::F32 => {
            for reg in o.iter().flatten() {
                k.line(format!("mul.rn.f32 {reg}, {reg}, {fold};"));
            }
        }
        RecordColumns::Half => {
            let (lo16, hi16, lo, hi) = (
                k.reg(RegClass::B16),
                k.reg(RegClass::B16),
                k.reg(RegClass::F32),
                k.reg(RegClass::F32),
            );
            for reg in o16.iter().flatten() {
                k.line(format!("mov.b32 {{{lo16}, {hi16}}}, {reg};"));
                k.line(format!("cvt.f32.f16 {lo}, {lo16};"));
                k.line(format!("cvt.f32.f16 {hi}, {hi16};"));
                k.line(format!("mul.rn.f32 {lo}, {lo}, {fold};"));
                k.line(format!("mul.rn.f32 {hi}, {hi}, {fold};"));
                k.line(format!("cvt.rn.f16x2.f32 {reg}, {hi}, {lo};"));
            }
        }
    }
}

/// Stores a lane's output columns of its two rows into their records (`o0`, `o1`, under `ok0`, `ok1`): an 8-column
/// tile's two columns a row, `f32` from `o` or, for [`RecordColumns::Half`], the half accumulators `o16` as they stand
/// (the lower column at the lower address, as `f32` columns stand).
pub(super) fn emit_record_columns(
    k: &mut KernelBuilder,
    record: RecordColumns,
    (o, o16): (&[[Reg; 4]], &[[Reg; 2]]),
    [(ok0, o0), (ok1, o1)]: [(Reg, Reg); 2],
) {
    match record {
        RecordColumns::F32 => {
            for (nd, c) in o.iter().enumerate() {
                let off = nd * 32;
                k.line(format!(
                    "@{ok0} st.global.v2.f32 [{o0}+{off}], {{{},{}}};",
                    c[0], c[1]
                ));
                k.line(format!(
                    "@{ok1} st.global.v2.f32 [{o1}+{off}], {{{},{}}};",
                    c[2], c[3]
                ));
            }
        }
        RecordColumns::Half => {
            for (nd, h) in o16.iter().enumerate() {
                let off = nd * 16;
                k.line(format!("@{ok0} st.global.b32 [{o0}+{off}], {};", h[0]));
                k.line(format!("@{ok1} st.global.b32 [{o1}+{off}], {};", h[1]));
            }
        }
    }
}

/// **The registers of the scaled pool's codes widened in registers** ([`paged_flash_prompt_split_e4m3`] at heads whose
/// rows are whole 64 columns): the stage read and the one filled (shared addresses), a lane's place in a stage's keys and
/// values, the block lookup's tile, the tile's key and value places, a fragment group's value words, the placed pairs,
/// the codes of a pair, the portable placement's scratch and the planes' powers.
#[derive(Clone, Copy)]
struct RegisterCodes {
    read: Reg,
    fill: Reg,
    key_lane: Reg,
    value_lane: Reg,
    /// the first key step a thread copies, past a stage's start (where the threads are a whole number of a row's steps)
    step_lane: Reg,
    ahead: Reg,
    keys_at: Reg,
    values_at: Reg,
    words: [Reg; 8],
    pairs: [Reg; 2],
    codes: [Reg; 2],
    magnitude: Reg,
    powers: [Reg; 2],
    portable: bool,
}

/// [`emit_record_columns`] for the accumulators of the codes widened in registers ([`RegisterCodes`]): the eight-column
/// tile `8 g + i` holds at its column `n` the head's column `64 g + 8 n + i`, so a lane's columns `2 t` and `2 t + 1` of
/// the eight tiles of group `g` are the head's 16 consecutive columns `64 g + 16 t ..` (`o0` and `o1` placed at the
/// lane's first, `16 t`). Each column lands where [`emit_record_columns`] stores it, in stores of the same widths.
fn emit_record_columns_grouped(
    k: &mut KernelBuilder,
    record: RecordColumns,
    (o, o16): (&[[Reg; 4]], &[[Reg; 2]]),
    [(ok0, o0), (ok1, o1)]: [(Reg, Reg); 2],
) {
    match record {
        RecordColumns::F32 => {
            for (group, tiles) in o.chunks(8).enumerate() {
                for (row, ok, oa) in [(0usize, ok0, o0), (1, ok1, o1)] {
                    for column in 0..2usize {
                        for pair in 0..4usize {
                            let off = group * 256 + (column * 8 + pair * 2) * 4;
                            k.line(format!(
                                "@{ok} st.global.v2.f32 [{oa}+{off}], {{{},{}}};",
                                tiles[2 * pair][2 * row + column],
                                tiles[2 * pair + 1][2 * row + column]
                            ));
                        }
                    }
                }
            }
        }
        RecordColumns::Half => {
            let word = k.reg(RegClass::B32);
            for (group, tiles) in o16.chunks(8).enumerate() {
                for (row, ok, oa) in [(0usize, ok0, o0), (1, ok1, o1)] {
                    // the lower halves (column `2 t`), then the upper ones (`2 t + 1`), of two tiles a word
                    for (column, selector) in [(0usize, "0x5410"), (1, "0x7632")] {
                        for pair in 0..4usize {
                            let off = group * 128 + (column * 8 + pair * 2) * 2;
                            k.line(format!(
                                "prmt.b32 {word}, {}, {}, {selector};",
                                tiles[2 * pair][row],
                                tiles[2 * pair + 1][row]
                            ));
                            k.line(format!("@{ok} st.global.b32 [{oa}+{off}], {word};"));
                        }
                    }
                }
            }
        }
    }
}

/// Builds `paged_flash_combine_f32_d{head_dim}`: the records of `paged_flash_split_f16` folded in ascending split order
/// into the pass's output (`f32`, `[row][q_heads * head_dim]`). Parameters `partial`, `lens`, `out`, `q_heads`, `splits`,
/// `split`, `row_base`; launch [`paged_flash_combine_launch_config`]. It reads the records of split kernels built for
/// `accumulate` ([`RecordColumns::of`]): half columns are widened as the split kernel of the same head width would have
/// widened them ([`super::paged_flash::half_output_saturates`]), so a row's bits are those of `f32` columns.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width [`paged_flash_split_supports`] refuses, or a builder error.
pub fn paged_flash_combine_f32(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    combine_kernel(
        target,
        head_dim,
        CombineOutput::Plain,
        false,
        RecordColumns::of(accumulate),
    )
}

/// Builds `paged_flash_combine_f32_d{head_dim}_win`: [`paged_flash_combine_f32`] of the records a windowed split kernel
/// writes ([`paged_flash_prompt_split_windowed_f16`],
/// [`super::paged_flash_decode::paged_flash_decode_split_windowed_f16`]). Its parameters are that kernel's, then
/// `window` and `first_split` (`u32`): a (row, head) holds the records of the splits `first_split..splits`, split `z`
/// in slot `z - first_split` (the prompt tiles' records from their run's first split, the one-row kernel's from split
/// 0), and a row folds them from the split holding its first visible position (`max(0, len - window)`, 0 at `window`
/// 0), never below `first_split`, in ascending order.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width the flash attention does not serve, or a builder error.
pub fn paged_flash_combine_windowed_f32(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    combine_kernel(
        target,
        head_dim,
        CombineOutput::Plain,
        true,
        RecordColumns::of(accumulate),
    )
}

/// Builds `paged_flash_combine_quantize_f32_d{head_dim}`: [`paged_flash_combine_f32`] whose output row is not stored but
/// quantised for the K-quant products as `kquant_quantize_f32` quantises it (the combined values are exactly the `f32`s the
/// plain kernel stores), so the chain combine -> quantise is one launch with the same bytes in `xq`, `xd` and `xa`.
/// Parameters `partial`, `lens`, `xq`, `xd`, `xa`, `q_heads`, `splits`, `split`, `row_base`; launch
/// [`paged_flash_combine_launch_config`]; the products' `K` is `q_heads * head_dim` and a token of the launch is its
/// block row `row` (the arrays are offset by the caller for a launch over later rows).
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width the flash attention does not serve or one that is not a multiple of 32 (a
/// quantiser block lies in one head), or a builder error.
pub fn paged_flash_combine_quantize_f32(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    combine_kernel(
        target,
        head_dim,
        CombineOutput::Quantised,
        false,
        RecordColumns::of(accumulate),
    )
}

/// Builds `paged_flash_combine_{q8,mx,out,bf16}_f32_d{head_dim}_win`: [`paged_flash_combine_windowed_f32`] whose output
/// row is written in `blocks`' form for the output product, by the row kernels' own instructions
/// ([`super::gemma4_kernels::emit_activation`]): a warp of the combine holds one 32-value block of a head, and the
/// combined values are exactly the `f32`s the plain kernel stores, so the chain combine -> quantise is one launch with
/// the same bytes. Parameters `partial`, `lens`, `x_codes`, `x_blocks`, then the windowed combine's; the arrays are
/// offset by the caller to the launch's first row, a row `q_heads * head_dim` values ([`ActivationBlocks::row_bytes`]).
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width the windowed combine does not serve or one that is not a multiple of 32,
/// or a builder error.
pub fn paged_flash_combine_blocks_windowed_f32(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
    blocks: ActivationBlocks,
) -> Result<PtxKernel, EmitError> {
    combine_kernel(
        target,
        head_dim,
        CombineOutput::Blocks(blocks),
        true,
        RecordColumns::of(accumulate),
    )
}

/// Builds `paged_flash_combine_gated_f32_d{head_dim}`: [`paged_flash_combine_f32`] followed by `sigmoid_mul_f32` of its
/// output with the attention gate, the combined row never stored. Parameters `partial`, `lens`, `out` (the gated row),
/// `gate`, `q_heads`, `splits`, `split`, `row_base`; the gate is `[row][q_heads * head_dim]` as the output.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width other than 64, 128 or 256, or a builder error.
pub fn paged_flash_combine_gated_f32(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    combine_kernel(
        target,
        head_dim,
        CombineOutput::Gated,
        false,
        RecordColumns::of(accumulate),
    )
}

/// What a combine kernel does with the row it combined.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CombineOutput {
    Plain,
    /// A slice's record of every head, the card's own heads to `out` and the others to `peer`
    /// ([`paged_flash_combine_records_f32`]).
    Records,
    Gated,
    Quantised,
    Blocks(ActivationBlocks),
}

/// The combine of records of `record` columns (the builders pass the accumulation's own, [`RecordColumns::of`]).
fn combine_kernel(
    target: Target,
    head_dim: u32,
    output: CombineOutput,
    windowed: bool,
    record: RecordColumns,
) -> Result<PtxKernel, EmitError> {
    let gated = output == CombineOutput::Gated;
    let quantised = output == CombineOutput::Quantised;
    let blocks = match output {
        CombineOutput::Blocks(blocks) => Some(blocks),
        _ => None,
    };
    if (quantised || blocks.is_some()) && !head_dim.is_multiple_of(32) {
        return Err(EmitError::BadOperand(
            "a quantised combine needs a head width that is a multiple of 32 (a quantiser block lies in one head)",
        ));
    }
    // heads of 512 take the plain combine, with a window or without
    let wide_plain = head_dim == PAGED_FLASH_WIDE_HEAD
        && matches!(
            output,
            CombineOutput::Plain | CombineOutput::Blocks(_) | CombineOutput::Records
        );
    if !paged_flash_supports(head_dim) && !wide_plain {
        return Err(EmitError::BadOperand(
            "head_dim must be a multiple of 16 from 64 to 256, a multiple of 32 past 144, or 512 for the plain combine",
        ));
    }
    let d = head_dim;
    let rec = record.suffix();
    let records_out = output == CombineOutput::Records;
    if records_out && !windowed {
        return Err(EmitError::BadOperand(
            "a slice's records are combined by the windowed build",
        ));
    }
    let name = match output {
        CombineOutput::Records => format!("paged_flash_combine_records_f32_d{d}{rec}_win_slc"),
        CombineOutput::Gated => format!("paged_flash_combine_gated_f32_d{d}{rec}"),
        CombineOutput::Quantised => format!("paged_flash_combine_quantize_f32_d{d}{rec}"),
        CombineOutput::Blocks(blocks) => format!(
            "paged_flash_combine_{}_f32_d{d}{rec}{}",
            blocks.mark(),
            if windowed { "_win" } else { "" }
        ),
        CombineOutput::Plain => format!(
            "paged_flash_combine_f32_d{d}{rec}{}",
            if windowed { "_win" } else { "" }
        ),
    };
    // a record's words, and the column load of half columns: widened as the split kernel of this width would have
    let words = record_floats(d, record);
    let saturates = half_output_saturates(d, windowed);
    let mut k = KernelBuilder::new(target, &name)?;
    k.exact_block([d, 1, 1])?;
    if quantised {
        k.shared(d * 4, 0);
    }
    let pointers: &[&str] = if quantised {
        &["partial", "lens", "xq", "xd", "xa"]
    } else if blocks.is_some() {
        &["partial", "lens", "x_codes", "x_blocks"]
    } else if records_out {
        &["partial", "lens", "out", "peer"]
    } else {
        &["partial", "lens", "out"]
    };
    for name in pointers {
        k.param(name, ArgKind::Ptr)?;
    }
    if gated {
        k.param("gate", ArgKind::Ptr)?;
    }
    for name in [
        "q_heads",
        "splits",
        "split",
        "row_base",
        "head_first",
        "heads",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    if windowed {
        k.param("window", ArgKind::U32)?;
        k.param("first_split", ArgKind::U32)?;
    }
    if records_out {
        k.param("own_first", ArgKind::U32)?;
        k.param("own_heads", ArgKind::U32)?;
        slice_params(&mut k)?;
    }
    let (partial, lens) = (k.ld_param("partial")?, k.ld_param("lens")?);
    let out = if quantised || blocks.is_some() {
        None
    } else {
        Some(k.ld_param("out")?)
    };
    let block_out = match blocks {
        Some(blocks) => Some((blocks, k.ld_param("x_codes")?, k.ld_param("x_blocks")?)),
        None => None,
    };
    let quant_out = if quantised {
        Some([k.ld_param("xq")?, k.ld_param("xd")?, k.ld_param("xa")?])
    } else {
        None
    };
    let gate = if gated {
        Some(k.ld_param("gate")?)
    } else {
        None
    };
    let (q_heads, splits, split, row_base, head_first, heads) = (
        k.ld_param("q_heads")?,
        k.ld_param("splits")?,
        k.ld_param("split")?,
        k.ld_param("row_base")?,
        k.ld_param("head_first")?,
        k.ld_param("heads")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (j, head, row, len, n, z, base, tmp) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (a, rec) = (rd(&mut k), rd(&mut k));
    let done = p(&mut k);
    let (mz, lz, oz, big, w, den, num, inv) = (
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
    );
    // this thread's column `j` of the record at `rec` into `value`: an `f32` column, or a half column widened (and
    // saturated where the split kernel saturates) as the split kernel would have stored it in `f32`
    let column_half = k.reg(RegClass::B16);
    let load_column = |k: &mut KernelBuilder, value: Reg, rec: Reg| match record {
        RecordColumns::F32 => {
            k.line(format!("mad.wide.u32 {a}, {j}, 4, {rec};"));
            k.line(format!("ld.global.f32 {value}, [{a}+16];"));
        }
        RecordColumns::Half => {
            k.line(format!("mad.wide.u32 {a}, {j}, 2, {rec};"));
            k.line(format!("ld.global.b16 {column_half}, [{a}+16];"));
            k.line(format!("cvt.f32.f16 {value}, {column_half};"));
            if saturates {
                emit_half_saturate(k, value);
            }
        }
    };
    k.line(format!("mov.u32 {j}, %tid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {lens};"));
    k.line(format!("ld.global.u32 {len}, [{a}];"));
    // a slice's records: the row's true length kept for its window, its length counted in the card's rows
    let slice = if records_out {
        Some(slice_count(&mut k)?)
    } else {
        None
    };
    let window_len = match slice {
        Some(slice) => {
            let true_len = r(&mut k);
            k.line(format!("mov.u32 {true_len}, {len};"));
            emit_slice_positions(&mut k, len, slice);
            true_len
        }
        None => len,
    };
    let split = emit_effective_split(&mut k, len, split, splits, "EFFECTIVE")?;
    k.line(format!("add.u32 {n}, {len}, {split};"));
    k.line(format!("sub.u32 {n}, {n}, 1;"));
    k.line(format!("div.u32 {n}, {n}, {split};"));
    k.line(format!("min.u32 {n}, {n}, {splits};"));
    // under a window, the split holding the row's first visible position (the splits below it wrote no record), never
    // below the first split the records hold (`first_split`): a (row, head) holds `splits - first_split` records
    let (first, held_from) = if windowed {
        let (window, first, short) = (k.ld_param("window")?, r(&mut k), p(&mut k));
        let held_from = k.ld_param("first_split")?;
        k.line(format!("setp.ne.u32 {short}, {window}, 0;"));
        k.line(format!(
            "setp.gt.and.u32 {short}, {window_len}, {window}, {short};"
        ));
        k.line(format!("sub.u32 {first}, {window_len}, {window};"));
        k.line(format!("selp.b32 {first}, {first}, 0, {short};"));
        if let Some(slice) = slice {
            emit_slice_positions(&mut k, first, slice);
        }
        k.line(format!("div.u32 {first}, {first}, {split};"));
        // (at most `n`: a row whose records all lie below `first_split` folds none)
        k.line(format!("max.u32 {first}, {first}, {held_from};"));
        k.line(format!("min.u32 {first}, {first}, {n};"));
        (Some(first), Some(held_from))
    } else {
        (None, None)
    };
    // the first split folded and the end of its whole groups of four
    let start_of = |k: &mut KernelBuilder, z: Reg, whole: Reg| match first {
        Some(first) => {
            k.line(format!("mov.u32 {z}, {first};"));
            k.line(format!("sub.u32 {whole}, {n}, {first};"));
            k.line(format!("and.b32 {whole}, {whole}, 0xFFFFFFFC;"));
            k.line(format!("add.u32 {whole}, {whole}, {first};"));
        }
        None => {
            k.line(format!("mov.u32 {z}, 0;"));
            k.line(format!("and.b32 {whole}, {n}, 0xFFFFFFFC;"));
        }
    };
    k.line(format!("add.u32 {base}, {row}, {row_base};"));
    k.line(format!("mad.lo.u32 {base}, {base}, {heads}, {head};"));
    match held_from {
        // the record of split `z` is `base + z` with the base taken back by `first_split` (wrapping: `z` is never
        // below it)
        Some(held_from) => {
            k.line(format!("sub.u32 {tmp}, {splits}, {held_from};"));
            k.line(format!("mul.lo.u32 {base}, {base}, {tmp};"));
            k.line(format!("sub.u32 {base}, {base}, {held_from};"));
        }
        None => {
            k.line(format!("mul.lo.u32 {base}, {base}, {splits};"));
        }
    }
    k.line(format!("add.u32 {head}, {head}, {head_first};"));
    // the largest maximum
    k.line(format!("mov.b32 {big}, 0fFF800000;"));
    // the maximum is exact in any order: four splits' loads at a time, then the rest one by one
    let (mq, nq) = ((0..4).map(|_| fr(&mut k)).collect::<Vec<_>>(), r(&mut k));
    start_of(&mut k, z, nq);
    k.label("MAXIMUM4")?;
    k.line(format!("setp.ge.u32 {done}, {z}, {nq};"));
    k.line(format!("@{done} bra MAXIMUM;"));
    for (i, m4) in mq.iter().enumerate() {
        k.line(format!("add.u32 {tmp}, {base}, {z};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {i};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {words};"));
        k.line(format!("mad.wide.u32 {rec}, {tmp}, 4, {partial};"));
        k.line(format!("ld.global.f32 {m4}, [{rec}];"));
    }
    for m4 in &mq {
        k.line(format!("max.f32 {big}, {big}, {m4};"));
    }
    k.line(format!("add.u32 {z}, {z}, 4;"));
    k.line("bra MAXIMUM4;");
    k.label("MAXIMUM")?;
    k.line(format!("setp.ge.u32 {done}, {z}, {n};"));
    k.line(format!("@{done} bra WEIGHTS;"));
    k.line(format!("add.u32 {tmp}, {base}, {z};"));
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, {words};"));
    k.line(format!("mad.wide.u32 {rec}, {tmp}, 4, {partial};"));
    k.line(format!("ld.global.f32 {mz}, [{rec}];"));
    k.line(format!("max.f32 {big}, {big}, {mz};"));
    k.line(format!("add.u32 {z}, {z}, 1;"));
    k.line("bra MAXIMUM;");
    // the weighted sums, in split order
    k.label("WEIGHTS")?;
    k.line(format!("mov.b32 {den}, 0f80000000;"));
    k.line(format!("mov.b32 {num}, 0f80000000;"));
    // four splits at a time: their loads are issued together, their updates keep the split order
    let quad: Vec<(Reg, Reg, Reg)> = (0..4)
        .map(|_| (fr(&mut k), fr(&mut k), fr(&mut k)))
        .collect();
    let (n4, recs) = (r(&mut k), (0..4).map(|_| rd(&mut k)).collect::<Vec<_>>());
    start_of(&mut k, z, n4);
    k.label("SUM4")?;
    k.line(format!("setp.ge.u32 {done}, {z}, {n4};"));
    k.line(format!("@{done} bra SUM;"));
    for (i, ((m4, l4, o4), rc)) in quad.iter().zip(&recs).enumerate() {
        k.line(format!("add.u32 {tmp}, {base}, {z};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {i};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {words};"));
        k.line(format!("mad.wide.u32 {rc}, {tmp}, 4, {partial};"));
        k.line(format!("ld.global.v2.f32 {{{m4},{l4}}}, [{rc}];"));
        load_column(&mut k, *o4, *rc);
    }
    for (m4, l4, o4) in &quad {
        k.line(format!("sub.rn.f32 {w}, {m4}, {big};"));
        k.line(format!("ex2.approx.ftz.f32 {w}, {w};"));
        k.line(format!("mul.rn.f32 {l4}, {l4}, {w};"));
        k.line(format!("add.rn.f32 {den}, {den}, {l4};"));
        k.line(format!("mul.rn.f32 {o4}, {o4}, {w};"));
        k.line(format!("add.rn.f32 {num}, {num}, {o4};"));
    }
    k.line(format!("add.u32 {z}, {z}, 4;"));
    k.line("bra SUM4;");
    k.label("SUM")?;
    k.line(format!("setp.ge.u32 {done}, {z}, {n};"));
    k.line(format!("@{done} bra STORE;"));
    k.line(format!("add.u32 {tmp}, {base}, {z};"));
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, {words};"));
    k.line(format!("mad.wide.u32 {rec}, {tmp}, 4, {partial};"));
    k.line(format!("ld.global.v2.f32 {{{mz},{lz}}}, [{rec}];"));
    load_column(&mut k, oz, rec);
    k.line(format!("sub.rn.f32 {w}, {mz}, {big};"));
    k.line(format!("ex2.approx.ftz.f32 {w}, {w};"));
    k.line(format!("mul.rn.f32 {lz}, {lz}, {w};"));
    k.line(format!("add.rn.f32 {den}, {den}, {lz};"));
    k.line(format!("mul.rn.f32 {oz}, {oz}, {w};"));
    k.line(format!("add.rn.f32 {num}, {num}, {oz};"));
    k.line(format!("add.u32 {z}, {z}, 1;"));
    k.line("bra SUM;");
    k.label("STORE")?;
    if records_out {
        // the record of (row, head): the card's own heads' to `out`, every other head's to `peer`, each array's heads in
        // order; the maximum, the total and two zero words by the first thread, an output a thread
        let (peer, own_first, own_heads) = (
            k.ld_param("peer")?,
            k.ld_param("own_first")?,
            k.ld_param("own_heads")?,
        );
        let out = out.ok_or(EmitError::BadOperand("a slice's records have no array"))?;
        let (own, first_thread) = (p(&mut k), p(&mut k));
        let (slot, count, at) = (r(&mut k), r(&mut k), rd(&mut k));
        let (base_out, zero) = (rd(&mut k), fr(&mut k));
        k.line(format!("sub.u32 {slot}, {head}, {own_first};"));
        k.line(format!("setp.ge.u32 {own}, {head}, {own_first};"));
        k.line(format!(
            "setp.lt.and.u32 {own}, {slot}, {own_heads}, {own};"
        ));
        // another head's slot among the others: below the card's heads its own index, past them less the card's heads
        k.line(format!("setp.lt.u32 {first_thread}, {head}, {own_first};"));
        k.line(format!("sub.u32 {tmp}, {head}, {own_heads};"));
        k.line(format!("selp.b32 {tmp}, {head}, {tmp}, {first_thread};"));
        k.line(format!("selp.b32 {slot}, {slot}, {tmp}, {own};"));
        k.line(format!("sub.u32 {count}, {q_heads}, {own_heads};"));
        k.line(format!("selp.b32 {count}, {own_heads}, {count}, {own};"));
        k.line(format!("selp.b64 {base_out}, {out}, {peer}, {own};"));
        k.line(format!("mad.lo.u32 {slot}, {row}, {count}, {slot};"));
        k.line(format!(
            "mul.lo.u32 {slot}, {slot}, {};",
            record_floats(d, RecordColumns::F32)
        ));
        k.line(format!("mad.wide.u32 {at}, {slot}, 4, {base_out};"));
        k.line(format!("mad.wide.u32 {a}, {j}, 4, {at};"));
        k.line(format!("st.global.f32 [{a}+16], {num};"));
        k.line(format!("setp.eq.u32 {first_thread}, {j}, 0;"));
        k.line(format!("mov.b32 {zero}, 0f00000000;"));
        k.line(format!(
            "@{first_thread} st.global.v4.f32 [{at}], {{{big}, {den}, {zero}, {zero}}};"
        ));
        k.line("ret;");
        return k.finish();
    }
    k.line(format!("rcp.rn.f32 {inv}, {den};"));
    k.line(format!("mul.rn.f32 {num}, {num}, {inv};"));
    k.line(format!("mad.lo.u32 {tmp}, {row}, {q_heads}, {head};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {d}, {j};"));
    if let Some(gate) = gate {
        let g = fr(&mut k);
        k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {gate};"));
        k.line(format!("ld.global.f32 {g}, [{a}];"));
        k.line(format!("neg.f32 {g}, {g};"));
        let e = super::elementwise::emit_exp(&mut k, g);
        k.line(format!("add.rn.f32 {e}, {e}, 0f3F800000;"));
        k.line(format!("div.rn.f32 {e}, 0f3F800000, {e};"));
        k.line(format!("mul.rn.f32 {num}, {num}, {e};"));
    }
    if let Some(quant_out) = quant_out {
        super::kquant_gemm::emit_quantize_attention_row(
            &mut k,
            num,
            [head, row, q_heads],
            d,
            quant_out,
        );
    } else if let Some((blocks, codes, records)) = block_out {
        // a warp is one block: 32 columns of one head (the width a multiple of 32); the row kernels' row is a head
        // here, `head_dim` values
        let (lane, unit, width) = (r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("and.b32 {lane}, {j}, 31;"));
        k.line(format!("mad.lo.u32 {unit}, {row}, {q_heads}, {head};"));
        k.line(format!("mov.u32 {width}, {d};"));
        super::gemma4_kernels::emit_activation(
            &mut k,
            blocks,
            num,
            lane,
            [codes, records],
            [unit, width, j],
        )?;
    } else if let Some(out) = out {
        k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {out};"));
        k.line(format!("st.global.f32 [{a}], {num};"));
    }
    k.line("ret;");
    k.finish()
}

/// **A slice form's two words** (ADR-0049 amendment of 2026-12-12, a layer cut in sequence slices): `slice_first`,
/// sixteen times the card's slice, and `slice_shift`, `log2(16 · slices)`, the last parameters of a slice form.
#[derive(Clone, Copy)]
pub(super) struct SliceCount {
    first: Reg,
    shift: Reg,
}

/// Declares a slice form's two parameters ([`SliceCount`]), after every other parameter of the kernel.
pub(super) fn slice_params(k: &mut KernelBuilder) -> Result<(), EmitError> {
    k.param("slice_first", ArgKind::U32)?;
    k.param("slice_shift", ArgKind::U32)?;
    Ok(())
}

/// Loads a slice form's two words ([`slice_params`]).
pub(super) fn slice_count(k: &mut KernelBuilder) -> Result<SliceCount, EmitError> {
    Ok(SliceCount {
        first: k.ld_param("slice_first")?,
        shift: k.ld_param("slice_shift")?,
    })
}

/// **Emits `x` replaced by the positions below it that the card's slice holds** (`partition::slice_positions`): the
/// slice's sixteen rows of every whole table block of `16 · slices` positions below `x`, and of the block `x` stands in
/// the rows of the slice's own sixteen below it. A slice's rows are a prefix of its compact pool in position order, so a
/// row that sees the positions below `x` sees exactly the card's compact rows below the answer: a slice form counts
/// every length, window start and split in them.
pub(super) fn emit_slice_positions(k: &mut KernelBuilder, x: Reg, slice: SliceCount) {
    let (hi, lo) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    k.line(format!("shr.u32 {hi}, {x}, {};", slice.shift));
    k.line(format!("shl.b32 {lo}, {hi}, {};", slice.shift));
    k.line(format!("sub.u32 {lo}, {x}, {lo};"));
    k.line(format!("sub.s32 {lo}, {lo}, {};", slice.first));
    k.line(format!("max.s32 {lo}, {lo}, 0;"));
    k.line(format!("min.s32 {lo}, {lo}, 16;"));
    k.line(format!("shl.b32 {hi}, {hi}, 4;"));
    k.line(format!("add.u32 {x}, {hi}, {lo};"));
}

/// **A slice form's two words for card `slice` of `slices`** ([`SliceCount`]): `16 · slice` and `log2(16 · slices)`;
/// `None` unless `slices` is a power of two past one and `slice` lies below it.
#[must_use]
pub const fn slice_words(slice: u32, slices: u32) -> Option<(u32, u32)> {
    if slices < 2 || !slices.is_power_of_two() || slice >= slices {
        None
    } else {
        Some((16 * slice, 4 + slices.trailing_zeros()))
    }
}

/// Builds `paged_flash_split_f16_d{head_dim}{_acc16}_win_slc`: [`paged_flash_prompt_split_windowed_f16`] on a card of a
/// layer cut in sequence slices (ADR-0049 amendment of 2026-12-12). Its parameters are that kernel's, then
/// `slice_first` and `slice_shift` ([`slice_words`]). The card's pool holds its slice's rows compactly (table entry `i`
/// its sixteen rows of table block `i`), so every row's length and first visible position is read as its true one and
/// counted in the card's rows ([`emit_slice_positions`]); the tiles, splits and records are the plain kernel's over those
/// counts, and a row whose slice holds no position it sees writes no record.
///
/// # Errors
/// As [`paged_flash_prompt_split_windowed_f16`].
pub fn paged_flash_prompt_split_windowed_sliced_f16(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    paged_flash_split_built(
        target,
        head_dim,
        (None, false),
        accumulate,
        (true, true),
        RecordColumns::of(accumulate),
        None,
    )
}

/// Builds `paged_flash_split_fp8_d{head_dim}{_acc16}{_hrec}_win_slc`: [`paged_flash_prompt_split_windowed_sliced_f16`] over
/// the plain E4M3 pool, as [`paged_flash_prompt_split_windowed_fp8`] reads it.
///
/// # Errors
/// As [`paged_flash_prompt_split_windowed_fp8`].
pub fn paged_flash_prompt_split_windowed_sliced_fp8(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    paged_flash_split_built(
        target,
        head_dim,
        (None, true),
        accumulate,
        (true, true),
        RecordColumns::of(accumulate),
        None,
    )
}

/// Builds `paged_flash_combine_records_f32_d{head_dim}{rec}_win_slc`: [`paged_flash_combine_windowed_f32`] on a card of a
/// layer cut in sequence slices, whose fold of a (row, head)'s splits is not normalized but left as one record of the
/// card's slice: the largest maximum `M`, the sum of the weighed totals and two zero words, then the `f32` sum of the
/// weighed outputs, [`split_record_floats`] of `f32` columns (the splits' order and instructions the plain combine's). A
/// head of the card's own (`own_first..own_first + own_heads`) is written to `out` (`[row][own_heads][record]`), any
/// other to `peer` (`[row][q_heads - own_heads][record]`, the heads in order). Its parameters are the windowed combine's
/// with `peer` after `out`, then `own_first`, `own_heads`, `slice_first` and `slice_shift`; the rows' lengths are read
/// as their true ones and counted in the card's rows. A row whose slice holds no position it sees leaves `M = -inf`, a
/// total and outputs of zero, a record that weighs nothing in [`paged_flash_fold_slices_f32`].
///
/// # Errors
/// As [`paged_flash_combine_windowed_f32`].
pub fn paged_flash_combine_records_f32(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    combine_kernel(
        target,
        head_dim,
        CombineOutput::Records,
        true,
        RecordColumns::of(accumulate),
    )
}

/// **The words of a slice record** ([`paged_flash_combine_records_f32`]): its maximum, total, two zero words and
/// `head_dim` `f32` outputs.
#[must_use]
pub const fn slice_record_floats(head_dim: u32) -> u32 {
    record_floats(head_dim, RecordColumns::F32)
}

/// Builds `paged_flash_fold_slices_f32_d{head_dim}`: the one combine of a (row, head)'s two slice records, slice 0's
/// then slice 1's (ADR-0049 amendment of 2026-12-12, `partition::combine_slice_records` with the factor one, the maxima
/// in the base-2 domain): the largest maximum `M`, clamped to the largest finite negative; then in slice order its weight
/// `w = 2^(m − M)`, `total = fma(w, t, total)` and each output `o = fma(w, o_s, o)`; one reciprocal of the total and a
/// multiply. A row's bits are a function of its two records alone. Parameters `first`, `second`, `out` (pointers),
/// `first_pitch` and `second_pitch` (the words of a row of each record array), `heads`; record `(row, head)` of an array
/// lies at word `row · pitch + head · words`; `out` is `f32` `[row][heads · head_dim]`. Launch
/// [`paged_flash_combine_launch_config`] over `heads`.
///
/// # Errors
/// A builder error.
pub fn paged_flash_fold_slices_f32(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    let d = head_dim;
    let words = slice_record_floats(d);
    let mut k = KernelBuilder::new(target, &format!("paged_flash_fold_slices_f32_d{d}"))?;
    k.exact_block([d, 1, 1])?;
    for name in ["first", "second", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["first_pitch", "second_pitch", "heads"] {
        k.param(name, ArgKind::U32)?;
    }
    let (first, second, out) = (
        k.ld_param("first")?,
        k.ld_param("second")?,
        k.ld_param("out")?,
    );
    let (first_pitch, second_pitch, heads) = (
        k.ld_param("first_pitch")?,
        k.ld_param("second_pitch")?,
        k.ld_param("heads")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (j, head, row, tmp) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let a = rd(&mut k);
    k.line(format!("mov.u32 {j}, %tid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    let mut loaded = Vec::new();
    for (base, pitch) in [(first, first_pitch), (second, second_pitch)] {
        let (m, t, o, at) = (fr(&mut k), fr(&mut k), fr(&mut k), rd(&mut k));
        k.line(format!("mul.lo.u32 {tmp}, {head}, {words};"));
        k.line(format!("mad.lo.u32 {tmp}, {row}, {pitch}, {tmp};"));
        k.line(format!("mad.wide.u32 {at}, {tmp}, 4, {base};"));
        k.line(format!("ld.global.v2.f32 {{{m},{t}}}, [{at}];"));
        k.line(format!("mad.wide.u32 {a}, {j}, 4, {at};"));
        k.line(format!("ld.global.f32 {o}, [{a}+16];"));
        loaded.push((m, t, o));
    }
    let (big, w, total, sum, inv) = (fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k));
    k.line(format!("max.f32 {big}, {}, {};", loaded[0].0, loaded[1].0));
    k.line(format!("max.f32 {big}, {big}, 0fFF7FFFFF;"));
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    k.line(format!("mov.b32 {sum}, 0f00000000;"));
    for (m, t, o) in &loaded {
        k.line(format!("sub.rn.f32 {w}, {m}, {big};"));
        k.line(format!("ex2.approx.ftz.f32 {w}, {w};"));
        k.line(format!("fma.rn.f32 {total}, {w}, {t}, {total};"));
        k.line(format!("fma.rn.f32 {sum}, {w}, {o}, {sum};"));
    }
    k.line(format!("rcp.rn.f32 {inv}, {total};"));
    k.line(format!("mul.rn.f32 {sum}, {inv}, {sum};"));
    k.line(format!("mad.lo.u32 {tmp}, {row}, {heads}, {head};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {d}, {j};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {out};"));
    k.line(format!("st.global.f32 [{a}], {sum};"));
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every slice form builds for Muse and Gemma 4 heads** (128, 256 and 512, both accumulations, on sm_86 and sm_121a): the sliced
    /// prompt and decode attention, the records combine and the fold. **Mutation.** Leave the records combine out of the
    /// wide plain combine's admission: the 512-wide build is refused.
    #[test]
    fn every_slice_form_builds_for_layered_heads() {
        for target in [Target::Sm86, Target::Sm121a] {
            for head in [128, 256, 512] {
                for accumulate in [AttentionAccumulate::F32, AttentionAccumulate::F16] {
                    paged_flash_prompt_split_windowed_sliced_f16(target, head, accumulate)
                        .expect("the sliced prompt form");
                    super::super::paged_flash_decode::paged_flash_decode_split_windowed_sliced_f16(
                        target, head, accumulate,
                    )
                    .expect("the sliced decode form");
                    paged_flash_combine_records_f32(target, head, accumulate)
                        .expect("the records combine");
                }
                paged_flash_fold_slices_f32(target, head).expect("the fold");
            }
        }
    }

    /// **The slice forms' arithmetic is the shared map** (ADR-0049 amendment of 2026-12-12): for each card of two and four
    /// slices, over every count of a few table blocks, the words of [`slice_words`] run through the instructions of
    /// [`emit_slice_positions`] (a length's count) and of the sliced head preparation (whether a position is the card's
    /// and its compact row) answer `partition::slice_positions`, `slice_owns` and `slice_compact_row`. **Mutation.** Clamp
    /// at 15 in the count: a length that ends a slice's block counts one row short.
    #[test]
    fn the_slice_words_count_the_shared_rows() {
        use tenta_tensor_parallel::partition::{slice_compact_row, slice_owns, slice_positions};
        assert_eq!(slice_words(0, 1), None);
        assert_eq!(slice_words(2, 2), None);
        assert_eq!(slice_words(0, 3), None);
        for slices in [2_u32, 4] {
            for slice in 0..slices {
                let (first, shift) = slice_words(slice, slices).expect("the words");
                for x in 0..16 * slices * 6 + 9 {
                    // emit_slice_positions
                    let hi = x >> shift;
                    let lo = (x - (hi << shift)) as i32 - first as i32;
                    let count = (hi << 4) + lo.clamp(0, 16) as u32;
                    let (at, c, s) = (x as usize, slice as usize, slices as usize);
                    assert_eq!(
                        count as usize,
                        slice_positions(at, c, s),
                        "{x} of {slice}/{slices}"
                    );
                    // the sliced head preparation
                    let low = (x & ((1 << shift) - 1)).wrapping_sub(first);
                    assert_eq!(low < 16, slice_owns(at, c, s), "{x} of {slice}/{slices}");
                    let row = ((x >> shift) << 4) | (x & 15);
                    assert_eq!(row as usize, slice_compact_row(at, s));
                }
            }
        }
    }

    /// **The fold of two slice records is the shared fold** (`partition::combine_slice_records` at the factor one): the
    /// fold kernel's instructions over records of a few shapes (a slice that saw nothing, equal maxima, one far below)
    /// answer the reference's bits, with `exp2` standing for `ex2.approx` on the host. **Mutation.** Fold slice 1 first:
    /// the sums' rounding differs.
    #[test]
    fn the_fold_is_the_shared_fold() {
        use tenta_tensor_parallel::partition::{SliceRecord, combine_slice_records};
        let records = [
            [
                (0.5_f32, 3.0_f32, [0.25_f32, -1.5]),
                (2.0, 1.5, [0.75, 0.125]),
            ],
            [
                (f32::NEG_INFINITY, 0.0, [0.0, 0.0]),
                (1.0, 2.0, [3.0, -4.0]),
            ],
            [(7.0, 1.0, [1.0, 1.0]), (7.0, 1.0, [1.0e-3, 2.0])],
            [(30.0, 4.0, [5.0, 6.0]), (-10.0, 9.0, [7.0, 8.0])],
        ];
        for pair in records {
            // the kernel: M the larger maximum clamped to the largest finite negative, then slice 0 and slice 1 with fma
            let big = pair[0].0.max(pair[1].0).max(-f32::MAX);
            let (mut total, mut sum) = (0.0_f32, [0.0_f32; 2]);
            for (m, t, o) in pair {
                let w = (m - big).exp2();
                total = w.mul_add(t, total);
                for (acc, value) in sum.iter_mut().zip(o) {
                    *acc = w.mul_add(value, *acc);
                }
            }
            let kernel = sum.map(|acc| (1.0 / total) * acc);
            let reference = combine_slice_records(
                &pair.map(|(m, t, o)| SliceRecord {
                    accumulator: o.to_vec(),
                    maximum: m,
                    total: t,
                }),
                1.0,
            )
            .expect("the reference fold");
            assert_eq!(
                kernel.map(f32::to_bits).to_vec(),
                reference
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "{pair:?}"
            );
        }
    }

    /// **A selecting pass runs the architecture's tile and cut**: the GB10 (and sm_89) runs 64-row tiles below
    /// [`SELECTED_ROWS_FROM`] and the rows past it row by row; sm_86 runs folded tiles of 8 rows at every length, a tile
    /// across a doubling of the split row by row as any tile's; a pass without a selection runs 64-row tiles everywhere.
    #[test]
    fn a_selecting_pass_runs_its_tiles_at_or_past_the_cut_row_by_row() {
        let head_dim = 256;
        let room = prompt_workspace_floats(head_dim, 2_048, AttentionAccumulate::F32);
        let runs = |target: Target, firsts: &[u32], selected: bool| {
            prompt_runs(
                target,
                128,
                firsts,
                2,
                (head_dim, AttentionAccumulate::F32),
                (
                    0,
                    selected.then(|| flash_split_rule(target).selected_prompt),
                    None,
                ),
                room,
            )
        };
        // (tile run, first tile, tiles, first row, rows)
        let kinds = |runs: &[PromptAttentionRun]| {
            runs.iter()
                .map(|run| match run {
                    PromptAttentionRun::Tiles {
                        first_tile,
                        tiles,
                        first_row,
                        rows,
                        ..
                    } => (true, *first_tile, *tiles, *first_row, *rows),
                    PromptAttentionRun::Rows { first_row, rows } => {
                        (false, 0, 0, *first_row, *rows)
                    }
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            flash_split_rule(Target::Sm121a).selected_prompt,
            SelectedPrompt {
                tile: PromptTile::Rows,
                rows_from: SELECTED_ROWS_FROM
            }
        );
        assert_eq!(
            flash_split_rule(Target::Sm86).selected_prompt,
            SelectedPrompt {
                tile: PromptTile::Folded,
                rows_from: u32::MAX
            }
        );
        // the GB10: the seat at 20,000 keeps the 64-row tile; the seat at 40,000 (past the cut, no doubling of its split
        // inside it) runs row by row
        assert_eq!(
            kinds(&runs(Target::Sm121a, &[20_000, 40_000], true)),
            vec![(true, 0, 2, 0, 128), (false, 0, 0, 128, 128)]
        );
        // sm_86: both seats in folded tiles of 8 rows, one run a split (512 positions below 32,768, 1,024 past it)
        assert_eq!(
            kinds(&runs(Target::Sm86, &[20_000, 40_000], true)),
            vec![(true, 0, 16, 0, 128), (true, 16, 16, 128, 128)]
        );
        // a seat across 32,768 on sm_86: the folded tile holding the doubling of the split (rows of 32,765 to 32,772
        // positions) runs row by row, the tiles on either side as tiles
        assert_eq!(
            kinds(&runs(Target::Sm86, &[32_700], true)),
            vec![
                (true, 0, 8, 0, 64),
                (false, 0, 0, 64, 8),
                (true, 9, 7, 72, 56)
            ]
        );
        // without a selection every architecture runs 64-row tiles at every length
        for target in [Target::Sm86, Target::Sm121a] {
            assert_eq!(
                kinds(&runs(target, &[20_000, 40_000], false)),
                vec![(true, 0, 2, 0, 128), (true, 2, 2, 128, 128)],
                "{target:?}"
            );
        }
        // a folded run's records are sized for one key head's eight heads: a launch's heads are whole key heads
        assert_eq!(PromptTile::Folded.head_group(3), 8);
        assert_eq!(PromptTile::Folded.head_group(16), 16);
        assert_eq!(PromptTile::Folded.head_group(13), 8);
        assert_eq!(PromptTile::Rows.head_group(3), 3);
    }

    #[test]
    fn a_prompt_pass_is_cut_into_tile_groups_and_decode_rows_by_the_decode_split() {
        let (_q_heads, head_dim) = (8, 128);
        let room = prompt_workspace_floats(head_dim, 512, AttentionAccumulate::F32);
        // one seat of 300 rows from position 0: five tiles in one group while their records fit
        assert_eq!(
            prompt_runs(
                Target::Sm86,
                300,
                &[0],
                8,
                (head_dim, AttentionAccumulate::F32),
                (0, None, None),
                room
            ),
            vec![PromptAttentionRun::Tiles {
                first_tile: 0,
                tiles: 5,
                first_row: 0,
                rows: 300,
                splits: 2,
                split: 256,
                first_split: 0
            }]
        );
        // two seats, the second far into the window: its tiles take the tile kernel at the split the 24-split cap of eight key
        // heads gives a row of 70,000 positions
        assert_eq!(
            prompt_runs(
                Target::Sm86,
                64,
                &[600, 70_000],
                8,
                (head_dim, AttentionAccumulate::F32),
                (0, None, None),
                room
            ),
            vec![
                PromptAttentionRun::Tiles {
                    first_tile: 0,
                    tiles: 1,
                    first_row: 0,
                    rows: 64,
                    splits: 3,
                    split: 256,
                    first_split: 0
                },
                PromptAttentionRun::Tiles {
                    first_tile: 1,
                    tiles: 1,
                    first_row: 64,
                    rows: 64,
                    splits: 18,
                    split: 4096,
                    first_split: 0
                },
            ]
        );
        // a tile across a doubling of the split (98,304 positions on eight key heads) runs the decode attention row by row
        assert_eq!(
            prompt_runs(
                Target::Sm86,
                64,
                &[98_290],
                8,
                (head_dim, AttentionAccumulate::F32),
                (0, None, None),
                room
            ),
            vec![PromptAttentionRun::Rows {
                first_row: 0,
                rows: 64
            }]
        );
        // two key heads: a row past 4,096 positions has a doubled split, a tile keeps it unless it crosses a doubling
        assert_eq!(
            prompt_runs(
                Target::Sm86,
                64,
                &[8_000],
                2,
                (head_dim, AttentionAccumulate::F32),
                (0, None, None),
                room
            ),
            vec![PromptAttentionRun::Tiles {
                first_tile: 0,
                tiles: 1,
                first_row: 0,
                rows: 64,
                splits: 63,
                split: 128,
                first_split: 0
            }]
        );
        assert_eq!(
            prompt_runs(
                Target::Sm86,
                64,
                &[8_170],
                2,
                (head_dim, AttentionAccumulate::F32),
                (0, None, None),
                room
            ),
            vec![PromptAttentionRun::Rows {
                first_row: 0,
                rows: 64
            }]
        );
        // one tile of one head at the most splits fits the workspace and is one launch of one head
        assert_eq!(
            prompt_head_group(
                Target::Sm86,
                64,
                512,
                32,
                head_dim,
                AttentionAccumulate::F32,
                room
            ),
            1
        );
        assert_eq!(
            prompt_head_group(
                Target::Sm86,
                64,
                4,
                32,
                head_dim,
                AttentionAccumulate::F32,
                room
            ),
            32
        );
        // a workspace of one tile at a time
        let one = split_workspace_floats(64, 1, head_dim, 1, AttentionAccumulate::F32);
        assert_eq!(
            prompt_runs(
                Target::Sm86,
                128,
                &[0],
                8,
                (head_dim, AttentionAccumulate::F32),
                (0, None, None),
                one
            )
            .len(),
            2
        );
        // every row is in exactly one launch, in order
        let mut next = 0;
        for run in prompt_runs(
            Target::Sm86,
            150,
            &[0, 5, 70_000, 9],
            2,
            (head_dim, AttentionAccumulate::F32),
            (0, None, None),
            room,
        ) {
            let (first, rows) = match run {
                PromptAttentionRun::Tiles {
                    first_row, rows, ..
                }
                | PromptAttentionRun::Rows { first_row, rows } => (first_row, rows),
            };
            assert_eq!(first, next);
            next += rows;
        }
        assert_eq!(next, 4 * 150);
    }

    /// **A windowed run launches and keeps its window's splits alone** (Gemma 4's sliding layers: heads of 256 over one
    /// key head, a window of 512, chunks of 256 rows): its first split is the one holding its shortest row's first
    /// visible position, so a chunk far past the window is one run whose records hold two or three splits and whose
    /// launch takes every head at once, where a launch of the whole row's 64 splits holds one head under a bound of the
    /// records in flight (the GB10's row).
    #[test]
    fn a_windowed_run_starts_at_the_split_of_its_first_visible_position() {
        let (q_heads, head_dim, window) = (8, 256, 512);
        let room = split_workspace_floats(256, q_heads, head_dim, 64, AttentionAccumulate::F32);
        let run = |first: u32, window: u32| {
            prompt_runs(
                Target::Sm86,
                256,
                &[first],
                1,
                (head_dim, AttentionAccumulate::F32),
                (window, None, None),
                room,
            )
        };
        // the first chunk sees every position: nothing below its window
        assert_eq!(
            run(0, window),
            vec![PromptAttentionRun::Tiles {
                first_tile: 0,
                tiles: 4,
                first_row: 0,
                rows: 256,
                splits: 4,
                split: 64,
                first_split: 0
            }]
        );
        // a chunk from 2,048: splits of 64, its shortest row (length 2,049) sees from 1,537, split 24
        assert_eq!(
            run(2_048, window),
            vec![PromptAttentionRun::Tiles {
                first_tile: 0,
                tiles: 4,
                first_row: 0,
                rows: 256,
                splits: 36,
                split: 64,
                first_split: 24
            }]
        );
        // the last chunk of 32,768: splits of 512, its shortest row (length 32,513) sees from 32,001, split 62
        let last = run(32_512, window);
        assert_eq!(
            last,
            vec![PromptAttentionRun::Tiles {
                first_tile: 0,
                tiles: 4,
                first_row: 0,
                rows: 256,
                splits: 64,
                split: 512,
                first_split: 62
            }]
        );
        assert_eq!(
            prompt_head_group(
                Target::Sm86,
                256,
                64 - 62,
                q_heads,
                head_dim,
                AttentionAccumulate::F32,
                room
            ),
            q_heads
        );
        // without the window the same chunk keeps every split: on sm_86, whose launches take what the workspace holds,
        // one run whose launch keeps every head's records of 64 splits, 32 times the window's two
        assert_eq!(
            run(32_512, 0),
            vec![PromptAttentionRun::Tiles {
                first_tile: 0,
                tiles: 4,
                first_row: 0,
                rows: 256,
                splits: 64,
                split: 512,
                first_split: 0
            }]
        );
        assert_eq!(
            prompt_head_group(
                Target::Sm86,
                256,
                64,
                q_heads,
                head_dim,
                AttentionAccumulate::F32,
                room
            ),
            q_heads
        );
        // sm_89's launches take what the workspace holds as sm_86's do: the same runs, every head a launch
        let on_sm89 = |first: u32, window: u32| {
            prompt_runs(
                Target::Sm89,
                256,
                &[first],
                1,
                (head_dim, AttentionAccumulate::F32),
                (window, None, None),
                room,
            )
        };
        assert_eq!(on_sm89(32_512, window), last);
        assert_eq!(on_sm89(32_512, 0), run(32_512, 0));
        assert_eq!(
            prompt_head_group(
                Target::Sm89,
                256,
                64,
                q_heads,
                head_dim,
                AttentionAccumulate::F32,
                room
            ),
            q_heads
        );
        // where the L2 bounds a launch's records (the GB10's row, 12 MiB) a launch of 64 splits of these rows holds one
        // head, and the window's two splits every head
        assert_eq!(
            prompt_head_group(
                Target::Sm121a,
                256,
                64,
                q_heads,
                head_dim,
                AttentionAccumulate::F32,
                room
            ),
            1
        );
        assert_eq!(
            prompt_head_group(
                Target::Sm121a,
                256,
                64 - 62,
                q_heads,
                head_dim,
                AttentionAccumulate::F32,
                room
            ),
            q_heads
        );
        // and the bound cuts a run of tiles: 2,048 rows from 40,000 positions take splits of 8,192 on the GB10, six a
        // row at the most, so a tile's records of one head are 64 * 6 of 260 floats and 12 MiB holds 31 tiles of them
        let wide_room =
            split_workspace_floats(2_048, q_heads, head_dim, 6, AttentionAccumulate::F32);
        let long_pass = |target: Target| {
            prompt_runs(
                target,
                2_048,
                &[40_000],
                1,
                (head_dim, AttentionAccumulate::F32),
                (0, None, None),
                wide_room,
            )
        };
        let tiles_of = |runs: &[PromptAttentionRun]| -> Vec<(u32, u32, u32)> {
            runs.iter()
                .map(|run| match *run {
                    PromptAttentionRun::Tiles {
                        tiles,
                        splits,
                        split,
                        ..
                    } => (tiles, splits, split),
                    PromptAttentionRun::Rows { .. } => (0, 0, 0),
                })
                .collect()
        };
        assert_eq!(
            tiles_of(&long_pass(Target::Sm121a)),
            vec![(31, 6, 8_192), (1, 6, 8_192)]
        );
        // two seats in one run take the lesser first split
        let both = prompt_runs(
            Target::Sm86,
            64,
            &[2_048, 2_300],
            1,
            (head_dim, AttentionAccumulate::F32),
            (window, None, None),
            room,
        );
        assert!(matches!(
            both.as_slice(),
            [PromptAttentionRun::Tiles {
                tiles: 2,
                first_split: 24,
                ..
            }]
        ));
    }

    #[test]
    fn the_split_kernels_build_for_the_head_widths() {
        for d in [64, 128, 256] {
            let kernel = paged_flash_prompt_split_f16(Target::Sm86, d, AttentionAccumulate::F32)
                .expect("builds");
            assert_eq!(kernel.descriptor.bounds.exact_block, Some([128, 1, 1]));
            assert!(
                kernel
                    .image
                    .text()
                    .contains(&format!("paged_flash_split_f16_d{d}"))
            );
            let combine =
                paged_flash_combine_f32(Target::Sm86, d, AttentionAccumulate::F32).expect("builds");
            let gated = paged_flash_combine_gated_f32(Target::Sm86, d, AttentionAccumulate::F32)
                .expect("builds");
            assert_eq!(
                gated.descriptor.args.len(),
                combine.descriptor.args.len() + 1
            );
            assert_eq!(combine.descriptor.bounds.exact_block, Some([d, 1, 1]));
        }
        assert!(paged_flash_prompt_split_f16(Target::Sm86, 72, AttentionAccumulate::F32).is_err());
        assert!(
            paged_flash_prompt_split_e4m3(
                Target::Sm86,
                72,
                AttentionAccumulate::F32,
                CodePowers::Scales
            )
            .is_err()
        );
        let e4m3 =
            |t, d, a, powers| paged_flash_prompt_split_e4m3(t, d, a, powers).expect("builds");
        for d in [64, 128, 256] {
            let portable = e4m3(
                Target::Sm86,
                d,
                AttentionAccumulate::F32,
                CodePowers::Scales,
            );
            assert!(
                portable
                    .image
                    .text()
                    .contains(&format!("paged_flash_split_e4m3_d{d}"))
            );
            assert!(!portable.image.text().contains("e4m3x2"));
            let native = e4m3(
                Target::Sm121a,
                d,
                AttentionAccumulate::F32,
                CodePowers::Scales,
            );
            assert!(native.image.text().contains("cvt.rn.f16x2.e4m3x2"));
            // two roads of the planes' powers where they ride the `f32` scales, the halves' named apart; one build
            // elsewhere
            let halves = e4m3(
                Target::Sm121a,
                d,
                AttentionAccumulate::F32,
                CodePowers::Halves,
            );
            assert!(
                halves
                    .image
                    .text()
                    .contains(&format!("paged_flash_split_e4m3_d{d}_ph"))
            );
            assert_ne!(halves.image.text(), native.image.text());
            for (t, a) in [
                (Target::Sm86, AttentionAccumulate::F32),
                (Target::Sm121a, AttentionAccumulate::F16),
            ] {
                assert_eq!(
                    e4m3(t, d, a, CodePowers::Halves).image.text(),
                    e4m3(t, d, a, CodePowers::Scales).image.text()
                );
            }
        }
        assert!(paged_flash_combine_f32(Target::Sm86, 72, AttentionAccumulate::F32).is_err());
    }

    /// **A layer's scales choose where the planes' powers go** ([`CodePowers::of_layer`]): every keys' scale a served
    /// layer carries (vLLM's default 1, the declared ones) and the largest rides the score scale at heads of 64 to 256;
    /// the least positive normal (its product with the score scale subnormal) and, under unscaled scores, the largest
    /// (a product past `f32`'s largest) keep them in the halves; and wherever they ride, the multiplier is `2^e` times
    /// the halves' road's one, exactly, over every exponent an admitted scale takes.
    #[test]
    fn a_layers_scales_choose_where_the_planes_powers_go() {
        for d in [64u32, 128, 256] {
            let scale = 1.0 / (d as f32).sqrt();
            for k_scale in [0.006, 0.37, 0.5, 1.0, 1.3, 2.0, 448.0, f32::MAX] {
                assert_eq!(
                    CodePowers::of_layer(scale, k_scale),
                    CodePowers::Scales,
                    "{d} {k_scale:e}"
                );
            }
            assert_eq!(
                CodePowers::of_layer(scale, f32::MIN_POSITIVE),
                CodePowers::Halves,
                "{d}"
            );
        }
        assert_eq!(CodePowers::of_layer(1.0, 1.0), CodePowers::Scales);
        assert_eq!(CodePowers::of_layer(1.0, f32::MAX), CodePowers::Halves);
        // the multiplier the kernel forms on each road (`scale2` times `k_scale`, or times the fold and `2^e` in the
        // halves)
        let scale2 = 0.0625 * f32::from_bits(0x3FB8_AA3B);
        let (mut scales, mut halves) = (0, 0);
        for biased in 1u32..255 {
            for mantissa in [0u32, 1, 0x2a_aaab, 0x7f_ffff] {
                let k_scale = f32::from_bits(biased << 23 | mantissa);
                let (power, fold) = super::super::paged_flash::ScaleFold::split(k_scale);
                assert_eq!(f64::from(power) * f64::from(fold), f64::from(k_scale));
                if CodePowers::of_layer(0.0625, k_scale) == CodePowers::Scales {
                    let ridden = scale2 * k_scale;
                    assert!(ridden.is_finite(), "{k_scale:e}");
                    assert_eq!(
                        f64::from(ridden),
                        f64::from(scale2 * fold) * f64::from(power)
                    );
                    scales += 1;
                } else {
                    halves += 1;
                }
            }
        }
        assert!(scales > 0 && halves > 0, "{scales} {halves}");
    }

    /// Heads of 512 build the decode, prompt tile and combine without a window and with one (a prompt block of eight
    /// warps, its launch of 256 threads, the same ring and exchange) and nothing else: no E4M3 pool, no gated or quantised
    /// combine. The windowed builds take the plain kernels' parameters, then `window`, `pitch` and `origins` (the
    /// attention) or `window` and `first_split` (the combine).
    #[test]
    fn heads_of_512_build_the_plain_and_windowed_kernels_alone() {
        use crate::emitter::kernels::paged_flash_decode::{
            paged_flash_decode_split_e4m3, paged_flash_decode_split_f16,
            paged_flash_decode_split_windowed_f16, paged_flash_decode_supports,
        };
        let d = PAGED_FLASH_WIDE_HEAD;
        for t in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for a in [AttentionAccumulate::F16, AttentionAccumulate::F32] {
                let prompt = paged_flash_prompt_split_f16(t, d, a).expect("builds");
                assert_eq!(prompt.descriptor.bounds.exact_block, Some([256, 1, 1]));
                // the ring of two key and value tiles and the exchange: 72 KiB of dynamic shared memory, no static array,
                // the most the launch asks
                assert_eq!(prompt.descriptor.bounds.static_shared_bytes, 0);
                assert_eq!(prompt.descriptor.bounds.max_dynamic_shared_bytes, 73_728);
                assert!(prompt.image.text().contains(".extern .shared"));
                let decode = paged_flash_decode_split_f16(t, d, a).expect("builds");
                assert_eq!(decode.descriptor.bounds.exact_block, Some([128, 1, 1]));
                // the partner's half of the scores (the prompt's half accumulators as they stand), and the rule on a
                // visible -inf under either accumulation
                let prompt_exchange = if a == AttentionAccumulate::F16 {
                    "ld.shared.v4.b32"
                } else {
                    "ld.shared.v4.f32"
                };
                for (text, exchange) in [
                    (prompt.image.text(), prompt_exchange),
                    (decode.image.text(), "ld.shared.v4.f32"),
                ] {
                    assert!(text.contains(exchange));
                    assert!(text.contains("0f7FFFFFFF"));
                }
                assert!(paged_flash_prompt_split_e4m3(t, d, a, CodePowers::Scales).is_err());
                assert!(paged_flash_decode_split_e4m3(t, d, a).is_err());
                let combine = paged_flash_combine_f32(t, d, a).expect("builds");
                assert_eq!(combine.descriptor.bounds.exact_block, Some([d, 1, 1]));
                // the windowed builds: the same block, ring, exchange and rule; the attention three words more (`window`,
                // `pitch`, `origins`; the prompt's eight, with the tier's `tier_k`, `tier_v`, `tier_from` and `tier_pitch`
                // and `records_from`, the first three of which the plain decode build already takes), the combine two (`window`, `first_split`)
                let win_prompt = paged_flash_prompt_split_windowed_f16(t, d, a).expect("builds");
                let win_decode = paged_flash_decode_split_windowed_f16(t, d, a).expect("builds");
                let win_combine = paged_flash_combine_windowed_f32(t, d, a).expect("builds");
                for (plain, windowed, more) in [
                    (&prompt, &win_prompt, 8),
                    (&decode, &win_decode, 3),
                    (&combine, &win_combine, 2),
                ] {
                    assert_eq!(
                        windowed.descriptor.name,
                        format!("{}_win", plain.descriptor.name)
                    );
                    assert_eq!(
                        windowed.descriptor.bounds.exact_block,
                        plain.descriptor.bounds.exact_block
                    );
                    assert_eq!(
                        (
                            windowed.descriptor.bounds.static_shared_bytes,
                            windowed.descriptor.bounds.max_dynamic_shared_bytes
                        ),
                        (
                            plain.descriptor.bounds.static_shared_bytes,
                            plain.descriptor.bounds.max_dynamic_shared_bytes
                        )
                    );
                    assert_eq!(
                        windowed.descriptor.args.len(),
                        plain.descriptor.args.len() + more
                    );
                }
                for (text, exchange) in [
                    (win_prompt.image.text(), prompt_exchange),
                    (win_decode.image.text(), "ld.shared.v4.f32"),
                ] {
                    assert!(text.contains(exchange));
                    assert!(text.contains("0f7FFFFFFF"));
                }
                assert!(paged_flash_combine_gated_f32(t, d, a).is_err());
                assert!(paged_flash_combine_quantize_f32(t, d, a).is_err());
            }
        }
        assert_eq!(paged_flash_split_threads(d), 256);
        assert_eq!(paged_flash_split_threads(256), 128);
        let launch = paged_flash_split_launch_config(130, 130, 8, d, every(4, 64), 1)
            .expect("a launch")
            .config;
        assert_eq!(
            (launch.block, launch.dynamic_shared_bytes),
            ([256, 1, 1], 73_728)
        );
        // below heads of 512 the tiles are a static array and the launch asks no dynamic shared memory
        for narrow in [64, 128, 256] {
            let launch = paged_flash_split_launch_config(130, 130, 8, narrow, every(4, 64), 1)
                .expect("a launch")
                .config;
            assert_eq!(launch.dynamic_shared_bytes, 0);
            let kernel =
                paged_flash_prompt_split_f16(Target::Sm86, narrow, AttentionAccumulate::F16)
                    .expect("builds");
            assert_eq!(kernel.descriptor.bounds.max_dynamic_shared_bytes, 0);
            assert!(kernel.descriptor.bounds.static_shared_bytes > 0);
        }
        assert!(paged_flash_decode_supports(d, 8, 1));
        assert!(paged_flash_prompt_split_f16(Target::Sm86, 288, AttentionAccumulate::F32).is_err());
    }

    /// The span of every split of rows of `splits` splits of `split` positions.
    fn every(splits: u32, split: u32) -> PromptSplitSpan {
        PromptSplitSpan {
            first: 0,
            count: splits,
            splits,
            split,
        }
    }

    #[test]
    fn the_launch_covers_every_tile_and_split() {
        let launch =
            paged_flash_split_launch_config(256, 256, 6, 128, every(16, 256), 1).expect("a launch");
        assert_eq!((launch.config.grid, launch.walk), ([6, 4, 16], 1));
        // a block of heads of 512 walking three splits: the last block of the run walks the one left; a narrower
        // kernel's block keeps one split whatever the most says
        let launch =
            paged_flash_split_launch_config(256, 256, 8, PAGED_FLASH_WIDE_HEAD, every(16, 64), 3)
                .expect("a launch");
        assert_eq!((launch.config.grid, launch.walk), ([8, 4, 6], 3));
        let launch =
            paged_flash_split_launch_config(256, 256, 6, 128, every(16, 256), 3).expect("a launch");
        assert_eq!((launch.config.grid, launch.walk), ([6, 4, 16], 1));
        assert!(paged_flash_split_launch_config(256, 256, 6, 128, every(16, 256), 0).is_none());
        assert!(paged_flash_split_launch_config(10, 4, 6, 128, every(2, 256), 1).is_none());
        // an empty span, and a span past the rows' splits
        let span = PromptSplitSpan {
            count: 0,
            ..every(16, 256)
        };
        assert!(paged_flash_split_launch_config(256, 256, 6, 128, span, 1).is_none());
        let span = PromptSplitSpan {
            first: 4,
            ..every(16, 256)
        };
        assert!(paged_flash_split_launch_config(256, 256, 6, 128, span, 1).is_none());
        let span = PromptSplitSpan {
            first: u32::MAX,
            ..every(16, 256)
        };
        assert!(paged_flash_split_launch_config(256, 256, 6, 128, span, 1).is_none());
        assert_eq!(split_count(131_072, PAGED_FLASH_SPLIT_POSITIONS), 32);
        assert_eq!(split_count(1, PAGED_FLASH_SPLIT_POSITIONS), 1);
        assert_eq!(
            paged_flash_combine_launch_config(256, 6, 256)
                .expect("a launch")
                .grid,
            [6, 256, 1]
        );
    }

    /// **A block walks splits only over a span that runs to the rows' last split, of whole key tiles, at heads of 512**:
    /// the kernel ends a walk at `splits`, so a span that stops before it walks one; a walk's next split starts where the
    /// last one's tile loop ended, so a split that is not a whole number of key tiles (16 at heads of 512) walks one; a
    /// narrower head walks one; and the architecture's most is sm_86's 3 at heads of 512 alone.
    #[test]
    fn a_walk_runs_to_the_last_split_over_whole_key_tiles_only() {
        let d = PAGED_FLASH_WIDE_HEAD;
        assert_eq!(key_tile(d), 16);
        let walk = |first: u32, count: u32, splits: u32, split: u32, most: u32| {
            let span = PromptSplitSpan {
                first,
                count,
                splits,
                split,
            };
            let launch =
                paged_flash_split_launch_config(128, 128, 8, d, span, most).expect("a launch");
            assert_eq!(launch.config.grid[2], count.div_ceil(launch.walk));
            assert_eq!(launch.walk, paged_flash_split_walk(d, span, most));
            launch.walk
        };
        // every effective split of heads of 512 (64 to 512 positions) is whole tiles, from the first split or a later one
        for split in [64, 128, 256, 512] {
            assert_eq!(walk(0, 18, 18, split, 3), 3);
            assert_eq!(walk(5, 13, 18, split, 3), 3);
        }
        // a span short of the last split
        assert_eq!(walk(0, 10, 18, 64, 3), 1);
        assert_eq!(walk(4, 10, 18, 64, 3), 1);
        // splits that end inside a key tile, and none
        for split in [8, 40, 72, 100, 4_095] {
            assert_eq!(walk(0, 18, 18, split, 3), 1, "split {split}");
        }
        assert_eq!(paged_flash_split_walk(d, every(18, 0), 3), 1);
        // a most of one, and a narrower head
        assert_eq!(walk(0, 18, 18, 64, 1), 1);
        assert_eq!(paged_flash_split_walk(256, every(18, 64), 3), 1);
        assert_eq!(prompt_walk(Target::Sm86, d), 3);
        assert_eq!(prompt_walk(Target::Sm86, 256), 1);
        assert_eq!(prompt_walk(Target::Sm89, d), 1);
        assert_eq!(prompt_walk(Target::Sm121a, d), 1);
    }

    /// **A launch's walking blocks leave the last wave to blocks of one split, and its grid covers each split once**: on
    /// the 3090's 82 SMs a 32K pass's tile run of 64 splits walked by three over one head of 16 tiles takes 20 walkers
    /// (four whole waves) and four splits of single blocks, where every block walking took five waves; a launch too small
    /// to fill the card takes a split a block; a walk of one, a card of no SMs or no blocks keep every block walking. Every
    /// count of walkers gives a grid whose blocks take the span's splits once each, in order, as the kernel maps them.
    #[test]
    fn a_launchs_walkers_fill_its_last_wave_with_single_splits() {
        assert_eq!(paged_flash_split_walkers(3, 64, 16, 82), 20);
        assert_eq!(paged_flash_split_walkers(3, 64, 32, 82), 20);
        assert_eq!(paged_flash_split_walkers(8, 6, 16, 82), 0);
        assert_eq!(paged_flash_split_walkers(1, 64, 16, 82), 64);
        assert_eq!(paged_flash_split_walkers(3, 64, 16, 0), 22);
        assert_eq!(paged_flash_split_walkers(3, 64, 0, 82), 22);
        let d = PAGED_FLASH_WIDE_HEAD;
        for (first, count, splits, walk) in
            [(0, 64, 64, 3), (2, 62, 64, 3), (0, 17, 17, 4), (0, 5, 5, 8)]
        {
            let span = PromptSplitSpan {
                first,
                count,
                splits,
                split: 64,
            };
            let launch =
                paged_flash_split_launch_config(128, 128, 8, d, span, walk).expect("a launch");
            assert_eq!(launch.walk, walk);
            assert_eq!(
                launch.walkers,
                count.div_ceil(walk),
                "every block walks by default"
            );
            for walkers in 0..=count.div_ceil(walk) + 1 {
                let walked = launch.walked_by(walkers, 3, 2);
                let [heads, tiles, z] = walked.config.grid;
                assert_eq!((heads, tiles), (3, 2));
                // the kernel's map: a walker from `first + z * walk` to `walk` splits on, bounded by `splits`; a block
                // past them the one split after the walkers' and the blocks before it
                let taken: Vec<u32> = (0..z)
                    .flat_map(|z| {
                        let w = z.min(walked.walkers);
                        let start = w * walk + first + (z - w);
                        let end = if z < walked.walkers {
                            start + walk
                        } else {
                            start + 1
                        };
                        start..end.min(splits)
                    })
                    .collect();
                assert_eq!(
                    taken,
                    (first..first + count).collect::<Vec<_>>(),
                    "span {first}+{count} of {splits}, walk {walk}, walkers {walkers}"
                );
            }
            let spread = launch.spread(8, 16, 82);
            assert_eq!(
                spread,
                launch.walked_by(paged_flash_split_walkers(walk, count, 128, 82), 8, 16)
            );
        }
    }

    /// **A record's columns follow the accumulation alone**: half accumulators keep half columns (a record of heads of
    /// 512 is 1,040 bytes where `f32` columns take 2,064), single precision `f32`; every kernel that writes or reads
    /// records is named by and built for the same rule (the split kernels store the halves as they stand, the combines
    /// load and widen them, saturating where the width's split kernel saturates), the workspace and a launch's heads are
    /// sized by it, and half columns under single-precision accumulators are refused.
    #[test]
    fn a_records_columns_follow_the_accumulation() {
        use crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split_f16;
        let (half, single) = (AttentionAccumulate::F16, AttentionAccumulate::F32);
        assert_eq!(RecordColumns::of(half), RecordColumns::Half);
        assert_eq!(RecordColumns::of(single), RecordColumns::F32);
        assert_eq!(split_record_floats(512, single) * 4, 2_064);
        assert_eq!(split_record_floats(512, half) * 4, 1_040);
        assert_eq!(split_record_floats(128, half) * 4, 272);
        for d in [64, 96, 128, 256, PAGED_FLASH_WIDE_HEAD] {
            // a half record stays 16-byte aligned
            assert!(
                (split_record_floats(d, half) * 4).is_multiple_of(16),
                "d{d}"
            );
            for a in [half, single] {
                let columns = RecordColumns::of(a);
                let words = format!(", {};", split_record_floats(d, a));
                let prompt = paged_flash_prompt_split_f16(Target::Sm86, d, a).expect("builds");
                let decode = paged_flash_decode_split_f16(Target::Sm86, d, a).expect("builds");
                let combine = paged_flash_combine_f32(Target::Sm86, d, a).expect("builds");
                for kernel in [&prompt, &decode, &combine] {
                    let text = kernel.image.text();
                    assert_eq!(
                        kernel.descriptor.name.contains("_hrec"),
                        columns == RecordColumns::Half,
                        "{}",
                        kernel.descriptor.name
                    );
                    assert!(
                        text.contains(&words),
                        "{}: the record stride",
                        kernel.descriptor.name
                    );
                }
                for split in [&prompt, &decode] {
                    assert_eq!(
                        split.image.text().contains("st.global.b32"),
                        columns == RecordColumns::Half,
                        "{}",
                        split.descriptor.name
                    );
                }
                let text = combine.image.text();
                assert_eq!(
                    text.contains("ld.global.b16"),
                    columns == RecordColumns::Half
                );
                // the combine saturates a half column where the split kernel of its width saturates
                assert_eq!(
                    text.contains("min.NaN.f32"),
                    columns == RecordColumns::Half && d != PAGED_FLASH_WIDE_HEAD,
                    "d{d}"
                );
            }
        }
        let windowed = paged_flash_combine_windowed_f32(Target::Sm86, 256, half).expect("builds");
        assert!(windowed.image.text().contains("ld.global.b16"));
        assert!(!windowed.image.text().contains("min.NaN.f32"));
        for d in [128, 256] {
            for kernel in [
                paged_flash_combine_gated_f32(Target::Sm86, d, half),
                paged_flash_combine_quantize_f32(Target::Sm86, d, half),
            ] {
                let text = kernel.expect("builds").image.text().to_owned();
                assert!(text.contains("ld.global.b16") && text.contains("min.NaN.f32"));
            }
        }
        // half columns hold half accumulators only
        assert!(
            paged_flash_split(
                Target::Sm86,
                128,
                false,
                single,
                false,
                RecordColumns::Half,
                None
            )
            .is_err()
        );
        // the workspace and a launch's heads follow the columns: a 1,024-row pass of heads of 512 over 32 splits in a
        // workspace of sixteen head-tiles of 64 splits in `f32` takes two heads a launch in `f32` columns, three in half
        let room = split_workspace_floats(1_024, 1, 512, 64, single);
        assert_eq!(room * 4, 135_266_304);
        assert_eq!(
            prompt_head_group(Target::Sm86, 1_024, 32, 8, 512, single, room),
            2
        );
        assert_eq!(
            prompt_head_group(Target::Sm86, 1_024, 32, 8, 512, half, room),
            3
        );
        // Gemma 4's full layers over 128 splits: the whole tile of every head in `f32` columns, and in half
        assert_eq!(
            prompt_tile_all_heads_bytes(8, 512, 128, single),
            135_266_304
        );
        assert_eq!(prompt_tile_all_heads_bytes(8, 512, 128, half), 68_157_440);
        for d in [256, PAGED_FLASH_WIDE_HEAD] {
            let bf16_combine = paged_flash_combine_blocks_windowed_f32(
                Target::Sm121a,
                d,
                single,
                ActivationBlocks::Bf16,
            )
            .expect("bf16 combine builds");
            assert_eq!(
                bf16_combine.descriptor.name,
                format!("paged_flash_combine_bf16_f32_d{d}_win")
            );
            assert!(bf16_combine.image.text().contains("cvt.rn.bf16.f32"));
            assert!(bf16_combine.image.text().contains("st.global.b16"));
        }
    }

    /// The SHA-256 of the PTX text of every split attention kernel without a selection for `target`, in a fixed order:
    /// for each head width the split builds take, the decode and prompt tile kernels (f16, E4M3, windowed) at both
    /// accumulations and both record columns, then the combines (plain, windowed, gated, quantised, the windowed
    /// activation blocks) and the unsplit prompt kernels. A build the width refuses adds its name.
    fn split_attention_text_digest(target: Target) -> String {
        use crate::emitter::kernels::{paged_flash, paged_flash_decode};
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        let mut add = |name: &str, kernel: Result<PtxKernel, EmitError>| match kernel {
            Ok(kernel) => hash.update(kernel.image.text().as_bytes()),
            Err(_) => hash.update(format!("refused {name}").as_bytes()),
        };
        let widths = (64..=256)
            .step_by(16)
            .filter(|&d| paged_flash_supports(d))
            .chain([PAGED_FLASH_WIDE_HEAD]);
        let builds = [
            (AttentionAccumulate::F32, RecordColumns::F32),
            (AttentionAccumulate::F16, RecordColumns::F32),
            (AttentionAccumulate::F16, RecordColumns::Half),
        ];
        for d in widths {
            for (accumulate, record) in builds {
                for (e4m3, windowed) in [(false, false), (true, false), (false, true)] {
                    add(
                        "decode",
                        paged_flash_decode::paged_flash_decode_split(
                            target, d, e4m3, accumulate, windowed, record, false,
                        ),
                    );
                    add(
                        "prompt",
                        paged_flash_split(target, d, e4m3, accumulate, windowed, record, None),
                    );
                }
            }
            for accumulate in [AttentionAccumulate::F32, AttentionAccumulate::F16] {
                add("combine", paged_flash_combine_f32(target, d, accumulate));
                add(
                    "combine windowed",
                    paged_flash_combine_windowed_f32(target, d, accumulate),
                );
                add(
                    "gated",
                    paged_flash_combine_gated_f32(target, d, accumulate),
                );
                add(
                    "quantised",
                    paged_flash_combine_quantize_f32(target, d, accumulate),
                );
                for blocks in [
                    ActivationBlocks::Q8,
                    ActivationBlocks::Mxfp4,
                    ActivationBlocks::F32,
                ] {
                    add(
                        "blocks",
                        paged_flash_combine_blocks_windowed_f32(target, d, accumulate, blocks),
                    );
                }
            }
            // the scaled pool's tile that keeps its planes' powers in the halves, where it is a build of its own
            if code_powers_ride_the_scales(target, d, AttentionAccumulate::F32) {
                add(
                    "prompt e4m3 powers in halves",
                    paged_flash_prompt_split_e4m3(
                        target,
                        d,
                        AttentionAccumulate::F32,
                        CodePowers::Halves,
                    ),
                );
            }
            add("unsplit", paged_flash::paged_flash_prompt_f16(target, d));
            add(
                "unsplit e4m3",
                paged_flash::paged_flash_prompt_e4m3(target, d),
            );
        }
        hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The selection-reading builds are named apart from the kernels without a selection, take `select` and
    /// `select_words` after those kernels' parameters, are built over the scaled E4M3 pool (its scales the last
    /// parameters), and are refused under a window and at heads of 512.
    #[test]
    fn the_selected_kernels_are_built_apart_and_refused_outside_their_reach() {
        use crate::emitter::kernels::paged_flash_decode;
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for accumulate in [AttentionAccumulate::F32, AttentionAccumulate::F16] {
                for d in [64, 128, 256] {
                    let rec = RecordColumns::of(accumulate).suffix();
                    let acc = accumulate.suffix();
                    let decode = paged_flash_decode::paged_flash_decode_split_selected_f16(
                        target, d, accumulate,
                    )
                    .expect("the selected decode builds");
                    assert_eq!(
                        decode.descriptor.name,
                        format!("paged_flash_decode_split_f16_d{d}{acc}{rec}_sel")
                    );
                    for (tile, suffix) in [
                        (PromptTile::Rows, "_sel"),
                        (PromptTile::Folded, "_sel_fold"),
                    ] {
                        let tiles =
                            paged_flash_prompt_split_selected_f16(target, d, accumulate, tile)
                                .expect("the selected tiles build");
                        assert_eq!(
                            tiles.descriptor.name,
                            format!("paged_flash_split_f16_d{d}{acc}{rec}{suffix}")
                        );
                        for (kernel, last) in [(&decode, "tier_from"), (&tiles, "walkers")] {
                            let text = kernel.image.text();
                            let at = |name: &str| text.find(&format!(" {name}")).expect(name);
                            assert!(at(&format!("{last},")) < at("select,"));
                            assert!(at("select,") < at("select_words"));
                        }
                        // the tiles read a store in place past the selection, the decode before it
                        let text = tiles.image.text();
                        let at = |name: &str| text.find(&format!(" {name}")).expect(name);
                        assert!(
                            at("select_words,") < at("tier_k,")
                                && at("tier_v,") < at("tier_from\n")
                        );
                        assert!(tiles.image.text().contains("red.shared.or.b32"));
                    }
                }
            }
            for accumulate in [AttentionAccumulate::F32, AttentionAccumulate::F16] {
                let (acc, rec) = (accumulate.suffix(), RecordColumns::of(accumulate).suffix());
                let decode = paged_flash_decode::paged_flash_decode_split_selected_e4m3(
                    target, 256, accumulate,
                )
                .expect("the selected E4M3 decode builds");
                assert_eq!(
                    decode.descriptor.name,
                    format!("paged_flash_decode_split_e4m3_d256{acc}{rec}_sel")
                );
                for tile in [PromptTile::Rows, PromptTile::Folded] {
                    let tiles =
                        paged_flash_prompt_split_selected_e4m3(target, 256, accumulate, tile)
                            .expect("the selected E4M3 tiles build");
                    for kernel in [&decode, &tiles] {
                        let text = kernel.image.text();
                        let at = |name: &str| text.find(&format!(" {name}")).expect(name);
                        assert!(
                            at("select_words") < at("k_scale,") && at("k_scale,") < at("v_scale\n")
                        );
                    }
                }
            }
            for (e4m3, windowed, record) in [
                (true, true, RecordColumns::F32),
                (false, true, RecordColumns::F32),
            ] {
                assert!(
                    paged_flash_decode::paged_flash_decode_split(
                        target,
                        128,
                        e4m3,
                        AttentionAccumulate::F32,
                        windowed,
                        record,
                        true
                    )
                    .is_err()
                );
                assert!(
                    paged_flash_split(
                        target,
                        128,
                        e4m3,
                        AttentionAccumulate::F32,
                        windowed,
                        record,
                        Some(PromptTile::Rows)
                    )
                    .is_err()
                );
            }
            assert!(
                paged_flash_decode::paged_flash_decode_split_selected_f16(
                    target,
                    PAGED_FLASH_WIDE_HEAD,
                    AttentionAccumulate::F32
                )
                .is_err()
            );
            for tile in [PromptTile::Rows, PromptTile::Folded] {
                assert!(
                    paged_flash_prompt_split_selected_f16(
                        target,
                        PAGED_FLASH_WIDE_HEAD,
                        AttentionAccumulate::F32,
                        tile
                    )
                    .is_err()
                );
            }
        }
    }

    /// **The selection-mask builds left the text of every split attention kernel without a selection as it was**: the
    /// digests are those of the staged pass's windowed tiles (`records_from` and a staged part's bases, measured by the
    /// card tests and served texts of `evidence/TF-P02-104/nvidia-gemma4-staged-pass-20261209.md`), every unwindowed
    /// build's text as before the selection, so every model's attention runs the kernels its card tests and goldens
    /// were measured on. A change to one of those kernels changes a digest and is measured before the digests move: the
    /// per-row value product of a tile holding a value that is not finite beside a row that leaves it out (2026-12-15,
    /// `a_nan_value_a_row_leaves_out_reaches_no_row_that_leaves_it_out`; a tile of finite values runs the one product
    /// it ran, the goldens unchanged) moved them, and its test moved into the tile with its registers off the plain
    /// tile's and the ring's next scores in each road (the same day, the goldens unchanged) moved them, and a thread's
    /// copies read from its first piece's slot and offset (the same day, the same bytes into the same places) moved
    /// them, and the tile walk in two copies, the guard only on the tiles some row of the block leaves a position of
    /// (the same day, the same tiles in the same order) moved them, and the E4M3 pool's builds reading codes under the
    /// layer's static scales (2026-12-16, ADR-0050 amendment of that day; every half pool's build's text unchanged byte
    /// for byte) moved them, and the scaled pool's tiles copied a tile ahead as codes and widened at the tile's start,
    /// the plain pool's road (the same day; the E4M3 outputs' bits unchanged, every half pool's build's text its
    /// register names alone, its machine code the same) moved them, and the scaled pool's scales folded out of the tile
    /// (decision A of 2026-12-17: a code staged as its value times the scale's power of two, the rest in the score
    /// scale and the record columns; every half pool's build's text unchanged byte for byte) moved them, and a pool
    /// row's byte offset widened in its product (2026-12-17: a store slot whose row's bytes pass 32 bits had wrapped
    /// onto another; the sm_121a order digests unchanged) moved them, and the scaled pool's codes widened in registers
    /// beside the products at heads of 64, 128, 192 and 256 (2026-12-17: two stages of codes, no half tile, one meeting
    /// a tile; only those widths' `paged_flash_split_e4m3` texts moved, every other build's byte for byte, the sm_121a
    /// order digests unchanged) moved them, and the prompt tile's registers freed (2026-12-17: an inner tile's copy of
    /// the walk emits no length or window mask, which masks no key there, and bounds its loop by one register,
    /// `min(end, inner_len - (key_tile - 1))`, in every prompt tile build; at heads of 256 some Q fragments a lane
    /// reads from shared memory at each tile's scores, [`q_shared_fragments`]; the same products in the same order, the
    /// sm_121a order digests unchanged) moved them, and the values' fold of half accumulators applied as halves before
    /// their widening moved them, and the scaled pool's road made a row by target (2026-12-17,
    /// [`codes_widened_in_registers`]: sm_86 and sm_89 widen staged codes into the half tiles again, fewer instructions
    /// there; only their `paged_flash_split_e4m3` texts at heads of 64, 128, 192 and 256 moved, the sm_121a text
    /// unchanged) moved them, and sm_121a's key codes read as one word a fragment, its planes' powers riding the `f32`
    /// scales (2026-12-17: only sm_121a's `paged_flash_split_e4m3` texts moved, the sm_121a order digests unchanged)
    /// moved them, and the tile that keeps those powers in the halves built beside it, for a layer whose keys' scale
    /// times the score scale is no normal `f32` (2026-12-17, [`CodePowers`]: sm_121a's digest alone moved, by the added
    /// `_ph` texts; every other text byte for byte) moved them last.
    #[test]
    fn the_split_attention_kernels_without_a_selection_are_the_same_text() {
        assert_eq!(
            [Target::Sm86, Target::Sm89, Target::Sm121a].map(split_attention_text_digest),
            [
                "86b61439eb627bbab92bcb254522c0fc3cef1f3d1cd532a32c367f637a3b6f61",
                "86b61439eb627bbab92bcb254522c0fc3cef1f3d1cd532a32c367f637a3b6f61",
                "9436919e4f7d2f0dab831bb020ce185e61d57187f66ede623c242b1c0ea8471e",
            ]
            .map(str::to_owned)
        );
    }
}

/// The one attention order on a card: for every head width, a prompt pass cut by the engine's own planner
/// ([`prompt_runs`] with the plan of [`crate::engine::flash_decode_plan`]) gives, bit for bit, the rows the decode
/// attention gives one row at a time and in a batch, over a random pool with peaked scores and rows past several splits.
/// Run: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia --lib
/// flash_order -- --ignored --nocapture --test-threads=1`.
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod flash_order {
    use super::*;
    use crate::driver::Function;
    use crate::driver::{Arg, Driver};
    use crate::emitter::kernels::paged_flash_decode::{
        paged_flash_decode_launch_config, paged_flash_decode_split_e4m3,
        paged_flash_decode_split_f16,
    };
    use crate::engine::{CUDA_POOL_BLOCK_POSITIONS, EngineLimits, flash_decode_plan, load_kernel};

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn half(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let man = bits & 0x7f_ffff;
        if exp >= 31 {
            return sign | 0x7c00;
        }
        if exp <= 0 {
            return sign;
        }
        let mut h = (exp as u32) << 10 | (man >> 13);
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        sign | h as u16
    }

    /// Output digests of the order fixture on sm_86 when the plan asks for single-precision accumulators (head width, key heads, E4M3 pool).
    const EXPLICIT_F32_DIGESTS_SM86: [(u32, u32, bool, u64); 20] = [
        (64, 8, true, 0x9b6b1b7d52eddf14),
        (80, 8, true, 0x73574313b2846ac0),
        (96, 8, true, 0x6805b1627186ce79),
        (112, 8, true, 0xb6777ae59638877e),
        (128, 8, true, 0xf860446cc5422b1a),
        (144, 8, true, 0x1619fbef43828220),
        (160, 8, true, 0x9946be60ee49397a),
        (192, 8, true, 0x66fe8b587dac8760),
        (224, 8, true, 0x71d99000f7e1c131),
        (256, 8, true, 0x5b5f2bff466d423b),
        (64, 8, false, 0x3625752539706f71),
        (80, 8, false, 0xa82d7e2d07cf786e),
        (96, 8, false, 0x8bb862886f80931e),
        (112, 8, false, 0x6562a82c2fa58356),
        (128, 8, false, 0x49b7be8d94749611),
        (144, 8, false, 0xd177a48b593b124a),
        (160, 8, false, 0x6822e220b97809fd),
        (192, 8, false, 0x36a7f6402091f66d),
        (224, 8, false, 0xbdccfa204dae0778),
        (256, 8, false, 0xf312bf199ebc7798),
    ];

    /// Output digests of the order fixture (`check`) per architecture (the default accumulation of its rule), head width and key heads.
    /// The E4M3 pool's rows are its codes under the layer's static scales (ADR-0050 amendment of 2026-12-16): sm_121a's
    /// measured on the GB10, sm_86's on a 3090 (2026-12-16).
    const EXPECTED_DIGESTS: [(crate::kernel::Target, u32, u32, bool, u64); 120] = [
        (crate::kernel::Target::Sm86, 64, 2, true, 0x190fca7b40732173),
        (crate::kernel::Target::Sm86, 80, 2, true, 0x692f89657d321467),
        (crate::kernel::Target::Sm86, 96, 2, true, 0x97c8f39237777ade),
        (
            crate::kernel::Target::Sm86,
            112,
            2,
            true,
            0xf02e21fb9a47aed6,
        ),
        (
            crate::kernel::Target::Sm86,
            128,
            2,
            true,
            0x34b2d671c9cb0be2,
        ),
        (
            crate::kernel::Target::Sm86,
            144,
            2,
            true,
            0x199dae6069beeff2,
        ),
        (
            crate::kernel::Target::Sm86,
            160,
            2,
            true,
            0x60fd57208c4d31d7,
        ),
        (
            crate::kernel::Target::Sm86,
            192,
            2,
            true,
            0x7c168bb3d81e9995,
        ),
        (
            crate::kernel::Target::Sm86,
            224,
            2,
            true,
            0x278cf99179cc8288,
        ),
        (
            crate::kernel::Target::Sm86,
            256,
            2,
            true,
            0x8b9a24bf2e383227,
        ),
        (crate::kernel::Target::Sm86, 64, 4, true, 0x777a9f10ae236fa9),
        (crate::kernel::Target::Sm86, 80, 4, true, 0x38d0c9997f16580d),
        (crate::kernel::Target::Sm86, 96, 4, true, 0x5a80b3b50a858f0d),
        (
            crate::kernel::Target::Sm86,
            112,
            4,
            true,
            0xed966631ac164bca,
        ),
        (
            crate::kernel::Target::Sm86,
            128,
            4,
            true,
            0x9af6c338ca76d457,
        ),
        (
            crate::kernel::Target::Sm86,
            144,
            4,
            true,
            0x8fd9a02fb86894f1,
        ),
        (
            crate::kernel::Target::Sm86,
            160,
            4,
            true,
            0x986ec3540c77af11,
        ),
        (
            crate::kernel::Target::Sm86,
            192,
            4,
            true,
            0x4ac02299377cdbff,
        ),
        (
            crate::kernel::Target::Sm86,
            224,
            4,
            true,
            0xa2bd06c61952e26d,
        ),
        (
            crate::kernel::Target::Sm86,
            256,
            4,
            true,
            0x4c6c38c0572a7e56,
        ),
        (crate::kernel::Target::Sm86, 64, 8, true, 0x7808b598953f4409),
        (crate::kernel::Target::Sm86, 80, 8, true, 0xb85a1c5563f61dd1),
        (crate::kernel::Target::Sm86, 96, 8, true, 0x8bc5f03a0c87fff5),
        (
            crate::kernel::Target::Sm86,
            112,
            8,
            true,
            0x0a03fceb3c6edea3,
        ),
        (
            crate::kernel::Target::Sm86,
            128,
            8,
            true,
            0x2225a45d584c3953,
        ),
        (
            crate::kernel::Target::Sm86,
            144,
            8,
            true,
            0xf3217ff6054c0cdd,
        ),
        (
            crate::kernel::Target::Sm86,
            160,
            8,
            true,
            0x6361d3e7ce9293bf,
        ),
        (
            crate::kernel::Target::Sm86,
            192,
            8,
            true,
            0x37fe3442d4ebd7b6,
        ),
        (
            crate::kernel::Target::Sm86,
            224,
            8,
            true,
            0x714cd6565de0a0e3,
        ),
        (
            crate::kernel::Target::Sm86,
            256,
            8,
            true,
            0x19ff64af272a45b6,
        ),
        (
            crate::kernel::Target::Sm86,
            64,
            2,
            false,
            0x40d5ca824a6ee976,
        ),
        (
            crate::kernel::Target::Sm86,
            80,
            2,
            false,
            0x4db52a134c9dd591,
        ),
        (
            crate::kernel::Target::Sm86,
            96,
            2,
            false,
            0xa06a697b64c840e7,
        ),
        (
            crate::kernel::Target::Sm86,
            112,
            2,
            false,
            0x8022e08d36ffaee3,
        ),
        (
            crate::kernel::Target::Sm86,
            128,
            2,
            false,
            0x55e75b24f7a165bf,
        ),
        (
            crate::kernel::Target::Sm86,
            144,
            2,
            false,
            0xe5f8dc1f718c3cff,
        ),
        (
            crate::kernel::Target::Sm86,
            160,
            2,
            false,
            0x92329e6c58405c26,
        ),
        (
            crate::kernel::Target::Sm86,
            192,
            2,
            false,
            0x4caf4c10003958b2,
        ),
        (
            crate::kernel::Target::Sm86,
            224,
            2,
            false,
            0xa0003ba09d4ab08d,
        ),
        (
            crate::kernel::Target::Sm86,
            256,
            2,
            false,
            0x2ac91425db774cca,
        ),
        (
            crate::kernel::Target::Sm86,
            64,
            4,
            false,
            0x559af76a02f1e91f,
        ),
        (
            crate::kernel::Target::Sm86,
            80,
            4,
            false,
            0x256fb1bbc669a5cc,
        ),
        (
            crate::kernel::Target::Sm86,
            96,
            4,
            false,
            0xe3d800e82989d041,
        ),
        (
            crate::kernel::Target::Sm86,
            112,
            4,
            false,
            0x6daad97075a0469f,
        ),
        (
            crate::kernel::Target::Sm86,
            128,
            4,
            false,
            0x435ad671c4b4bf5f,
        ),
        (
            crate::kernel::Target::Sm86,
            144,
            4,
            false,
            0xdbc7861cb2ece445,
        ),
        (
            crate::kernel::Target::Sm86,
            160,
            4,
            false,
            0x1f75d575f8c3e386,
        ),
        (
            crate::kernel::Target::Sm86,
            192,
            4,
            false,
            0xce72569908bb4878,
        ),
        (
            crate::kernel::Target::Sm86,
            224,
            4,
            false,
            0x55b61baadf9c366d,
        ),
        (
            crate::kernel::Target::Sm86,
            256,
            4,
            false,
            0x9d2ef7dd2181797c,
        ),
        (
            crate::kernel::Target::Sm86,
            64,
            8,
            false,
            0xa215ee9c8e04bfbd,
        ),
        (
            crate::kernel::Target::Sm86,
            80,
            8,
            false,
            0xe298b1d01cd5bdb3,
        ),
        (
            crate::kernel::Target::Sm86,
            96,
            8,
            false,
            0xa30518d5d905e50f,
        ),
        (
            crate::kernel::Target::Sm86,
            112,
            8,
            false,
            0x04714e446ffe8a48,
        ),
        (
            crate::kernel::Target::Sm86,
            128,
            8,
            false,
            0xcbcadd2250eab9f9,
        ),
        (
            crate::kernel::Target::Sm86,
            144,
            8,
            false,
            0xa86f959136f8ee64,
        ),
        (
            crate::kernel::Target::Sm86,
            160,
            8,
            false,
            0xa43c7c3219f57012,
        ),
        (
            crate::kernel::Target::Sm86,
            192,
            8,
            false,
            0x789b3aecd257ee8a,
        ),
        (
            crate::kernel::Target::Sm86,
            224,
            8,
            false,
            0xb0fecb9f683b5305,
        ),
        (
            crate::kernel::Target::Sm86,
            256,
            8,
            false,
            0x1f825bf4b1b3adc9,
        ),
        (
            crate::kernel::Target::Sm121a,
            64,
            2,
            false,
            0xbd4d0c5cfb2d32b7,
        ),
        (
            crate::kernel::Target::Sm121a,
            80,
            2,
            false,
            0x1d60b4550a413f53,
        ),
        (
            crate::kernel::Target::Sm121a,
            96,
            2,
            false,
            0x268d962d0c9feb3c,
        ),
        (
            crate::kernel::Target::Sm121a,
            112,
            2,
            false,
            0x91c64586e88ac7ee,
        ),
        (
            crate::kernel::Target::Sm121a,
            128,
            2,
            false,
            0xe45e52b11b9d3050,
        ),
        (
            crate::kernel::Target::Sm121a,
            144,
            2,
            false,
            0xf01de583fa201fbe,
        ),
        (
            crate::kernel::Target::Sm121a,
            160,
            2,
            false,
            0x50c6936e90d9dbb0,
        ),
        (
            crate::kernel::Target::Sm121a,
            192,
            2,
            false,
            0xc303a9ed96dda36b,
        ),
        (
            crate::kernel::Target::Sm121a,
            224,
            2,
            false,
            0x47de5b3fa984144f,
        ),
        (
            crate::kernel::Target::Sm121a,
            256,
            2,
            false,
            0x1ee33233e7c5be34,
        ),
        (
            crate::kernel::Target::Sm121a,
            64,
            4,
            false,
            0xd8543b4c7ea313c4,
        ),
        (
            crate::kernel::Target::Sm121a,
            80,
            4,
            false,
            0x1c2a336fb4670209,
        ),
        (
            crate::kernel::Target::Sm121a,
            96,
            4,
            false,
            0x030ce4463f2c691d,
        ),
        (
            crate::kernel::Target::Sm121a,
            112,
            4,
            false,
            0x1f8048c1b9609392,
        ),
        (
            crate::kernel::Target::Sm121a,
            128,
            4,
            false,
            0x8043e249f5c26e1f,
        ),
        (
            crate::kernel::Target::Sm121a,
            144,
            4,
            false,
            0x69239dc8b30586ba,
        ),
        (
            crate::kernel::Target::Sm121a,
            160,
            4,
            false,
            0x7022035fe3ad575f,
        ),
        (
            crate::kernel::Target::Sm121a,
            192,
            4,
            false,
            0x41f6b6148328def5,
        ),
        (
            crate::kernel::Target::Sm121a,
            224,
            4,
            false,
            0x88f43f289b55d75a,
        ),
        (
            crate::kernel::Target::Sm121a,
            256,
            4,
            false,
            0xe22732d8be760c57,
        ),
        (
            crate::kernel::Target::Sm121a,
            64,
            2,
            true,
            0x95e48c132b817438,
        ),
        (
            crate::kernel::Target::Sm121a,
            80,
            2,
            true,
            0x8d6ae612f921a304,
        ),
        (
            crate::kernel::Target::Sm121a,
            96,
            2,
            true,
            0x9fd7b53683ad5ede,
        ),
        (
            crate::kernel::Target::Sm121a,
            112,
            2,
            true,
            0x703cce3c837de21b,
        ),
        (
            crate::kernel::Target::Sm121a,
            128,
            2,
            true,
            0xcf413a387a509038,
        ),
        (
            crate::kernel::Target::Sm121a,
            144,
            2,
            true,
            0x270c4c7749c1dcda,
        ),
        (
            crate::kernel::Target::Sm121a,
            160,
            2,
            true,
            0x7ca0df2220db4d18,
        ),
        (
            crate::kernel::Target::Sm121a,
            192,
            2,
            true,
            0x2c0c0563acad2bc8,
        ),
        (
            crate::kernel::Target::Sm121a,
            224,
            2,
            true,
            0x77ee8a677c519d67,
        ),
        (
            crate::kernel::Target::Sm121a,
            256,
            2,
            true,
            0x32ae69f3af1f0dda,
        ),
        (
            crate::kernel::Target::Sm121a,
            64,
            4,
            true,
            0xb532a3a19a854c8b,
        ),
        (
            crate::kernel::Target::Sm121a,
            80,
            4,
            true,
            0x1e2edd2299ef3e6f,
        ),
        (
            crate::kernel::Target::Sm121a,
            96,
            4,
            true,
            0xce27a8d46a15a5b8,
        ),
        (
            crate::kernel::Target::Sm121a,
            112,
            4,
            true,
            0x5fa603539bf18a0f,
        ),
        (
            crate::kernel::Target::Sm121a,
            128,
            4,
            true,
            0xd8109165bfd1352a,
        ),
        (
            crate::kernel::Target::Sm121a,
            144,
            4,
            true,
            0xbb80b625b0fc8476,
        ),
        (
            crate::kernel::Target::Sm121a,
            160,
            4,
            true,
            0x76cb23e1b9e64498,
        ),
        (
            crate::kernel::Target::Sm121a,
            192,
            4,
            true,
            0x3397c6dddac1fc4b,
        ),
        (
            crate::kernel::Target::Sm121a,
            224,
            4,
            true,
            0xac3b85578fe2ca56,
        ),
        (
            crate::kernel::Target::Sm121a,
            256,
            4,
            true,
            0xcd57a3c962e2ed46,
        ),
        (
            crate::kernel::Target::Sm121a,
            64,
            8,
            true,
            0xceacedb40467783a,
        ),
        (
            crate::kernel::Target::Sm121a,
            80,
            8,
            true,
            0xb2ab3539f1fbd8f2,
        ),
        (
            crate::kernel::Target::Sm121a,
            96,
            8,
            true,
            0xaa4dab7d708257ec,
        ),
        (
            crate::kernel::Target::Sm121a,
            112,
            8,
            true,
            0x24d0a20faa0cd0c8,
        ),
        (
            crate::kernel::Target::Sm121a,
            128,
            8,
            true,
            0x59b9c56dd7c5db41,
        ),
        (
            crate::kernel::Target::Sm121a,
            144,
            8,
            true,
            0x45fba3d9d8372e07,
        ),
        (
            crate::kernel::Target::Sm121a,
            160,
            8,
            true,
            0x41c054bf2a4cb04b,
        ),
        (
            crate::kernel::Target::Sm121a,
            192,
            8,
            true,
            0x4c4aa2ef09c1a3b4,
        ),
        (
            crate::kernel::Target::Sm121a,
            224,
            8,
            true,
            0x4c1139d63f480f70,
        ),
        (
            crate::kernel::Target::Sm121a,
            256,
            8,
            true,
            0x1deedc741756501b,
        ),
        (
            crate::kernel::Target::Sm121a,
            64,
            8,
            false,
            0x618d103b69adfbea,
        ),
        (
            crate::kernel::Target::Sm121a,
            80,
            8,
            false,
            0xdb7ddcef12a4789b,
        ),
        (
            crate::kernel::Target::Sm121a,
            96,
            8,
            false,
            0x603561d2e6fc48c7,
        ),
        (
            crate::kernel::Target::Sm121a,
            112,
            8,
            false,
            0xe7e16d774453369d,
        ),
        (
            crate::kernel::Target::Sm121a,
            128,
            8,
            false,
            0x53fd39094031a0fd,
        ),
        (
            crate::kernel::Target::Sm121a,
            144,
            8,
            false,
            0x882645279188f66a,
        ),
        (
            crate::kernel::Target::Sm121a,
            160,
            8,
            false,
            0xbc3467e5db91df4a,
        ),
        (
            crate::kernel::Target::Sm121a,
            192,
            8,
            false,
            0xcc8d87c583b38a82,
        ),
        (
            crate::kernel::Target::Sm121a,
            224,
            8,
            false,
            0xcb4a1f33c44ea80f,
        ),
        (
            crate::kernel::Target::Sm121a,
            256,
            8,
            false,
            0xce45fe91bbd13ac5,
        ),
    ];

    fn check(head_dim: u32, kv_heads: u32, e4m3: bool, accumulate: Option<AttentionAccumulate>) {
        check_with(head_dim, kv_heads, e4m3, accumulate, false);
    }

    /// The order fixture; with `overflow` the pools hold keys and queries whose scores exceed the half range
    /// (`Q K^T` = 64 * 8 * 200 and more), every key equal and every value 3, so the saturating reference is exact: every
    /// score saturates to the same value, every probability is one and every output element is `3 * len * (1 / len)` in f32.
    fn check_with(
        head_dim: u32,
        kv_heads: u32,
        e4m3: bool,
        accumulate: Option<AttentionAccumulate>,
        overflow: bool,
    ) {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let t = crate::engine::target_of(&card).expect("a served card");
        let q_heads = 16u32;
        let bp = CUDA_POOL_BLOCK_POSITIONS;
        let base = crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split_positions(
            t, kv_heads,
        );
        let per_seat = 128u32;
        // one seat short of the first doubling of the split, one whose tile crosses a doubling of the architecture's cap
        // of splits (cap * base), one past it
        let cap =
            crate::emitter::kernels::paged_flash_decode::paged_flash_decode_max_splits(t, kv_heads)
                .min(48);
        let firsts = [3 * base + 5, cap * base - 60, (cap + 1) * base + 5];
        let seats = firsts.len() as u32;
        let m = seats * per_seat;
        let longest = firsts[2] + per_seat;
        let max_blocks = longest.div_ceil(bp) as usize;
        let limits = EngineLimits {
            seats: seats as usize,
            pool_blocks: seats as usize * max_blocks,
            max_blocks,
            max_rows: m as usize,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: accumulate,
        };
        let plan = flash_decode_plan(t, head_dim, q_heads, kv_heads, &limits).expect("a plan");
        let a = plan.accumulate;
        let mut keep = Vec::new();
        let mut load = |k: Result<PtxKernel, EmitError>| {
            load_kernel(&card, k.expect("builds"), &mut keep).expect("loads")
        };
        let (decode, tiles) = if e4m3 {
            (
                load(paged_flash_decode_split_e4m3(t, head_dim, plan.accumulate)),
                load(paged_flash_prompt_split_e4m3(
                    t,
                    head_dim,
                    plan.accumulate,
                    CodePowers::of_layer(1.0 / (head_dim as f32).sqrt(), 0.006),
                )),
            )
        } else {
            (
                load(paged_flash_decode_split_f16(t, head_dim, plan.accumulate)),
                load(paged_flash_prompt_split_f16(t, head_dim, plan.accumulate)),
            )
        };
        let combine = load(paged_flash_combine_f32(t, head_dim, plan.accumulate));
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ u64::from(head_dim) << 8 ^ u64::from(kv_heads));
        let pool_elems = seats as usize * max_blocks * (kv_heads * bp * head_dim) as usize;
        let half_bytes = |rng: &mut Rng, scale: f32| -> Vec<u8> {
            (0..pool_elems)
                .flat_map(|_| half(rng.unit() * scale).to_le_bytes())
                .collect()
        };
        // an E4M3 pool: a code an element (never the NaN code), read under the layer's static scales below
        let code_bytes = |rng: &mut Rng| -> Vec<u8> {
            (0..pool_elems)
                .map(|_| {
                    let code = ((rng.unit() * 127.0) as i32 & 0xff) as u8;
                    if code & 0x7f == 0x7f { 0x3f } else { code }
                })
                .collect()
        };
        // the layer's static key and value scales, the launches' last words under `e4m3`
        let cache_tail: Vec<Arg<'static>> = if e4m3 {
            vec![Arg::U32(0.006f32.to_bits()), Arg::U32(0.003f32.to_bits())]
        } else {
            Vec::new()
        };
        let (k_pool, v_pool) = if overflow {
            let constant = |value: f32| -> Vec<u8> {
                (0..pool_elems)
                    .flat_map(|_| half(value).to_le_bytes())
                    .collect()
            };
            (up(&constant(200.0)), up(&constant(3.0)))
        } else if e4m3 {
            (up(&code_bytes(&mut rng)), up(&code_bytes(&mut rng)))
        } else {
            (
                up(&half_bytes(&mut rng, 2.0)),
                up(&half_bytes(&mut rng, 1.0)),
            )
        };
        let width = (q_heads * head_dim) as usize;
        let q = up(&(0..m as usize * width)
            .flat_map(|_| {
                let value = rng.unit() * 3.0;
                (if overflow { 8.0 } else { value }).to_le_bytes()
            })
            .collect::<Vec<u8>>());
        let table = up(&(0..m)
            .flat_map(|r| {
                let seat = r / per_seat;
                (0..max_blocks as u32)
                    .flat_map(move |b| (seat * max_blocks as u32 + b).to_le_bytes())
            })
            .collect::<Vec<u8>>());
        let lens = up(&(0..m)
            .flat_map(|r| (firsts[(r / per_seat) as usize] + r % per_seat + 1).to_le_bytes())
            .collect::<Vec<u8>>());
        let work_floats =
            split_workspace_floats(plan.rows as usize, q_heads, head_dim, plan.splits, a).max(
                prompt_workspace_floats(head_dim, prompt_tile_splits(head_dim, plan.splits, a), a),
            );
        let work = card.alloc(work_floats * 4).expect("workspace");
        let out_batch = card.alloc(m as usize * width * 4).expect("out");
        let out_solo = card.alloc(m as usize * width * 4).expect("out");
        let out_tile = card.alloc(m as usize * width * 4).expect("out");
        let scale = 1.0 / (head_dim as f32).sqrt();
        let decode_rows = |out: &crate::driver::DeviceBuffer, from: u32, to: u32, chunk: u32| {
            let mut first = from;
            while first < to {
                let count = (to - first).min(chunk);
                let (r, n) = (first as usize, count as usize);
                let v_q = q.view(r * width * 4, n * width * 4).unwrap();
                let v_table = table.view(r * max_blocks * 4, n * max_blocks * 4).unwrap();
                let v_len = lens.view(r * 4, n * 4).unwrap();
                let v_out = out.view(r * width * 4, n * width * 4).unwrap();
                let fc = paged_flash_decode_launch_config(count, kv_heads, plan.splits).unwrap();
                let mut args = vec![
                    Arg::View(&v_q),
                    Arg::Ptr(&k_pool),
                    Arg::Ptr(&v_pool),
                    Arg::View(&v_table),
                    Arg::View(&v_len),
                    Arg::Ptr(&work),
                    Arg::U32(q_heads),
                    Arg::U32(kv_heads),
                    Arg::U32(max_blocks as u32),
                    Arg::U32(1),
                    Arg::U32(plan.splits),
                    Arg::U32(plan.split),
                    Arg::U32(0),
                    Arg::U32(scale.to_bits()),
                    Arg::U64(0),
                    Arg::U64(0),
                    Arg::U32(u32::MAX),
                ];
                args.extend(cache_tail.iter().cloned());
                decode.launch(fc.grid, fc.block, 0, &args, None).unwrap();
                let cc = paged_flash_combine_launch_config(count, q_heads, head_dim).unwrap();
                combine
                    .launch(
                        cc.grid,
                        cc.block,
                        0,
                        &[
                            Arg::Ptr(&work),
                            Arg::View(&v_len),
                            Arg::View(&v_out),
                            Arg::U32(q_heads),
                            Arg::U32(plan.splits),
                            Arg::U32(plan.split),
                            Arg::U32(0),
                            Arg::U32(0),
                            Arg::U32(q_heads),
                        ],
                        None,
                    )
                    .unwrap();
                card.synchronize().unwrap();
                first += count;
            }
        };
        // the decode attention in batches, then every row alone
        decode_rows(&out_batch, 0, m, plan.rows);
        decode_rows(&out_solo, 0, m, 1);
        // the engine's prompt pass: tiles where the planner cuts them, rows where it does not
        let mut tiled = 0;
        for run in prompt_runs(
            t,
            per_seat,
            &firsts,
            kv_heads,
            (head_dim, a),
            (0, None, None),
            work_floats,
        ) {
            match run {
                PromptAttentionRun::Rows { first_row, rows } => {
                    decode_rows(&out_tile, first_row, first_row + rows, plan.rows);
                }
                PromptAttentionRun::Tiles {
                    first_tile,
                    tiles: count,
                    first_row,
                    rows,
                    splits,
                    split,
                    ..
                } => {
                    tiled += rows;
                    let span = PromptSplitSpan {
                        first: 0,
                        count: splits,
                        splits,
                        split,
                    };
                    let launch = paged_flash_split_launch_config(
                        m,
                        per_seat,
                        q_heads,
                        head_dim,
                        span,
                        prompt_walk(t, head_dim),
                    )
                    .unwrap();
                    let mut fc = launch
                        .over_elements(head_dim, if e4m3 { 1 } else { 2 })
                        .config;
                    fc.grid[1] = count;
                    let group =
                        prompt_head_group(t, rows, splits, q_heads, head_dim, a, work_floats);
                    for head_first in (0..q_heads).step_by(group as usize) {
                        let heads = group.min(q_heads - head_first);
                        fc.grid[0] = heads;
                        let mut args = vec![
                            Arg::Ptr(&q),
                            Arg::Ptr(&k_pool),
                            Arg::Ptr(&v_pool),
                            Arg::Ptr(&table),
                            Arg::Ptr(&lens),
                            Arg::Ptr(&work),
                            Arg::U32(q_heads),
                            Arg::U32(kv_heads),
                            Arg::U32(max_blocks as u32),
                            Arg::U32(per_seat),
                            Arg::U32(splits),
                            Arg::U32(split),
                            Arg::U32(0u32.wrapping_sub(first_row)),
                            Arg::U32(scale.to_bits()),
                            Arg::U32(first_tile),
                            Arg::U32(head_first),
                            Arg::U32(heads),
                            Arg::U32(0),
                            Arg::U32(launch.walk),
                            Arg::U32(launch.walkers),
                        ];
                        args.extend(cache_tail.iter().cloned());
                        tiles
                            .launch(fc.grid, fc.block, fc.dynamic_shared_bytes, &args, None)
                            .unwrap();
                        let v_len = lens
                            .view(first_row as usize * 4, rows as usize * 4)
                            .unwrap();
                        let v_out = out_tile
                            .view(first_row as usize * width * 4, rows as usize * width * 4)
                            .unwrap();
                        let cc = paged_flash_combine_launch_config(rows, heads, head_dim).unwrap();
                        combine
                            .launch(
                                cc.grid,
                                cc.block,
                                0,
                                &[
                                    Arg::Ptr(&work),
                                    Arg::View(&v_len),
                                    Arg::View(&v_out),
                                    Arg::U32(q_heads),
                                    Arg::U32(splits),
                                    Arg::U32(split),
                                    Arg::U32(0),
                                    Arg::U32(head_first),
                                    Arg::U32(heads),
                                ],
                                None,
                            )
                            .unwrap();
                    }
                    card.synchronize().unwrap();
                }
            }
        }
        assert!(
            tiled > 0,
            "d{head_dim} kv{kv_heads}: no row ran through the tile kernel"
        );
        let read = |b: &crate::driver::DeviceBuffer| {
            let mut bytes = vec![0u8; m as usize * width * 4];
            b.read(&mut bytes).unwrap();
            bytes
        };
        let (batch, solo, tile) = (read(&out_batch), read(&out_solo), read(&out_tile));
        assert!(
            batch.iter().any(|&byte| byte != 0),
            "d{head_dim} kv{kv_heads}: the decode attention answered nothing"
        );
        if overflow {
            // The saturating reference, in the combine's own f32 operations: every score of a row is the same saturated
            // value, so every probability is one, the row's numerator is 3 * len (exact in f32 and in the half
            // accumulators of any split) and its denominator len; the combine multiplies by the correctly rounded
            // reciprocal (`rcp.rn`), which is the reference below (IEEE f32 round to nearest even, as the card).
            for (name, bytes) in [("batch", &batch), ("solo", &solo), ("tile", &tile)] {
                #[allow(clippy::chunks_exact_to_as_chunks)]
                // as_chunks is newer than the workspace's rustc
                for (i, word) in bytes.chunks_exact(4).enumerate() {
                    let row = (i / width) as u32;
                    let len = (firsts[(row / per_seat) as usize] + row % per_seat + 1) as f32;
                    let reference = (3.0 * len) * (1.0 / len);
                    let value = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                    assert!(
                        value.is_finite(),
                        "d{head_dim} kv{kv_heads} {name}: element {i} is {value}"
                    );
                    assert_eq!(
                        value.to_bits(),
                        reference.to_bits(),
                        "d{head_dim} kv{kv_heads} {name}: element {i} (row {row}, {len} keys) is {value}, the saturating reference is {reference}"
                    );
                }
            }
            return;
        }
        // The batch's bits against the table of the architecture (FNV-1a of the output bytes): a change of the split,
        // the key tile or an accumulation order moves them. Fixed fixtures, synthetic pools (a guard of the order, not of
        // the model); an architecture without a table here is held to the equalities below only.
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &byte in &batch {
            h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
        eprintln!(
            "ORDERDIGEST d{head_dim} kv{kv_heads} e4m3={e4m3} acc={:?} {h:016x}",
            plan.accumulate
        );
        // an architecture the table holds has a row for every case it runs: a missing row fails (its digest is the
        // ORDERDIGEST line above, pinned on that architecture's card), never passes unguarded
        if accumulate.is_none() && EXPECTED_DIGESTS.iter().any(|row| row.0 == t) {
            let expected = EXPECTED_DIGESTS
                .iter()
                .find(|&&(target, d, kv, e, _)| {
                    target == t && d == head_dim && kv == kv_heads && e == e4m3
                })
                .map(|row| row.4);
            assert_eq!(
                Some(h),
                expected,
                "d{head_dim} kv{kv_heads} e4m3={e4m3}: the output bits moved from the table, or the table holds no row"
            );
        }
        if t == crate::kernel::Target::Sm86 && accumulate == Some(AttentionAccumulate::F32) {
            let expected = EXPLICIT_F32_DIGESTS_SM86
                .iter()
                .find(|&&(d, kv, e, _)| d == head_dim && kv == kv_heads && e == e4m3)
                .map(|row| row.3);
            assert_eq!(
                Some(h),
                expected,
                "d{head_dim} kv{kv_heads} e4m3={e4m3}: the f32 output bits moved, or the table holds no row"
            );
        }
        let first_difference = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
        assert_eq!(
            first_difference(&batch, &solo),
            None,
            "d{head_dim} kv{kv_heads}: a decode row differs from itself alone"
        );
        let at = first_difference(&batch, &tile);
        assert_eq!(
            at.map(|i| i / (width * 4)),
            None,
            "d{head_dim} kv{kv_heads}: a prompt-tile row differs from the decode attention of its length"
        );
    }

    /// Every width is checked; the widths that fail are named together.
    fn every_width(kv_heads: u32, e4m3: bool, accumulate: Option<AttentionAccumulate>) {
        let failed: Vec<u32> = [64, 80, 96, 112, 128, 144, 160, 192, 224, 256]
            .into_iter()
            .filter(|&head_dim| {
                std::panic::catch_unwind(|| check(head_dim, kv_heads, e4m3, accumulate)).is_err()
            })
            .collect();
        assert!(
            failed.is_empty(),
            "kv{kv_heads}: widths that fail: {failed:?}"
        );
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_flash_attention_has_one_order_at_every_head_width_over_two_key_heads() {
        every_width(2, false, None);
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_e4m3_flash_attention_has_one_order_at_every_head_width_over_two_key_heads() {
        every_width(2, true, None);
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_flash_attention_has_one_order_at_every_head_width_over_four_key_heads() {
        every_width(4, false, None);
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_e4m3_flash_attention_has_one_order_at_every_head_width_over_four_key_heads() {
        every_width(4, true, None);
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_flash_attention_has_one_order_at_every_head_width_over_eight_key_heads() {
        every_width(8, false, None);
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_e4m3_flash_attention_has_one_order_at_every_head_width_over_eight_key_heads() {
        every_width(8, true, None);
    }

    /// The exact accumulation a plan can ask for keeps the one order too.
    /// **Scores past the half range saturate, they never become NaN**: queries of 8 against keys of 200 overflow the half
    /// accumulators of `Q K^T` within three of the sixteen-wide steps at every head width; the decode and tile kernels both
    /// answer the saturating reference (`3 * len * (1 / len)` in f32, no NaN) for a batch, every row alone and the planner's tiles, and the
    /// single-precision kernels agree on it.
    #[test]
    #[ignore = "opens card 0"]
    fn scores_past_the_half_range_saturate_and_never_become_nan() {
        for accumulate in [
            Some(AttentionAccumulate::F16),
            Some(AttentionAccumulate::F32),
        ] {
            let failed: Vec<u32> = [64, 80, 96, 112, 128, 144, 160, 192, 224, 256]
                .into_iter()
                .filter(|&head_dim| {
                    std::panic::catch_unwind(|| check_with(head_dim, 8, false, accumulate, true))
                        .is_err()
                })
                .collect();
            assert!(
                failed.is_empty(),
                "{accumulate:?}: widths that fail: {failed:?}"
            );
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_single_precision_accumulation_has_one_order_over_eight_key_heads() {
        every_width(8, false, Some(AttentionAccumulate::F32));
        every_width(8, true, Some(AttentionAccumulate::F32));
    }

    /// The half-precision accumulation asked for explicitly has the architecture's one order too.
    #[test]
    #[ignore = "opens card 0"]
    fn the_half_precision_accumulation_has_one_order_over_four_key_heads() {
        every_width(4, false, Some(AttentionAccumulate::F16));
        every_width(4, true, Some(AttentionAccumulate::F16));
    }

    /// How the windowed fixture launches its prompt pass's tile runs.
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Walk {
        /// As the engine: each run from its `first_split` ([`prompt_runs`] under the window), its records from there.
        Bounded,
        /// Every run from split 0 with every split's records, cut as without a window: the launch before the bound.
        Whole,
        /// The mutation: each run one split past its `first_split` (at most its last split), its records from there.
        Late,
        /// As the engine, every tile of a run launched alone, one head a launch: the launches of one head-tile a bound
        /// of 12 MiB of records in flight gave a head of 512 at 64 splits.
        Apart,
    }

    /// The windowed fixture's seats (their prompt chunks' first positions, `per_seat` rows each), walk and records:
    /// `records` names the records' columns the kernels are built with in place of the accumulation's own
    /// ([`RecordColumns::of`]), and then the fixture also runs the gated and the quantised combine over the decode
    /// attention's records where they are built (no window, no E4M3 pool, heads below 512).
    /// `splits_a_block` names the most splits a block of the tile kernel walks in place of the architecture's rule
    /// ([`prompt_walk`]), and then the fixture keeps every tile launch's records ([`Windowed::records`]); `walkers` names
    /// the blocks of a launch that walk them in place of the engine's spread over the card ([`PromptSplitLaunch::spread`]).
    #[derive(Clone, Copy)]
    struct Layout {
        firsts: &'static [u32],
        per_seat: u32,
        walk: Walk,
        records: Option<RecordColumns>,
        splits_a_block: Option<u32>,
        walkers: Option<u32>,
        place: Option<Place>,
        /// **A host store read in place** (windowed kernels only): every other block of the table, from its second, is
        /// copied into a mapped host store at a slot of its own and the table names the store's id, the block left in the
        /// pool NaN, so a read of the pool's copy reaches an output.
        store: Store,
    }

    /// Where the fixture's odd blocks lie ([`Layout::store`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Store {
        /// Every block in the pool.
        Pool,
        /// The odd blocks in a mapped host store, read in place by every kernel.
        InPlace,
        /// The odd blocks in the mapped host store and (the layer's key heads alone, `tier_pitch` of the windowed
        /// prompt tiles) in a staging buffer on the card at the same slot: the decode attention reads the store in place,
        /// the prompt tiles a split a launch out of the staging buffer (`tenta_pool_runtime::staged_pass`'s parts), their
        /// records in the run's slots (`records_from`).
        Staged,
    }

    /// A layer's place in the windowed kernels' position-major pool: `pitch` elements a position, the layer's key heads
    /// from element `offset`, every other element of a row another layer's finite halves (a read outside the place moves
    /// a row's bits). `None` in [`Layout::place`]: the layer's heads from element 64 of rows 128 elements wider than the
    /// layer, an infinity in every other element (a read outside the place makes its head NaN).
    #[derive(Clone, Copy, Debug)]
    struct Place {
        pitch: u32,
        offset: u32,
    }

    /// Three seats of 128 prompt rows from positions 0, 300 and 2,000, the engine's walk.
    const THREE_SEATS: Layout = Layout {
        firsts: &[0, 300, 2000],
        per_seat: 128,
        walk: Walk::Bounded,
        records: None,
        splits_a_block: None,
        walkers: None,
        place: None,
        store: Store::Pool,
    };

    /// The outputs of the windowed fixture and what the reference needs of it.
    struct Windowed {
        batch: Vec<f32>,
        solo: Vec<f32>,
        tile: Vec<f32>,
        /// The first split of each tile run as launched, the blocks the tile launches held and each tile launch's heads,
        /// tiles and splits (its grid's third axis is the splits over the splits a block walks).
        first_splits: Vec<u32>,
        tile_blocks: u64,
        launches: Vec<[u32; 3]>,
        /// The one-kernel prompt attention's rows (`paged_flash_prompt_f16`), run only without a window.
        whole: Vec<f32>,
        /// The gated and the quantised combine of the decode attention's batch (codes, then block scales, then block
        /// sums), run only where [`Layout::records`] names the columns and the kernels are built; empty otherwise.
        gated: Vec<f32>,
        quantised: Vec<u8>,
        /// Rows of the prompt pass that ran through the tile kernel.
        tiled: u32,
        /// Where [`Layout::splits_a_block`] names the walk, each tile launch's records as it wrote them, in launch order:
        /// the workspace is set to `0xff` before the launch and read back after it, before its combine and the next
        /// launch. The bytes of the launch's records (its rows, heads and records a (row, head), a record no block wrote
        /// keeping `0xff`), and whether every byte of the workspace past them kept `0xff`. Empty otherwise.
        records: Vec<(Vec<u8>, bool)>,
        /// Bytes of one record (`m`, `l`, two spare and the output's columns).
        record_bytes: usize,
        lens: Vec<u32>,
        q: Vec<f32>,
        keys: Vec<u16>,
        values: Vec<u16>,
        max_blocks: usize,
    }

    /// What the fixture's pool holds past its random halves.
    #[derive(Clone, Copy, PartialEq)]
    enum Poison {
        Clean,
        /// An infinity in element 3 of key head 0 at the third seat's position 2,010.
        InfiniteKey,
        /// Every value of the third seat's blocks NaN.
        ThirdSeatValues,
        /// Every key and value of a seat's blocks at or past its last row's length, as an earlier request leaves them in
        /// a block the pool hands on: half keys `+inf` and NaN by turns and half values NaN; in an E4M3 pool the values'
        /// codes and scales NaN, the keys' scales `+inf` and every other position's codes NaN.
        PastTheSeats,
        /// Every value of the pool 60,000 (the NaN halves below a window kept): the half accumulators of `P V` overflow to
        /// infinities (and NaN where a rescale by zero meets one), which the saturating kernels clamp to the half range
        /// and the exact ones keep.
        LargeValues,
        /// The pool's keys and values drawn as E4M3 codes (a key's code that of 16 times the key, exponent fields below
        /// 12 for the keys and 8 for the values, one NaN key code at the second seat's first row's position, the NaN
        /// value codes of [`Poison::MaskedValue`]) and held as the halves they widen to: the half kernels over the
        /// numbers the FP8 kernels read.
        CodesHalf,
        /// [`Poison::CodesHalf`]'s draws, the pool holding the codes, a byte an element, read by the `_fp8` kernels.
        Codes,
        /// Every value of every key head NaN at the third seat's position 2,045 (its 46th row's): its rows from the 46th
        /// see it, the 45 before leave it out, and a stack or a prompt tile holds both. [`Poison::CodesHalf`] and
        /// [`Poison::Codes`] hold it too, as the NaN value code.
        MaskedValue,
    }

    /// The E4M3 code's value (never the NaN code).
    fn e4m3_of(code: u8) -> f32 {
        let (exp, man) = ((code >> 3) & 0xf, f32::from(code & 7));
        let magnitude = if exp == 0 {
            man / 8.0 * 2f32.powi(-6)
        } else {
            (1.0 + man / 8.0) * 2f32.powi(i32::from(exp) - 7)
        };
        if code & 0x80 != 0 {
            -magnitude
        } else {
            magnitude
        }
    }

    /// The half's value.
    fn widen(h: u16) -> f64 {
        let (sign, exp, man) = (h >> 15, (h >> 10) & 0x1f, f64::from(h & 0x3ff));
        let magnitude = match exp {
            0 => man * 2f64.powi(-24),
            31 => f64::INFINITY,
            _ => (1.0 + man / 1024.0) * 2f64.powi(i32::from(exp) - 15),
        };
        if sign == 1 { -magnitude } else { magnitude }
    }

    /// The seats of `layout` (three seats of 128 prompt rows from positions 0, 300 and 2,000 in [`THREE_SEATS`]) through
    /// the split attention: the decode kernel in batches and every row alone, and the prompt pass as the engine cuts it
    /// (or as `layout.walk` names). `window` `None` runs the kernels without a
    /// window; `Some(w)` the windowed kernels at `w`, the pool blocks wholly below each seat's first row's first visible
    /// position filled with NaN keys and values (a read of one would reach an output); `poison` adds its non-finite
    /// halves. `e4m3` runs the E4M3 pool's kernels (no window) over a pool of random codes, poisoned only by
    /// [`Poison::PastTheSeats`].
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn windowed(
        head_dim: u32,
        q_heads: u32,
        kv_heads: u32,
        window: Option<u32>,
        accumulate: Option<AttentionAccumulate>,
        e4m3: bool,
        poison: Poison,
        layout: Layout,
    ) -> Windowed {
        windowed_at(
            None,
            (head_dim, q_heads, kv_heads, window),
            accumulate,
            e4m3,
            poison,
            layout,
        )
    }

    /// [`windowed`] with kernels built for `target` (the card's own where `None`; a lower target's text is compiled by
    /// the driver's JIT on the card).
    fn windowed_at(
        target: Option<Target>,
        (head_dim, q_heads, kv_heads, window): (u32, u32, u32, Option<u32>),
        accumulate: Option<AttentionAccumulate>,
        e4m3: bool,
        poison: Poison,
        layout: Layout,
    ) -> Windowed {
        assert!(
            !e4m3 || (window.is_none() && matches!(poison, Poison::Clean | Poison::PastTheSeats)),
            "an E4M3 pool is run without a window, clean or past the seats"
        );
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let t = target.unwrap_or_else(|| crate::engine::target_of(&card).expect("a served card"));
        let bp = CUDA_POOL_BLOCK_POSITIONS;
        let (firsts, per_seat) = (layout.firsts, layout.per_seat);
        assert!(
            poison == Poison::Clean || firsts == THREE_SEATS.firsts,
            "a poisoned pool names the three seats' positions"
        );
        let seats = firsts.len() as u32;
        let m = seats * per_seat;
        let longest = firsts.iter().max().copied().unwrap_or(0) + per_seat;
        let max_blocks = longest.div_ceil(bp) as usize;
        let limits = EngineLimits {
            seats: seats as usize,
            pool_blocks: seats as usize * max_blocks,
            max_blocks,
            max_rows: m as usize,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: accumulate,
        };
        let plan = flash_decode_plan(t, head_dim, q_heads, kv_heads, &limits).expect("a plan");
        // the records' columns, and the accumulation whose rule gives them: a launch's heads and rows are sized by it, the
        // workspace (as the engine's) in records of `f32` columns
        let columns = layout.records.unwrap_or(RecordColumns::of(plan.accumulate));
        let sized = match columns {
            RecordColumns::F32 => AttentionAccumulate::F32,
            RecordColumns::Half => AttentionAccumulate::F16,
        };
        let mut keep = Vec::new();
        let mut load = |k: Result<PtxKernel, EmitError>| {
            load_kernel(&card, k.expect("builds"), &mut keep).expect("loads")
        };
        let windowed_pool = window.is_some();
        let codes = poison == Poison::Codes;
        let code_draws = codes || poison == Poison::CodesHalf;
        assert!(
            !code_draws
                || (windowed_pool
                    && !e4m3
                    && layout.store == Store::Pool
                    && columns == RecordColumns::of(plan.accumulate)),
            "a pool of codes is a windowed pool, its records its accumulation's"
        );
        let (decode, tiles, combine) = (
            load(if codes {
                crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split_windowed_fp8(
                    t,
                    head_dim,
                    plan.accumulate,
                )
            } else {
                crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split(
                    t,
                    head_dim,
                    e4m3,
                    plan.accumulate,
                    windowed_pool,
                    columns,
                    false,
                )
            }),
            load(if codes {
                super::paged_flash_prompt_split_windowed_fp8(t, head_dim, plan.accumulate)
            } else {
                paged_flash_split(
                    t,
                    head_dim,
                    e4m3,
                    plan.accumulate,
                    windowed_pool,
                    columns,
                    None,
                )
            }),
            load(combine_kernel(
                t,
                head_dim,
                CombineOutput::Plain,
                windowed_pool,
                columns,
            )),
        );
        // the gated and the quantised combine over the same records, where the test names the columns
        let extra = (layout.records.is_some()
            && !windowed_pool
            && !e4m3
            && head_dim != PAGED_FLASH_WIDE_HEAD)
            .then(|| {
                (
                    load(combine_kernel(
                        t,
                        head_dim,
                        CombineOutput::Gated,
                        false,
                        columns,
                    )),
                    head_dim.is_multiple_of(32).then(|| {
                        load(combine_kernel(
                            t,
                            head_dim,
                            CombineOutput::Quantised,
                            false,
                            columns,
                        ))
                    }),
                )
            });
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        // whether a seat's position lies at or past its last row's length
        let past = |seat: usize, position: usize| position >= (firsts[seat] + per_seat) as usize;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ u64::from(head_dim) << 8 ^ u64::from(kv_heads));
        let block_elems = (kv_heads * bp * head_dim) as usize;
        let pool_elems = seats as usize * max_blocks * block_elems;
        let mut keys: Vec<u16> = (0..pool_elems).map(|_| half(rng.unit() * 2.0)).collect();
        let mut values: Vec<u16> = (0..pool_elems).map(|_| half(rng.unit())).collect();
        let (mut key_codes, mut value_codes) = (Vec::new(), Vec::new());
        if code_draws {
            let mut code = |below: u32| -> u8 {
                let bits = (rng.unit().abs() * 65_536.0) as u32;
                ((bits & 0x87) | ((bits >> 8) % below) << 3) as u8
            };
            key_codes = (0..pool_elems).map(|_| code(12)).collect::<Vec<u8>>();
            value_codes = (0..pool_elems).map(|_| code(8)).collect::<Vec<u8>>();
            let p = firsts[1] as usize;
            key_codes[((max_blocks + p / bp as usize) * kv_heads as usize * bp as usize
                + p % bp as usize)
                * head_dim as usize
                + 5] = 0x7f;
            keys = key_codes
                .iter()
                .map(|&c| {
                    if c == 0x7f {
                        0x7e00
                    } else {
                        half(e4m3_of(c) / 16.0)
                    }
                })
                .collect();
            values = value_codes.iter().map(|&c| half(e4m3_of(c))).collect();
        }
        if let Some(w) = window {
            for (seat, &first) in firsts.iter().enumerate() {
                let least = tenta_schedule::shared_kv::first_visible(
                    first as usize,
                    (w != 0).then_some(w as usize),
                );
                for block in 0..least / bp as usize {
                    let at = (seat * max_blocks + block) * block_elems;
                    keys[at..at + block_elems].fill(0x7e00);
                    values[at..at + block_elems].fill(0x7e00);
                    if code_draws {
                        key_codes[at..at + block_elems].fill(0x7f);
                        value_codes[at..at + block_elems].fill(0x7f);
                    }
                }
            }
        }
        if matches!(
            poison,
            Poison::MaskedValue | Poison::CodesHalf | Poison::Codes
        ) {
            let (d, heads) = (head_dim as usize, kv_heads as usize);
            let p = firsts[2] as usize + 45;
            let block = 2 * max_blocks + p / bp as usize;
            for head in 0..heads {
                let at = ((block * heads + head) * bp as usize + p % bp as usize) * d;
                values[at..at + d].fill(0x7e00);
                if code_draws {
                    value_codes[at..at + d].fill(0x7f);
                }
            }
        }
        if poison == Poison::ThirdSeatValues {
            let at = 2 * max_blocks * block_elems;
            values[at..at + max_blocks * block_elems].fill(0x7e00);
        }
        if poison == Poison::InfiniteKey {
            // heads of 512: a second infinity, in the second seat and the head width's second half (the odd warp's
            // scores)
            let mut infinities = vec![(2, 2010, 3)];
            if head_dim == PAGED_FLASH_WIDE_HEAD {
                infinities.push((1, 350, 259));
            }
            for (seat, at, element) in infinities {
                keys[((seat * max_blocks + at / bp as usize) * kv_heads as usize * bp as usize
                    + at % bp as usize)
                    * head_dim as usize
                    + element] = 0x7c00;
            }
        }
        if poison == Poison::LargeValues {
            let large = half(60_000.0);
            for value in values.iter_mut().filter(|value| **value != 0x7e00) {
                *value = large;
            }
        }
        if poison == Poison::PastTheSeats {
            let (d, heads) = (head_dim as usize, kv_heads as usize);
            for block in 0..seats as usize * max_blocks {
                let (seat, from) = (block / max_blocks, block % max_blocks * bp as usize);
                for slot in (0..bp as usize).filter(|&slot| past(seat, from + slot)) {
                    for head in 0..heads {
                        let at = ((block * heads + head) * bp as usize + slot) * d;
                        for i in 0..d {
                            keys[at + i] = if i % 2 == 0 { 0x7c00 } else { 0x7e00 };
                            values[at + i] = 0x7e00;
                        }
                    }
                }
            }
        }
        let bytes =
            |halves: &[u16]| -> Vec<u8> { halves.iter().flat_map(|h| h.to_le_bytes()).collect() };
        // an E4M3 pool: a code an element (never the NaN code but where a row past its seat's length is poisoned, as
        // `PastTheSeats` names it: a value row's every code and an odd slot's key codes NaN), read under the layer's static
        // scales (the same draws either way, so the other rows are the clean pool's)
        let e4m3_pool = |rng: &mut Rng, values: bool| -> Vec<u8> {
            let (d, heads) = (head_dim as usize, kv_heads as usize);
            let mut pool = Vec::with_capacity(pool_elems);
            for block in 0..seats as usize * max_blocks {
                let (seat, from) = (block / max_blocks, block % max_blocks * bp as usize);
                for _ in 0..heads {
                    for slot in 0..bp as usize {
                        let left = poison == Poison::PastTheSeats && past(seat, from + slot);
                        let nan_codes = left && (values || slot % 2 == 1);
                        for _ in 0..d {
                            let code = ((rng.unit() * 127.0) as i32 & 0xff) as u8;
                            pool.push(if nan_codes {
                                0x7f
                            } else if code & 0x7f == 0x7f {
                                0x3f
                            } else {
                                code
                            });
                        }
                    }
                }
            }
            pool
        };
        let (k_pool, v_pool) = if e4m3 {
            (
                up(&e4m3_pool(&mut rng, false)),
                up(&e4m3_pool(&mut rng, true)),
            )
        } else {
            (up(&bytes(&keys)), up(&bytes(&values)))
        };
        // The windowed kernels read a position-major pool (`tenta_pool_runtime::KvRows`): a position's row of `pitch`
        // elements, the layer's key heads side by side from element `layer_offset` and the rest of the row another
        // layer's ([`Layout::place`]). The host passes the pool's base at the layer's offset.
        let (pitch, layer_offset) = layout
            .place
            .map_or(((kv_heads * head_dim) as usize + 128, 64), |place| {
                (place.pitch as usize, place.offset as usize)
            });
        assert!(
            layer_offset + (kv_heads * head_dim) as usize <= pitch,
            "the layer's place lies in the row"
        );
        let position_major = |head_major: &[u16]| -> Vec<u16> {
            let (d, heads) = (head_dim as usize, kv_heads as usize);
            let len = seats as usize * max_blocks * bp as usize * pitch;
            let mut rows = match layout.place {
                None => vec![0x7c00u16; len],
                // another layer's finite halves (magnitudes below 1), by the element's index
                Some(_) => (0..len)
                    .map(|i| ((i as u32).wrapping_mul(0x9e37_79b9) >> 16) as u16 & 0xbbff)
                    .collect(),
            };
            for block in 0..seats as usize * max_blocks {
                for head in 0..heads {
                    for slot in 0..bp as usize {
                        let from = ((block * heads + head) * bp as usize + slot) * d;
                        let to = (block * bp as usize + slot) * pitch + layer_offset + head * d;
                        rows[to..to + d].copy_from_slice(&head_major[from..from + d]);
                    }
                }
            }
            rows
        };
        // **a host store read in place** (`layout.store`): every odd pool block lies in a mapped host store at slot
        // `id / 2`, named `tier_from + id / 2` by the table, its pool copy NaN
        assert!(
            layout.store == Store::Pool || window.is_some(),
            "a store is read by the windowed kernels"
        );
        let pool_blocks = seats * max_blocks as u32;
        let stored = |id: u32| layout.store != Store::Pool && id % 2 == 1;
        let block_halves = bp as usize * pitch;
        // a staged slot: the layer's key heads of the block's 16 positions, side by side
        let layer_halves = (kv_heads * head_dim) as usize;
        let mut store_buffers = Vec::new();
        let mut staged_buffers = Vec::new();
        let mut rows_of_side = |head_major: &[u16]| -> crate::driver::DeviceBuffer {
            let mut rows = position_major(head_major);
            if layout.store != Store::Pool {
                let slots = pool_blocks as usize / 2;
                let (mut store, address) = card
                    .alloc_pinned_mapped((slots * block_halves * 2).max(16))
                    .expect("a mapped store");
                let mut staged = vec![0x7e00u16; (slots * bp as usize * layer_halves).max(8)];
                for id in (0..pool_blocks).filter(|&id| stored(id)) {
                    let block =
                        &mut rows[id as usize * block_halves..(id as usize + 1) * block_halves];
                    store
                        .copy_in((id as usize / 2) * block_halves * 2, &bytes(block))
                        .expect("the store's slot");
                    for position in 0..bp as usize {
                        let from = position * pitch + layer_offset;
                        let to = ((id as usize / 2) * bp as usize + position) * layer_halves;
                        staged[to..to + layer_halves]
                            .copy_from_slice(&block[from..from + layer_halves]);
                    }
                    block.fill(0x7e00);
                }
                store_buffers.push((store, address));
                staged_buffers.push(up(&bytes(&staged)));
            }
            up(&bytes(&rows))
        };
        // a pool of codes: the position-major rows a byte an element, another layer's codes finite
        let code_rows = |head_major: &[u8]| -> Vec<u8> {
            let (d, heads) = (head_dim as usize, kv_heads as usize);
            let len = seats as usize * max_blocks * bp as usize * pitch;
            let mut rows: Vec<u8> = (0..len)
                .map(|i| ((i as u32).wrapping_mul(0x9e37_79b9) >> 24) as u8 & 0xb7)
                .collect();
            for block in 0..seats as usize * max_blocks {
                for head in 0..heads {
                    for slot in 0..bp as usize {
                        let from = ((block * heads + head) * bp as usize + slot) * d;
                        let to = (block * bp as usize + slot) * pitch + layer_offset + head * d;
                        rows[to..to + d].copy_from_slice(&head_major[from..from + d]);
                    }
                }
            }
            rows
        };
        let (k_rows, v_rows) = if codes {
            (up(&code_rows(&key_codes)), up(&code_rows(&value_codes)))
        } else if window.is_some() {
            (rows_of_side(&keys), rows_of_side(&values))
        } else {
            (up(&[0u8; 16]), up(&[0u8; 16]))
        };
        // the store's bases at the layer's place, and its first id (none: every entry over the pools)
        let tier: (u64, u64, u32) = match store_buffers.as_slice() {
            [(_, k_store), (_, v_store)] => (
                k_store + layer_offset as u64 * 2,
                v_store + layer_offset as u64 * 2,
                pool_blocks,
            ),
            _ => (0, 0, u32::MAX),
        };
        // what the prompt tiles read a tier slot over: the store at the pool's pitch, or the staging buffer at the layer's
        let tile_tier: (u64, u64, u32, u32) = match (layout.store, staged_buffers.as_slice()) {
            (Store::Staged, [k_staged, v_staged]) => (
                k_staged.address(),
                v_staged.address(),
                pool_blocks,
                layer_halves as u32,
            ),
            _ => (tier.0, tier.1, tier.2, pitch as u32),
        };
        // the head-major pool, or (`at`, the windowed kernels) the rows from the layer's place, `at` bytes in
        fn layer_view<'a>(
            pool: &'a crate::driver::DeviceBuffer,
            rows: &'a crate::driver::DeviceBuffer,
            at: Option<usize>,
        ) -> crate::driver::DeviceView<'a> {
            match at {
                Some(at) => rows.view(at, rows.len() - at).unwrap(),
                None => pool.view(0, pool.len()).unwrap(),
            }
        }
        let at = window.map(|_| layer_offset * if codes { 1 } else { 2 });
        let (k_layer, v_layer) = (
            layer_view(&k_pool, &k_rows, at),
            layer_view(&v_pool, &v_rows, at),
        );
        let width = (q_heads * head_dim) as usize;
        // queries a half holds exactly (the plain builds round an `f32` query to half, the windowed builds read the
        // half query Gemma 4's head preparation rounds): both read the same values
        let q: Vec<f32> = (0..m as usize * width)
            .map(|_| widen(half(rng.unit() * 3.0)) as f32)
            .collect();
        let q_buffer = up(&if windowed_pool {
            q.iter()
                .flat_map(|v| half(*v).to_le_bytes())
                .collect::<Vec<u8>>()
        } else {
            q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()
        });
        // a windowed seat's table row begins at its lane's origin (ADR-0069 amendment of 2026-12-05, NVIDIA's form): a
        // block below its window, less one block, is dropped, and the row reads entry `(p >> 4) - origin`; the blocks
        // stay where they are, so the answers are the uncut table's
        let origin_of = |seat: u32| match window {
            Some(w) if w > 0 => (firsts[seat as usize] + 1).saturating_sub(w + bp) / bp,
            _ => 0,
        };
        let table = up(&(0..m)
            .flat_map(|r| {
                let seat = r / per_seat;
                let origin = origin_of(seat);
                (0..max_blocks as u32).flat_map(move |b| {
                    let id = seat * max_blocks as u32 + (b + origin) % max_blocks as u32;
                    let id = if stored(id) { pool_blocks + id / 2 } else { id };
                    id.to_le_bytes()
                })
            })
            .collect::<Vec<u8>>());
        let origins = up(&(0..m)
            .flat_map(|r| origin_of(r / per_seat).to_le_bytes())
            .collect::<Vec<u8>>());
        let lens: Vec<u32> = (0..m)
            .map(|r| firsts[(r / per_seat) as usize] + r % per_seat + 1)
            .collect();
        let lens_buffer = up(&lens
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>());
        let single = AttentionAccumulate::F32;
        let work_floats =
            split_workspace_floats(plan.rows as usize, q_heads, head_dim, plan.splits, single).max(
                prompt_workspace_floats(
                    head_dim,
                    prompt_tile_splits(head_dim, plan.splits, single),
                    single,
                ),
            );
        let work = card.alloc(work_floats * 4).expect("workspace");
        let outs: Vec<crate::driver::DeviceBuffer> = (0..5)
            .map(|_| card.alloc(m as usize * width * 4).expect("out"))
            .collect();
        // the gate rows of the gated combine, and the quantised rows: codes (a byte an element), block scales and block
        // sums (an `f32` a block of 32)
        let gate = up(&(0..m as usize * width)
            .flat_map(|_| rng.unit().to_le_bytes())
            .collect::<Vec<u8>>());
        let blocks = width / 32;
        let quantised: [crate::driver::DeviceBuffer; 3] = [
            card.alloc(m as usize * width).expect("codes"),
            card.alloc(m as usize * blocks * 4).expect("scales"),
            card.alloc(m as usize * blocks * 4).expect("sums"),
        ];
        let scale = 1.0 / (head_dim as f32).sqrt();
        // the arguments a windowed combine takes last: the window and the first split its records hold
        let tail = |first_split: u32| -> Vec<Arg<'static>> {
            window
                .map(|w| [Arg::U32(w), Arg::U32(first_split)])
                .into_iter()
                .flatten()
                .collect()
        };
        // the arguments a windowed attention takes last: the window, the pool's pitch and the origins from pass row `from`
        let pool_tail = |from: usize| -> Vec<Arg<'static>> {
            window
                .map(|w| {
                    [
                        Arg::U32(w),
                        Arg::U32(pitch as u32),
                        Arg::U64(origins.address() + 4 * from as u64),
                    ]
                })
                .into_iter()
                .flatten()
                .chain(
                    // the layer's static key and value scales of an E4M3 pool (whose kernels take no window)
                    e4m3.then(|| [Arg::U32(0.006f32.to_bits()), Arg::U32(0.003f32.to_bits())])
                        .into_iter()
                        .flatten(),
                )
                .collect()
        };
        let decode_rows = |out: &crate::driver::DeviceBuffer, from: u32, to: u32, chunk: u32| {
            let extras = std::ptr::eq(out, &outs[0]);
            let mut first = from;
            while first < to {
                let count = (to - first).min(chunk);
                let (r, n) = (first as usize, count as usize);
                let q_bytes = if windowed_pool { 2 } else { 4 };
                let v_q = q_buffer
                    .view(r * width * q_bytes, n * width * q_bytes)
                    .unwrap();
                let v_table = table.view(r * max_blocks * 4, n * max_blocks * 4).unwrap();
                let v_len = lens_buffer.view(r * 4, n * 4).unwrap();
                let v_out = out.view(r * width * 4, n * width * 4).unwrap();
                let fc = paged_flash_decode_launch_config(count, kv_heads, plan.splits).unwrap();
                let mut args = vec![
                    Arg::View(&v_q),
                    Arg::View(&k_layer),
                    Arg::View(&v_layer),
                    Arg::View(&v_table),
                    Arg::View(&v_len),
                    Arg::Ptr(&work),
                    Arg::U32(q_heads),
                    Arg::U32(kv_heads),
                    Arg::U32(max_blocks as u32),
                    Arg::U32(1),
                    Arg::U32(plan.splits),
                    Arg::U32(plan.split),
                    Arg::U32(0),
                    Arg::U32(scale.to_bits()),
                    Arg::U64(tier.0),
                    Arg::U64(tier.1),
                    Arg::U32(tier.2),
                ];
                args.extend(pool_tail(r));
                decode.launch(fc.grid, fc.block, 0, &args, None).unwrap();
                let cc = paged_flash_combine_launch_config(count, q_heads, head_dim).unwrap();
                let mut args = vec![
                    Arg::Ptr(&work),
                    Arg::View(&v_len),
                    Arg::View(&v_out),
                    Arg::U32(q_heads),
                    Arg::U32(plan.splits),
                    Arg::U32(plan.split),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(q_heads),
                ];
                args.extend(tail(0));
                combine.launch(cc.grid, cc.block, 0, &args, None).unwrap();
                if let Some((gated, quantise)) = extra.as_ref().filter(|_| extras) {
                    let v_gate = gate.view(r * width * 4, n * width * 4).unwrap();
                    let v_gated = outs[4].view(r * width * 4, n * width * 4).unwrap();
                    let heads = [Arg::U32(0), Arg::U32(0), Arg::U32(q_heads)];
                    let mut args = vec![
                        Arg::Ptr(&work),
                        Arg::View(&v_len),
                        Arg::View(&v_gated),
                        Arg::View(&v_gate),
                        Arg::U32(q_heads),
                        Arg::U32(plan.splits),
                        Arg::U32(plan.split),
                    ];
                    args.extend(heads.iter().cloned());
                    gated.launch(cc.grid, cc.block, 0, &args, None).unwrap();
                    if let Some(quantise) = quantise {
                        let v_codes = quantised[0].view(r * width, n * width).unwrap();
                        let v_scales = quantised[1].view(r * blocks * 4, n * blocks * 4).unwrap();
                        let v_sums = quantised[2].view(r * blocks * 4, n * blocks * 4).unwrap();
                        let mut args = vec![
                            Arg::Ptr(&work),
                            Arg::View(&v_len),
                            Arg::View(&v_codes),
                            Arg::View(&v_scales),
                            Arg::View(&v_sums),
                            Arg::U32(q_heads),
                            Arg::U32(plan.splits),
                            Arg::U32(plan.split),
                        ];
                        args.extend(heads.iter().cloned());
                        quantise.launch(cc.grid, cc.block, 0, &args, None).unwrap();
                    }
                }
                card.synchronize().unwrap();
                first += count;
            }
        };
        decode_rows(&outs[0], 0, m, plan.rows);
        decode_rows(&outs[1], 0, m, 1);
        // **the stacked decode kernel** (a windowed f16 pool under `f32` accumulators and records): each seat's rows one
        // run, in launches of the plan's rows and of five rows (a stack cut by its launch), each row's output the bits of
        // the row alone
        if window.is_some()
            && !e4m3
            && plan.accumulate == AttentionAccumulate::F32
            && columns == RecordColumns::F32
        {
            let stacked = load(if codes {
                crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split_stacked_fp8(
                    t,
                    head_dim,
                    plan.accumulate,
                )
            } else {
                crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split_stacked_f16(
                    t,
                    head_dim,
                    plan.accumulate,
                )
            });
            let runs = up(&(0..m)
                .flat_map(|r| {
                    let offset = r % per_seat;
                    (offset | (per_seat - offset) << 16).to_le_bytes()
                })
                .collect::<Vec<u8>>());
            let mut alone = vec![0u8; m as usize * width * 4];
            outs[1].read(&mut alone).unwrap();
            let out = card.alloc(m as usize * width * 4).expect("out");
            for chunk in [plan.rows, 5] {
                out.write(&vec![0xa5u8; m as usize * width * 4]).unwrap();
                let mut first = 0;
                while first < m {
                    let count = (m - first).min(chunk);
                    let (r, n) = (first as usize, count as usize);
                    let v_q = q_buffer.view(r * width * 2, n * width * 2).unwrap();
                    let v_table = table.view(r * max_blocks * 4, n * max_blocks * 4).unwrap();
                    let v_len = lens_buffer.view(r * 4, n * 4).unwrap();
                    let v_runs = runs.view(r * 4, n * 4).unwrap();
                    let v_out = out.view(r * width * 4, n * width * 4).unwrap();
                    let fc =
                        paged_flash_decode_launch_config(count, kv_heads, plan.splits).unwrap();
                    let mut args = vec![
                        Arg::View(&v_q),
                        Arg::View(&k_layer),
                        Arg::View(&v_layer),
                        Arg::View(&v_table),
                        Arg::View(&v_len),
                        Arg::Ptr(&work),
                        Arg::U32(q_heads),
                        Arg::U32(kv_heads),
                        Arg::U32(max_blocks as u32),
                        Arg::U32(1),
                        Arg::U32(plan.splits),
                        Arg::U32(plan.split),
                        Arg::U32(0),
                        Arg::U32(scale.to_bits()),
                        Arg::U64(tier.0),
                        Arg::U64(tier.1),
                        Arg::U32(tier.2),
                    ];
                    args.extend(pool_tail(r));
                    args.push(Arg::View(&v_runs));
                    stacked.launch(fc.grid, fc.block, 0, &args, None).unwrap();
                    let cc = paged_flash_combine_launch_config(count, q_heads, head_dim).unwrap();
                    let mut args = vec![
                        Arg::Ptr(&work),
                        Arg::View(&v_len),
                        Arg::View(&v_out),
                        Arg::U32(q_heads),
                        Arg::U32(plan.splits),
                        Arg::U32(plan.split),
                        Arg::U32(0),
                        Arg::U32(0),
                        Arg::U32(q_heads),
                    ];
                    args.extend(tail(0));
                    combine.launch(cc.grid, cc.block, 0, &args, None).unwrap();
                    card.synchronize().unwrap();
                    first += count;
                }
                let mut got = vec![0u8; m as usize * width * 4];
                out.read(&mut got).unwrap();
                for (row, len) in lens.iter().enumerate().take(m as usize) {
                    let span = row * width * 4..(row + 1) * width * 4;
                    assert!(
                        got[span.clone()] == alone[span],
                        "d{head_dim} {q_heads}/{kv_heads} window {window:?}: row {row} (length {len}) of a \
                         stacked launch of {chunk} rows against the row alone"
                    );
                }
            }
        }
        let (mut tiled, mut first_splits, mut tile_blocks) = (0, Vec::new(), 0u64);
        let (mut launches, mut records) = (Vec::new(), Vec::new());
        let cut_by = match layout.walk {
            Walk::Whole => 0,
            Walk::Bounded | Walk::Late | Walk::Apart => window.unwrap_or(0),
        };
        let tps = per_seat.div_ceil(PAGED_FLASH_ROWS);
        for run in prompt_runs(
            t,
            per_seat,
            firsts,
            kv_heads,
            (head_dim, sized),
            (cut_by, None, None),
            work_floats,
        ) {
            match run {
                PromptAttentionRun::Rows { first_row, rows } => {
                    decode_rows(&outs[2], first_row, first_row + rows, plan.rows);
                }
                PromptAttentionRun::Tiles {
                    first_tile,
                    tiles: count,
                    first_row,
                    rows,
                    splits,
                    split,
                    first_split,
                } => {
                    tiled += rows;
                    let first_split = match layout.walk {
                        Walk::Bounded | Walk::Whole | Walk::Apart => first_split,
                        Walk::Late => (first_split + 1).min(splits - 1),
                    };
                    first_splits.push(first_split);
                    let held = splits - first_split;
                    let span = PromptSplitSpan {
                        first: first_split,
                        count: held,
                        splits,
                        split,
                    };
                    let most = layout.splits_a_block.unwrap_or(prompt_walk(t, head_dim));
                    // a pool of codes, plain or scaled, is a byte an element: its launch takes the codes build's dynamic
                    // memory (heads of 144 stage their codes past 48 KiB)
                    let launch =
                        paged_flash_split_launch_config(m, per_seat, q_heads, head_dim, span, most)
                            .unwrap()
                            .over_elements(head_dim, if codes || e4m3 { 1 } else { 2 });
                    // the run's launches of tiles (first tile, tiles, first row, rows): the run, or a tile apiece
                    let (parts, group) = if layout.walk == Walk::Apart {
                        let parts = (first_tile..first_tile + count)
                            .map(|tile| {
                                let within = tile % tps * PAGED_FLASH_ROWS;
                                let rows = (per_seat - within).min(PAGED_FLASH_ROWS);
                                (tile, 1, tile / tps * per_seat + within, rows)
                            })
                            .collect::<Vec<_>>();
                        (parts, 1)
                    } else {
                        let group =
                            prompt_head_group(t, rows, held, q_heads, head_dim, sized, work_floats);
                        (vec![(first_tile, count, first_row, rows)], group)
                    };
                    // the launches' spans of splits: the run's, or (a staged store) the staged pass's parts of one
                    // split, as many a launch as the pass launches together
                    let spans: Vec<PromptSplitSpan> = if layout.store == Store::Staged {
                        let together = crate::engine::staged_reads::STAGED_PARTS_A_LAUNCH as u32;
                        (first_split..splits)
                            .step_by(together as usize)
                            .map(|first| PromptSplitSpan {
                                first,
                                count: together.min(splits - first),
                                splits,
                                split,
                            })
                            .collect()
                    } else {
                        vec![span]
                    };
                    let run_first_split = first_split;
                    for (first_tile, count, first_row, rows) in parts {
                        for head_first in (0..q_heads).step_by(group as usize) {
                            for span in &spans {
                                let first_split = span.first;
                                let launch = if layout.store == Store::Staged {
                                    paged_flash_split_launch_config(
                                        m, per_seat, q_heads, head_dim, *span, most,
                                    )
                                    .unwrap()
                                    .over_elements(head_dim, if codes || e4m3 { 1 } else { 2 })
                                } else {
                                    launch
                                };
                                let heads = group.min(q_heads - head_first);
                                let launch = match layout.walkers {
                                    Some(walkers) => launch.walked_by(walkers, heads, count),
                                    None => {
                                        launch.spread(heads, count, card.info().multiprocessors)
                                    }
                                };
                                let fc = launch.config;
                                tile_blocks +=
                                    fc.grid.iter().map(|&n| u64::from(n)).product::<u64>();
                                launches.push([fc.grid[0], fc.grid[1], span.count]);
                                let mut args = vec![
                                    Arg::Ptr(&q_buffer),
                                    Arg::View(&k_layer),
                                    Arg::View(&v_layer),
                                    Arg::Ptr(&table),
                                    Arg::Ptr(&lens_buffer),
                                    Arg::Ptr(&work),
                                    Arg::U32(q_heads),
                                    Arg::U32(kv_heads),
                                    Arg::U32(max_blocks as u32),
                                    Arg::U32(per_seat),
                                    Arg::U32(splits),
                                    Arg::U32(split),
                                    Arg::U32(0u32.wrapping_sub(first_row)),
                                    Arg::U32(scale.to_bits()),
                                    Arg::U32(first_tile),
                                    Arg::U32(head_first),
                                    Arg::U32(heads),
                                    Arg::U32(first_split),
                                    Arg::U32(launch.walk),
                                    Arg::U32(launch.walkers),
                                ];
                                args.extend(pool_tail(0));
                                if window.is_some() {
                                    args.extend([
                                        Arg::U64(tile_tier.0),
                                        Arg::U64(tile_tier.1),
                                        Arg::U32(tile_tier.2),
                                        Arg::U32(tile_tier.3),
                                        Arg::U32(run_first_split),
                                    ]);
                                }
                                // the records a head group's launches leave unwritten stay at their fill
                                if layout.splits_a_block.is_some() && span.first == spans[0].first {
                                    work.fill(0xff).unwrap();
                                }
                                tiles
                                    .launch(fc.grid, fc.block, fc.dynamic_shared_bytes, &args, None)
                                    .unwrap();
                            }
                            let first_split = run_first_split;
                            let heads = group.min(q_heads - head_first);
                            if layout.splits_a_block.is_some() {
                                // the launch's records: `[row][head][slot]` from its first row and head, a (row,
                                // head) holding `splits - first_split` slots under a window and `splits` without
                                card.synchronize().unwrap();
                                let mut bytes = vec![0u8; work.len()];
                                work.read(&mut bytes).unwrap();
                                let slots = if windowed_pool { held } else { splits };
                                let written = rows as usize
                                    * heads as usize
                                    * slots as usize
                                    * record_floats(head_dim, columns) as usize
                                    * 4;
                                let rest_kept = bytes[written..].iter().all(|&b| b == 0xff);
                                bytes.truncate(written);
                                records.push((bytes, rest_kept));
                            }
                            let v_len = lens_buffer
                                .view(first_row as usize * 4, rows as usize * 4)
                                .unwrap();
                            let v_out = outs[2]
                                .view(first_row as usize * width * 4, rows as usize * width * 4)
                                .unwrap();
                            let cc =
                                paged_flash_combine_launch_config(rows, heads, head_dim).unwrap();
                            let mut args = vec![
                                Arg::Ptr(&work),
                                Arg::View(&v_len),
                                Arg::View(&v_out),
                                Arg::U32(q_heads),
                                Arg::U32(splits),
                                Arg::U32(split),
                                Arg::U32(0),
                                Arg::U32(head_first),
                                Arg::U32(heads),
                            ];
                            args.extend(tail(first_split));
                            combine.launch(cc.grid, cc.block, 0, &args, None).unwrap();
                        }
                    }
                    card.synchronize().unwrap();
                }
            }
        }
        let read = |b: &crate::driver::DeviceBuffer| {
            let mut bytes = vec![0u8; m as usize * width * 4];
            b.read(&mut bytes).unwrap();
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| f32::from_le_bytes(*w))
                .collect::<Vec<f32>>()
        };
        if window.is_none() && head_dim != PAGED_FLASH_WIDE_HEAD {
            let whole = load(if e4m3 {
                crate::emitter::kernels::paged_flash::paged_flash_prompt_e4m3(t, head_dim)
            } else {
                crate::emitter::kernels::paged_flash::paged_flash_prompt_f16(t, head_dim)
            });
            let fc = crate::emitter::kernels::paged_flash::paged_flash_launch_config(
                m, per_seat, q_heads,
            )
            .unwrap();
            let mut args = vec![
                Arg::Ptr(&q_buffer),
                Arg::Ptr(&k_pool),
                Arg::Ptr(&v_pool),
                Arg::Ptr(&table),
                Arg::Ptr(&lens_buffer),
                Arg::Ptr(&outs[3]),
                Arg::U32(q_heads),
                Arg::U32(kv_heads),
                Arg::U32(max_blocks as u32),
                Arg::U32(per_seat),
                Arg::U32(scale.to_bits()),
            ];
            args.extend(pool_tail(0));
            whole.launch(fc.grid, fc.block, 0, &args, None).unwrap();
            card.synchronize().unwrap();
        }
        Windowed {
            batch: read(&outs[0]),
            solo: read(&outs[1]),
            tile: read(&outs[2]),
            whole: if window.is_none() && head_dim != PAGED_FLASH_WIDE_HEAD {
                read(&outs[3])
            } else {
                Vec::new()
            },
            gated: if extra.is_some() {
                read(&outs[4])
            } else {
                Vec::new()
            },
            quantised: match &extra {
                Some((_, Some(_))) => quantised
                    .iter()
                    .flat_map(|b| {
                        let mut bytes = vec![0u8; b.len()];
                        b.read(&mut bytes).unwrap();
                        bytes
                    })
                    .collect(),
                _ => Vec::new(),
            },
            tiled,
            records,
            record_bytes: record_floats(head_dim, columns) as usize * 4,
            first_splits,
            tile_blocks,
            launches,
            lens,
            q,
            keys,
            values,
            max_blocks,
        }
    }

    /// Bits equal, or NaN on both sides, element for element; the first that differs is named.
    fn same_bits(a: &[f32], b: &[f32], what: &str) {
        let at = a
            .iter()
            .zip(b)
            .position(|(x, y)| x.to_bits() != y.to_bits() && !(x.is_nan() && y.is_nan()));
        assert_eq!(at, None, "{what}: element {at:?} differs");
    }

    /// The window's checks at one head width and group: one order (a decode row alone and in a batch, a prompt-tile row
    /// and the decode row of its length, bit for bit), no NaN of the pool blocks below the window in any output, and
    /// every output within `tolerance` of the `f64` attention over the positions `first_visible` names (the queries
    /// rounded to half as the kernels round them). An infinite key is in the pool: a head whose row sees it scores it
    /// non-finite and is NaN, as the CPU oracle's attention is; a head whose row's window excludes it stays finite.
    fn check_window(
        head_dim: u32,
        q_heads: u32,
        kv_heads: u32,
        window: Option<u32>,
        accumulate: Option<AttentionAccumulate>,
        tolerance: f64,
    ) {
        let what = format!("d{head_dim} q{q_heads} kv{kv_heads} window {window:?} {accumulate:?}");
        let run = windowed(
            head_dim,
            q_heads,
            kv_heads,
            window,
            accumulate,
            false,
            Poison::InfiniteKey,
            THREE_SEATS,
        );
        assert!(run.tiled > 0, "{what}: no row ran through the tile kernel");
        same_bits(
            &run.batch,
            &run.solo,
            &format!("{what}: a decode row against itself alone"),
        );
        same_bits(
            &run.tile,
            &run.batch,
            &format!("{what}: a prompt-tile row against the decode row"),
        );
        let d = head_dim as usize;
        let (width, group) = (q_heads as usize * d, (q_heads / kv_heads) as usize);
        let bp = CUDA_POOL_BLOCK_POSITIONS as usize;
        let scale = f64::from(1.0 / (head_dim as f32).sqrt());
        let mut worst = 0.0_f64;
        let (mut poisoned, mut spared, mut second_half) = (0, 0, 0);
        for (row, &len) in run.lens.iter().enumerate() {
            let seat = row / 128;
            let position = len as usize - 1;
            let low =
                tenta_schedule::shared_kv::first_visible(position, window.map(|w| w as usize));
            for head in 0..q_heads as usize {
                let kvh = head / group;
                let element = |pool: &[u16], at: usize, i: usize| {
                    let block = seat * run.max_blocks + at / bp;
                    widen(pool[((block * kv_heads as usize + kvh) * bp + at % bp) * d + i])
                };
                let query: Vec<f64> = (0..d)
                    .map(|i| widen(half(run.q[row * width + head * d + i])))
                    .collect();
                let scores: Vec<f64> = (low..len as usize)
                    .map(|at| {
                        (0..d)
                            .map(|i| query[i] * element(&run.keys, at, i))
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                // the CPU oracle's rule: a visible score that is not finite makes the head's outputs NaN
                if scores.iter().any(|s| !s.is_finite()) {
                    poisoned += 1;
                    if seat == 1 {
                        second_half += 1;
                    }
                    for i in 0..d {
                        let got = run.batch[row * width + head * d + i];
                        assert!(
                            got.is_nan(),
                            "{what}: row {row} head {head} element {i} sees the infinite key and is {got}"
                        );
                    }
                    continue;
                }
                if seat == 2 && kvh == 0 && len > 2010 {
                    spared += 1;
                }
                for i in 0..d {
                    let want = (low..len as usize)
                        .zip(&weights)
                        .map(|(at, w)| w * element(&run.values, at, i))
                        .sum::<f64>()
                        / total;
                    let got = f64::from(run.batch[row * width + head * d + i]);
                    assert!(
                        got.is_finite(),
                        "{what}: row {row} head {head} element {i} is {got}"
                    );
                    worst = worst.max((got - want).abs());
                }
            }
        }
        assert!(poisoned > 0, "{what}: no head saw the infinite key");
        if head_dim == PAGED_FLASH_WIDE_HEAD {
            assert!(
                second_half > 0,
                "{what}: no head saw the infinite key in the head width's second half"
            );
        }
        if window.is_some_and(|w| w < 128) {
            assert!(
                spared > 0,
                "{what}: no head past the infinite key had it outside its window"
            );
        }
        eprintln!(
            "WINDOW {what}: largest difference from the f64 attention {worst:.3e}; {poisoned} heads NaN by an infinite key ({second_half} by the second half's), {spared} past it finite"
        );
        assert!(
            worst <= tolerance,
            "{what}: {worst:e} past the tolerance {tolerance:e}"
        );
    }

    /// **A windowed row sees the positions `first_visible` names, in one order** (ignored: a card): Gemma 4's sliding
    /// width (256 over one key head of eight query heads) and two others, windows of 100 (no whole tile) and 512 (Gemma
    /// 4's), the architecture's accumulation and single precision. The `f64` reference's tolerance is 5e-4 with
    /// single-precision accumulators and 1e-2 with half ones (the scores of a half accumulator carry its rounding).
    #[test]
    #[ignore = "opens card 0"]
    fn a_windowed_row_sees_what_first_visible_names_in_one_order() {
        for (head_dim, q_heads, kv_heads) in [(256, 8, 1), (128, 16, 2), (64, 8, 1)] {
            for window in [100, 512] {
                check_window(
                    head_dim,
                    q_heads,
                    kv_heads,
                    Some(window),
                    Some(AttentionAccumulate::F32),
                    5e-4,
                );
                check_window(head_dim, q_heads, kv_heads, Some(window), None, 1e-2);
            }
        }
    }

    /// **A window that reaches every row's start answers the kernels without one, bit for bit** (ignored: a card):
    /// window 0 and a window past the longest row, against the unwindowed split kernels on the same fixture.
    #[test]
    #[ignore = "opens card 0"]
    fn a_window_past_every_row_answers_the_kernels_without_one() {
        for (head_dim, q_heads, kv_heads) in [(256, 8, 1), (128, 16, 2)] {
            let plain = windowed(
                head_dim,
                q_heads,
                kv_heads,
                None,
                None,
                false,
                Poison::Clean,
                THREE_SEATS,
            );
            for window in [0, 1 << 20] {
                let run = windowed(
                    head_dim,
                    q_heads,
                    kv_heads,
                    Some(window),
                    None,
                    false,
                    Poison::Clean,
                    THREE_SEATS,
                );
                let what = format!("d{head_dim} kv{kv_heads} window {window}");
                same_bits(&run.batch, &plain.batch, &format!("{what}: decode"));
                same_bits(&run.tile, &plain.tile, &format!("{what}: prompt"));
            }
        }
    }

    /// **Heads of 512 read at a place answer the head-major pool's bits** (ignored: a card): Gemma 4's full layers read
    /// through the windowed builds at `window` 0 from a position-major pool whose rows are wider than the layer, beside
    /// another layer's finite halves, against the builds without a window over the head-major copy of the same keys and
    /// values: the decode attention in a batch and every row alone, the prompt pass's tiles, and (where the walk is named)
    /// every tile launch's record bytes. Query over key heads 8/1, 16/1, 8/2 and 32/4; places of a 1-head layer in rows
    /// of 2,048 at offsets 0 and 1,536 (the 12B), a 4-head layer in rows of 4,096 at offset 0 (the 31B) and layers at
    /// nonzero offsets; three seats from 0, 300 and 2,000 and three from 250, 1,013 and 7,941 (64 splits of 128), the
    /// architecture's walk and blocks walking three splits (spread, and one walker a launch); under single precision and
    /// half accumulators.
    #[test]
    #[ignore = "opens card 0"]
    fn heads_of_512_at_a_place_answer_the_head_major_pools_bits() {
        const LONG_SEATS: Layout = Layout {
            firsts: &[250, 1_013, 7_941],
            ..THREE_SEATS
        };
        let place = |pitch, offset| Place { pitch, offset };
        let groups: [(u32, u32, &[Place]); 4] = [
            (8, 1, &[place(2048, 0), place(2048, 1536)]),
            (16, 1, &[place(2048, 512)]),
            (8, 2, &[place(2048, 1024), place(3072, 512)]),
            (32, 4, &[place(4096, 0), place(6144, 1024)]),
        ];
        let layouts = [
            ("three seats", THREE_SEATS),
            ("long seats", LONG_SEATS),
            (
                "long seats, walks of 3",
                Layout {
                    splits_a_block: Some(3),
                    ..LONG_SEATS
                },
            ),
            (
                "long seats, walks of 3, one walker",
                Layout {
                    splits_a_block: Some(3),
                    walkers: Some(1),
                    ..LONG_SEATS
                },
            ),
        ];
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let mut compared = 0usize;
        for (q_heads, kv_heads, places) in groups {
            for accumulate in [AttentionAccumulate::F32, AttentionAccumulate::F16] {
                for (name, layout) in layouts {
                    let plain = windowed(
                        PAGED_FLASH_WIDE_HEAD,
                        q_heads,
                        kv_heads,
                        None,
                        Some(accumulate),
                        false,
                        Poison::Clean,
                        layout,
                    );
                    assert!(
                        plain.tiled > 0,
                        "{name}: no row ran through the tile kernel"
                    );
                    assert!(
                        plain.batch.iter().chain(&plain.tile).all(|v| v.is_finite()),
                        "{name}: the head-major pool answers a value that is not finite"
                    );
                    for &at in places {
                        let what = format!(
                            "d512 q{q_heads} kv{kv_heads} {accumulate:?} {name}, pitch {} offset {}",
                            at.pitch, at.offset
                        );
                        let run = windowed(
                            PAGED_FLASH_WIDE_HEAD,
                            q_heads,
                            kv_heads,
                            Some(0),
                            Some(accumulate),
                            false,
                            Poison::Clean,
                            Layout {
                                place: Some(at),
                                ..layout
                            },
                        );
                        assert_eq!(run.tiled, plain.tiled, "{what}: the rows tiled");
                        for (road, a, b) in [
                            ("decode", &run.batch, &plain.batch),
                            ("alone", &run.solo, &plain.solo),
                            ("prompt", &run.tile, &plain.tile),
                        ] {
                            identical(&bits(a), &bits(b), &format!("{what}: {road}"));
                        }
                        assert_eq!(
                            run.records.len(),
                            plain.records.len(),
                            "{what}: the tile launches"
                        );
                        for (launch, ((placed, placed_rest), (head_major, rest))) in
                            run.records.iter().zip(&plain.records).enumerate()
                        {
                            identical(
                                placed,
                                head_major,
                                &format!("{what}: launch {launch}'s records"),
                            );
                            assert!(
                                *placed_rest && *rest,
                                "{what}: launch {launch} wrote past its records"
                            );
                        }
                        compared += 1;
                        eprintln!(
                            "PLACED 512 {what}: {} outputs a road and {} tile launches' records equal ({} rows tiled)",
                            run.batch.len(),
                            run.records.len(),
                            run.tiled
                        );
                    }
                }
            }
        }
        assert_eq!(compared, 2 * 4 * 7);
    }

    /// **The FP8 readers answer the half readers' bits** (Gemma 4's E4M3 pool, ADR-0050 amendment of 2026-12-15; on
    /// sm_121a by its conversion, and at sm_86 and sm_89 by the portable placement, each target the card runs, its own and
    /// those below it through the JIT; under `f32` and half accumulators): over a pool of E4M3 codes the windowed decode, its stacked form (held by the fixture to the row
    /// alone) and the windowed prompt tiles answer, at heads of 256 and 512, Gemma 4 31B's groups and a window or none,
    /// the bits the half kernels answer over the halves the codes widen to (a key the code's value over 16); the NaN
    /// key code reaches the rows that see it, and the NaN blocks below the window reach none.
    #[test]
    #[ignore = "opens card 0"]
    fn the_fp8_readers_answer_the_half_readers_over_the_widened_codes() {
        let card_target = {
            let card = Driver::load().expect("driver").open(0).expect("card 0");
            crate::engine::target_of(&card).expect("a served card")
        };
        let targets: &[Target] = match card_target {
            Target::Sm121a => &[Target::Sm121a, Target::Sm89, Target::Sm86],
            Target::Sm89 => &[Target::Sm89, Target::Sm86],
            _ => &[Target::Sm86],
        };
        let cases = targets.iter().flat_map(|&target| {
            [AttentionAccumulate::F32, AttentionAccumulate::F16]
                .map(|accumulate| (target, accumulate))
        });
        for ((target, accumulate), (head_dim, q_heads, kv_heads, window)) in cases.flat_map(|at| {
            [
                (256, 32, 16, 1_024),
                (256, 2, 1, 100),
                (PAGED_FLASH_WIDE_HEAD, 8, 1, 0),
                (PAGED_FLASH_WIDE_HEAD, 16, 2, 512),
            ]
            .map(|case| (at, case))
        }) {
            let what = format!(
                "{target:?} {accumulate:?} d{head_dim} q{q_heads} kv{kv_heads} window {window}"
            );
            let run = |poison| {
                windowed_at(
                    Some(target),
                    (head_dim, q_heads, kv_heads, Some(window)),
                    Some(accumulate),
                    false,
                    poison,
                    THREE_SEATS,
                )
            };
            let (halves, codes) = (run(Poison::CodesHalf), run(Poison::Codes));
            assert!(codes.tiled > 0, "{what}: the prompt tiles ran");
            same_bits(
                &codes.batch,
                &halves.batch,
                &format!("{what}: the decode batch"),
            );
            same_bits(
                &codes.solo,
                &halves.solo,
                &format!("{what}: the decode rows alone"),
            );
            same_bits(
                &codes.tile,
                &halves.tile,
                &format!("{what}: the prompt pass"),
            );
            let width = (q_heads * head_dim) as usize;
            let per_seat = THREE_SEATS.per_seat as usize;
            let seat = |s: usize| &codes.solo[s * per_seat * width..(s + 1) * per_seat * width];
            assert!(
                seat(1)[..width].iter().any(|x| x.is_nan()),
                "{what}: the NaN key code reaches its row"
            );
            assert!(
                seat(0).iter().all(|x| x.is_finite()),
                "{what}: the first seat's rows finite"
            );
            masked_value_held(&codes, &what);
        }
    }

    /// The third seat's rows over [`Poison::MaskedValue`]'s NaN value: the 45 that leave it out finite in the decode
    /// rows alone and the prompt pass, the 46th (it sees it) NaN.
    fn masked_value_held(run: &Windowed, what: &str) {
        let width = run.solo.len() / run.lens.len();
        let per_seat = THREE_SEATS.per_seat as usize;
        for out in [&run.solo, &run.batch, &run.tile] {
            let seat = &out[2 * per_seat * width..3 * per_seat * width];
            assert!(
                seat[..45 * width].iter().all(|x| x.is_finite()),
                "{what}: the rows that leave the NaN value out finite"
            );
            assert!(
                seat[45 * width..46 * width].iter().any(|x| x.is_nan()),
                "{what}: the NaN value reaches the row that sees it"
            );
        }
    }

    /// **A row never multiplies a value it leaves out** (ignored: a card): a NaN value at a seat's position, which the
    /// seat's earlier rows leave out and its later ones see, reaches only the rows that see it. The fixture holds every
    /// stacked decode row (Gemma 4's verify stacks, launches of the plan's rows and of five) to the row alone, and the
    /// test holds the decode rows in a batch and the prompt pass's rows (a tile holding both kinds of rows) to the rows
    /// alone, bit for bit, at heads of 256 and 512, a window or none, under `f32` and half accumulators. The NaN value
    /// over the E4M3 pool is held by [`the_fp8_readers_answer_the_half_readers_over_the_widened_codes`].
    #[test]
    #[ignore = "opens card 0"]
    fn a_nan_value_a_row_leaves_out_reaches_no_row_that_leaves_it_out() {
        for (head_dim, q_heads, kv_heads, window) in [
            (256, 32, 16, 1_024),
            (256, 2, 1, 100),
            (256, 16, 8, 0),
            (PAGED_FLASH_WIDE_HEAD, 8, 1, 0),
            (PAGED_FLASH_WIDE_HEAD, 16, 2, 512),
        ] {
            for accumulate in [AttentionAccumulate::F32, AttentionAccumulate::F16] {
                let what =
                    format!("d{head_dim} q{q_heads} kv{kv_heads} window {window} {accumulate:?}");
                let run = windowed(
                    head_dim,
                    q_heads,
                    kv_heads,
                    Some(window),
                    Some(accumulate),
                    false,
                    Poison::MaskedValue,
                    THREE_SEATS,
                );
                assert!(run.tiled > 0, "{what}: the prompt tiles ran");
                same_bits(
                    &run.batch,
                    &run.solo,
                    &format!("{what}: a decode row against itself alone"),
                );
                same_bits(
                    &run.tile,
                    &run.batch,
                    &format!("{what}: a prompt-tile row against the decode row"),
                );
                masked_value_held(&run, &what);
            }
        }
    }

    /// **A window over heads of 512 sees what `first_visible` names, in one order** (ignored: a card): the windowed builds
    /// at heads of 512 (eight query heads over one key head and 16 over two) at windows of 100 and 512, the architecture's
    /// accumulation and single precision, against the reference of the narrower windowed builds
    /// ([`check_window`]); and seats far past the window whose blocks walk three splits (the whole walk from split 0, the
    /// engine's from each run's first split, and one walker a launch) answer one split a block and the decode attention,
    /// bit for bit, every output finite over the NaN blocks below the window.
    #[test]
    #[ignore = "opens card 0"]
    fn a_window_over_heads_of_512_sees_what_first_visible_names() {
        for (q_heads, kv_heads) in [(8, 1), (16, 2)] {
            for window in [100, 512] {
                check_window(
                    PAGED_FLASH_WIDE_HEAD,
                    q_heads,
                    kv_heads,
                    Some(window),
                    Some(AttentionAccumulate::F32),
                    5e-4,
                );
                check_window(
                    PAGED_FLASH_WIDE_HEAD,
                    q_heads,
                    kv_heads,
                    Some(window),
                    None,
                    1e-2,
                );
            }
        }
        const FAR: Layout = Layout {
            firsts: &[0, 2_048, 20_000],
            per_seat: 256,
            ..THREE_SEATS
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for accumulate in [None, Some(AttentionAccumulate::F32)] {
            for window in [100, 512] {
                let run = |walk, splits_a_block, walkers| {
                    windowed(
                        PAGED_FLASH_WIDE_HEAD,
                        8,
                        1,
                        Some(window),
                        accumulate,
                        false,
                        Poison::Clean,
                        Layout {
                            walk,
                            splits_a_block,
                            walkers,
                            ..FAR
                        },
                    )
                };
                let what = format!("d512 q8 kv1 {accumulate:?} window {window}");
                let one = run(Walk::Bounded, Some(1), None);
                assert!(one.tiled > 0, "{what}: no row ran through the tile kernel");
                assert!(
                    one.first_splits.iter().any(|&split| split > 0),
                    "{what}: the bound was not exercised ({:?})",
                    one.first_splits
                );
                identical(
                    &bits(&one.tile),
                    &bits(&one.batch),
                    &format!("{what}: one split a block against the decode row"),
                );
                identical(
                    &bits(&one.batch),
                    &bits(&one.solo),
                    &format!("{what}: a decode row against itself alone"),
                );
                assert!(
                    one.tile.iter().all(|v| v.is_finite()),
                    "{what}: a block below the window reached an output"
                );
                for (walk, walkers) in [
                    (Walk::Bounded, None),
                    (Walk::Bounded, Some(1)),
                    (Walk::Whole, None),
                    (Walk::Whole, Some(1)),
                ] {
                    let walked = run(walk, Some(3), walkers);
                    identical(
                        &bits(&walked.tile),
                        &bits(&one.tile),
                        &format!(
                            "{what}: {walk:?} walks of three, walkers {walkers:?}, against one split a block"
                        ),
                    );
                    if walk == Walk::Bounded {
                        for (launch, ((walked, walked_rest), (one, one_rest))) in
                            walked.records.iter().zip(&one.records).enumerate()
                        {
                            identical(
                                walked,
                                one,
                                &format!("{what}: walkers {walkers:?}, launch {launch}'s records"),
                            );
                            assert!(*walked_rest && *one_rest);
                        }
                    }
                    eprintln!(
                        "WINDOW 512 WALK {what}: {walk:?} walks of three, walkers {walkers:?}: {} tile blocks against {} \
                         a split a block, first splits {:?}",
                        walked.tile_blocks, one.tile_blocks, walked.first_splits
                    );
                }
            }
        }
    }

    /// **A block read in place from a host store answers the pool's bits** (ignored: a card): the windowed builds over a
    /// table whose every odd block lies in a mapped host store (`Layout::store`: the pool's copy NaN, so a read of it
    /// reaches an output), against the same fixture with every block in the pool: the decode attention in a batch and
    /// every row alone and the prompt pass's tiles, bit for bit. **And staged** ([`Store::Staged`], ADR-0069 amendment of
    /// 2026-12-08): the prompt tiles over the store's slots copied to the card at the layer's own pitch, a launch the
    /// parts a staged pass launches together (`STAGED_PARTS_A_LAUNCH` splits, the last launch the splits left),
    /// their records in the run's slots, the pool's bits. Gemma 4's full layers (heads of 512 at `window` 0, the
    /// 31B's 32/4 at a place in rows of 4,096 and the 12B's 8/1 in rows of 2,048, the architecture's walk and walks of
    /// three) and its sliding layers (heads of 256 at a window of 512), under single precision and half accumulators.
    /// **And the selected builds** (Qwen4-35B-A3B's attention, the `Stream` engine's store): every odd block of a
    /// head-major pool in a mapped host store (`Selected::run`'s `stored`, the pool's copy NaN), the selected decode in
    /// batches and alone and the selected prompt tiles answer the pool's bits under a selection of every block and under
    /// a sparse one, at the architecture's accumulation and in single precision.
    #[test]
    #[ignore = "opens card 0"]
    fn a_block_read_from_the_store_answers_the_pools_bits() {
        const LONG_SEATS: Layout = Layout {
            firsts: &[250, 1_013, 7_941],
            ..THREE_SEATS
        };
        let place = |pitch, offset| Some(Place { pitch, offset });
        let cases: [(u32, u32, u32, u32, Option<Place>, Layout); 4] = [
            (PAGED_FLASH_WIDE_HEAD, 32, 4, 0, place(4096, 0), LONG_SEATS),
            (
                PAGED_FLASH_WIDE_HEAD,
                8,
                1,
                0,
                place(2048, 1536),
                THREE_SEATS,
            ),
            (
                PAGED_FLASH_WIDE_HEAD,
                32,
                4,
                0,
                place(4096, 2048),
                Layout {
                    splits_a_block: Some(3),
                    ..LONG_SEATS
                },
            ),
            (256, 16, 2, 512, place(4096, 0), LONG_SEATS),
        ];
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for (head_dim, q_heads, kv_heads, window, at, layout) in cases {
            for accumulate in [AttentionAccumulate::F32, AttentionAccumulate::F16] {
                let run = |store: Store| {
                    windowed(
                        head_dim,
                        q_heads,
                        kv_heads,
                        Some(window),
                        Some(accumulate),
                        false,
                        Poison::Clean,
                        Layout {
                            place: at,
                            store,
                            ..layout
                        },
                    )
                };
                let (pool, stored, staged) =
                    (run(Store::Pool), run(Store::InPlace), run(Store::Staged));
                let what =
                    format!("d{head_dim} q{q_heads} kv{kv_heads} window {window} {accumulate:?}");
                assert!(pool.tiled > 0, "{what}: no row ran through the tile kernel");
                assert_eq!(stored.tiled, pool.tiled, "{what}: the rows tiled");
                assert!(
                    pool.batch.iter().chain(&pool.tile).all(|v| v.is_finite()),
                    "{what}: the pool answers a value that is not finite"
                );
                assert_eq!(staged.tiled, pool.tiled, "{what}: the rows tiled staged");
                for (road, a, b) in [
                    ("decode", &stored.batch, &pool.batch),
                    ("alone", &stored.solo, &pool.solo),
                    ("prompt", &stored.tile, &pool.tile),
                    ("prompt staged", &staged.tile, &pool.tile),
                ] {
                    identical(&bits(a), &bits(b), &format!("{what}: {road}"));
                }
            }
        }
        for accumulate in [None, Some(AttentionAccumulate::F32)] {
            let fx = Selected::new(accumulate);
            let mut keep = Vec::new();
            let (selected, _) = selected_and_plain(&fx, &mut keep);
            let prompt_tiles = selected.prompt_tiles.as_ref().expect("the selected tiles");
            let kernels = (&selected.decode, &selected.combine);
            let tiles = [(prompt_tiles, flash_split_rule(fx.t).selected_prompt.tile)];
            // every block, and a row's own two thirds of its complete blocks (its last always)
            let lens = fx.lens.clone();
            let sparse = fx.selection(|row, block| {
                block + 1 == lens[row] / SELECTION_BLOCK_POSITIONS
                    || !(row as u32 + block).is_multiple_of(3)
            });
            for (selection, chosen) in [(fx.selection(|_, _| true), "every"), (sparse, "sparse")] {
                let what = format!("selected {:?} {:?} {chosen}", fx.t, fx.plan.accumulate);
                let pool = fx.run(kernels, &tiles, Some(&selection), Store::Pool);
                let stored = fx.run(kernels, &tiles, Some(&selection), Store::InPlace);
                assert!(pool.tiled > 0, "{what}: no row ran through the tile kernel");
                assert_eq!(stored.tiled, pool.tiled, "{what}: the rows tiled");
                assert!(
                    pool.batch.iter().chain(pool.tile()).all(|v| v.is_finite()),
                    "{what}: the pool answers a value that is not finite"
                );
                for (road, a, b) in [
                    ("decode", &stored.batch[..], &pool.batch[..]),
                    ("alone", &stored.solo, &pool.solo),
                    ("prompt", stored.tile(), pool.tile()),
                ] {
                    identical(&bits(a), &bits(b), &format!("{what}: {road}"));
                }
            }
        }
    }

    /// **A prompt chunk far past its window launches and walks its window alone, bit for bit** (ignored: a card): seats
    /// whose chunks of 256 rows (Gemma 4's served chunk) start at 0, 2,048 and 20,000, so that most of a seat's blocks lie
    /// below its window (and hold NaN keys and values there), at Gemma 4's sliding width and one other, windows of 100 and
    /// 512. The engine's walk ([`Walk::Bounded`]: each tile run from the split of its rows' least first visible position)
    /// answers the bits of the whole walk ([`Walk::Whole`]: every split from 0, cut as without a window) and of the decode
    /// attention alone and in a batch, every output finite, in fewer blocks; one split late ([`Walk::Late`]) changes rows.
    #[test]
    #[ignore = "opens card 0"]
    fn a_chunk_far_past_its_window_walks_its_window_alone_bit_for_bit() {
        const FAR: Layout = Layout {
            firsts: &[0, 2_048, 20_000],
            per_seat: 256,
            walk: Walk::Bounded,
            records: None,
            splits_a_block: None,
            walkers: None,
            place: None,
            store: Store::Pool,
        };
        for (head_dim, q_heads, kv_heads) in [(256, 8, 1), (128, 16, 2)] {
            for window in [100, 512] {
                let what = format!("d{head_dim} q{q_heads} kv{kv_heads} window {window}");
                let run = |walk| {
                    windowed(
                        head_dim,
                        q_heads,
                        kv_heads,
                        Some(window),
                        None,
                        false,
                        Poison::Clean,
                        Layout { walk, ..FAR },
                    )
                };
                let (bounded, whole, late) =
                    (run(Walk::Bounded), run(Walk::Whole), run(Walk::Late));
                assert!(
                    bounded.tiled > 0,
                    "{what}: no row ran through the tile kernel"
                );
                assert!(
                    bounded.first_splits.iter().any(|&split| split > 0)
                        && whole.first_splits.iter().all(|&split| split == 0),
                    "{what}: the bound was not exercised ({:?})",
                    bounded.first_splits
                );
                assert!(
                    bounded.tile_blocks < whole.tile_blocks,
                    "{what}: {} blocks bounded against {} whole",
                    bounded.tile_blocks,
                    whole.tile_blocks
                );
                same_bits(
                    &bounded.tile,
                    &whole.tile,
                    &format!("{what}: the bounded walk against the whole walk"),
                );
                same_bits(
                    &bounded.tile,
                    &bounded.batch,
                    &format!("{what}: a prompt-tile row against the decode row"),
                );
                same_bits(
                    &bounded.batch,
                    &bounded.solo,
                    &format!("{what}: a decode row against itself alone"),
                );
                assert!(
                    bounded.tile.iter().all(|v| v.is_finite()),
                    "{what}: a block below the window reached an output"
                );
                let moved = late
                    .tile
                    .iter()
                    .zip(&bounded.tile)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert!(moved > 0, "{what}: a walk one split late changed no output");
                eprintln!(
                    "FAR {what}: first splits {:?}, {} tile blocks bounded against {} whole, {moved} outputs moved one split late",
                    bounded.first_splits, bounded.tile_blocks, whole.tile_blocks
                );
            }
        }
    }

    /// **A tile holds one sequence's keys and values** (ignored: a card): with every value of the third seat NaN, the
    /// first two seats' rows answer, decode in a batch, alone and in prompt tiles, the bits of the same pool without the
    /// NaN, with a window and without one; the third seat's rows are NaN (the kernels without a window under half
    /// accumulators too: their saturation keeps a NaN). A row's tile and block table are its seat's,
    /// so another request's non-finite value never reaches it.
    #[test]
    #[ignore = "opens card 0"]
    fn a_tile_never_holds_another_sequences_values() {
        for (head_dim, q_heads, kv_heads) in [(256, 8, 1), (128, 16, 2)] {
            for window in [None, Some(100), Some(512)] {
                let clean = windowed(
                    head_dim,
                    q_heads,
                    kv_heads,
                    window,
                    None,
                    false,
                    Poison::Clean,
                    THREE_SEATS,
                );
                let run = windowed(
                    head_dim,
                    q_heads,
                    kv_heads,
                    window,
                    None,
                    false,
                    Poison::ThirdSeatValues,
                    THREE_SEATS,
                );
                let what = format!("d{head_dim} kv{kv_heads} window {window:?}");
                let others = 2 * 128 * (q_heads * head_dim) as usize;
                same_bits(
                    &run.batch[..others],
                    &clean.batch[..others],
                    &format!("{what}: decode"),
                );
                same_bits(
                    &run.solo[..others],
                    &clean.solo[..others],
                    &format!("{what}: alone"),
                );
                same_bits(
                    &run.tile[..others],
                    &clean.tile[..others],
                    &format!("{what}: prompt"),
                );
                assert!(run.tiled > 0, "{what}: no row ran through the prompt tiles");
                let finite = run.batch[others..]
                    .iter()
                    .chain(&run.solo[others..])
                    .chain(&run.tile[others..])
                    .filter(|v| !v.is_nan())
                    .count();
                eprintln!(
                    "ONE SEQUENCE {what}: the first two seats' bits held; third seat outputs not NaN: {finite}"
                );
                assert_eq!(
                    finite, 0,
                    "{what}: a row of the third seat is finite over its NaN values"
                );
                assert!(
                    clean
                        .batch
                        .iter()
                        .chain(&clean.solo)
                        .chain(&clean.tile)
                        .all(|v| v.is_finite()),
                    "{what}: clean"
                );
            }
        }
    }

    /// **A recycled block's keys and values past a seat's last token change none of its bits** (ignored: a card): the
    /// fixture's seats end at positions 128, 428 and 2,128, and every position of a seat's blocks at or past its length
    /// holds an earlier request's leftovers ([`Poison::PastTheSeats`]: `+inf` and NaN keys, NaN values), in the block
    /// of its last token (428 to 431) and the blocks after it. Every row answers the clean pool's bits, decode in a batch
    /// and alone, the engine's prompt pass (tiles and decode rows) and the one-kernel prompt attention: every head width
    /// the family builds (64 to 512), without a window and at windows 100 and 512, over a half
    /// pool and an E4M3 pool (no window), under half and single-precision accumulators. The builds whose bits moved are
    /// named together.
    ///
    /// **Mutation caught.** A copy bounded by the end of the tile (or of the pool block) rather than by the block's last
    /// row's length reads 428 to 447, and a zero weight times a NaN value makes the rows of the seat's last tile NaN.
    #[test]
    #[ignore = "opens card 0"]
    fn a_recycled_blocks_keys_and_values_past_a_seats_last_token_change_none_of_its_bits() {
        let differing = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        };
        let mut failed = Vec::new();
        for head_dim in [
            64,
            80,
            96,
            112,
            128,
            144,
            160,
            192,
            224,
            256,
            PAGED_FLASH_WIDE_HEAD,
        ] {
            let wide = head_dim == PAGED_FLASH_WIDE_HEAD;
            let (q_heads, kv_heads) = if wide { (8, 1) } else { (16, 2) };
            for (window, e4m3) in [
                (None, false),
                (Some(100), false),
                (Some(512), false),
                (None, true),
            ] {
                if wide && e4m3 {
                    continue;
                }
                for accumulate in [AttentionAccumulate::F16, AttentionAccumulate::F32] {
                    let what = format!("d{head_dim} window {window:?} e4m3 {e4m3} {accumulate:?}");
                    let pass = |poison| {
                        windowed(
                            head_dim,
                            q_heads,
                            kv_heads,
                            window,
                            Some(accumulate),
                            e4m3,
                            poison,
                            THREE_SEATS,
                        )
                    };
                    let (clean, run) = (pass(Poison::Clean), pass(Poison::PastTheSeats));
                    assert!(run.tiled > 0, "{what}: no row ran through the prompt tiles");
                    assert!(
                        clean
                            .batch
                            .iter()
                            .chain(&clean.solo)
                            .chain(&clean.tile)
                            .chain(&clean.whole)
                            .all(|v| v.is_finite()),
                        "{what}: the clean pool answers a value that is not finite"
                    );
                    let moved = [
                        differing(&run.batch, &clean.batch),
                        differing(&run.solo, &clean.solo),
                        differing(&run.tile, &clean.tile),
                        differing(&run.whole, &clean.whole),
                    ];
                    eprintln!(
                        "RECYCLED {what}: values differing from the clean pool: decode {} alone {} prompt pass {} one-kernel prompt {} (of {} each; {} rows tiled)",
                        moved[0],
                        moved[1],
                        moved[2],
                        moved[3],
                        run.batch.len(),
                        run.tiled
                    );
                    if moved.iter().any(|&n| n != 0) {
                        failed.push(what);
                    }
                }
            }
        }
        assert!(
            failed.is_empty(),
            "builds whose bits a recycled block moved: {failed:?}"
        );
    }

    /// **Under single-precision accumulators an infinite key makes every head that sees it NaN, without a window too**
    /// (ignored: a card): an infinity in element 3 of key head 0 at the third seat's position 2,010, under queries of
    /// both signs (a `+inf` score and a `-inf` one); every head that does not see it keeps the clean pool's bits, and a
    /// row's bits are one order (alone, in a batch, in a prompt tile).
    #[test]
    #[ignore = "opens card 0"]
    fn an_infinite_key_makes_its_heads_nan_under_single_precision_accumulators() {
        for (head_dim, q_heads, kv_heads) in [(256, 8, 1), (128, 16, 2), (64, 8, 1)] {
            let what = format!("d{head_dim} q{q_heads} kv{kv_heads}");
            let accumulate = Some(AttentionAccumulate::F32);
            let run = windowed(
                head_dim,
                q_heads,
                kv_heads,
                None,
                accumulate,
                false,
                Poison::InfiniteKey,
                THREE_SEATS,
            );
            let clean = windowed(
                head_dim,
                q_heads,
                kv_heads,
                None,
                accumulate,
                false,
                Poison::Clean,
                THREE_SEATS,
            );
            assert!(run.tiled > 0, "{what}: no row ran through the tile kernel");
            same_bits(&run.batch, &run.solo, &format!("{what}: alone"));
            same_bits(&run.tile, &run.batch, &format!("{what}: prompt"));
            let d = head_dim as usize;
            let (width, group) = (q_heads as usize * d, (q_heads / kv_heads) as usize);
            let (mut negative, mut positive) = (0, 0);
            for (row, &len) in run.lens.iter().enumerate() {
                for head in 0..q_heads as usize {
                    let at = row * width + head * d;
                    if row / 128 == 2 && head / group == 0 && len > 2010 {
                        if run.q[at + 3] < 0.0 {
                            negative += 1;
                        } else {
                            positive += 1;
                        }
                        assert!(
                            run.batch[at..at + d].iter().all(|v| v.is_nan()),
                            "{what}: row {row} head {head} sees the infinite key and is not NaN"
                        );
                        assert!(
                            run.whole[at..at + d].iter().all(|v| v.is_nan()),
                            "{what}: row {row} head {head} of the one-kernel prompt attention is not NaN"
                        );
                    } else {
                        same_bits(
                            &run.batch[at..at + d],
                            &clean.batch[at..at + d],
                            &format!("{what}: row {row} head {head} against the clean pool"),
                        );
                        same_bits(
                            &run.whole[at..at + d],
                            &clean.whole[at..at + d],
                            &format!(
                                "{what}: one-kernel row {row} head {head} against the clean pool"
                            ),
                        );
                    }
                }
            }
            assert!(
                negative > 0 && positive > 0,
                "{what}: queries of one sign only"
            );
            eprintln!(
                "INFINITE KEY {what}: {negative} heads under a -inf score and {positive} under +inf, all NaN"
            );
        }
    }

    /// **A head of 512 is the split attention's one order** (ignored: a card): Gemma 4's full layers, eight query heads
    /// over one key head, no window, the architecture's accumulation and single precision: a decode row alone and in a
    /// batch, a prompt-tile row and the decode row of its length, bit for bit; every output within the stated tolerance
    /// of the `f64` attention; an infinite key makes every head that sees it NaN under either accumulation.
    #[test]
    #[ignore = "opens card 0"]
    fn a_head_of_512_is_one_order_and_the_attention() {
        check_window(512, 8, 1, None, Some(AttentionAccumulate::F32), 5e-4);
        check_window(512, 8, 1, None, None, 1e-2);
    }

    /// **Heads of 512 launched together keep the bits of one head-tile a launch** (ignored: a card): Gemma 4's full
    /// layers (eight query heads over one key head, no window, the architecture's accumulation), a seat of two tiles from
    /// position 256 and two seats of two tiles from 7,936 and 8,064 (one run of four tiles, as many splits as the
    /// architecture's rule cuts 8,192 positions into: 64 of 128 on sm_86, 8 of 1,024 on sm_121a). The engine's launches
    /// ([`Walk::Bounded`]) answer the bits of every tile launched alone, one head a launch ([`Walk::Apart`]), and of the
    /// decode attention alone and in a batch, every output finite. Where the architecture's row leaves a launch to the
    /// workspace (sm_86, whose half accumulators keep records of half columns) a launch of the run's splits holds the run's
    /// four tiles and more than one head but not all eight, so a group that starts past the first head is launched as well.
    #[test]
    #[ignore = "opens card 0"]
    fn heads_of_512_launched_together_keep_the_bits_of_one_head_tile_a_launch() {
        const LONG: Layout = Layout {
            firsts: &[256, 7_936, 8_064],
            per_seat: 128,
            walk: Walk::Bounded,
            records: None,
            splits_a_block: None,
            walkers: None,
            place: None,
            store: Store::Pool,
        };
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let t = crate::engine::target_of(&card).expect("a served card");
        drop(card);
        let what = format!("d512 q8 kv1 on {t:?}");
        let run = |walk| {
            windowed(
                PAGED_FLASH_WIDE_HEAD,
                8,
                1,
                None,
                None,
                false,
                Poison::Clean,
                Layout { walk, ..LONG },
            )
        };
        let (together, apart) = (run(Walk::Bounded), run(Walk::Apart));
        assert_eq!(together.tiled, 384, "{what}: a row missed the tile kernel");
        assert!(
            apart
                .launches
                .iter()
                .all(|grid| grid[0] == 1 && grid[1] == 1),
            "{what}: a launch apart held more than one head-tile ({:?})",
            apart.launches
        );
        // the run's splits: its longest row (to 8,192) over the architecture's own split there (64 of 128 on sm_86)
        let run_splits = 8_192u32.div_ceil(
            super::super::paged_flash_decode::paged_flash_decode_effective_split(t, 1, 8_192),
        );
        let at_run: Vec<&[u32; 3]> = together
            .launches
            .iter()
            .filter(|grid| grid[2] == run_splits)
            .collect();
        assert!(
            !at_run.is_empty(),
            "{what}: no launch of the run's {run_splits} splits ({:?})",
            together.launches
        );
        if flash_split_rule(t).prompt_records_in_flight == 0 {
            assert!(
                at_run.iter().all(|grid| grid[1] == 4)
                    && at_run.iter().any(|grid| grid[0] > 1 && grid[0] < 8),
                "{what}: the launches of the run's splits did not take the run's four tiles and a group of heads ({at_run:?})"
            );
        }
        same_bits(
            &together.tile,
            &apart.tile,
            &format!("{what}: launched together against a head-tile a launch"),
        );
        same_bits(
            &together.tile,
            &together.batch,
            &format!("{what}: a prompt-tile row against the decode row"),
        );
        same_bits(
            &together.batch,
            &together.solo,
            &format!("{what}: a decode row against itself alone"),
        );
        assert!(
            together.tile.iter().all(|v| v.is_finite()),
            "{what}: an output is not finite"
        );
        eprintln!(
            "TOGETHER {what}: launches {:?} against {} launches apart",
            together.launches,
            apart.launches.len()
        );
    }

    /// **A block of heads of 512 walking several splits writes the records of one split a block** (ignored: a card):
    /// Gemma 4's full width (eight query heads over one key head, no window), under the architecture's accumulation and
    /// under single precision (records of half and of `f32` columns), three seats of two tiles whose rows end inside a key
    /// tile: from 250 (five and six splits of 64, the last of 58 positions), from 1,013 (17 and 18 splits of 64, the last
    /// of 53) and from 7,941 (63 and 64 splits of 128, the last of 69 and of 5 positions). The tile kernel's blocks walk 2,
    /// 3, 4 and 8 splits (a run's last block walking the splits left, a block's walk ending at its longest row), spread
    /// as the engine spreads them over the card ([`PromptSplitLaunch::spread`]) and with one walking block a launch's
    /// (head, tile), the blocks past it a split each, in fewer blocks, against one split a block, bit for bit: every output, and every tile launch's records launch by launch
    /// (every run and every group of heads; the workspace set to `0xff` before each launch and read back after it, before
    /// its combine and the next launch, so no launch's records are overwritten before they are compared): the bytes of
    /// the launch's rows, heads and records a (row, head) (a record one walk leaves unwritten keeps `0xff` and differs),
    /// and every byte of the workspace past them still `0xff` under both walks. One split a block answers the decode
    /// attention's bits.
    #[test]
    #[ignore = "opens card 0"]
    fn a_block_walking_splits_of_heads_of_512_writes_the_records_of_one_split_a_block() {
        const SEATS: Layout = Layout {
            firsts: &[250, 1_013, 7_941],
            per_seat: 128,
            walk: Walk::Bounded,
            records: None,
            splits_a_block: Some(1),
            walkers: None,
            place: None,
            store: Store::Pool,
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for accumulate in [None, Some(AttentionAccumulate::F32)] {
            let run = |walk: u32, walkers: Option<u32>| {
                windowed(
                    PAGED_FLASH_WIDE_HEAD,
                    8,
                    1,
                    None,
                    accumulate,
                    false,
                    Poison::Clean,
                    Layout {
                        splits_a_block: Some(walk),
                        walkers,
                        ..SEATS
                    },
                )
            };
            let one = run(1, None);
            let what = format!("d512 q8 kv1 {accumulate:?}");
            assert_eq!(one.tiled, 384, "{what}: a row missed the tile kernel");
            same_bits(
                &one.tile,
                &one.batch,
                &format!("{what}: one split a block against the decode row"),
            );
            assert!(
                one.tile.iter().all(|v| v.is_finite()),
                "{what}: an output is not finite"
            );
            for (walk, walkers) in [2, 3, 4, 8]
                .into_iter()
                .flat_map(|walk| [(walk, None), (walk, Some(1))])
            {
                let walked = run(walk, walkers);
                let what = format!("{what}, walkers {walkers:?}");
                identical(
                    &bits(&walked.tile),
                    &bits(&one.tile),
                    &format!("{what}: {walk} splits a block against one, the outputs"),
                );
                assert_eq!(
                    walked.records.len(),
                    one.records.len(),
                    "{what}: {walk} splits a block against one, the tile launches"
                );
                let (mut compared, mut written) = (0usize, 0usize);
                assert_eq!(walked.record_bytes, one.record_bytes);
                let walked_record_bytes = walked.record_bytes;
                for (launch, ((walked, walked_rest), (one, one_rest))) in
                    walked.records.iter().zip(&one.records).enumerate()
                {
                    let at = format!("{what}: {walk} splits a block against one, launch {launch}");
                    identical(walked, one, &format!("{at}, the records"));
                    assert!(
                        *walked_rest && *one_rest,
                        "{at}: a byte of the workspace past the launch's records was written"
                    );
                    compared += one.len();
                    written += one
                        .chunks(walked_record_bytes)
                        .filter(|r| r[..4] != [0xff; 4])
                        .count();
                }
                assert!(written > 0, "{what}: no launch wrote a record");
                // the engine's spread may take a split a block over a launch too small to fill the card
                assert!(
                    walked.tile_blocks < one.tile_blocks
                        || (walkers.is_none() && walked.tile_blocks == one.tile_blocks),
                    "{what}: {walk} splits a block launched {} blocks, one split a block {}",
                    walked.tile_blocks,
                    one.tile_blocks
                );
                eprintln!(
                    "WALK {what}: {walk} splits a block, {} blocks against {}, {} tile launches, {compared} record \
                     bytes equal ({written} records written), every byte past them unwritten",
                    walked.tile_blocks,
                    one.tile_blocks,
                    one.records.len()
                );
            }
        }
    }

    /// **The ring of heads of 512 crosses a split on either stage bit for bit** (ignored: a card): the tile kernel's two
    /// stages alternate a key tile, so a walk over splits of an odd number of key tiles starts every other split on the
    /// stage the engine's splits (64 positions and up, an even number of tiles) never start one on. Eight query heads over
    /// one key head, under half and single-precision accumulation, two seats of 128 rows from 250 and from 1,013 (rows
    /// ending inside a key tile, a seat's last split short), over splits of 16, 48 and 80 positions (one, three and five
    /// key tiles): blocks walking 2, 3 and 4 splits answer one split a block, every output and every record byte (the
    /// workspace set to `0xff` before the launch, so a record left unwritten differs), every output finite.
    #[test]
    #[ignore = "opens card 0"]
    fn the_ring_of_heads_of_512_crosses_splits_on_either_stage_bit_for_bit() {
        const FIRSTS: [u32; 2] = [250, 1_013];
        const PER_SEAT: u32 = 128;
        let (d, q_heads, kv_heads) = (PAGED_FLASH_WIDE_HEAD, 8u32, 1u32);
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let t = crate::engine::target_of(&card).expect("a served card");
        let bp = CUDA_POOL_BLOCK_POSITIONS;
        let seats = FIRSTS.len() as u32;
        let m = seats * PER_SEAT;
        let longest = FIRSTS.iter().max().copied().unwrap_or(0) + PER_SEAT;
        let max_blocks = longest.div_ceil(bp);
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let mut rng = Rng(0x5eed_0512);
        let pool = (seats * max_blocks * kv_heads * bp * d) as usize;
        let halves = |rng: &mut Rng, scale: f32| -> Vec<u8> {
            (0..pool)
                .flat_map(|_| half(rng.unit() * scale).to_le_bytes())
                .collect()
        };
        let (keys, values) = (up(&halves(&mut rng, 2.0)), up(&halves(&mut rng, 1.0)));
        let q = up(&(0..m * q_heads * d)
            .flat_map(|_| (rng.unit() * 3.0).to_le_bytes())
            .collect::<Vec<u8>>());
        let table = up(&(0..m)
            .flat_map(|r| {
                let seat = r / PER_SEAT;
                (0..max_blocks).flat_map(move |b| (seat * max_blocks + b).to_le_bytes())
            })
            .collect::<Vec<u8>>());
        let lens = up(&(0..m)
            .flat_map(|r| (FIRSTS[(r / PER_SEAT) as usize] + r % PER_SEAT + 1).to_le_bytes())
            .collect::<Vec<u8>>());
        let out = card.alloc((m * q_heads * d * 4) as usize).expect("out");
        let scale = 1.0 / (d as f32).sqrt();
        for accumulate in [AttentionAccumulate::F16, AttentionAccumulate::F32] {
            let mut keep = Vec::new();
            let tiles = load_kernel(
                &card,
                paged_flash_prompt_split_f16(t, d, accumulate).expect("builds"),
                &mut keep,
            )
            .expect("loads");
            let combine = load_kernel(
                &card,
                paged_flash_combine_f32(t, d, accumulate).expect("builds"),
                &mut keep,
            )
            .expect("loads");
            for split in [16u32, 48, 80] {
                let splits = longest.div_ceil(split);
                let span = PromptSplitSpan {
                    first: 0,
                    count: splits,
                    splits,
                    split,
                };
                let work_bytes = m as usize
                    * q_heads as usize
                    * splits as usize
                    * split_record_floats(d, accumulate) as usize
                    * 4;
                let work = card.alloc(work_bytes).expect("workspace");
                // the records and the outputs of a launch whose blocks walk at most `most` splits, and its walk
                let run = |most: u32| -> (Vec<u8>, Vec<u32>, u32) {
                    let launch =
                        paged_flash_split_launch_config(m, PER_SEAT, q_heads, d, span, most)
                            .expect("a launch");
                    work.fill(0xff).expect("fill");
                    let fc = launch.config;
                    tiles
                        .launch(
                            fc.grid,
                            fc.block,
                            fc.dynamic_shared_bytes,
                            &[
                                Arg::Ptr(&q),
                                Arg::Ptr(&keys),
                                Arg::Ptr(&values),
                                Arg::Ptr(&table),
                                Arg::Ptr(&lens),
                                Arg::Ptr(&work),
                                Arg::U32(q_heads),
                                Arg::U32(kv_heads),
                                Arg::U32(max_blocks),
                                Arg::U32(PER_SEAT),
                                Arg::U32(splits),
                                Arg::U32(split),
                                Arg::U32(0),
                                Arg::U32(scale.to_bits()),
                                Arg::U32(0),
                                Arg::U32(0),
                                Arg::U32(q_heads),
                                Arg::U32(0),
                                Arg::U32(launch.walk),
                                Arg::U32(launch.walkers),
                            ],
                            None,
                        )
                        .expect("tile launch");
                    card.synchronize().expect("sync");
                    let mut records = vec![0u8; work_bytes];
                    work.read(&mut records).expect("read");
                    let cc =
                        paged_flash_combine_launch_config(m, q_heads, d).expect("combine launch");
                    combine
                        .launch(
                            cc.grid,
                            cc.block,
                            cc.dynamic_shared_bytes,
                            &[
                                Arg::Ptr(&work),
                                Arg::Ptr(&lens),
                                Arg::Ptr(&out),
                                Arg::U32(q_heads),
                                Arg::U32(splits),
                                Arg::U32(split),
                                Arg::U32(0),
                                Arg::U32(0),
                                Arg::U32(q_heads),
                            ],
                            None,
                        )
                        .expect("combine");
                    card.synchronize().expect("sync");
                    let mut bytes = vec![0u8; (m * q_heads * d * 4) as usize];
                    out.read(&mut bytes).expect("read");
                    let outputs = bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| u32::from_le_bytes(*c))
                        .collect();
                    (records, outputs, launch.walk)
                };
                let what = format!("d512 q8 kv1 {accumulate:?} splits of {split}");
                let (records, outputs, walk) = run(1);
                assert_eq!(walk, 1, "{what}: one split a block");
                assert!(
                    outputs.iter().all(|&b| f32::from_bits(b).is_finite()),
                    "{what}: an output is not finite"
                );
                for most in [2, 3, 4] {
                    let (walked_records, walked_outputs, walk) = run(most);
                    assert_eq!(walk, most, "{what}: the launch walks {most}");
                    identical(
                        &walked_outputs,
                        &outputs,
                        &format!("{what}: {most} splits a block against one, the outputs"),
                    );
                    identical(
                        &walked_records,
                        &records,
                        &format!("{what}: {most} splits a block against one, the records"),
                    );
                }
                eprintln!(
                    "RING {what}: walks 2, 3 and 4 answer one split a block, {} record bytes and {} outputs equal",
                    records.len(),
                    outputs.len()
                );
            }
        }
    }

    /// Element for element the same bits, NaN payloads included; the first that differs is named.
    fn identical<T: PartialEq + std::fmt::Debug>(a: &[T], b: &[T], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: lengths");
        let at = a.iter().zip(b).position(|(x, y)| x != y);
        assert_eq!(
            at,
            None,
            "{what}: element {at:?} differs ({:?} against {:?})",
            at.map(|i| &a[i]),
            at.map(|i| &b[i])
        );
    }

    /// **The combine that writes the output product's activations** (`paged_flash_combine_blocks_windowed_f32`, Gemma
    /// 4's road) holds, byte for byte, the plain windowed combine followed by the product's own quantiser
    /// (`mxfp4_quantize_f32`, `q4_0_quantize_f32`): over random records of both column kinds, heads of 256 and 512,
    /// rows under and past a window, the records held from a first split above zero, the heads in two launches of a
    /// head group each as the tile road launches them, a NaN column and a huge one.
    #[test]
    #[ignore = "opens card 0"]
    #[allow(clippy::too_many_lines)]
    fn the_combine_writing_activation_blocks_equals_the_combine_and_its_quantiser() {
        use crate::emitter::kernels::{bf16_gemm, mxfp4_quantize, q4_0_gemm};
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let t = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let mut load = |k: Result<PtxKernel, EmitError>| {
            load_kernel(&card, k.expect("builds"), &mut keep).expect("loads")
        };
        let quantisers = [
            (
                ActivationBlocks::Mxfp4,
                load(mxfp4_quantize::mxfp4_quantize_f32(t)),
            ),
            (ActivationBlocks::Q8, load(q4_0_gemm::q4_0_quantize_f32(t))),
            (ActivationBlocks::Bf16, load(bf16_gemm::round_rows_bf16(t))),
        ];
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let read = |b: &crate::driver::DeviceBuffer, len: usize| {
            let mut bytes = vec![0u8; len];
            b.read(&mut bytes).expect("read");
            bytes
        };
        let (m, q_heads, splits, split) = (37u32, 8u32, 6u32, 64u32);
        let group = 4u32;
        let mut checked = 0usize;
        for d in [256u32, PAGED_FLASH_WIDE_HEAD] {
            for columns in [RecordColumns::F32, RecordColumns::Half] {
                for (window, first_split) in [(0u32, 0u32), (150, 0), (150, 2)] {
                    let mut rng =
                        Rng(0x00c0_ffee ^ u64::from(d) << 4 ^ u64::from(window + first_split));
                    let words = record_floats(d, columns) as usize;
                    let held = (splits - first_split) as usize;
                    let lens: Vec<u32> = (0..m)
                        .map(|r| {
                            1 + (((rng.unit() + 1.0) * 0.5 * (splits * split) as f32) as u32 + r)
                                % (splits * split)
                        })
                        .collect();
                    let lens_d = up(&lens
                        .iter()
                        .flat_map(|l| l.to_le_bytes())
                        .collect::<Vec<u8>>());
                    // one workspace a head group: (row, head of the group, held split) records
                    let records: Vec<_> = (0..q_heads / group)
                        .map(|g| {
                            let mut bytes =
                                Vec::with_capacity(m as usize * group as usize * held * words * 4);
                            for record in 0..m as usize * group as usize * held {
                                let mut words_of = vec![0u8; words * 4];
                                let (mx, l) = (rng.unit() * 6.0, 0.5 + (rng.unit() + 1.0));
                                words_of[..4].copy_from_slice(&mx.to_le_bytes());
                                words_of[4..8].copy_from_slice(&l.to_le_bytes());
                                for c in 0..d as usize {
                                    let mut v = rng.unit() * 3.0;
                                    // a huge column, and a NaN, in a few records
                                    if record % 97 == 5 && c == 40 {
                                        v = 6.0e4;
                                    }
                                    if record % 131 == 7 && c == 70 && g == 1 {
                                        v = f32::NAN;
                                    }
                                    match columns {
                                        RecordColumns::F32 => words_of[16 + 4 * c..20 + 4 * c]
                                            .copy_from_slice(&v.to_le_bytes()),
                                        RecordColumns::Half => {
                                            let h = if v.is_nan() { 0x7e00 } else { half(v) };
                                            words_of[16 + 2 * c..18 + 2 * c]
                                                .copy_from_slice(&h.to_le_bytes());
                                        }
                                    }
                                }
                                bytes.extend_from_slice(&words_of);
                            }
                            up(&bytes)
                        })
                        .collect();
                    let width = (q_heads * d) as usize;
                    let launch =
                        |combine: &crate::driver::Function,
                         outs: &[&crate::driver::DeviceBuffer]| {
                            for (g, records) in records.iter().enumerate() {
                                let cc = paged_flash_combine_launch_config(m, group, d)
                                    .expect("combine launch");
                                let mut args = vec![Arg::Ptr(records), Arg::Ptr(&lens_d)];
                                args.extend(outs.iter().map(|b| Arg::Ptr(b)));
                                args.extend([
                                    Arg::U32(q_heads),
                                    Arg::U32(splits),
                                    Arg::U32(split),
                                    Arg::U32(0),
                                    Arg::U32(g as u32 * group),
                                    Arg::U32(group),
                                    Arg::U32(window),
                                    Arg::U32(first_split),
                                ]);
                                combine
                                    .launch(cc.grid, cc.block, 0, &args, None)
                                    .expect("combine");
                            }
                            card.synchronize().expect("sync");
                        };
                    let plain = load(paged_flash_combine_windowed_f32(
                        t,
                        d,
                        match columns {
                            RecordColumns::F32 => AttentionAccumulate::F32,
                            RecordColumns::Half => AttentionAccumulate::F16,
                        },
                    ));
                    let out = up(&vec![0u8; m as usize * width * 4]);
                    launch(&plain, &[&out]);
                    for (blocks, quantiser) in &quantisers {
                        let (code_bytes, block_bytes) = blocks.row_bytes(width);
                        let (code_len, block_len) =
                            (m as usize * code_bytes, m as usize * block_bytes);
                        let (codes_a, blocks_a) =
                            (up(&vec![0x5a; code_len]), up(&vec![0x5a; block_len]));
                        match blocks {
                            ActivationBlocks::Bf16 => {
                                let pairs = m * width as u32 / 2;
                                let config = bf16_gemm::round_rows_launch_config(pairs)
                                    .expect("round launch");
                                quantiser
                                    .launch(
                                        config.grid,
                                        config.block,
                                        0,
                                        &[Arg::Ptr(&out), Arg::Ptr(&codes_a), Arg::U32(pairs)],
                                        None,
                                    )
                                    .expect("round");
                            }
                            _ => {
                                let config = match blocks {
                                    ActivationBlocks::Mxfp4 => {
                                        mxfp4_quantize::launch_config(width as u32, m)
                                            .expect("launch")
                                    }
                                    _ => q4_0_gemm::quantize_launch_config(width as u32, m)
                                        .expect("launch"),
                                };
                                quantiser
                                    .launch(
                                        config.grid,
                                        config.block,
                                        0,
                                        &[
                                            Arg::Ptr(&out),
                                            Arg::Ptr(&codes_a),
                                            Arg::Ptr(&blocks_a),
                                            Arg::U32(width as u32),
                                            Arg::U32(m),
                                        ],
                                        None,
                                    )
                                    .expect("quantiser");
                            }
                        }
                        card.synchronize().expect("sync");
                        let fused = load(paged_flash_combine_blocks_windowed_f32(
                            t,
                            d,
                            match columns {
                                RecordColumns::F32 => AttentionAccumulate::F32,
                                RecordColumns::Half => AttentionAccumulate::F16,
                            },
                            *blocks,
                        ));
                        let (codes_b, blocks_b) =
                            (up(&vec![0xa5; code_len]), up(&vec![0xa5; block_len]));
                        launch(&fused, &[&codes_b, &blocks_b]);
                        let what = format!(
                            "d{d} {columns:?} window {window} first split {first_split} {blocks:?}"
                        );
                        identical(
                            &read(&codes_a, code_len),
                            &read(&codes_b, code_len),
                            &format!("{what}: codes"),
                        );
                        identical(
                            &read(&blocks_a, block_len),
                            &read(&blocks_b, block_len),
                            &format!("{what}: blocks"),
                        );
                        checked += code_len + block_len;
                    }
                    let mut outputs = vec![0u8; m as usize * width * 4];
                    out.read(&mut outputs).expect("read");
                    let nan = outputs
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .filter(|c| f32::from_le_bytes(**c).is_nan())
                        .count();
                    assert!(
                        nan > 0,
                        "d{d} {columns:?}: the NaN column reached no output"
                    );
                }
            }
        }
        eprintln!("ACTIVATION COMBINE: {checked} bytes equal");
    }

    /// **Records of half columns answer the bits of `f32` columns** (half accumulators, sm_86's default): the decode
    /// kernel and the prompt tile kernel over a plain pool at heads of 96 (the decode kernel's unshared columns), 128, 256
    /// and 512, over an E4M3 pool at 128 and under sliding windows at 256, and the plain, windowed, gated and quantised
    /// combines, each run with records of half columns (the rule, [`RecordColumns::of`]) and of `f32` columns (the halves
    /// widened in the split kernel, as before the rule), one workspace in `f32` columns and each road's launches sized by
    /// its own columns (half columns take more heads a launch):
    /// every output, bit for bit (NaN payloads included), over a clean pool, one with an infinite key and one whose values
    /// overflow the half accumulators of `P V` (saturated or kept infinite by the width's rule).
    #[test]
    #[ignore = "opens card 0"]
    fn half_record_columns_answer_the_bits_of_f32_columns() {
        let mut gated_checked = 0;
        let mut quantised_checked = 0;
        for (head_dim, q_heads, kv_heads, window, e4m3) in [
            (96, 16, 4, None, false),
            (128, 16, 2, None, false),
            (256, 8, 1, None, false),
            (PAGED_FLASH_WIDE_HEAD, 8, 1, None, false),
            (128, 16, 2, None, true),
            (256, 8, 1, Some(512), false),
            (256, 8, 1, Some(100), false),
        ] {
            let poisons: &[Poison] = if e4m3 {
                &[Poison::Clean, Poison::PastTheSeats]
            } else {
                &[Poison::Clean, Poison::InfiniteKey, Poison::LargeValues]
            };
            for &poison in poisons {
                let run = |records: RecordColumns| {
                    windowed(
                        head_dim,
                        q_heads,
                        kv_heads,
                        window,
                        Some(AttentionAccumulate::F16),
                        e4m3,
                        poison,
                        Layout {
                            records: Some(records),
                            ..THREE_SEATS
                        },
                    )
                };
                let (half, single) = (run(RecordColumns::Half), run(RecordColumns::F32));
                let what = format!(
                    "d{head_dim} q{q_heads} kv{kv_heads} window {window:?} e4m3={e4m3} poison {}",
                    match poison {
                        Poison::Clean => "clean",
                        Poison::InfiniteKey => "infinite key",
                        Poison::ThirdSeatValues => "third seat's values",
                        Poison::PastTheSeats => "past the seats",
                        Poison::LargeValues => "large values",
                        Poison::CodesHalf | Poison::Codes => "codes",
                        Poison::MaskedValue => "masked value",
                    }
                );
                assert!(half.tiled > 0, "{what}: no row ran through the tile kernel");
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                for (road, a, b) in [
                    ("batch", &half.batch, &single.batch),
                    ("solo", &half.solo, &single.solo),
                    ("tile", &half.tile, &single.tile),
                    ("gated", &half.gated, &single.gated),
                ] {
                    identical(&bits(a), &bits(b), &format!("{what}: {road}"));
                }
                identical(
                    &half.quantised,
                    &single.quantised,
                    &format!("{what}: quantised"),
                );
                gated_checked += usize::from(!half.gated.is_empty());
                quantised_checked += usize::from(!half.quantised.is_empty());
                eprintln!(
                    "HALF RECORDS {what}: {} outputs equal, {} not finite; gated {}, quantised {} bytes",
                    half.batch.len(),
                    half.batch.iter().filter(|x| !x.is_finite()).count(),
                    half.gated.len(),
                    half.quantised.len()
                );
            }
        }
        // the gated and quantised combines ran over every plain pool below heads of 512 (widths of 32s, all three here)
        assert_eq!((gated_checked, quantised_checked), (9, 9));
    }

    /// **The selected attention's fixture**: three seats of 128 prompt rows of Qwen4-35B-A3B's attention shape (16 query
    /// heads over 2 key heads of 256), the first short of the selection's budget (every block selected), the others past
    /// it, over random f16 pools; the pass's lengths, table and queries, and the engine's plan for them.
    struct Selected {
        card: std::sync::Arc<crate::driver::Card>,
        t: crate::kernel::Target,
        plan: crate::engine::FlashDecodePlan,
        head_dim: u32,
        q_heads: u32,
        kv_heads: u32,
        per_seat: u32,
        firsts: Vec<u32>,
        max_blocks: usize,
        lens: Vec<u32>,
        keys: Vec<u16>,
        values: Vec<u16>,
        q_host: Vec<f32>,
        k_pool: crate::driver::DeviceBuffer,
        v_pool: crate::driver::DeviceBuffer,
        q: crate::driver::DeviceBuffer,
        table: crate::driver::DeviceBuffer,
        len_d: crate::driver::DeviceBuffer,
        work: crate::driver::DeviceBuffer,
        work_floats: usize,
        /// The pools of E4M3 codes beside the half pools ([`Self::over_codes`]) and the layer's `k_scale` and `v_scale`,
        /// the last words of every launch that reads them (the fixture's keys and values the widened codes times them).
        codes: Option<(
            crate::driver::DeviceBuffer,
            crate::driver::DeviceBuffer,
            (f32, f32),
        )>,
        /// The host's copies of the pools of codes (the keys', the values'), which a store of codes lays out.
        code_bytes: Option<(Vec<u8>, Vec<u8>)>,
    }

    /// The rows' outputs of one selection: the decode attention in batches and every row alone, the prompt pass as the
    /// engine cuts it through each tile kernel run, and the rows the first tile kernel took.
    struct SelectedRun {
        batch: Vec<f32>,
        solo: Vec<f32>,
        tiles: Vec<Vec<f32>>,
        tiled: u32,
    }

    impl SelectedRun {
        /// The prompt pass through the first tile kernel run.
        fn tile(&self) -> &[f32] {
            &self.tiles[0]
        }
    }

    impl Selected {
        /// Three seats of 128 rows: one inside the budget of 512 blocks (2,048 positions), one past it, one far past it
        /// (several splits on every architecture).
        fn new(accumulate: Option<AttentionAccumulate>) -> Self {
            Self::with(accumulate, &[37, 2_900, 9_000], 128)
        }

        /// Seats of `per_seat` rows whose chunks start at `firsts`.
        fn with(accumulate: Option<AttentionAccumulate>, firsts: &[u32], per_seat: u32) -> Self {
            Self::with_at(None, accumulate, firsts, per_seat)
        }

        /// [`Self::with`] with kernels built for `target` (the card's own where `None`; a lower target's text is
        /// compiled by the driver's JIT on the card).
        fn with_at(
            target: Option<crate::kernel::Target>,
            accumulate: Option<AttentionAccumulate>,
            firsts: &[u32],
            per_seat: u32,
        ) -> Self {
            let card = Driver::load().expect("driver").open(0).expect("card 0");
            let t =
                target.unwrap_or_else(|| crate::engine::target_of(&card).expect("a served card"));
            let (head_dim, q_heads, kv_heads) = (256u32, 16u32, 2u32);
            let bp = CUDA_POOL_BLOCK_POSITIONS;
            let firsts = firsts.to_vec();
            let seats = firsts.len() as u32;
            let m = seats * per_seat;
            let max_blocks =
                (firsts.iter().max().copied().unwrap_or(0) + per_seat).div_ceil(bp) as usize;
            let limits = EngineLimits {
                seats: seats as usize,
                pool_blocks: seats as usize * max_blocks,
                max_blocks,
                max_rows: m as usize,
                verify_lanes: 0,
                state_pages: 0,
                attention_accumulate: accumulate,
            };
            let plan = flash_decode_plan(t, head_dim, q_heads, kv_heads, &limits).expect("a plan");
            let up = |bytes: &[u8]| {
                let b = card.alloc(bytes.len().max(16)).expect("alloc");
                b.write(bytes).expect("write");
                b
            };
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
            let pool_elems = seats as usize * max_blocks * (kv_heads * bp * head_dim) as usize;
            let mut halves = |scale: f32| -> Vec<u16> {
                (0..pool_elems).map(|_| half(rng.unit() * scale)).collect()
            };
            let (keys, values) = (halves(2.0), halves(1.0));
            let bytes = |h: &[u16]| h.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
            let width = (q_heads * head_dim) as usize;
            let q_host: Vec<f32> = (0..m as usize * width).map(|_| rng.unit() * 3.0).collect();
            let lens: Vec<u32> = (0..m)
                .map(|r| firsts[(r / per_seat) as usize] + r % per_seat + 1)
                .collect();
            let a = plan.accumulate;
            let work_floats =
                split_workspace_floats(plan.rows as usize, q_heads, head_dim, plan.splits, a).max(
                    prompt_workspace_floats(
                        head_dim,
                        prompt_tile_splits(head_dim, plan.splits, a),
                        a,
                    ),
                );
            Self {
                k_pool: up(&bytes(&keys)),
                v_pool: up(&bytes(&values)),
                q: up(&q_host
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>()),
                table: up(&(0..m)
                    .flat_map(|r| {
                        let seat = r / per_seat;
                        (0..max_blocks as u32)
                            .flat_map(move |b| (seat * max_blocks as u32 + b).to_le_bytes())
                    })
                    .collect::<Vec<u8>>()),
                len_d: up(&lens
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>()),
                work: card.alloc(work_floats * 4).expect("workspace"),
                card,
                t,
                plan,
                head_dim,
                q_heads,
                kv_heads,
                per_seat,
                firsts,
                max_blocks,
                lens,
                keys,
                values,
                q_host,
                work_floats,
                codes: None,
                code_bytes: None,
            }
        }

        /// **A fixture over one pool of E4M3 codes** under the layer's scales `(k_scale, v_scale)`: its half pools hold
        /// each code's value times its scale (exact for powers of two), and its pools of codes the codes themselves, read
        /// by [`Self::run_over_codes`] with the scales as the launches' last words.
        fn over_codes(
            target: crate::kernel::Target,
            accumulate: Option<AttentionAccumulate>,
            scales: (f32, f32),
        ) -> Self {
            use crate::emitter::kernels::kv_e4m3::{e4m3_decode_bits, e4m3_encode_bits};
            let mut fx = Self::with_at(Some(target), accumulate, &[37, 2_900, 9_000], 128);
            let mut rng = Rng(0x2545_f491_4f6c_dd1d);
            let mut draw = |n: usize, spread: f32, scale: f32| -> (Vec<u8>, Vec<u16>) {
                // held to the codes' range, so a tiny scale still draws every code
                let spread = spread.min(crate::emitter::kernels::kv_e4m3::KV_E4M3_MAX * scale);
                let codes: Vec<u8> = (0..n)
                    .map(|_| e4m3_encode_bits(rng.unit() * spread / scale))
                    .collect();
                let widened = codes
                    .iter()
                    .map(|&code| half(e4m3_decode_bits(code).expect("a finite code") * scale))
                    .collect();
                (codes, widened)
            };
            let n = fx.keys.len();
            let ((key_codes, keys), (value_codes, values)) =
                (draw(n, 2.0, scales.0), draw(n, 1.0, scales.1));
            let up = |bytes: &[u8]| {
                let b = fx.card.alloc(bytes.len().max(16)).expect("alloc");
                b.write(bytes).expect("write");
                b
            };
            let bytes = |h: &[u16]| h.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
            let (k_pool, v_pool) = (up(&bytes(&keys)), up(&bytes(&values)));
            let codes = Some((up(&key_codes), up(&value_codes), scales));
            fx.k_pool = k_pool;
            fx.v_pool = v_pool;
            fx.keys = keys;
            fx.values = values;
            fx.codes = codes;
            fx.code_bytes = Some((key_codes, value_codes));
            fx
        }

        /// **NaN value codes planted** (`0x7f`) at position `at` of every seat, element 5 of key head 0 (its pool of codes
        /// written again; the half pools keep their numbers): a row whose selection takes the position's block is NaN in
        /// that head's queries, a row that leaves it out never reads it.
        fn plant_value_nans(&mut self, at: u32) {
            let (head_dim, kv_heads) = (self.head_dim as usize, self.kv_heads as usize);
            let bp = CUDA_POOL_BLOCK_POSITIONS as usize;
            let (max_blocks, seats) = (self.max_blocks, self.firsts.len());
            let (_, values) = self.code_bytes.as_mut().expect("a fixture over codes");
            for seat in 0..seats {
                let block = seat * max_blocks + at as usize / bp;
                let slot = at as usize % bp;
                values[(block * kv_heads * bp + slot) * head_dim + 5] = 0x7f;
            }
            let (_, v_codes, _) = self.codes.as_ref().expect("a fixture over codes");
            v_codes.write(values).expect("the planted codes");
        }

        /// The selection's words a row: a bit for each block of 4 positions the table reaches.
        fn words(&self) -> u32 {
            (self.max_blocks as u32 * CUDA_POOL_BLOCK_POSITIONS / SELECTION_BLOCK_POSITIONS)
                .div_ceil(32)
        }

        /// The selection of every row as `chosen(row, block)` names its complete blocks (the bits past them left clear).
        fn selection(&self, chosen: impl Fn(usize, u32) -> bool) -> Vec<u32> {
            let words = self.words() as usize;
            let mut select = vec![0u32; self.lens.len() * words];
            for (row, &len) in self.lens.iter().enumerate() {
                for block in 0..len / SELECTION_BLOCK_POSITIONS {
                    if chosen(row, block) {
                        select[row * words + (block / 32) as usize] |= 1 << (block % 32);
                    }
                }
            }
            select
        }

        /// Whether `row` attends key position `at`: its tail, or a block its selection sets.
        fn attends(&self, select: &[u32], row: usize, at: u32) -> bool {
            let words = self.words() as usize;
            let (len, block) = (self.lens[row], at / SELECTION_BLOCK_POSITIONS);
            at < len
                && (block >= len / SELECTION_BLOCK_POSITIONS
                    || select[row * words + (block / 32) as usize] >> (block % 32) & 1 == 1)
        }

        /// The rows' outputs through `decode` and `combine` and each prompt tile kernel of `tiles` (its [`PromptTile`]),
        /// the selected kernels' with `select` (its words uploaded), the kernels without a selection (64-row tiles) with
        /// `None`. `store` (the selected kernels alone past [`Store::Pool`]): every odd pool block lies in a mapped host
        /// store at slot `id / 2`, laid out as the pools (a slot a block, its key heads head-major), the table naming the
        /// store's id `pool_blocks + id / 2` and the pool's copy NaN, so a block read from the pool reaches an output;
        /// [`Store::Staged`]: the prompt tiles read the store's slots out of a copy on the card, a launch the splits a
        /// staged pass launches together (`STAGED_PARTS_A_LAUNCH`), their records in the run's slots, while the decode
        /// attention reads the store in place.
        fn run(
            &self,
            kernels: (&Function, &Function),
            tiles: &[(&Function, PromptTile)],
            select: Option<&[u32]>,
            store: Store,
        ) -> SelectedRun {
            self.run_with(kernels, tiles, select, (store, false, 0))
        }

        /// [`Self::run`] over the fixture's pools of codes ([`Self::over_codes`]), the E4M3 builds' scales their last
        /// words.
        fn run_over_codes(
            &self,
            kernels: (&Function, &Function),
            tiles: &[(&Function, PromptTile)],
            select: Option<&[u32]>,
        ) -> SelectedRun {
            assert!(self.codes.is_some(), "a fixture over codes");
            self.run_with(kernels, tiles, select, (Store::Pool, true, 0))
        }

        /// **The records of the pass's first tile run over the fixture's pools of codes, and the decode attention's of
        /// the same rows** (the run as [`prompt_runs`] cuts it, every head in one launch of `tiles`; `decode` over the
        /// run's rows in one launch under the run's splits, so both lay a record out at `[row][head][split]`): the
        /// words of each record a row reaches (`split * z < len`), its maximum, its sum and its output's columns (the
        /// two spare words left out), the tile's and the decode attention's.
        fn first_run_records(&self, decode: &Function, tiles: &Function) -> [Vec<u32>; 2] {
            let (k_pool, v_pool, (k_scale, v_scale)) = self
                .codes
                .as_ref()
                .map(|(k, v, scales)| (k, v, *scales))
                .expect("a fixture over codes");
            let (q_heads, kv_heads, head_dim, per_seat) =
                (self.q_heads, self.kv_heads, self.head_dim, self.per_seat);
            let (a, max_blocks) = (self.plan.accumulate, self.max_blocks);
            let m = self.lens.len() as u32;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let (first_tile, count, first_row, rows, splits, split) = prompt_runs(
                self.t,
                per_seat,
                &self.firsts,
                kv_heads,
                (head_dim, a),
                (0, None, None),
                self.work_floats,
            )
            .into_iter()
            .find_map(|run| match run {
                PromptAttentionRun::Tiles {
                    first_tile,
                    tiles,
                    first_row,
                    rows,
                    splits,
                    split,
                    ..
                } => Some((first_tile, tiles, first_row, rows, splits, split)),
                PromptAttentionRun::Rows { .. } => None,
            })
            .expect("a tile run");
            let floats = record_floats(head_dim, RecordColumns::of(a)) as usize;
            let bytes = rows as usize * q_heads as usize * splits as usize * floats * 4;
            let work = self.card.alloc(bytes).expect("the records");
            let tail = || [Arg::U32(k_scale.to_bits()), Arg::U32(v_scale.to_bits())];
            let read = || -> Vec<u32> {
                self.card.synchronize().unwrap();
                let mut raw = vec![0u8; bytes];
                work.read(&mut raw).unwrap();
                #[allow(clippy::chunks_exact_to_as_chunks)]
                // as_chunks is newer than the workspace's rustc
                let words: Vec<u32> = raw
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                    .collect();
                words
                    .chunks_exact(floats)
                    .enumerate()
                    .filter(|(at, _)| {
                        let (row, z) = (at / (q_heads * splits) as usize, at % splits as usize);
                        z as u32 * split < self.lens[first_row as usize + row]
                    })
                    .flat_map(|(_, record)| record[..2].iter().chain(&record[4..]).copied())
                    .collect()
            };
            work.fill(0xff).unwrap();
            let span = PromptSplitSpan {
                first: 0,
                count: splits,
                splits,
                split,
            };
            let fc = paged_flash_split_launch_config(
                m,
                per_seat,
                q_heads,
                head_dim,
                span,
                prompt_walk(self.t, head_dim),
            )
            .unwrap()
            .over_elements_selected(head_dim, 1, false)
            .spread(q_heads, count, self.card.info().multiprocessors);
            let mut args = vec![
                Arg::Ptr(&self.q),
                Arg::Ptr(k_pool),
                Arg::Ptr(v_pool),
                Arg::Ptr(&self.table),
                Arg::Ptr(&self.len_d),
                Arg::Ptr(&work),
                Arg::U32(q_heads),
                Arg::U32(kv_heads),
                Arg::U32(max_blocks as u32),
                Arg::U32(per_seat),
                Arg::U32(splits),
                Arg::U32(split),
                Arg::U32(0u32.wrapping_sub(first_row)),
                Arg::U32(scale.to_bits()),
                Arg::U32(first_tile),
                Arg::U32(0),
                Arg::U32(q_heads),
                Arg::U32(0),
                Arg::U32(fc.walk),
                Arg::U32(fc.walkers),
            ];
            args.extend(tail());
            tiles
                .launch(
                    fc.config.grid,
                    fc.config.block,
                    fc.config.dynamic_shared_bytes,
                    &args,
                    None,
                )
                .unwrap();
            let tile = read();
            work.fill(0xff).unwrap();
            let (r, n) = (first_row as usize, rows as usize);
            let width = (q_heads * head_dim) as usize;
            let v_q = self.q.view(r * width * 4, n * width * 4).unwrap();
            let v_table = self
                .table
                .view(r * max_blocks * 4, n * max_blocks * 4)
                .unwrap();
            let v_len = self.len_d.view(r * 4, n * 4).unwrap();
            let mut args = vec![
                Arg::View(&v_q),
                Arg::Ptr(k_pool),
                Arg::Ptr(v_pool),
                Arg::View(&v_table),
                Arg::View(&v_len),
                Arg::Ptr(&work),
                Arg::U32(q_heads),
                Arg::U32(kv_heads),
                Arg::U32(max_blocks as u32),
                Arg::U32(1),
                Arg::U32(splits),
                Arg::U32(split),
                Arg::U32(0),
                Arg::U32(scale.to_bits()),
                Arg::U64(0),
                Arg::U64(0),
                Arg::U32(u32::MAX),
            ];
            args.extend(tail());
            let dc = paged_flash_decode_launch_config(rows, kv_heads, splits).unwrap();
            decode.launch(dc.grid, dc.block, 0, &args, None).unwrap();
            [tile, read()]
        }

        /// [`Self::run_with`]'s last word: `over_codes` the fixture's pools of codes, and `slot_from` the first store slot
        /// the table names (the store's base taken back by as many slots, so the same bytes are read at slots past it).
        #[allow(clippy::too_many_lines)]
        fn run_with(
            &self,
            (decode, combine): (&Function, &Function),
            tiles: &[(&Function, PromptTile)],
            select: Option<&[u32]>,
            (store, over_codes, slot_from): (Store, bool, u32),
        ) -> SelectedRun {
            let codes = self.codes.as_ref().filter(|_| over_codes);
            let stored = store != Store::Pool;
            assert!(
                !stored || select.is_some(),
                "a store is read by the selected kernels"
            );
            let (q_heads, kv_heads, head_dim, per_seat) =
                (self.q_heads, self.kv_heads, self.head_dim, self.per_seat);
            let (plan, max_blocks) = (self.plan, self.max_blocks);
            let m = self.lens.len() as u32;
            let width = (q_heads * head_dim) as usize;
            let words = self.words();
            let up = |bytes: &[u8]| {
                let b = self.card.alloc(bytes.len().max(16)).expect("alloc");
                b.write(bytes).expect("write");
                b
            };
            let block = (kv_heads * CUDA_POOL_BLOCK_POSITIONS * head_dim) as usize;
            let pool_blocks = self.keys.len() / block;
            let halves = |h: &[u16]| h.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
            // the store of each side (and its copy on the card where staged), and the pool and the table the kernels read
            let mut stores = Vec::new();
            let mut staged_copies = Vec::new();
            // a side's bytes (`eb` an element: halves, or codes), its odd blocks moved to the store and its pool's copy of
            // them NaN
            let eb = if codes.is_some() { 1 } else { 2 };
            let slot_bytes = block * eb;
            let mut pool_of = |side: Vec<u8>| {
                let (mut store_buffer, address) = self
                    .card
                    .alloc_pinned_mapped(pool_blocks.div_ceil(2) * slot_bytes)
                    .expect("a mapped store");
                let mut pool = side.clone();
                let mut slots = vec![0u8; pool_blocks.div_ceil(2) * slot_bytes];
                for id in (1..pool_blocks).step_by(2) {
                    slots[id / 2 * slot_bytes..(id / 2 + 1) * slot_bytes]
                        .copy_from_slice(&side[id * slot_bytes..(id + 1) * slot_bytes]);
                    for (i, byte) in pool[id * slot_bytes..(id + 1) * slot_bytes]
                        .iter_mut()
                        .enumerate()
                    {
                        *byte = match (eb, i % 2) {
                            (1, _) => 0x7f,
                            (_, 0) => 0x00,
                            _ => 0x7e,
                        };
                    }
                }
                store_buffer.copy_in(0, &slots).expect("the store's slots");
                stores.push(store_buffer);
                let back = u64::from(slot_from) * slot_bytes as u64;
                let staged_at = (store == Store::Staged).then(|| {
                    let copy = up(&slots);
                    let at = copy.address().wrapping_sub(back);
                    staged_copies.push(copy);
                    at
                });
                (up(&pool), address.wrapping_sub(back), staged_at)
            };
            let stored_pools = stored.then(|| {
                let (key_side, value_side) = match &self.code_bytes {
                    Some((keys, values)) if codes.is_some() => (keys.clone(), values.clone()),
                    _ => (halves(&self.keys), halves(&self.values)),
                };
                let ((k_pool, k_store, k_staged), (v_pool, v_store, v_staged)) =
                    (pool_of(key_side), pool_of(value_side));
                let entries = pool_blocks as u32;
                let table: Vec<u8> = (0..m)
                    .flat_map(|r| {
                        let seat = r / per_seat;
                        (0..max_blocks as u32).flat_map(move |b| {
                            let id = seat * max_blocks as u32 + b;
                            if id % 2 == 1 {
                                entries + slot_from + id / 2
                            } else {
                                id
                            }
                            .to_le_bytes()
                        })
                    })
                    .collect();
                let staged = k_staged.zip(v_staged).map(|(k, v)| (k, v, entries));
                (
                    k_pool,
                    v_pool,
                    up(&table),
                    (k_store, v_store, entries),
                    staged,
                )
            });
            let (k_pool, v_pool, table, tier, staged) = match &stored_pools {
                Some((k_pool, v_pool, table, tier, staged)) => {
                    (k_pool, v_pool, table, *tier, *staged)
                }
                None => (
                    codes.map_or(&self.k_pool, |(k, _, _)| k),
                    codes.map_or(&self.v_pool, |(_, v, _)| v),
                    &self.table,
                    (0, 0, u32::MAX),
                    None,
                ),
            };
            // what the prompt tiles read a store slot over: the copy on the card where staged, else the store in place
            let tile_tier = staged.unwrap_or(tier);
            let select_d = select.map(|select| {
                let bytes: Vec<u8> = select.iter().flat_map(|v| v.to_le_bytes()).collect();
                let b = self.card.alloc(bytes.len()).expect("alloc");
                b.write(&bytes).expect("write");
                b
            });
            let scale = 1.0 / (head_dim as f32).sqrt();
            let outs = [0, 1].map(|_| self.card.alloc(m as usize * width * 4).expect("out"));
            let decode_rows =
                |out: &crate::driver::DeviceBuffer, from: u32, to: u32, chunk: u32| {
                    let mut first = from;
                    while first < to {
                        let count = (to - first).min(chunk);
                        let (r, n) = (first as usize, count as usize);
                        let v_q = self.q.view(r * width * 4, n * width * 4).unwrap();
                        let v_table = table.view(r * max_blocks * 4, n * max_blocks * 4).unwrap();
                        let v_len = self.len_d.view(r * 4, n * 4).unwrap();
                        let v_out = out.view(r * width * 4, n * width * 4).unwrap();
                        let v_select = select_d.as_ref().map(|b| {
                            b.view(r * words as usize * 4, n * words as usize * 4)
                                .unwrap()
                        });
                        let fc =
                            paged_flash_decode_launch_config(count, kv_heads, plan.splits).unwrap();
                        let mut args = vec![
                            Arg::View(&v_q),
                            Arg::Ptr(k_pool),
                            Arg::Ptr(v_pool),
                            Arg::View(&v_table),
                            Arg::View(&v_len),
                            Arg::Ptr(&self.work),
                            Arg::U32(q_heads),
                            Arg::U32(kv_heads),
                            Arg::U32(max_blocks as u32),
                            Arg::U32(1),
                            Arg::U32(plan.splits),
                            Arg::U32(plan.split),
                            Arg::U32(0),
                            Arg::U32(scale.to_bits()),
                            Arg::U64(tier.0),
                            Arg::U64(tier.1),
                            Arg::U32(tier.2),
                        ];
                        if let Some(v_select) = &v_select {
                            args.extend([Arg::View(v_select), Arg::U32(words)]);
                        }
                        if let Some((_, _, (k_scale, v_scale))) = codes {
                            args.extend([Arg::U32(k_scale.to_bits()), Arg::U32(v_scale.to_bits())]);
                        }
                        decode.launch(fc.grid, fc.block, 0, &args, None).unwrap();
                        let cc =
                            paged_flash_combine_launch_config(count, q_heads, head_dim).unwrap();
                        combine
                            .launch(
                                cc.grid,
                                cc.block,
                                0,
                                &[
                                    Arg::Ptr(&self.work),
                                    Arg::View(&v_len),
                                    Arg::View(&v_out),
                                    Arg::U32(q_heads),
                                    Arg::U32(plan.splits),
                                    Arg::U32(plan.split),
                                    Arg::U32(0),
                                    Arg::U32(0),
                                    Arg::U32(q_heads),
                                ],
                                None,
                            )
                            .unwrap();
                        self.card.synchronize().unwrap();
                        first += count;
                    }
                };
            decode_rows(&outs[0], 0, m, plan.rows);
            decode_rows(&outs[1], 0, m, 1);
            let a = plan.accumulate;
            let read = |b: &crate::driver::DeviceBuffer| {
                let mut bytes = vec![0u8; m as usize * width * 4];
                b.read(&mut bytes).unwrap();
                #[allow(clippy::chunks_exact_to_as_chunks)]
                // as_chunks is newer than the workspace's rustc
                bytes
                    .chunks_exact(4)
                    .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                    .collect::<Vec<f32>>()
            };
            let mut tiled = 0;
            let mut tile_outs = Vec::new();
            for (index, &(tiles_fn, tile)) in tiles.iter().enumerate() {
                assert!(
                    select.is_some() || tile == PromptTile::Rows,
                    "the kernels without a selection run 64-row tiles"
                );
                let out = self.card.alloc(m as usize * width * 4).expect("out");
                for run in prompt_runs(
                    self.t,
                    per_seat,
                    &self.firsts,
                    kv_heads,
                    (head_dim, a),
                    (
                        0,
                        select.map(|_| SelectedPrompt {
                            tile,
                            rows_from: u32::MAX,
                        }),
                        None,
                    ),
                    self.work_floats,
                ) {
                    match run {
                        PromptAttentionRun::Rows { first_row, rows } => {
                            decode_rows(&out, first_row, first_row + rows, plan.rows);
                        }
                        PromptAttentionRun::Tiles {
                            first_tile,
                            tiles: count,
                            first_row,
                            rows,
                            splits,
                            split,
                            ..
                        } => {
                            if index == 0 {
                                tiled += rows;
                            }
                            // the run's splits in one launch, or (staged) in the staged pass's launches of parts
                            let together = if store == Store::Staged {
                                crate::engine::staged_reads::STAGED_PARTS_A_LAUNCH as u32
                            } else {
                                splits
                            };
                            let group = tile.head_group(prompt_head_group(
                                self.t,
                                rows,
                                splits,
                                q_heads,
                                head_dim,
                                a,
                                self.work_floats,
                            ));
                            for head_first in (0..q_heads).step_by(group as usize) {
                                let heads = group.min(q_heads - head_first);
                                for first in (0..splits).step_by(together as usize) {
                                    let span = PromptSplitSpan {
                                        first,
                                        count: together.min(splits - first),
                                        splits,
                                        split,
                                    };
                                    let fc = paged_flash_split_launch_config(
                                        m,
                                        per_seat,
                                        q_heads,
                                        head_dim,
                                        span,
                                        prompt_walk(self.t, head_dim),
                                    )
                                    .unwrap()
                                    .over_elements_selected(
                                        head_dim,
                                        if codes.is_some() { 1 } else { 2 },
                                        select.is_some(),
                                    )
                                    .spread(
                                        heads / tile.heads(),
                                        count,
                                        self.card.info().multiprocessors,
                                    );
                                    let mut args = vec![
                                        Arg::Ptr(&self.q),
                                        Arg::Ptr(k_pool),
                                        Arg::Ptr(v_pool),
                                        Arg::Ptr(table),
                                        Arg::Ptr(&self.len_d),
                                        Arg::Ptr(&self.work),
                                        Arg::U32(q_heads),
                                        Arg::U32(kv_heads),
                                        Arg::U32(max_blocks as u32),
                                        Arg::U32(per_seat),
                                        Arg::U32(splits),
                                        Arg::U32(split),
                                        Arg::U32(0u32.wrapping_sub(first_row)),
                                        Arg::U32(scale.to_bits()),
                                        Arg::U32(first_tile),
                                        Arg::U32(head_first),
                                        Arg::U32(heads),
                                        Arg::U32(first),
                                        Arg::U32(fc.walk),
                                        Arg::U32(fc.walkers),
                                    ];
                                    if let Some(select_d) = &select_d {
                                        args.extend([
                                            Arg::Ptr(select_d),
                                            Arg::U32(words),
                                            Arg::U64(tile_tier.0),
                                            Arg::U64(tile_tier.1),
                                            Arg::U32(tile_tier.2),
                                        ]);
                                    }
                                    if let Some((_, _, (k_scale, v_scale))) = codes {
                                        args.extend([
                                            Arg::U32(k_scale.to_bits()),
                                            Arg::U32(v_scale.to_bits()),
                                        ]);
                                    }
                                    tiles_fn
                                        .launch(
                                            fc.config.grid,
                                            fc.config.block,
                                            fc.config.dynamic_shared_bytes,
                                            &args,
                                            None,
                                        )
                                        .unwrap();
                                }
                                let v_len = self
                                    .len_d
                                    .view(first_row as usize * 4, rows as usize * 4)
                                    .unwrap();
                                let v_out = out
                                    .view(first_row as usize * width * 4, rows as usize * width * 4)
                                    .unwrap();
                                let cc = paged_flash_combine_launch_config(rows, heads, head_dim)
                                    .unwrap();
                                combine
                                    .launch(
                                        cc.grid,
                                        cc.block,
                                        0,
                                        &[
                                            Arg::Ptr(&self.work),
                                            Arg::View(&v_len),
                                            Arg::View(&v_out),
                                            Arg::U32(q_heads),
                                            Arg::U32(splits),
                                            Arg::U32(split),
                                            Arg::U32(0),
                                            Arg::U32(head_first),
                                            Arg::U32(heads),
                                        ],
                                        None,
                                    )
                                    .unwrap();
                            }
                            self.card.synchronize().unwrap();
                        }
                    }
                }
                tile_outs.push(read(&out));
            }
            SelectedRun {
                batch: read(&outs[0]),
                solo: read(&outs[1]),
                tiles: tile_outs,
                tiled,
            }
        }

        /// The largest difference of `got` (every `stride`-th row) from the `f64` attention over the positions `select`
        /// names (the queries rounded to half as the kernels round them).
        fn worst_against_the_reference(&self, got: &[f32], select: &[u32], stride: usize) -> f64 {
            let d = self.head_dim as usize;
            let (width, group) = (
                self.q_heads as usize * d,
                (self.q_heads / self.kv_heads) as usize,
            );
            let bp = CUDA_POOL_BLOCK_POSITIONS as usize;
            let scale = f64::from(1.0 / (self.head_dim as f32).sqrt());
            let mut worst = 0.0_f64;
            for row in (0..self.lens.len()).step_by(stride) {
                let seat = row / self.per_seat as usize;
                let seen: Vec<usize> = (0..self.lens[row])
                    .filter(|&at| self.attends(select, row, at))
                    .map(|at| at as usize)
                    .collect();
                for head in 0..self.q_heads as usize {
                    let kvh = head / group;
                    let element = |pool: &[u16], at: usize, i: usize| {
                        let block = seat * self.max_blocks + at / bp;
                        widen(pool[((block * self.kv_heads as usize + kvh) * bp + at % bp) * d + i])
                    };
                    let query: Vec<f64> = (0..d)
                        .map(|i| widen(half(self.q_host[row * width + head * d + i])))
                        .collect();
                    let scores: Vec<f64> = seen
                        .iter()
                        .map(|&at| {
                            (0..d)
                                .map(|i| query[i] * element(&self.keys, at, i))
                                .sum::<f64>()
                                * scale
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    for i in 0..d {
                        let want = seen
                            .iter()
                            .zip(&weights)
                            .map(|(&at, w)| w * element(&self.values, at, i))
                            .sum::<f64>()
                            / total;
                        let value = f64::from(got[row * width + head * d + i]);
                        assert!(
                            value.is_finite(),
                            "row {row} head {head} element {i} is {value}"
                        );
                        worst = worst.max((value - want).abs());
                    }
                }
            }
            worst
        }
    }

    /// The fixture's selected prompt tile kernels of both tiles: [`PromptTile::Folded`], then [`PromptTile::Rows`].
    fn selected_tiles(
        fx: &Selected,
        keep: &mut Vec<std::sync::Arc<crate::driver::LoadedModule>>,
    ) -> [Function; 2] {
        [PromptTile::Folded, PromptTile::Rows].map(|tile| {
            load_kernel(
                &fx.card,
                paged_flash_prompt_split_selected_f16(fx.t, fx.head_dim, fx.plan.accumulate, tile)
                    .expect("builds"),
                keep,
            )
            .expect("loads")
        })
    }

    /// The selected kernels of the fixture's plan (through the loader a Stream engine takes) and the kernels without a
    /// selection.
    fn selected_and_plain(
        fx: &Selected,
        keep: &mut Vec<std::sync::Arc<crate::driver::LoadedModule>>,
    ) -> (crate::engine::FlashDecode, [Function; 2]) {
        let selected = crate::engine::pass_attention::selected_flash_decode(
            &fx.card,
            (fx.head_dim, false),
            fx.plan,
            keep,
        )
        .expect("the selected set loads");
        let a = fx.plan.accumulate;
        let mut load = |k: Result<PtxKernel, EmitError>| {
            load_kernel(&fx.card, k.expect("builds"), keep).expect("loads")
        };
        let plain = [
            load(paged_flash_decode_split_f16(fx.t, fx.head_dim, a)),
            load(paged_flash_prompt_split_f16(fx.t, fx.head_dim, a)),
        ];
        (selected, plain)
    }

    /// **The selected E4M3 kernels answer the selected half kernels over the widened codes, bit for bit** (ignored: a
    /// card; the `Stream` engine's `--kv-cache fp8`, decision A of 2026-12-17): over a pool of codes under the layer's
    /// scales 0.5 and 2.0 (powers of two, so the folds are one), Qwen4-35B-A3B's attention shape over three seats inside
    /// and past the budget, a selection that leaves blocks out: the decode attention in batches and alone and both
    /// prompt tiles as the engine cuts the pass answer what the half kernels answer over the codes' values, at the
    /// architecture's accumulation, in single and in half precision, and each prompt-tile row the decode row's bits; on
    /// every target the card runs (its own, and those below it through the JIT).
    #[test]
    #[ignore = "opens card 0"]
    fn the_selected_e4m3_kernels_answer_the_half_kernels_over_the_widened_codes() {
        use crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split_selected_e4m3;
        let card_target = {
            let card = Driver::load().expect("driver").open(0).expect("card 0");
            crate::engine::target_of(&card).expect("a served card")
        };
        let targets: &[Target] = match card_target {
            Target::Sm121a => &[Target::Sm121a, Target::Sm89, Target::Sm86],
            Target::Sm89 => &[Target::Sm89, Target::Sm86],
            _ => &[Target::Sm86],
        };
        let accumulations = [
            None,
            Some(AttentionAccumulate::F32),
            Some(AttentionAccumulate::F16),
        ];
        for (&target, accumulate) in targets
            .iter()
            .flat_map(|target| accumulations.map(|accumulate| (target, accumulate)))
        {
            let fx = Selected::over_codes(target, accumulate, (0.5, 2.0));
            let (halves, codes) = (&fx, &fx);
            let what = format!("{:?} {:?} E4M3", codes.t, codes.plan.accumulate);
            let mut keep = Vec::new();
            let (selected, _) = selected_and_plain(halves, &mut keep);
            let [folded, rows] = selected_tiles(halves, &mut keep);
            let half_tiles = [(&folded, PromptTile::Folded), (&rows, PromptTile::Rows)];
            let a = codes.plan.accumulate;
            let mut load = |k: Result<PtxKernel, EmitError>| {
                load_kernel(&codes.card, k.expect("builds"), &mut keep).expect("loads")
            };
            let code_decode = load(paged_flash_decode_split_selected_e4m3(
                codes.t,
                codes.head_dim,
                a,
            ));
            let code_combine = load(paged_flash_combine_f32(codes.t, codes.head_dim, a));
            let code_folded = load(paged_flash_prompt_split_selected_e4m3(
                codes.t,
                codes.head_dim,
                a,
                PromptTile::Folded,
            ));
            let code_rows = load(paged_flash_prompt_split_selected_e4m3(
                codes.t,
                codes.head_dim,
                a,
                PromptTile::Rows,
            ));
            let code_tiles = [
                (&code_folded, PromptTile::Folded),
                (&code_rows, PromptTile::Rows),
            ];
            let lens = halves.lens.clone();
            let select = halves.selection(|row, block| {
                block + 1 == lens[row] / SELECTION_BLOCK_POSITIONS
                    || !(row as u32 + block).is_multiple_of(3)
            });
            let want = halves.run(
                (&selected.decode, &selected.combine),
                &half_tiles,
                Some(&select),
                Store::Pool,
            );
            let got =
                codes.run_over_codes((&code_decode, &code_combine), &code_tiles, Some(&select));
            assert!(got.tiled > 0, "{what}: no row ran through the tile kernel");
            same_bits(
                &got.batch,
                &want.batch,
                &format!("{what}: the decode batch"),
            );
            same_bits(
                &got.solo,
                &want.solo,
                &format!("{what}: the decode rows alone"),
            );
            for (index, (_, tile)) in code_tiles.iter().enumerate() {
                same_bits(
                    &got.tiles[index],
                    &want.tiles[index],
                    &format!("{what}: the {tile:?} prompt tiles"),
                );
                same_bits(
                    &got.tiles[index],
                    &got.batch,
                    &format!("{what}: a {tile:?} prompt-tile row against the decode row"),
                );
            }
            eprintln!("{what}: the selected E4M3 kernels answer the half kernels' bits");
        }
    }

    /// **The scaled pool's tile without a selection answers the half tile over the widened codes, bit for bit** (ignored: a
    /// card; its codes widened in registers beside the products, [`paged_flash_prompt_split_e4m3`]): over a pool of codes
    /// under the layer's scales 0.5 and 2.0 (powers of two, so the folds are one), three seats inside and past the budget
    /// at heads of 256, the decode attention in batches and alone and the prompt pass as the engine cuts it answer what
    /// the half kernels answer over the codes' values, and each prompt-tile row the decode row's bits, at the
    /// architecture's accumulation, in single and in half precision, on every target the card runs (its own, and those
    /// below it through the JIT). With a NaN value code planted at a position some rows of a tile reach and others do not
    /// (the per-row value product), every row answers the decode batch's bits and a row short of it stays finite.
    #[test]
    #[ignore = "opens card 0"]
    fn the_e4m3_tile_answers_the_half_tile_over_the_widened_codes() {
        use crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split_e4m3;
        let card_target = {
            let card = Driver::load().expect("driver").open(0).expect("card 0");
            crate::engine::target_of(&card).expect("a served card")
        };
        let targets: &[Target] = match card_target {
            Target::Sm121a => &[Target::Sm121a, Target::Sm89, Target::Sm86],
            Target::Sm89 => &[Target::Sm89, Target::Sm86],
            _ => &[Target::Sm86],
        };
        let accumulations = [
            None,
            Some(AttentionAccumulate::F32),
            Some(AttentionAccumulate::F16),
        ];
        for (&target, accumulate) in targets
            .iter()
            .flat_map(|target| accumulations.map(|accumulate| (target, accumulate)))
        {
            let mut fx = Selected::over_codes(target, accumulate, (0.5, 2.0));
            let what = format!("{:?} {:?} E4M3", fx.t, fx.plan.accumulate);
            let a = fx.plan.accumulate;
            let mut keep = Vec::new();
            let mut load = |k: Result<PtxKernel, EmitError>| {
                load_kernel(&fx.card, k.expect("builds"), &mut keep).expect("loads")
            };
            let half_decode = load(paged_flash_decode_split_f16(fx.t, fx.head_dim, a));
            let half_tile = load(paged_flash_prompt_split_f16(fx.t, fx.head_dim, a));
            let combine = load(paged_flash_combine_f32(fx.t, fx.head_dim, a));
            let code_decode = load(paged_flash_decode_split_e4m3(fx.t, fx.head_dim, a));
            let code_tile = load(paged_flash_prompt_split_e4m3(
                fx.t,
                fx.head_dim,
                a,
                CodePowers::Scales,
            ));
            let want = fx.run(
                (&half_decode, &combine),
                &[(&half_tile, PromptTile::Rows)],
                None,
                Store::Pool,
            );
            let codes = [(&code_tile, PromptTile::Rows)];
            let got = fx.run_over_codes((&code_decode, &combine), &codes, None);
            assert!(got.tiled > 0, "{what}: no row ran through the tile kernel");
            same_bits(
                &got.batch,
                &want.batch,
                &format!("{what}: the decode batch"),
            );
            same_bits(
                &got.solo,
                &want.solo,
                &format!("{what}: the decode rows alone"),
            );
            same_bits(
                got.tile(),
                want.tile(),
                &format!("{what}: the prompt tiles"),
            );
            same_bits(
                got.tile(),
                &got.batch,
                &format!("{what}: a prompt-tile row against the decode row"),
            );
            // a NaN value code at the second seat's 60th position: its rows from length 2,961 on reach it, those before
            // it do not (the first seat's rows never do; the third's all do)
            let at = fx.firsts[1] + 60;
            fx.plant_value_nans(at);
            let nan = fx.run_over_codes((&code_decode, &combine), &codes, None);
            same_bits(
                &nan.solo,
                &nan.batch,
                &format!("{what}, a planted NaN: the decode rows alone"),
            );
            same_bits(
                nan.tile(),
                &nan.batch,
                &format!("{what}, a planted NaN: a prompt-tile row against the decode row"),
            );
            let width = (fx.q_heads * fx.head_dim) as usize;
            let (mut finite, mut poisoned) = (0, 0);
            for (row, out) in nan.tile().chunks(width).enumerate() {
                if fx.lens[row] <= at {
                    assert!(
                        out.iter().all(|x| x.is_finite()),
                        "{what}: row {row} is short of the NaN and must stay finite"
                    );
                    finite += 1;
                } else if out.iter().any(|x| x.is_nan()) {
                    poisoned += 1;
                }
            }
            assert!(
                finite > 0 && poisoned > 0,
                "{what}: the planted NaN splits the rows ({finite} finite, {poisoned} NaN)"
            );
            eprintln!(
                "{what}: the tile answers the half kernels' bits; a planted NaN reaches {poisoned} rows, {finite} finite"
            );
        }
    }

    /// **The scaled pool's tile without a selection answers the decode rows' bits under every admitted scale**
    /// (ignored: a card; [`paged_flash_prompt_split_e4m3`] built as the layer's scales choose,
    /// [`CodePowers::of_layer`]): over codes under scales of no power of two (0.37 and 1.3) and under the least
    /// positive normal for both (2^-126, where the keys' scale times the score scale is no normal `f32`, so the tile
    /// keeps its planes' powers in the halves), three seats inside and past the budget at heads of 256 on the card's
    /// own target, in single and in half precision, the records of the pass's first tile run are the decode attention's
    /// of its rows under its splits, word for word, and each prompt-tile row and each row alone answers the decode
    /// batch's bits. The tile whose powers rode the scales at 2^-126 rounded the first record's maximum to 0x05952b80
    /// where the decode attention's is 0x05952b7c (its outputs the same: every score there is so small that its power
    /// is exactly one).
    #[test]
    #[ignore = "opens card 0"]
    fn the_e4m3_tile_answers_the_decode_rows_under_every_admitted_scale() {
        use crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split_e4m3;
        let target = {
            let card = Driver::load().expect("driver").open(0).expect("card 0");
            crate::engine::target_of(&card).expect("a served card")
        };
        let least = f32::MIN_POSITIVE;
        for scales in [(0.37, 1.3), (least, least)] {
            for accumulate in [AttentionAccumulate::F32, AttentionAccumulate::F16] {
                let fx = Selected::over_codes(target, Some(accumulate), scales);
                let a = fx.plan.accumulate;
                // the launch's score scale (the fixture's), and the road the layer's keys' scale takes under it
                let powers = CodePowers::of_layer(1.0 / (fx.head_dim as f32).sqrt(), scales.0);
                let what = format!(
                    "{:?} {a:?} E4M3 under {:e} and {:e} ({powers:?})",
                    fx.t, scales.0, scales.1
                );
                let mut keep = Vec::new();
                let mut load = |k: Result<PtxKernel, EmitError>| {
                    load_kernel(&fx.card, k.expect("builds"), &mut keep).expect("loads")
                };
                let decode = load(paged_flash_decode_split_e4m3(fx.t, fx.head_dim, a));
                let combine = load(paged_flash_combine_f32(fx.t, fx.head_dim, a));
                let tile = load(paged_flash_prompt_split_e4m3(fx.t, fx.head_dim, a, powers));
                let [tile_records, decode_records] = fx.first_run_records(&decode, &tile);
                assert_eq!(tile_records.len(), decode_records.len());
                assert!(
                    !tile_records.is_empty() && tile_records.iter().all(|&word| word != u32::MAX),
                    "{what}: every record a row reaches is written"
                );
                if let Some(at) =
                    (0..tile_records.len()).find(|&at| tile_records[at] != decode_records[at])
                {
                    panic!(
                        "{what}: the tile's records differ from the decode's at word {at}: {:#010x} against {:#010x}",
                        tile_records[at], decode_records[at]
                    );
                }
                let run =
                    fx.run_over_codes((&decode, &combine), &[(&tile, PromptTile::Rows)], None);
                assert!(run.tiled > 0, "{what}: no row ran through the tile kernel");
                assert!(
                    run.batch.iter().all(|x| x.is_finite()),
                    "{what}: finite codes answer finite rows"
                );
                same_bits(
                    &run.solo,
                    &run.batch,
                    &format!("{what}: the decode rows alone"),
                );
                same_bits(
                    run.tile(),
                    &run.batch,
                    &format!("{what}: a prompt-tile row against the decode row"),
                );
                eprintln!("{what}: the tile answers the decode batch's bits");
            }
        }
    }

    /// **The selected kernels read a store slot whose bytes pass 32 bits, keep a value a row leaves out out of it, and
    /// read a pool of codes under scales that are not powers of two** (ignored: a card). The store's odd blocks are read
    /// at slots on both sides of `2^32 / slot bytes` (the store's base taken back by as many slots): every output is the
    /// pool's run's, half pools and codes alike. Over codes under scales 0.37 and 1.3 a prompt-tile row and a row alone
    /// answer the decode batch's bits from the pool, the store in place and the far slots. With a NaN value code planted
    /// in a block some rows of a tile take and others leave out, a row that leaves it out stays finite and every road
    /// answers the batch's bits (a zero weight times the NaN had reached the rows that leave it out).
    #[test]
    #[ignore = "opens card 0"]
    fn the_selected_kernels_read_far_slots_and_keep_a_left_out_nan_out() {
        use crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split_selected_e4m3;
        let chosen = |lens: Vec<u32>| {
            move |row: usize, block: u32| {
                block + 1 == lens[row] / SELECTION_BLOCK_POSITIONS
                    || !(row as u32 + block).is_multiple_of(3)
            }
        };
        let same_run = |got: &SelectedRun, want: &SelectedRun, what: &str| {
            same_bits(
                &got.batch,
                &want.batch,
                &format!("{what}: the decode batch"),
            );
            same_bits(
                &got.solo,
                &want.solo,
                &format!("{what}: the decode rows alone"),
            );
            for (index, tile) in got.tiles.iter().enumerate() {
                same_bits(
                    tile,
                    &want.tiles[index],
                    &format!("{what}: prompt tile {index}"),
                );
            }
        };
        let one_order = |run: &SelectedRun, what: &str| {
            same_bits(&run.solo, &run.batch, &format!("{what}: a row alone"));
            for (index, tile) in run.tiles.iter().enumerate() {
                same_bits(tile, &run.batch, &format!("{what}: prompt tile {index}"));
            }
        };
        // the first far slot: the store's slots straddle the one whose bytes reach 2^32
        let far_from = |fx: &Selected, element_bytes: u64| {
            let slot_bytes =
                u64::from(fx.kv_heads * CUDA_POOL_BLOCK_POSITIONS * fx.head_dim) * element_bytes;
            let stored = (fx.firsts.len() * fx.max_blocks / 2) as u64;
            ((1u64 << 32) / slot_bytes - stored / 2) as u32
        };
        // the half pools
        {
            let fx = Selected::new(None);
            let mut keep = Vec::new();
            let (selected, _) = selected_and_plain(&fx, &mut keep);
            let [folded, rows] = selected_tiles(&fx, &mut keep);
            let tiles = [(&folded, PromptTile::Folded), (&rows, PromptTile::Rows)];
            let select = fx.selection(chosen(fx.lens.clone()));
            let kernels = (&selected.decode, &selected.combine);
            let pool = fx.run(kernels, &tiles, Some(&select), Store::Pool);
            let far = fx.run_with(
                kernels,
                &tiles,
                Some(&select),
                (Store::InPlace, false, far_from(&fx, 2)),
            );
            assert!(far.tiled > 0, "no row ran through the tile kernel");
            same_run(&far, &pool, "half pools, far slots");
            eprintln!("the half pools' far slots answer the pool's bits");
        }
        // the pools of codes (the card's target read by an opener closed before the fixture's)
        let target = {
            let card = Driver::load().expect("driver").open(0).expect("card 0");
            crate::engine::target_of(&card).expect("a served card")
        };
        let mut fx = Selected::over_codes(target, None, (0.37, 1.3));
        let mut keep = Vec::new();
        let a = fx.plan.accumulate;
        let mut load = |k: Result<PtxKernel, EmitError>| {
            load_kernel(&fx.card, k.expect("builds"), &mut keep).expect("loads")
        };
        let decode = load(paged_flash_decode_split_selected_e4m3(fx.t, fx.head_dim, a));
        let combine = load(paged_flash_combine_f32(fx.t, fx.head_dim, a));
        let folded = load(paged_flash_prompt_split_selected_e4m3(
            fx.t,
            fx.head_dim,
            a,
            PromptTile::Folded,
        ));
        let rows = load(paged_flash_prompt_split_selected_e4m3(
            fx.t,
            fx.head_dim,
            a,
            PromptTile::Rows,
        ));
        let tiles = [(&folded, PromptTile::Folded), (&rows, PromptTile::Rows)];
        let select = fx.selection(chosen(fx.lens.clone()));
        let kernels = (&decode, &combine);
        let pool = fx.run_with(kernels, &tiles, Some(&select), (Store::Pool, true, 0));
        assert!(pool.tiled > 0, "no row ran through the tile kernel");
        assert!(
            pool.batch.iter().all(|x| x.is_finite()),
            "finite codes answer finite rows"
        );
        one_order(&pool, "codes under 0.37 and 1.3");
        let in_place = fx.run_with(kernels, &tiles, Some(&select), (Store::InPlace, true, 0));
        same_run(&in_place, &pool, "codes, the store in place");
        let far = fx.run_with(
            kernels,
            &tiles,
            Some(&select),
            (Store::InPlace, true, far_from(&fx, 1)),
        );
        same_run(&far, &pool, "codes, far slots");
        eprintln!(
            "the codes under scales of no power of two answer one order from the pool, the store and far slots"
        );
        // a NaN value code at position 21 (selection block 5) of every seat
        fx.plant_value_nans(21);
        let nan = fx.run_with(kernels, &tiles, Some(&select), (Store::Pool, true, 0));
        one_order(&nan, "a planted NaN");
        let width = (fx.q_heads * fx.head_dim) as usize;
        let (mut finite, mut poisoned) = (0, 0);
        for (row, out) in nan.batch.chunks(width).enumerate() {
            if (row as u32 + 5).is_multiple_of(3) {
                assert!(
                    out.iter().all(|x| x.is_finite()),
                    "row {row} leaves the NaN's block out and must stay finite"
                );
                finite += 1;
            } else if out.iter().any(|x| x.is_nan()) {
                poisoned += 1;
            }
        }
        assert!(
            finite > 0 && poisoned > 0,
            "the planted NaN splits the rows ({finite} finite, {poisoned} NaN)"
        );
        eprintln!(
            "a NaN one row leaves out reaches no row that leaves it out ({finite} finite, {poisoned} NaN)"
        );
    }

    /// **A selection of every complete block answers the attention without a selection, bit for bit** (ignored: a
    /// card): Qwen4-35B-A3B's attention shape over three seats inside and past the budget, the decode kernel in
    /// batches and alone and the prompt pass as the engine cuts it, at the architecture's accumulation and in single
    /// precision.
    #[test]
    #[ignore = "opens card 0"]
    fn a_selection_of_every_block_answers_the_attention_without_one() {
        for accumulate in [None, Some(AttentionAccumulate::F32)] {
            let fx = Selected::new(accumulate);
            let what = format!("{:?} {:?}", fx.t, fx.plan.accumulate);
            let mut keep = Vec::new();
            let (selected, [decode, tiles]) = selected_and_plain(&fx, &mut keep);
            let prompt_tiles = selected.prompt_tiles.as_ref().expect("the selected tiles");
            let every = fx.selection(|_, _| true);
            let masked = fx.run(
                (&selected.decode, &selected.combine),
                &[(prompt_tiles, flash_split_rule(fx.t).selected_prompt.tile)],
                Some(&every),
                Store::Pool,
            );
            let plain = fx.run(
                (&decode, &selected.combine),
                &[(&tiles, PromptTile::Rows)],
                None,
                Store::Pool,
            );
            assert!(
                masked.tiled > 0,
                "{what}: no row ran through the tile kernel"
            );
            same_bits(
                &masked.batch,
                &plain.batch,
                &format!("{what}: the decode batch"),
            );
            same_bits(
                &masked.solo,
                &plain.solo,
                &format!("{what}: the decode rows alone"),
            );
            same_bits(
                masked.tile(),
                plain.tile(),
                &format!("{what}: the prompt pass"),
            );
            same_bits(
                masked.tile(),
                &masked.batch,
                &format!("{what}: tile against decode"),
            );
            eprintln!(
                "SELECT-EVERY {what}: {} rows tiled, bit for bit",
                masked.tiled
            );
        }
    }

    /// **The folded tile and the 64-row tile answer the decode row of each length, bit for bit** (ignored: a card): the
    /// two selected prompt tiles ([`PromptTile::Folded`], sm_86's row, and [`PromptTile::Rows`], the GB10's) of
    /// Qwen4-35B-A3B's attention shape, every row a tile (no cut), against the one-row decode attention of each row alone
    /// and against each other: three seats of 1 to 2,048 rows (whole folded tiles, a part of one, and of a 64-row tile),
    /// the third straddling 32,768 (a doubling of the split, run row by row by both, and rows the GB10's cut sends to the
    /// decode kernel), under a selection of every block and a sparse one (a row's own eighth of its blocks, none of its
    /// middle third: key tiles and splits no row of a tile attends), at the architecture's accumulation and in single
    /// precision, every block in the pool, every odd block read in place from a mapped host store, and staged (the
    /// store's slots out of a copy on the card, the staged pass's launches of parts).
    #[test]
    #[ignore = "opens card 0"]
    fn the_folded_and_the_64_row_tiles_answer_the_decode_row_of_each_length() {
        for per_seat in [1u32, 3, 8, 13, 64, 100, 2_048] {
            for accumulate in [None, Some(AttentionAccumulate::F32)] {
                let fx = Selected::with(accumulate, &[37, 2_900, 32_768 - per_seat / 2], per_seat);
                let mut keep = Vec::new();
                let (selected, _) = selected_and_plain(&fx, &mut keep);
                let kernels = (&selected.decode, &selected.combine);
                let [folded, rows] = selected_tiles(&fx, &mut keep);
                let tiles = [(&folded, PromptTile::Folded), (&rows, PromptTile::Rows)];
                let lens = fx.lens.clone();
                let sparse = fx.selection(|row, block| {
                    let complete = lens[row] / SELECTION_BLOCK_POSITIONS;
                    let mut rng = Rng(((row as u64) << 24 ^ u64::from(block))
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        | 1);
                    rng.unit();
                    block + 1 == complete
                        || !(complete / 3..2 * complete / 3).contains(&block) && rng.unit() < -0.75
                });
                for (selection, chosen) in
                    [(fx.selection(|_, _| true), "every"), (sparse, "sparse")]
                {
                    let mut pool_tile: Option<Vec<f32>> = None;
                    for store in [Store::Pool, Store::InPlace, Store::Staged] {
                        let what = format!(
                            "{:?} {:?} {per_seat} rows a seat, {chosen}, {store:?}",
                            fx.t, fx.plan.accumulate
                        );
                        let run = fx.run(kernels, &tiles, Some(&selection), store);
                        assert_eq!(
                            run.tiled,
                            3 * per_seat - run_rows_by_row(&fx, PromptTile::Folded),
                            "{what}: the rows tiled"
                        );
                        assert!(
                            run.solo.iter().all(|v| v.is_finite()),
                            "{what}: a value that is not finite"
                        );
                        same_bits(
                            &run.batch,
                            &run.solo,
                            &format!("{what}: decode batch against alone"),
                        );
                        same_bits(
                            &run.tiles[0],
                            &run.solo,
                            &format!("{what}: the folded tile against the decode row"),
                        );
                        same_bits(
                            &run.tiles[0],
                            &run.tiles[1],
                            &format!("{what}: the folded tile against the 64-row tile"),
                        );
                        match &pool_tile {
                            Some(pool) => {
                                same_bits(&run.tiles[0], pool, &format!("{what}: against the pool"))
                            }
                            None => pool_tile = Some(run.tiles[0].clone()),
                        }
                        eprintln!("FOLDED {what}: {} rows tiled, bit for bit", run.tiled);
                    }
                }
            }
        }
    }

    /// The fixture's rows a selecting pass of `tile` runs row by row with no cut: the tiles across a doubling of the split.
    fn run_rows_by_row(fx: &Selected, tile: PromptTile) -> u32 {
        prompt_runs(
            fx.t,
            fx.per_seat,
            &fx.firsts,
            fx.kv_heads,
            (fx.head_dim, fx.plan.accumulate),
            (
                0,
                Some(SelectedPrompt {
                    tile,
                    rows_from: u32::MAX,
                }),
                None,
            ),
            fx.work_floats,
        )
        .iter()
        .map(|run| match run {
            PromptAttentionRun::Rows { rows, .. } => *rows,
            PromptAttentionRun::Tiles { .. } => 0,
        })
        .sum()
    }

    /// **A selected row attends what its selection names, in one order** (ignored: a card): every row of the fixture
    /// selects its own random quarter of its complete blocks and none of its middle third (whole key tiles and splits that
    /// no row of a tile attends); a decode row alone and in a batch, and a prompt-tile row and the decode row of its
    /// length, are bit for bit the same; a prompt-tile row keeps its bits when the other rows of its tile select
    /// differently; and every output is within the window test's tolerance of the `f64` attention over the selected
    /// positions and the tail (5e-4 with single-precision accumulators, 1e-2 with half ones).
    #[test]
    #[ignore = "opens card 0"]
    fn a_selected_row_attends_what_its_selection_names_in_one_order() {
        for accumulate in [None, Some(AttentionAccumulate::F32)] {
            let fx = Selected::new(accumulate);
            let what = format!("{:?} {:?}", fx.t, fx.plan.accumulate);
            let mut keep = Vec::new();
            let (selected, _) = selected_and_plain(&fx, &mut keep);
            let kernels = (&selected.decode, &selected.combine);
            let [folded, rows] = selected_tiles(&fx, &mut keep);
            let tiles = [(&folded, PromptTile::Folded), (&rows, PromptTile::Rows)];
            // a row's own random choice, a function of the row, the block and a seed
            let choice = |seed: u64| {
                move |row: usize, block: u32| {
                    let mut rng = Rng((seed ^ (row as u64) << 24 ^ u64::from(block))
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        | 1);
                    rng.unit();
                    rng.unit() < -0.5
                }
            };
            let lens = fx.lens.clone();
            let gap = move |row: usize, block: u32| {
                let complete = lens[row] / SELECTION_BLOCK_POSITIONS;
                (complete / 3..2 * complete / 3).contains(&block)
            };
            // the indexer selects `min(512, complete)` blocks, so a row with a complete block selects one: here its last
            // (a row of a multiple of 4 positions has no tail, and a selection of none would attend nothing)
            let lens = fx.lens.clone();
            let last =
                move |row: usize, block: u32| block + 1 == lens[row] / SELECTION_BLOCK_POSITIONS;
            let first = fx.selection(|row, block| {
                last(row, block) || !gap(row, block) && choice(1)(row, block)
            });
            // the odd rows choose again; the even rows keep their choice
            let second = fx.selection(|row, block| {
                last(row, block)
                    || !gap(row, block) && choice(if row % 2 == 0 { 1 } else { 2 })(row, block)
            });
            let one = fx.run(kernels, &tiles, Some(&first), Store::Pool);
            let two = fx.run(kernels, &tiles, Some(&second), Store::Pool);
            assert!(one.tiled > 0, "{what}: no row ran through the tile kernel");
            same_bits(
                &one.batch,
                &one.solo,
                &format!("{what}: a decode row against itself alone"),
            );
            let width = (fx.q_heads * fx.head_dim) as usize;
            for (index, (_, tile)) in tiles.iter().enumerate() {
                same_bits(
                    &one.tiles[index],
                    &one.batch,
                    &format!("{what}: a {tile:?} prompt-tile row against the decode row"),
                );
                same_bits(
                    &two.tiles[index],
                    &two.batch,
                    &format!("{what}: the second selection's {tile:?} tile against its decode"),
                );
                for row in (0..fx.lens.len()).step_by(2) {
                    let at = row * width..(row + 1) * width;
                    same_bits(
                        &one.tiles[index][at.clone()],
                        &two.tiles[index][at],
                        &format!("{what}: {tile:?} row {row} beside rows that select differently"),
                    );
                }
            }
            let tolerance = if fx.plan.accumulate == AttentionAccumulate::F32 {
                5e-4
            } else {
                1e-2
            };
            let worst = fx.worst_against_the_reference(&one.batch, &first, 7);
            eprintln!(
                "SELECT-SPARSE {what}: {} rows tiled; largest difference from the f64 attention {worst:.3e}",
                one.tiled
            );
            assert!(
                worst <= tolerance,
                "{what}: {worst:e} past the tolerance {tolerance:e}"
            );
        }
    }
}
