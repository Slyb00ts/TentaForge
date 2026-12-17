// =============================================================================
// File: paged_flash_decode.rs
// Description: The half-probability tensor-core attention of ONE query row per sequence (a decode step, a row of a
//              verify run, a prompt row of one) over the engine's paged half-precision pool, the key range cut into
//              fixed absolute splits (`paged_flash_decode_split_positions` of the key heads, doubled for a row too long for
//              `paged_flash_decode_max_splits` of them), one block each: a block is a (key head,
//              row, split), its mma tile the query heads that share the key head (the grouped-query rows), so the keys
//              and values are read once for the whole group, and the splits fill the card at any length. A launch has a
//              fixed grid (`splits` = the window's splits, at most the cap; a block past the row's length returns at once), so a decode
//              graph can record it; `paged_flash_combine_f32` folds the row's records in ascending split order.
// Example: paged_flash_decode_split_f16(Target::Sm86, 256, AttentionAccumulate::F16)?
// =============================================================================

//! **Arithmetic.** As `paged_flash_split_f16` (f16 query, key and value, `S = Q K^T` accumulated in `f32` (in `f16` where the
//! kernel is built with [`AttentionAccumulate::F16`], the products of `Q K^T` and `P V` both, converted to `f32` before the
//! scale and for the record, as the split kernel does) over the
//! head width, scale and log2(e) multiplied in, online softmax in the base-2 domain over key tiles of 32 (64 below
//! heads of 256) absolute positions, `ex2.approx` probabilities rounded to `f16` for `P V` with `f32` accumulation,
//! a split's `[max, sum, output]` record). A row's bits are a function of its own query, its sequence's keys and
//! values up to its length and the head, nothing else: the splits and tiles are absolute, a key or value at or past
//! the row's length is never read (its copy is zero-filled, a select, never a product with a zero weight), and the
//! matrix unit mixes no two rows. A row too long for `splits` splits of `split` positions doubles the split until it
//! fits, so a row's split is a function of its own length, never of the window the launch was sized for.
//! The same bits as the key-split kernel's row of one run at the same (effective) split.
//!
//! **Layout.** Pool `[block][kv_head][position_in_block (16)][head_dim]` `f16`; the table row of row `r` is
//! `table[r * max_blocks ..]`, its length `lens[r]`; `q`, `out` `f32` `[row][q_heads * head_dim]`; the workspace
//! `[row][head][split]` records of [`super::paged_flash_split::split_record_floats`] floats, their output's columns as
//! the accumulation says ([`RecordColumns::of`]: the half accumulators as they stand under [`AttentionAccumulate::F16`]).
//! The group (`q_heads / kv_heads`) is at most 16.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

use super::paged_flash::{
    AttentionAccumulate, CodePiece, PAGED_FLASH_WIDE_HEAD, RecordColumns, emit_half_rescale,
    emit_half_to_f32, emit_half_widen, emit_half_zero, emit_mma_half, emit_piece_split,
    half_output_saturates, key_tile, paged_flash_split_supports,
};
use super::paged_flash_split::{PromptTile, SELECTED_ROWS_FROM, SelectedPrompt};
use super::paged_flash_split::{
    SELECTION_BLOCK_POSITIONS, SelectedRow, SelectionScratch, emit_next_attended,
    emit_row_tile_bits, emit_selection_mask, emit_unattended_piece,
};

/// **The registers of a decode block that reads its row's selection** ([`paged_flash_decode_split_selected_f16`]): the
/// row's selection, the scratch of its reads, the attended blocks of the tile walked (`cur`) and of the next (`next`),
/// and the mask's scratch.
struct Selection {
    row: SelectedRow,
    scratch: SelectionScratch,
    cur: Reg,
    next: Reg,
    lane_bits: Reg,
    x: Reg,
    off: Reg,
}

/// Positions a split covers (a multiple of every key tile) for a rank of many key heads. Part of the numerics of a row.
pub const PAGED_FLASH_DECODE_SPLIT: u32 = 256;
const _: () = assert!(PAGED_FLASH_DECODE_SPLIT.is_multiple_of(64));

/// Positions of the finest split: the key tile, the base split of a rank of one or two key heads.
pub const PAGED_FLASH_DECODE_FINE_SPLIT: u32 = 64;

/// The most splits a row of at most [`PAGED_FLASH_DECODE_LONG_ROW`] positions is cut into on a rank that starts at the
/// finest split.
pub const PAGED_FLASH_DECODE_SHORT_SPLITS: u32 = 64;

/// Positions past which a row on a rank that starts at the finest split may be cut into as many splits as the rank's
/// grid has ([`FlashSplitRule::max_splits`]). Up to it a row keeps at most [`PAGED_FLASH_DECODE_SHORT_SPLITS`].
pub const PAGED_FLASH_DECODE_LONG_ROW: u32 = 32_768;

/// Blocks a row's splits fill across a rank of more than two key heads on sm_86 ([`FlashSplitRule::split_blocks`]).
const PAGED_FLASH_SPLIT_BLOCKS_SM86: u32 = 192;

/// How an architecture cuts a row into splits and how many blocks of the attention kernels it keeps on an SM. One row
/// of this table per architecture; the split numbers are part of the numerics of a row on that architecture (its golden
/// digests carry them), the blocks per SM only bound the registers of the kernels and never move a bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FlashSplitRule {
    /// Positions a split covers on a rank of many key heads.
    pub base: u32,
    /// Positions a split covers on a rank of one or two key heads.
    pub base_few_heads: u32,
    /// The most splits a row is cut into (the launch's grid) on a rank of one key head, of two, of more.
    pub max_splits: [u32; 3],
    /// Where not zero, the blocks a row's splits fill across a rank of more than two key heads: such a rank cuts a row
    /// into at most `max(1, split_blocks / key_heads)` splits, in place of the third of [`Self::max_splits`].
    pub split_blocks: u32,
    /// What the matrix unit accumulates the attention products in where the plan names nothing.
    pub accumulate: AttentionAccumulate,
    /// Blocks an SM holds of the decode split kernel (zero: the compiler's own choice).
    pub decode_blocks_per_sm: u32,
    /// Blocks an SM holds of the prompt tile kernel at the head widths 64, 112 and 128, and at every other width (zero:
    /// the compiler's own choice). Three blocks leave the registers a narrow width needs; from a width of 144 the
    /// accumulators and fragments need more than three blocks allow and the kernel spills to local memory.
    pub tile_blocks_per_sm: [u32; 2],
    /// Bytes of split records one launch of a prompt tile run keeps before its combine reads them, where the card's L2
    /// holds that many between the two kernels (zero: the pass's records workspace alone bounds a launch). A launch's
    /// heads and tiles share their key head's keys and values in the L2, so a bound that cuts a run into launches of
    /// one head-tile reads them again a launch; the bound moves no bit (every record lands in its own slot and every
    /// row folds its records in the one order).
    pub prompt_records_in_flight: u64,
    /// Consecutive splits a block of the prompt tile kernel walks at heads of 512 (one block of them holds an SM). A block
    /// loads its query tile once and writes each split's record as a block of that split alone would, so the walk moves
    /// no bit; it amortises the block's fixed cost against fewer blocks a launch.
    pub wide_prompt_walk: u32,
    /// How a selecting pass's prompt rows run (Qwen4-35B-A3B's sparse attention): the selected tile kernel's tile and the
    /// position from which rows run the one-row attention. Every choice answers a row the one-row attention's bits of its
    /// own length, so the row moves no bit.
    pub selected_prompt: SelectedPrompt,
}

/// The rule of `target`. sm_121a (the GB10, 273 GB/s of memory): at most 8 splits of 256 positions a row whatever the key
/// heads, because the records of the splits a long row would otherwise write and combine (a prompt pass of 512 rows over
/// a 16,384-position row: 550 MB a layer at 64 splits) cost more than the parallelism they buy; the tile kernel keeps two
/// blocks an SM from a head width of 144 (65.7 TFLOP/s at width 256, against 8.9 with three blocks that spill). Every
/// other architecture keeps the splits it had: 256 positions (64 below three key heads), at most 128 and 64 splits below
/// three key heads. sm_86 (82 SMs, 936 GB/s): a rank of more than two key heads cuts a row into at most
/// `max(1, 192 / key_heads)` splits (about 2.3 blocks an SM; 24 splits of 256 positions for 8 key heads), which leaves the
/// 16,384-position prefill 10 % sooner and its decode 3 to 9 % faster against the 512 splits it had, and accumulates
/// `Q K^T` and `P V` in half precision on the matrix unit (llama.cpp's mode), the card's wider ceiling. The GB10 keeps
/// the 12 MiB of records in flight its prompt tiles were launched under (not measured against the workspace there, and
/// suspect: on sm_89 the same bound cost Gemma 4's long prompts half their rate). sm_86's L2 (6 MB) never held them (one
/// 64-row tile of a head of 512 over 64 splits is 8.45 MB), so its launches take what the workspace holds: a launch of
/// one head-tile of Gemma 4's full layers at 32,768 positions read the 64 MB of its key head's keys and values from
/// memory, every launch again (96 us a launch, about 660 GB/s), where a launch of sixteen head-tiles reads them once for
/// all sixteen (69 us a head-tile; evidence/TF-P02-104/nvidia-gemma4-full-attention-20261204.md). sm_89's launches take
/// what the workspace holds too: under 12 MiB a head-tile of a head of 512 over 48 splits or more was a launch of its
/// own (on one key head the top quarter of each doubling of the split, and every row past 32K), 384 launches of
/// about 296 us a 1,050-row chunk at 120K positions on E2B, each reading its key head's 247 MB again; from the
/// workspace, its 122,881-token prompt is served in 5.13 s where it took 9.08
/// (evidence/TF-P02-104/nvidia-gemma4-sm89-long-prefill-20261206.md). sm_86's blocks of heads of 512 walk
/// three splits a block: Gemma 4's full layers' split kernel takes 18 % less card time over a 2K prompt, 15 % over 8K
/// and 4.5 % over 32K than a block a split, against 16, 14 and 2.6 % at four splits and 16, 12 and 4.1 % at two (a walk of more splits
/// amortises a block's fixed cost further, but leaves fewer blocks to fill the SMs' waves; a launch of one head over 64
/// splits of 512 positions is 6.4 % slower at three, 7.7 % served; evidence/TF-P02-104/nvidia-gemma4-split-walk-20261204.md); the GB10
/// and sm_89 keep a block a split (not measured). sm_86 runs a selecting pass's prompt rows in folded tiles (8 rows by
/// the 8 query heads of a key head, [`PromptTile::Folded`]) at every length: the 64-row tile's union of its rows'
/// selections walks nearly every key tile at depth (1,715 of 3,580 tiles past 48K positions on a 64K prompt, against 772
/// for eight rows), and the one-row kernel rows from 32,768 took 3.4 s of a 64K prompt's attention there
/// (TF-P02-140's sm_86 profile of 2026-12-12); the GB10 and sm_89 keep the 64-row tile and its
/// cut at [`SELECTED_ROWS_FROM`] (the GB10's measurement; sm_89 not measured).
#[must_use]
pub(crate) const fn flash_split_rule(target: Target) -> FlashSplitRule {
    match target {
        Target::Sm121a => FlashSplitRule {
            base: PAGED_FLASH_DECODE_SPLIT,
            base_few_heads: PAGED_FLASH_DECODE_SPLIT,
            max_splits: [8, 8, 8],
            split_blocks: 0,
            accumulate: AttentionAccumulate::F32,
            decode_blocks_per_sm: 3,
            tile_blocks_per_sm: [3, 2],
            prompt_records_in_flight: 12 << 20,
            wide_prompt_walk: 1,
            selected_prompt: SelectedPrompt {
                tile: PromptTile::Rows,
                rows_from: SELECTED_ROWS_FROM,
            },
        },
        Target::Sm89 => FlashSplitRule {
            base: PAGED_FLASH_DECODE_SPLIT,
            base_few_heads: PAGED_FLASH_DECODE_FINE_SPLIT,
            max_splits: [
                2 * PAGED_FLASH_DECODE_SHORT_SPLITS,
                PAGED_FLASH_DECODE_SHORT_SPLITS,
                512,
            ],
            split_blocks: 0,
            accumulate: AttentionAccumulate::F32,
            decode_blocks_per_sm: 0,
            tile_blocks_per_sm: [0, 0],
            prompt_records_in_flight: 0,
            wide_prompt_walk: 1,
            selected_prompt: SelectedPrompt {
                tile: PromptTile::Rows,
                rows_from: SELECTED_ROWS_FROM,
            },
        },
        Target::Sm86 => FlashSplitRule {
            base: PAGED_FLASH_DECODE_SPLIT,
            base_few_heads: PAGED_FLASH_DECODE_FINE_SPLIT,
            max_splits: [
                2 * PAGED_FLASH_DECODE_SHORT_SPLITS,
                PAGED_FLASH_DECODE_SHORT_SPLITS,
                512,
            ],
            split_blocks: PAGED_FLASH_SPLIT_BLOCKS_SM86,
            accumulate: AttentionAccumulate::F16,
            decode_blocks_per_sm: 0,
            tile_blocks_per_sm: [0, 0],
            prompt_records_in_flight: 0,
            wide_prompt_walk: 3,
            selected_prompt: SelectedPrompt {
                tile: PromptTile::Folded,
                rows_from: u32::MAX,
            },
        },
    }
}

/// Positions a split covers on a rank of `kv_heads` key heads: a block is a (key head, row, split), so where the rule
/// starts a rank of one or two key heads at the smallest split (the key tile) it fills the card at a short length. Part
/// of the numerics of a row, a function of the architecture and the rank's key heads alone.
#[must_use]
pub const fn paged_flash_decode_split_positions(target: Target, kv_heads: u32) -> u32 {
    let rule = flash_split_rule(target);
    if kv_heads <= 2 {
        rule.base_few_heads
    } else {
        rule.base
    }
}

/// The most splits a row of a rank of `kv_heads` key heads is cut into (the launch's grid): a row of more positions
/// than that many base splits doubles its split in the kernels until it fits, so a long row keeps few blocks and a
/// short combine. Where the base is the finest split a row of at most [`PAGED_FLASH_DECODE_LONG_ROW`] positions keeps
/// at most [`PAGED_FLASH_DECODE_SHORT_SPLITS`] of them (a longer row gains from the finer cut, a shorter one pays more
/// for the extra splits than it saves).
#[must_use]
pub const fn paged_flash_decode_max_splits(target: Target, kv_heads: u32) -> u32 {
    let rule = flash_split_rule(target);
    match kv_heads {
        1 => rule.max_splits[0],
        2 => rule.max_splits[1],
        _ if rule.split_blocks != 0 && kv_heads != 0 => {
            let cap = rule.split_blocks / kv_heads;
            if cap == 0 { 1 } else { cap }
        }
        _ => rule.max_splits[2],
    }
}

/// The positions a split covers in a row of `len` positions on a rank of `kv_heads` key heads: the base split doubled
/// until the row fits in its cap of splits. The host model of the rule the kernels emit
/// (`emit_effective_split`); a function of the row's own length and the rank's key heads, never of its window or of
/// the rows of its launch.
#[must_use]
pub const fn paged_flash_decode_effective_split(target: Target, kv_heads: u32, len: u32) -> u32 {
    let mut split = paged_flash_decode_split_positions(target, kv_heads);
    let mut cap = paged_flash_decode_max_splits(target, kv_heads);
    if split == PAGED_FLASH_DECODE_FINE_SPLIT
        && len <= PAGED_FLASH_DECODE_LONG_ROW
        && cap > PAGED_FLASH_DECODE_SHORT_SPLITS
    {
        cap = PAGED_FLASH_DECODE_SHORT_SPLITS;
    }
    while len.div_ceil(split) > cap {
        split *= 2;
    }
    split
}

/// Positions in a pool block.
const FLASH_BLOCK_POSITIONS: u32 = 16;

/// Whether the kernel is built for a model of `head_dim` and `q_heads` over `kv_heads` key heads.
#[must_use]
pub const fn paged_flash_decode_supports(head_dim: u32, q_heads: u32, kv_heads: u32) -> bool {
    paged_flash_split_supports(head_dim)
        && kv_heads != 0
        && q_heads.is_multiple_of(kv_heads)
        && q_heads / kv_heads <= 16
}

/// Splits that cover a window of `positions`.
#[must_use]
pub const fn paged_flash_decode_splits(positions: u32) -> u32 {
    positions.div_ceil(PAGED_FLASH_DECODE_SPLIT)
}

/// Rows a launch may carry so that its workspace stays within `budget_bytes` in records of `f32` columns: at least one.
/// Records of half columns ([`RecordColumns::Half`]) carry the same rows in half the bytes; twice the rows a launch
/// measured 1.5 % slower at 32 clients of Gemma 4 E2B on sm_86
/// (`evidence/TF-P02-104/nvidia-half-split-records-20261204.md`).
#[must_use]
pub fn paged_flash_decode_rows_per_launch(
    budget_bytes: u64,
    q_heads: u32,
    head_dim: u32,
    splits: u32,
) -> u32 {
    let record = u64::from(super::paged_flash_split::split_record_floats(
        head_dim,
        AttentionAccumulate::F32,
    )) * 4;
    let per_row = u64::from(q_heads) * u64::from(splits.max(1)) * record;
    u32::try_from((budget_bytes / per_row.max(1)).max(1)).unwrap_or(u32::MAX)
}

/// The launch for `m` rows over `kv_heads` key heads and `splits` splits: grid `(kv_heads, m, splits)`, block
/// `(128, 1, 1)`.
#[must_use]
pub fn paged_flash_decode_launch_config(
    m: u32,
    kv_heads: u32,
    splits: u32,
) -> Option<LaunchConfig> {
    (m != 0 && m <= 65_535 && kv_heads != 0 && splits != 0).then_some(LaunchConfig {
        grid: [kv_heads, m, splits],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `paged_flash_decode_split_f16_d{head_dim}`. Parameters `q, k_pool, v_pool, table, lens, partial`, `q_heads`,
/// `kv_heads`, `max_blocks`, `per_seat` (1), `splits` (records a (row, head) of `partial`), `split` (positions a
/// split), `first_split` (0: the split the launch's first block is, so a row's splits may be launched in spans over
/// different pools), `scale` (`f32`): the split kernel's, so one workspace and one combine serve both. Then `tier_k`,
/// `tier_v`, `tier_from`: a table entry at or past `tier_from` names slot `entry - tier_from` of a one-depth tier's
/// mapped file, read over those bases (`u32::MAX` for none). Under single-precision accumulators a visible `-inf` score
/// is NaN, so an infinite key makes its head NaN; half accumulators saturate an infinite score (`emit_half_to_f32`), but
/// at heads of 512 they widen exactly and take the rule as well.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width [`paged_flash_split_supports`] refuses, or a builder error.
pub fn paged_flash_decode_split_f16(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    paged_flash_decode_split(
        target,
        head_dim,
        false,
        accumulate,
        false,
        RecordColumns::of(accumulate),
        false,
    )
}

/// Builds `paged_flash_decode_split_e4m3_d{head_dim}`: the same kernel over an E4M3 pool. A pool row is `head_dim`
/// code bytes (no scale, ADR-0050 amendment of 2026-12-16); a staged element is the code's value (placed with integers
/// on the portable profile, which has no E4M3 conversion) times the power of two of the layer's static `k_scale` or
/// `v_scale` (the launch's last words), exact, the rest of each scale folded into the score scale and the record columns
/// ([`super::paged_flash::ScaleFold`], decision A of 2026-12-17). The keys and values are staged together and
/// synchronously (no copy engine path).
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width other than 64, 128 or 256, or a builder error.
pub fn paged_flash_decode_split_e4m3(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    paged_flash_decode_split(
        target,
        head_dim,
        true,
        accumulate,
        false,
        RecordColumns::of(accumulate),
        false,
    )
}

/// Builds `paged_flash_decode_split_f16_d{head_dim}{_acc16}_win`: [`paged_flash_decode_split_f16`] over a sliding window.
/// Its parameters are that kernel's, then `window` and `pitch` (`u32`) and `origins` (one `u32` a row: the row reads
/// position `p` at table entry `(p >> 4) - origins[row]`, its lane's row beginning there, ADR-0069 amendment of
/// 2026-12-05): a row of length `len` sees the positions
/// `max(0, len - window) .. len`, its own included (`tenta_schedule::shared_kv::first_visible` of its position), and
/// every position at `window` 0. Its pools are position-major (`tenta_pool_runtime::KvRows`): a position's row holds
/// `pitch` elements, the layer's key heads side by side from the pools' bases (the host passes each base, and each
/// tier base, at the layer's offset in the row), so element `i` of key head `h` at a block's slot `s` is
/// `(block * 16 + s) * pitch + h * head_dim + i`. The copies are 16 bytes: the host keeps the bases 16-byte aligned
/// and the pitch and the offset multiples of 8 elements; a block is placed by a 64-bit product of its entry, so the pool
/// reaches the table's every block whatever the pitch. The tiles and splits stay absolute: a position below the row's first visible one
/// scores `-inf` and is never read (its copy is zero-filled), and a split wholly below it returns at once, its record
/// unwritten ([`super::paged_flash_split::paged_flash_combine_windowed_f32`] starts past it). **The walk covers the
/// window**: a block walks its split's key tiles from the one holding the row's first visible position (rounded down to
/// the key tile) to the row's length, so a row far past the window walks its window's positions alone; the launch keeps
/// the fixed grid from split 0 (a recorded decode graph replays it at any length, and its records are every split's,
/// combined with `first_split` 0), the blocks below the window returning before any load of a key. A visible score that is not
/// finite makes the head's outputs NaN, as the CPU oracle's Gemma 4 attention does: a visible `-inf` is NaN before the
/// mask, and the scores and outputs of half accumulators are widened exactly, never saturated (so a half score past the
/// half range is NaN as well). A window that reaches the row's start answers the bits of the kernel without one while
/// every score and output lies inside the half range. Heads of 512 are built too (Gemma 4's full layers read at their
/// place, `window` 0): their kernel without a window widens exactly already, so there a window that reaches the row's
/// start answers its bits over the head-major copy of the same keys and values whatever the scores.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width the kernel is not built for, or a builder error.
pub fn paged_flash_decode_split_windowed_f16(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    paged_flash_decode_split(
        target,
        head_dim,
        false,
        accumulate,
        true,
        RecordColumns::of(accumulate),
        false,
    )
}

/// Builds `paged_flash_decode_split_f16_d{head_dim}{_acc16}_win_slc`: [`paged_flash_decode_split_windowed_f16`] on a card
/// of a layer cut in sequence slices (ADR-0049 amendment of 2026-12-12). Its parameters are that kernel's, then
/// `slice_first` and `slice_shift` ([`super::paged_flash_split::slice_words`]): the row's length and first visible
/// position are read as its true ones and counted in the card's compact rows
/// ([`super::paged_flash_split::emit_slice_positions`]), its splits and record the plain kernel's over those counts; a
/// row whose slice holds no position it sees writes no record.
///
/// # Errors
/// As [`paged_flash_decode_split_windowed_f16`].
pub fn paged_flash_decode_split_windowed_sliced_f16(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    decode_split_built(
        target,
        head_dim,
        (false, accumulate, true),
        RecordColumns::of(accumulate),
        (false, false, false, true),
    )
}

/// Builds `paged_flash_decode_split_fp8_d{head_dim}{_acc16}{_hrec}_win_slc`: [`paged_flash_decode_split_windowed_sliced_f16`]
/// over the plain E4M3 pool, as [`paged_flash_decode_split_windowed_fp8`] reads it.
///
/// # Errors
/// As [`paged_flash_decode_split_windowed_fp8`].
pub fn paged_flash_decode_split_windowed_sliced_fp8(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    decode_split_built(
        target,
        head_dim,
        (false, accumulate, true),
        RecordColumns::of(accumulate),
        (false, false, true, true),
    )
}

/// Builds `paged_flash_decode_split_f16_d{head_dim}{_acc16}{_hrec}_sel`: [`paged_flash_decode_split_f16`] reading a
/// selection of each row's key blocks (Qwen4-35B-A3B's sparse attention). Its parameters are that kernel's, then `select`
/// (one `u32` word a bit of 32 blocks of [`super::paged_flash_split::SELECTION_BLOCK_POSITIONS`] positions,
/// `select_words` words a row, the launch's rows from its first) and `select_words`. A row of length `len` (its position
/// `len - 1`) attends key position `q < len` iff `q >= 4 * (len / 4)` (the tail) or bit `(q / 4) % 32` of
/// `select[row * select_words + (q / 4) / 32]` is set (a word past `select_words` sets none). A position the row does
/// not attend scores `-inf` (its probability an exact zero, the row's maximum unmoved) and its key and value copies are
/// zero-filled (read nothing); a key tile none of whose positions the row attends is skipped, which leaves the split's
/// state as walking it would (an all `-inf` tile multiplies every sum by one, or keeps the empty state empty). Every
/// other instruction is the kernel's own, in its order, so a row whose selection sets every block below `len / 4` has
/// that kernel's bits. Built over an f16 pool without a window, below heads of 512.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width the kernel is not built for, or a builder error.
pub fn paged_flash_decode_split_selected_f16(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    paged_flash_decode_split(
        target,
        head_dim,
        false,
        accumulate,
        false,
        RecordColumns::of(accumulate),
        true,
    )
}

/// Builds `paged_flash_decode_split_e4m3_d{head_dim}{_acc16}{_hrec}_sel`: [`paged_flash_decode_split_selected_f16`] over
/// the scaled E4M3 pool ([`paged_flash_decode_split_e4m3`]: its parameters, then the layer's `k_scale` and `v_scale`
/// last), a code widened as that kernel widens it and the scales folded out of the tile (decision A of 2026-12-17). A
/// position the row leaves out is zero-filled in its load and scores `-inf`; a tile the row attends no position of is
/// skipped. The `Stream` engine's `--kv-cache fp8`.
///
/// # Errors
/// As [`paged_flash_decode_split_selected_f16`].
pub fn paged_flash_decode_split_selected_e4m3(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    paged_flash_decode_split(
        target,
        head_dim,
        true,
        accumulate,
        false,
        RecordColumns::of(accumulate),
        true,
    )
}

#[allow(clippy::too_many_lines)]
/// **The base a block id is read over** (`paged_flash_decode_split`): an id at or past `tier_from` is a one-depth tier's
/// slot, `id - tier_from`, over the tier's mapped file (`tier`), any other the card pool's block (`pool`). The offset
/// arithmetic after it is the same for both, so a block's bits do not depend on where it lies.
pub(super) fn emit_tier_select(
    k: &mut KernelBuilder,
    (blk, deep, base): (Reg, Reg, Reg),
    tier_from: Reg,
    (tier, pool): (Reg, Reg),
) {
    k.line(format!("setp.ge.u32 {deep}, {blk}, {tier_from};"));
    k.line(format!("@{deep} sub.u32 {blk}, {blk}, {tier_from};"));
    k.line(format!("selp.b64 {base}, {tier}, {pool}, {deep};"));
}

/// Builds `paged_flash_decode_split_f16_d{head_dim}_win_stk`: [`paged_flash_decode_split_windowed_f16`] whose block takes a
/// **stack** of a seat's consecutive rows (a verify run's), the mma tile's sixteen rows (row, head) pairs: row `i / group`
/// of the stack and head `i % group` of the key head's group, so a block reads each key and value tile once for
/// `16 / group` rows (eight at Gemma 4's sliding heads, two at its full heads). Its parameters are that kernel's, then
/// `runs` (one `u32` a row of the launch: its offset in its seat's run in the low 16 bits, the rows left in the run from
/// it, itself included, in the high 16; the host's `stack_words`). Block `y` takes a stack where row `y` begins one (the
/// launch's first row, a row whose offset is a multiple of `16 / group`, or a row whose effective split is not the row
/// before it's), of the rows from it to the next such row, within its run and the launch; any other block returns at
/// once. Every row of a stack has one effective split ([`super::paged_flash_split::emit_effective_split`] of its own
/// length), so a stack's blocks are the splits each of its rows takes alone. Each row keeps its own length, first
/// visible position and walk: a key tile the row does not walk alone (below the tile of its first visible position or
/// past its length) scores `-inf` at every position, and its rescale is one, so its state is the state it had; its record
/// is written only where its split holds a position it sees. A row of a stack answers the bits of the kernel without
/// stacks at its own length while the values of the sequence its tiles hold are finite: a tile's zero weights multiply
/// the values between the stack's first row's window and its own, and between its length and the stack's last row's (the
/// prompt tile kernel's rule, [`super::paged_flash_split::paged_flash_prompt_split_windowed_f16`]). A launch of runs of
/// one row is the kernel without stacks, block for block. Built over an f16 pool with `f32` accumulators.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width the kernel is not built for, half accumulators, or a builder error.
pub fn paged_flash_decode_split_stacked_f16(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    decode_split_built(
        target,
        head_dim,
        (false, accumulate, true),
        RecordColumns::of(accumulate),
        (false, true, false, false),
    )
}

/// Builds `paged_flash_decode_split_fp8_d{head_dim}_win`: [`paged_flash_decode_split_windowed_f16`] over the plain E4M3
/// pool ([`CodePiece`]: a byte an element, no scale, a key stored as the code of 16 times it). Its parameters are that
/// kernel's, the pitch and offsets in elements, which are bytes here; the copies are eight codes, 8-byte aligned. A row
/// answers the half-precision kernel's bits over a cache holding the widened numbers, under `accumulate` (its records
/// the accumulation's own columns), on every target.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width the kernel is not built for, or a builder error.
pub fn paged_flash_decode_split_windowed_fp8(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    decode_split_built(
        target,
        head_dim,
        (false, accumulate, true),
        RecordColumns::of(accumulate),
        (false, false, true, false),
    )
}

/// Builds `paged_flash_decode_split_fp8_d{head_dim}_win_stk`: [`paged_flash_decode_split_stacked_f16`] over the plain
/// E4M3 pool, as [`paged_flash_decode_split_windowed_fp8`] reads it.
///
/// # Errors
/// As [`paged_flash_decode_split_windowed_fp8`].
pub fn paged_flash_decode_split_stacked_fp8(
    target: Target,
    head_dim: u32,
    accumulate: AttentionAccumulate,
) -> Result<PtxKernel, EmitError> {
    decode_split_built(
        target,
        head_dim,
        (false, accumulate, true),
        RecordColumns::of(accumulate),
        (false, true, true, false),
    )
}

/// The decode kernel whose records keep their output's columns as `record` says: the builders pass the accumulation's
/// own ([`RecordColumns::of`]); `f32` columns under half accumulators are built for the test that holds the two to the
/// same bits alone. `selected` reads each row's selection ([`paged_flash_decode_split_selected_f16`]).
#[allow(clippy::fn_params_excessive_bools)]
pub(super) fn paged_flash_decode_split(
    target: Target,
    head_dim: u32,
    e4m3: bool,
    accumulate: AttentionAccumulate,
    windowed: bool,
    record: RecordColumns,
    selected: bool,
) -> Result<PtxKernel, EmitError> {
    decode_split_built(
        target,
        head_dim,
        (e4m3, accumulate, windowed),
        record,
        (selected, false, false, false),
    )
}

/// [`paged_flash_decode_split`], (`stacked`) [`paged_flash_decode_split_stacked_f16`], and (`codes`) their reads of the
/// plain E4M3 pool ([`paged_flash_decode_split_windowed_fp8`]).
#[allow(clippy::too_many_lines)]
fn decode_split_built(
    target: Target,
    head_dim: u32,
    (e4m3, accumulate, windowed): (bool, AttentionAccumulate, bool),
    record: RecordColumns,
    (selected, stacked, codes, sliced): (bool, bool, bool, bool),
) -> Result<PtxKernel, EmitError> {
    if sliced && (!windowed || e4m3 || selected || stacked) {
        return Err(EmitError::BadOperand(
            "a slice form is built over an f16 pool or plain codes under a window, one row a block, without a selection",
        ));
    }
    if codes && (e4m3 || !windowed || selected) {
        return Err(EmitError::BadOperand(
            "the plain E4M3 pool is read under a window, without a selection",
        ));
    }
    // a pool element's bytes: a half, or a plain E4M3 code
    let element_bytes: u32 = if codes { 1 } else { 2 };
    if stacked && (e4m3 || !windowed || selected || accumulate != AttentionAccumulate::F32) {
        return Err(EmitError::BadOperand(
            "a stack of rows is built over an f16 pool with a window and f32 accumulators",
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
    // heads of 512: warps 0 and 2 form the scores over the first half of the head width, warps 1 and 3 over the second;
    // every warp sums the two halves in `f32`, so all four hold the same scores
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
    let d = head_dim;
    let key_tile = key_tile(d);
    let ksteps = d / 16;
    // the 16-wide steps of the head width a warp's scores take
    let qsteps = if wide_head { ksteps / 2 } else { ksteps };
    // the halves' exchange: eight scores a lane of every warp
    let exchange_bytes = 4 * 32 * 8 * 4;
    // The four warps all form the scores and the probabilities (the same bits); the output columns are shared: where the
    // 16-column pairs divide by four a warp owns a quarter of them (each output element keeps its own accumulation).
    let split_columns = (d / 16).is_multiple_of(4);
    let npw = if split_columns { d / 64 } else { d / 16 };
    // A row of 128-byte multiples is stored without padding, its 16-byte pieces swizzled by the row (piece ^ row % 8), so the
    // keys' word reads and the values' matrix loads stay free of bank conflicts; other widths keep the padded pitch.
    let swizzled = (d * 2).is_multiple_of(128);
    let pitch = if swizzled { d * 2 } else { d * 2 + 16 };
    let tile_bytes = key_tile * pitch;
    let parts = if e4m3 { d / 8 } else { d * 2 / 16 }; // pieces a key: 16 bytes of f16, or 8 E4M3 codes
    let per_thread = key_tile * parts / 128;
    let mut k = KernelBuilder::new(
        target,
        &format!(
            "paged_flash_decode_split_{}_d{d}{}{}{}{}{}{}",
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
            if selected { "_sel" } else { "" },
            if stacked { "_stk" } else { "" },
            if sliced { "_slc" } else { "" }
        ),
    )?;
    k.exact_block([128, 1, 1])?;
    // a block of heads of 512 holds its scores' half, a quarter of the output and both halves' exchange: two an SM at the
    // most, or it spills
    let decode_blocks = flash_split_rule(target).decode_blocks_per_sm;
    k.min_ctas(if wide_head {
        decode_blocks.min(2)
    } else {
        decode_blocks
    });
    k.shared(
        2 * tile_bytes + if wide_head { exchange_bytes } else { 0 },
        0,
    );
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
        "first_split",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    // **the tier's bases** (a one-depth tier's mapped file): an entry at or past `tier_from` names slot `entry -
    // tier_from` over `tier_k`/`tier_v`; `tier_from` `u32::MAX` reads every entry over the pools
    for name in ["tier_k", "tier_v"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tier_from", ArgKind::U32)?;
    if selected {
        k.param("select", ArgKind::Ptr)?;
        k.param("select_words", ArgKind::U32)?;
    }
    if windowed {
        k.param("window", ArgKind::U32)?;
        k.param("pitch", ArgKind::U32)?;
        // **a row's table begins at its lane's origin** (ADR-0069 amendment of 2026-12-05, NVIDIA's form): the row reads
        // position `p` at entry `(p >> 4) - origins[row]`
        k.param("origins", ArgKind::Ptr)?;
    }
    if stacked {
        k.param("runs", ArgKind::Ptr)?;
    }
    if sliced {
        super::paged_flash_split::slice_params(&mut k)?;
    }
    if e4m3 {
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
    let (q_heads, kv_heads, max_blocks, per_seat, splits, split, first_split) = (
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("max_blocks")?,
        k.ld_param("per_seat")?,
        k.ld_param("splits")?,
        k.ld_param("split")?,
        k.ld_param("first_split")?,
    );
    let scale = k.ld_param("scale")?;
    // **the layer's folded scales** (decision A of 2026-12-17, [`super::paged_flash::ScaleFold`]): a staged element is
    // its code's value times the power of two of its layer's scale, the keys' fold in the score scale and the values' in
    // the record columns
    let fold = if e4m3 {
        Some(super::paged_flash::ScaleFold::load(&mut k, target)?)
    } else {
        None
    };
    let (tier_k, tier_v, tier_from) = (
        k.ld_param("tier_k")?,
        k.ld_param("tier_v")?,
        k.ld_param("tier_from")?,
    );
    // (the launch is the split kernel's: one row a seat)
    let _ = per_seat;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, lane, wid, g, t) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (kvh, row, group, tmp, tmp2) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    k.line(format!("mov.u32 {kvh}, %ctaid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("div.u32 {group}, {q_heads}, {kv_heads};"));
    // this lane's two rows of the mma tile are two query heads of the key head's group (rows past the group are
    // clamped copies of the last head and never stored); every warp holds the same tile
    let (head0, head1, len, kmax) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    // a slice form: the row's true length kept for its window, its length counted in the card's rows
    let slice = if sliced {
        Some(super::paged_flash_split::slice_count(&mut k)?)
    } else {
        None
    };
    let true_len = if sliced { r(&mut k) } else { len };
    let window_len = true_len;
    let (ok0, ok1, lead) = (p(&mut k), p(&mut k), p(&mut k));
    let la = rd(&mut k);
    // a stack's row count and its last row's first visible position (the tiles its rows see differently)
    let stack_last = stacked.then(|| (r(&mut k), r(&mut k)));
    // a stack: the lane's two tile rows are (row, head) pairs of the stack's rows (`row` its first), each its own length
    let (row0, row1, len0, len1, valid0, valid1) = if stacked {
        (
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            p(&mut k),
            p(&mut k),
        )
    } else {
        (row, row, len, len, ok0, ok1)
    };
    if stacked {
        let runs = k.ld_param("runs")?;
        let (word, offset, left, rps, count, cut, at) = (
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            rd(&mut k),
        );
        let (begins, short) = (p(&mut k), p(&mut k));
        let (first_split, rows_left) = (r(&mut k), r(&mut k));
        k.line(format!("div.u32 {rps}, 16, {group};"));
        k.line(format!("mad.wide.u32 {at}, {row}, 4, {runs};"));
        k.line(format!("ld.global.nc.u32 {word}, [{at}];"));
        k.line(format!("and.b32 {offset}, {word}, 65535;"));
        k.line(format!("shr.u32 {left}, {word}, 16;"));
        // the rows the stack may take: to the run's end, the launch's end and the next multiple of the stack's rows
        k.line(format!("rem.u32 {tmp}, {offset}, {rps};"));
        k.line(format!("setp.eq.u32 {begins}, {tmp}, 0;"));
        k.line(format!("setp.eq.or.u32 {begins}, {row}, 0, {begins};"));
        k.line(format!("sub.u32 {count}, {rps}, {tmp};"));
        k.line(format!("min.u32 {count}, {count}, {left};"));
        k.line(format!("mov.u32 {rows_left}, %nctaid.y;"));
        k.line(format!("sub.u32 {rows_left}, {rows_left}, {row};"));
        k.line(format!("min.u32 {count}, {count}, {rows_left};"));
        k.line(format!("max.u32 {count}, {count}, 1;"));
        // a row whose effective split is not the row before it's begins a stack (its own run's rows keep theirs)
        k.line(format!("mad.wide.u32 {la}, {row}, 4, {lens};"));
        k.line(format!("ld.global.u32 {len}, [{la}];"));
        let own = super::paged_flash_split::emit_effective_split(
            &mut k,
            len,
            split,
            splits,
            "STACK_OWN",
        )?;
        k.line(format!("mov.u32 {first_split}, {own};"));
        k.line(format!("setp.eq.u32 {short}, {offset}, 0;"));
        k.line(format!("@{short} bra STACK_HEAD_DONE;"));
        k.line(format!("sub.u64 {at}, {la}, 4;"));
        k.line(format!("ld.global.u32 {tmp2}, [{at}];"));
        let before = super::paged_flash_split::emit_effective_split(
            &mut k,
            tmp2,
            split,
            splits,
            "STACK_BEFORE",
        )?;
        k.line(format!(
            "setp.ne.or.u32 {begins}, {before}, {first_split}, {begins};"
        ));
        k.label("STACK_HEAD_DONE")?;
        k.line(format!("@!{begins} ret;"));
        // the stack ends before the first of its rows whose effective split is not its first row's
        k.label("STACK_CUT")?;
        k.line(format!("setp.le.u32 {short}, {count}, 1;"));
        k.line(format!("@{short} bra STACK_CUT_DONE;"));
        k.line(format!("sub.u32 {cut}, {count}, 1;"));
        k.line(format!("mul.wide.u32 {at}, {cut}, 4;"));
        k.line(format!("add.u64 {at}, {at}, {la};"));
        k.line(format!("ld.global.u32 {tmp2}, [{at}];"));
        let last = super::paged_flash_split::emit_effective_split(
            &mut k,
            tmp2,
            split,
            splits,
            "STACK_LAST",
        )?;
        k.line(format!("setp.eq.u32 {short}, {last}, {first_split};"));
        k.line(format!("@{short} bra STACK_CUT_DONE;"));
        k.line(format!("mov.u32 {count}, {cut};"));
        k.line("bra STACK_CUT;");
        k.label("STACK_CUT_DONE")?;
        // the lane's (row, head) pairs: tile row `i` is row `i / group` of the stack (clamped to its last) and head
        // `i % group`; a pair past the stack is a copy, never stored
        for (i, (rr, hd, ln, valid)) in [(row0, head0, len0, valid0), (row1, head1, len1, valid1)]
            .into_iter()
            .enumerate()
        {
            k.line(format!("add.u32 {tmp}, {g}, {};", 8 * i));
            k.line(format!("div.u32 {rr}, {tmp}, {group};"));
            k.line(format!("rem.u32 {hd}, {tmp}, {group};"));
            k.line(format!("setp.lt.u32 {valid}, {rr}, {count};"));
            k.line(format!("sub.u32 {tmp2}, {count}, 1;"));
            k.line(format!("min.u32 {rr}, {rr}, {tmp2};"));
            k.line(format!("add.u32 {rr}, {rr}, {row};"));
            k.line(format!("mad.lo.u32 {hd}, {kvh}, {group}, {hd};"));
            k.line(format!("mad.wide.u32 {at}, {rr}, 4, {lens};"));
            k.line(format!("ld.global.u32 {ln}, [{at}];"));
        }
        k.line(format!("setp.eq.u32 {lead}, {wid}, 0;"));
        k.line(format!("and.pred {ok0}, {valid0}, {lead};"));
        k.line(format!("and.pred {ok1}, {valid1}, {lead};"));
        // the stack's last row is its longest: the block's walk reaches its length
        k.line(format!("sub.u32 {tmp}, {count}, 1;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {row};"));
        k.line(format!("mad.wide.u32 {at}, {tmp}, 4, {lens};"));
        k.line(format!("ld.global.u32 {kmax}, [{at}];"));
        if let Some((stack_count, low_last)) = stack_last {
            let window = k.ld_param("window")?;
            k.line(format!("mov.u32 {stack_count}, {count};"));
            k.line(format!("sub.u32 {low_last}, {kmax}, {window};"));
            k.line(format!("setp.ne.u32 {short}, {window}, 0;"));
            k.line(format!(
                "setp.gt.and.u32 {short}, {kmax}, {window}, {short};"
            ));
            k.line(format!("selp.b32 {low_last}, {low_last}, 0, {short};"));
        }
    } else {
        k.line(format!("setp.lt.u32 {ok0}, {g}, {group};"));
        k.line(format!("add.u32 {tmp}, {g}, 8;"));
        k.line(format!("setp.lt.u32 {ok1}, {tmp}, {group};"));
        k.line(format!("setp.eq.u32 {lead}, {wid}, 0;"));
        k.line(format!("and.pred {ok0}, {ok0}, {lead};"));
        k.line(format!("and.pred {ok1}, {ok1}, {lead};"));
        k.line(format!("sub.u32 {tmp2}, {group}, 1;"));
        k.line(format!("min.u32 {head0}, {g}, {tmp2};"));
        k.line(format!("min.u32 {head1}, {tmp}, {tmp2};"));
        k.line(format!("mad.lo.u32 {head0}, {kvh}, {group}, {head0};"));
        k.line(format!("mad.lo.u32 {head1}, {kvh}, {group}, {head1};"));
        k.line(format!("mad.wide.u32 {la}, {row}, 4, {lens};"));
        k.line(format!("ld.global.u32 {len}, [{la}];"));
        if let Some(slice) = slice {
            k.line(format!("mov.u32 {true_len}, {len};"));
            super::paged_flash_split::emit_slice_positions(&mut k, len, slice);
        }
        k.line(format!("mov.u32 {kmax}, {len};"));
    }
    // the split's positions: a block whose split starts past the row's length has nothing to add
    let (z, start, end) = (r(&mut k), r(&mut k), r(&mut k));
    let idle = p(&mut k);
    let split =
        super::paged_flash_split::emit_effective_split(&mut k, kmax, split, splits, "EFFECTIVE")?;
    // a launch may cover a span of the row's splits: its first block is split `first_split`, so every record lands in its
    // own slot and the combine folds all of them as one launch's
    k.line(format!("mov.u32 {z}, %ctaid.z;"));
    k.line(format!("add.u32 {z}, {z}, {first_split};"));
    k.line(format!("mul.lo.u32 {start}, {z}, {split};"));
    k.line(format!("setp.ge.u32 {idle}, {start}, {kmax};"));
    k.line(format!("@{idle} ret;"));
    k.line(format!("add.u32 {end}, {start}, {split};"));
    k.line(format!("min.u32 {end}, {end}, {kmax};"));
    // the row's first visible position: `len - window` where the window is shorter than the row, else 0; a split that
    // ends at or below it has nothing to add
    let low = if windowed { Some(r(&mut k)) } else { None };
    // under a window the pool is position-major (`tenta_pool_runtime::KvRows`): a position's row holds `pitch` elements,
    // the layer's from the pool's base (the host passes the base at the layer's offset), its key heads side by side
    let row_pitch = if windowed {
        Some(k.ld_param("pitch")?)
    } else {
        None
    };
    // a block's bytes under a window (`16` positions of `pitch` halves): a block is placed by a 64-bit product of its
    // entry, so a pool reaches the table's every block whatever its pitch
    let block_bytes = row_pitch.map(|row_pitch| {
        let bytes = r(&mut k);
        k.line(format!(
            "mul.lo.u32 {bytes}, {row_pitch}, {};",
            FLASH_BLOCK_POSITIONS * element_bytes
        ));
        bytes
    });
    let origin = if windowed {
        let (origins, at, origin) = (k.ld_param("origins")?, rd(&mut k), r(&mut k));
        k.line(format!("mad.wide.u32 {at}, {row}, 4, {origins};"));
        k.line(format!("ld.global.u32 {origin}, [{at}];"));
        Some(origin)
    } else {
        None
    };
    if let Some(low) = low {
        let (window, short) = (k.ld_param("window")?, p(&mut k));
        k.line(format!("sub.u32 {low}, {window_len}, {window};"));
        k.line(format!("setp.ne.u32 {short}, {window}, 0;"));
        k.line(format!(
            "setp.gt.and.u32 {short}, {window_len}, {window}, {short};"
        ));
        k.line(format!("selp.b32 {low}, {low}, 0, {short};"));
        if let Some(slice) = slice {
            super::paged_flash_split::emit_slice_positions(&mut k, low, slice);
        }
        k.line(format!("setp.le.u32 {idle}, {end}, {low};"));
        k.line(format!("@{idle} ret;"));
    }
    // a stack's rows: each its own first visible position, the first tile it walks alone, the end of its split, and
    // whether its split holds a position it sees (else its record is never written, as its block alone would return)
    let own_rows = if stacked {
        let window = k.ld_param("window")?;
        let mut rows = Vec::new();
        for (ln, ok, okc) in [(len0, ok0, valid0), (len1, ok1, valid1)] {
            let (lw, first, last, short, seen) =
                (r(&mut k), r(&mut k), r(&mut k), p(&mut k), p(&mut k));
            k.line(format!("sub.u32 {lw}, {ln}, {window};"));
            k.line(format!("setp.ne.u32 {short}, {window}, 0;"));
            k.line(format!("setp.gt.and.u32 {short}, {ln}, {window}, {short};"));
            k.line(format!("selp.b32 {lw}, {lw}, 0, {short};"));
            k.line(format!("and.b32 {first}, {lw}, {};", !(key_tile - 1)));
            k.line(format!("max.u32 {first}, {first}, {start};"));
            k.line(format!("add.u32 {last}, {start}, {split};"));
            k.line(format!("min.u32 {last}, {last}, {ln};"));
            k.line(format!("setp.lt.u32 {seen}, {start}, {ln};"));
            k.line(format!("setp.gt.and.u32 {seen}, {last}, {lw}, {seen};"));
            k.line(format!("and.pred {ok}, {ok}, {seen};"));
            k.line(format!("and.pred {okc}, {okc}, {seen};"));
            rows.push((lw, first, last));
        }
        Some([rows[0], rows[1]])
    } else {
        None
    };

    // the half of the head width this warp's scores take (heads of 512)
    let half_of = if wide_head {
        let h = r(&mut k);
        k.line(format!("and.b32 {h}, {wid}, 1;"));
        Some(h)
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
        for (hd, a, rr) in [(head0, a0, row0), (head1, a1, row1)] {
            k.line(format!("mad.lo.u32 {tmp}, {rr}, {q_heads}, {hd};"));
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
    // the table row of the seat
    let tbase = rd(&mut k);
    k.line(format!("mul.lo.u32 {tmp}, {row}, {max_blocks};"));
    k.line(format!("mad.wide.u32 {tbase}, {tmp}, 4, {table};"));
    // the row's selection (the launch's row `row`, of length `kmax`): the tile's attended blocks (`cur`, `next` the next
    // tile's), one bit a block
    let selection = if selected {
        let (select, words) = (k.ld_param("select")?, k.ld_param("select_words")?);
        Some(Selection {
            row: SelectedRow {
                select,
                words,
                row,
                len: kmax,
            },
            scratch: SelectionScratch::new(&mut k),
            cur: r(&mut k),
            next: r(&mut k),
            lane_bits: r(&mut k),
            x: r(&mut k),
            off: p(&mut k),
        })
    } else {
        None
    };

    // state
    let half = accumulate == AttentionAccumulate::F16;
    let o: Vec<[Reg; 4]> = (0..2 * npw)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    let o16: Vec<[Reg; 2]> = if half {
        (0..2 * npw).map(|_| [r(&mut k), r(&mut k)]).collect()
    } else {
        Vec::new()
    };
    for h in &o16 {
        emit_half_zero(&mut k, *h);
    }
    if !half {
        for c in &o {
            for reg in c {
                k.line(format!("mov.b32 {reg}, 0f00000000;"));
            }
        }
    }
    let (m0, m1, l0, l1) = (fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k));
    k.line(format!("mov.b32 {m0}, 0fFF800000;"));
    k.line(format!("mov.b32 {m1}, 0fFF800000;"));
    k.line(format!("mov.b32 {l0}, 0f00000000;"));
    k.line(format!("mov.b32 {l1}, 0f00000000;"));
    let (sbase, vbase) = (r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("add.u32 {vbase}, {sbase}, {tile_bytes};"));
    let scale2 = fr(&mut k);
    k.line(format!("mul.rn.f32 {scale2}, {scale}, 0f3FB8AA3B;"));
    if let Some(fold) = fold {
        k.line(format!("mul.rn.f32 {scale2}, {scale2}, {};", fold.folds[0]));
    }
    let s: Vec<[Reg; 4]> = (0..key_tile / 8)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    let pfr: Vec<[Reg; 4]> = (0..key_tile / 16)
        .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
        .collect();
    let more = p(&mut k);
    let bfr = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let (bits, other_bits, other) = (r(&mut k), r(&mut k), fr(&mut k));
    let ts = r(&mut k);
    k.line(format!("mov.u32 {ts}, {start};"));
    if let Some(low) = low {
        // the first tile holding a visible position
        k.line(format!("and.b32 {tmp}, {low}, {};", !(key_tile - 1)));
        k.line(format!("max.u32 {ts}, {ts}, {tmp};"));
    }
    // under a selection the walk starts at the split's first tile the row attends a position of
    let tile_blocks = key_tile / SELECTION_BLOCK_POSITIONS;
    let advance = |k: &mut KernelBuilder, sel: &Selection, cand: Reg, bits: Reg, label: &str| {
        emit_next_attended(
            k,
            (cand, end, key_tile),
            (bits, sel.scratch.flag),
            label,
            |k, tile, out| emit_row_tile_bits(k, sel.row, sel.scratch, tile, out, tile_blocks),
        )
    };
    if let Some(sel) = &selection {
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
    let (deep, base) = (p(&mut k), rd(&mut k));
    let (pair16, half2, _lo16, _hi16) = (
        k.reg(RegClass::B16),
        r(&mut k),
        k.reg(RegClass::B16),
        k.reg(RegClass::B16),
    );
    // the register a row's scale took before the layer's scales (ADR-0050 amendment of 2026-12-16), declared and unread
    // so every build's register numbering, and a half pool's text and pins, stand
    let (words, _row_scale, code, _lo, _hi, out4) = (
        [r(&mut k), r(&mut k)],
        fr(&mut k),
        r(&mut k),
        fr(&mut k),
        fr(&mut k),
        [r(&mut k), r(&mut k), r(&mut k), r(&mut k)],
    );
    // A half-precision tile's copies: the keys (`values` false) or the values of the positions `tile ..` through the
    // block table, a position past `kmax` zero-filled (its copy names a held position and reads nothing).
    // Under a selection a position in a block the row leaves out (`bits`, the tile's attended blocks) is zero-filled too.
    // the plain E4M3 pool's widening (its copies are loads, widened in registers, and stores into the same places)
    let code_piece = codes.then(|| CodePiece::new(&mut k, target));
    let copy_f16 = |k: &mut KernelBuilder, tile: Reg, values: bool, bits: Option<Reg>| {
        for j in 0..per_thread {
            k.line(format!("add.u32 {piece}, {tid}, {};", 128 * j));
            emit_piece_split(k, key, part, piece, parts);
            k.line(format!("add.u32 {pos}, {tile}, {key};"));
            k.line(format!("setp.lt.u32 {inside}, {pos}, {kmax};"));
            if let Some(low) = low {
                k.line(format!("setp.ge.and.u32 {inside}, {pos}, {low}, {inside};"));
            }
            if let Some(bits) = bits {
                emit_unattended_piece(k, (key, bits, tmp, inside));
            }
            k.line(format!("selp.b32 {size}, 16, 0, {inside};"));
            k.line(format!("sub.u32 {tmp}, {kmax}, 1;"));
            k.line(format!("min.u32 {pos}, {pos}, {tmp};"));
            if let Some(low) = low {
                k.line(format!("max.u32 {pos}, {pos}, {low};"));
            }
            k.line(format!("shr.u32 {tmp2}, {pos}, 4;"));
            if let Some(origin) = origin {
                k.line(format!("sub.u32 {tmp2}, {tmp2}, {origin};"));
            }
            k.line(format!("mad.wide.u32 {ta}, {tmp2}, 4, {tbase};"));
            k.line(format!("ld.global.nc.u32 {blk}, [{ta}];"));
            emit_tier_select(
                k,
                (blk, deep, base),
                tier_from,
                if values { (tier_v, vp) } else { (tier_k, kp) },
            );
            let slot_of = |k: &mut KernelBuilder| {
                k.line(format!(
                    "and.b32 {tmp2}, {pos}, {};",
                    FLASH_BLOCK_POSITIONS - 1
                ));
            };
            if let (Some(block_bytes), Some(row_pitch)) = (block_bytes, row_pitch) {
                // the block's bytes in 64 bits, then the piece's elements inside it
                k.line(format!("mul.wide.u32 {wide}, {blk}, {block_bytes};"));
                slot_of(k);
                k.line(format!("mul.lo.u32 {tmp}, {tmp2}, {row_pitch};"));
                k.line(format!("mad.lo.u32 {tmp}, {kvh}, {d}, {tmp};"));
                k.line(format!("mad.lo.u32 {tmp}, {part}, 8, {tmp};"));
                k.line(format!(
                    "mad.wide.u32 {wide}, {tmp}, {element_bytes}, {wide};"
                ));
            } else {
                k.line(format!("mad.lo.u32 {tmp}, {blk}, {kv_heads}, {kvh};"));
                k.line(format!("shl.b32 {tmp}, {tmp}, 4;"));
                slot_of(k);
                k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
                k.line(format!("mul.lo.u32 {tmp}, {tmp}, {d};"));
                k.line(format!("mad.lo.u32 {tmp}, {part}, 8, {tmp};"));
                k.line(format!("mul.wide.u32 {wide}, {tmp}, 2;"));
            }
            k.line(format!("add.u64 {src_k}, {wide}, {base};"));
            k.line(format!("mad.lo.u32 {dst}, {key}, {pitch}, {sbase};"));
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
                widen.emit(k, (dst, src_k, inside), !values);
            } else {
                k.line(format!(
                    "cp.async.cg.shared.global [{dst}], [{src_k}], 16, {size};"
                ));
            }
        }
        k.line("cp.async.commit_group;");
    };
    // A half-precision cache overlaps the copies with the arithmetic: the first keys before the loop, a tile's values
    // while its scores are formed, the next tile's keys while its probabilities meet the values.
    if !e4m3 {
        copy_f16(&mut k, ts, false, selection.as_ref().map(|sel| sel.cur));
    }
    let next_ts = r(&mut k);

    k.label("TILES")?;
    k.line(format!("setp.ge.u32 {more}, {ts}, {end};"));
    k.line(format!("@{more} bra FINISH;"));
    // ---- the key and value tiles through the block table, positions past `kmax` zero-filled ----
    if let Some(fold) = fold {
        for j in 0..per_thread {
            k.line(format!("add.u32 {piece}, {tid}, {};", 128 * j));
            emit_piece_split(&mut k, key, part, piece, parts);
            k.line(format!("add.u32 {pos}, {ts}, {key};"));
            k.line(format!("setp.lt.u32 {inside}, {pos}, {kmax};"));
            if let Some(sel) = &selection {
                // a position in a block the row leaves out is zero-filled, as the half copies do
                super::paged_flash_split::emit_unattended_piece(
                    &mut k,
                    (key, sel.cur, tmp, inside),
                );
            }
            // the position the load names stays inside what the sequence holds
            k.line(format!("sub.u32 {tmp}, {kmax}, 1;"));
            k.line(format!("min.u32 {pos}, {pos}, {tmp};"));
            k.line(format!("shr.u32 {tmp2}, {pos}, 4;"));
            k.line(format!("mad.wide.u32 {ta}, {tmp2}, 4, {tbase};"));
            k.line(format!("ld.global.nc.u32 {blk}, [{ta}];"));
            k.line(format!("setp.ge.u32 {deep}, {blk}, {tier_from};"));
            k.line(format!("@{deep} sub.u32 {blk}, {blk}, {tier_from};"));
            k.line(format!("mad.lo.u32 {tmp}, {blk}, {kv_heads}, {kvh};"));
            k.line(format!("shl.b32 {tmp}, {tmp}, 4;"));
            k.line(format!(
                "and.b32 {tmp2}, {pos}, {};",
                FLASH_BLOCK_POSITIONS - 1
            ));
            k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
            // the row's byte offset: `head_dim` codes a row
            k.line(format!("mul.wide.u32 {wide}, {tmp}, {d};"));
            for (pool, tier, base_dst, power) in [
                (kp, tier_k, 0u32, fold.powers[0]),
                (vp, tier_v, tile_bytes, fold.powers[1]),
            ] {
                k.line(format!("selp.b64 {base}, {tier}, {pool}, {deep};"));
                k.line(format!("add.u64 {src_k}, {wide}, {base};"));
                k.line(format!("mad.wide.u32 {src_v}, {part}, 8, {src_k};"));
                k.line(format!("mov.b32 {}, 0;", words[0]));
                k.line(format!("mov.b32 {}, 0;", words[1]));
                k.line(format!(
                    "@{inside} ld.global.nc.u32 {}, [{src_v}];",
                    words[0]
                ));
                k.line(format!(
                    "@{inside} ld.global.nc.u32 {}, [{src_v}+4];",
                    words[1]
                ));
                for (i, word) in words.iter().enumerate() {
                    for half in 0..2usize {
                        if target == Target::Sm121a {
                            // two codes to two halves in one conversion
                            k.line(format!("shr.u32 {code}, {word}, {};", 16 * half));
                            k.line(format!("cvt.u16.u32 {pair16}, {code};"));
                            k.line(format!("cvt.rn.f16x2.e4m3x2 {half2}, {pair16};"));
                        } else {
                            super::paged_flash::emit_portable_code_halves(
                                &mut k,
                                (*word, half == 1),
                                (half2, code),
                            );
                        }
                        k.line(format!(
                            "mul.rn.f16x2 {}, {half2}, {power};",
                            out4[2 * i + half]
                        ));
                    }
                }
                k.line(format!("mad.lo.u32 {dst}, {key}, {pitch}, {sbase};"));
                if swizzled {
                    k.line(format!("and.b32 {tmp2}, {key}, 7;"));
                    k.line(format!("xor.b32 {tmp2}, {tmp2}, {part};"));
                    k.line(format!("mad.lo.u32 {dst}, {tmp2}, 16, {dst};"));
                } else {
                    k.line(format!("mad.lo.u32 {dst}, {part}, 16, {dst};"));
                }
                if base_dst != 0 {
                    k.line(format!("add.u32 {dst}, {dst}, {base_dst};"));
                }
                k.line(format!(
                    "st.shared.v4.b32 [{dst}], {{{},{},{},{}}};",
                    out4[0], out4[1], out4[2], out4[3]
                ));
            }
        }
        k.line("bar.sync 0;");
    } else {
        copy_f16(&mut k, ts, true, selection.as_ref().map(|sel| sel.cur));
        // the tile's keys are in (its values may still be on their way)
        k.line("cp.async.wait_group 1;");
        k.line("bar.sync 0;");
    }
    // ---- S = Q K^T ----
    let s16: Vec<[Reg; 2]> = if half {
        s.iter().map(|_| [r(&mut k), r(&mut k)]).collect()
    } else {
        Vec::new()
    };
    for h in &s16 {
        emit_half_zero(&mut k, *h);
    }
    if !half {
        for c in &s {
            for reg in c {
                k.line(format!("mov.b32 {reg}, 0f00000000;"));
            }
        }
    }
    {
        // The key fragments by matrix loads: one load a pair of eight-key tiles and a 16-wide step (the same bytes the
        // word loads read, in the same fragments).
        let (kbase, kxor, rr, hi) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("and.b32 {rr}, {lane}, 7;"));
        k.line(format!("shr.u32 {hi}, {lane}, 4;"));
        k.line(format!("and.b32 {hi}, {hi}, 1;"));
        k.line(format!("mad.lo.u32 {kbase}, {hi}, 8, {rr};"));
        k.line(format!("mad.lo.u32 {kbase}, {kbase}, {pitch}, {sbase};"));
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
        let kaddr = r(&mut k);
        for ks in 0..qsteps {
            if swizzled {
                k.line(format!("xor.b32 {kaddr}, {kxor}, {};", 2 * ks));
                k.line(format!("mad.lo.u32 {kaddr}, {kaddr}, 16, {kbase};"));
            } else {
                k.line(format!("add.u32 {kaddr}, {kbase}, {};", ks * 32));
            }
            for ntp in 0..s.len() / 2 {
                k.line(format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{},{},{},{}}}, [{kaddr}+{}];",
                    bfr[0],
                    bfr[1],
                    bfr[2],
                    bfr[3],
                    ntp as u32 * 16 * pitch
                ));
                if half {
                    emit_mma_half(&mut k, s16[2 * ntp], afr[ks as usize], [bfr[0], bfr[1]]);
                    emit_mma_half(&mut k, s16[2 * ntp + 1], afr[ks as usize], [bfr[2], bfr[3]]);
                } else {
                    k.mma_f16_m16n8k16_to(
                        s[2 * ntp],
                        afr[ks as usize],
                        [bfr[0], bfr[1]],
                        s[2 * ntp],
                    )?;
                    k.mma_f16_m16n8k16_to(
                        s[2 * ntp + 1],
                        afr[ks as usize],
                        [bfr[2], bfr[3]],
                        s[2 * ntp + 1],
                    )?;
                }
            }
        }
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
        // added in `f32`, the same sum in both warps
        let (xoff, xaddr) = (r(&mut k), r(&mut k));
        let other_half = [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)];
        k.line(format!("mad.lo.u32 {xoff}, {wid}, 32, {lane};"));
        k.line(format!("shl.b32 {xoff}, {xoff}, 5;"));
        k.line(format!("add.u32 {xaddr}, {xoff}, {sbase};"));
        k.line(format!("add.u32 {xaddr}, {xaddr}, {};", 2 * tile_bytes));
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
        k.line("bar.sync 0;");
        k.line(format!("xor.b32 {xoff}, {xoff}, 1024;"));
        k.line(format!("add.u32 {xaddr}, {xoff}, {sbase};"));
        k.line(format!("add.u32 {xaddr}, {xaddr}, {};", 2 * tile_bytes));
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
    for c in &s {
        for reg in c {
            k.line(format!("mul.rn.f32 {reg}, {reg}, {scale2};"));
        }
    }
    if !e4m3 {
        // every warp has read the keys: the next tile's go in their place (under a selection, the next tile the row
        // attends a position of)
        k.line("bar.sync 0;");
        k.line(format!("add.u32 {next_ts}, {ts}, {key_tile};"));
        if let Some(sel) = &selection {
            advance(&mut k, sel, next_ts, sel.next, "SKIP_NEXT")?;
        }
        copy_f16(
            &mut k,
            next_ts,
            false,
            selection.as_ref().map(|sel| sel.next),
        );
    } else if let Some(sel) = &selection {
        // an E4M3 tile is loaded at its turn: the walk finds the next tile the row attends a position of
        k.line(format!("add.u32 {next_ts}, {ts}, {key_tile};"));
        advance(&mut k, sel, next_ts, sel.next, "SKIP_NEXT")?;
    }
    // ---- the mask: a key at or past the row's length, or below its first visible position, scores -inf; a visible
    // -inf score is NaN first (half accumulators without a window saturated it already), so a non-finite input reaches
    // the output and a masked key is excluded ----
    {
        let (key, bad) = (r(&mut k), p(&mut k));
        for (nt, c) in s.iter().enumerate() {
            for (i, reg) in c.iter().enumerate() {
                if windowed || wide_head || !half {
                    k.line(format!("setp.eq.f32 {bad}, {reg}, 0fFF800000;"));
                    k.line(format!("@{bad} mov.b32 {reg}, 0f7FFFFFFF;"));
                }
                k.line(format!("mad.lo.u32 {key}, {t}, 2, {ts};"));
                k.line(format!(
                    "add.u32 {key}, {key}, {};",
                    nt as u32 * 8 + (i as u32 & 1)
                ));
                k.line(format!(
                    "setp.ge.u32 {bad}, {key}, {};",
                    if i < 2 { len0 } else { len1 }
                ));
                if let Some(rows) = own_rows {
                    let low = rows[usize::from(i >= 2)].0;
                    k.line(format!("setp.lt.or.u32 {bad}, {key}, {low}, {bad};"));
                } else if let Some(low) = low {
                    k.line(format!("setp.lt.or.u32 {bad}, {key}, {low}, {bad};"));
                }
                k.line(format!("@{bad} mov.b32 {reg}, 0fFF800000;"));
            }
        }
        // a position the row's selection leaves out scores -inf (both rows of the tile are the row's heads)
        if let Some(sel) = &selection {
            k.line(format!("mov.b32 {}, {};", sel.lane_bits, sel.cur));
            emit_selection_mask(&mut k, &s, ([sel.lane_bits; 2], t), (sel.x, sel.off));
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
    // a stack's row that does not walk the tile alone (every score of it `-inf`): its rescale is one, so its sums and
    // output are what they were
    if let Some(rows) = own_rows {
        let walks = p(&mut k);
        for ((_, first, last), alpha) in rows.into_iter().zip([alpha0, alpha1]) {
            k.line(format!("setp.ge.u32 {walks}, {ts}, {first};"));
            k.line(format!("setp.lt.and.u32 {walks}, {ts}, {last}, {walks};"));
            k.line(format!("@!{walks} mov.b32 {alpha}, 0f3F800000;"));
        }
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
        for c in &o {
            k.line(format!("mul.rn.f32 {}, {}, {alpha0};", c[0], c[0]));
            k.line(format!("mul.rn.f32 {}, {}, {alpha0};", c[1], c[1]));
            k.line(format!("mul.rn.f32 {}, {}, {alpha1};", c[2], c[2]));
            k.line(format!("mul.rn.f32 {}, {}, {alpha1};", c[3], c[3]));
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
    if !e4m3 {
        // the tile's values are in (the next keys may still be on their way)
        k.line("cp.async.wait_group 1;");
        k.line("bar.sync 0;");
    }
    // ---- O += P V ----
    {
        let (m, rr, vaddr, base) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("shr.u32 {m}, {lane}, 3;"));
        k.line(format!("and.b32 {rr}, {lane}, 7;"));
        k.line(format!("and.b32 {tmp}, {m}, 1;"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, 8, {rr};"));
        k.line(format!("mad.lo.u32 {base}, {tmp}, {pitch}, {vbase};"));
        k.line(format!("shr.u32 {m}, {m}, 1;"));
        // the 16-byte piece of the lane's matrix: the pair's two pieces by the matrix, the warp's pairs by the warp
        let first_piece = r(&mut k);
        if split_columns {
            k.line(format!(
                "mad.lo.u32 {first_piece}, {wid}, {}, {m};",
                2 * npw
            ));
        } else {
            k.line(format!("mov.u32 {first_piece}, {m};"));
        }
        let vcol: Vec<Reg> = (0..npw).map(|_| r(&mut k)).collect();
        for (ndp, col) in vcol.iter().enumerate() {
            k.line(format!("add.u32 {tmp}, {first_piece}, {};", 2 * ndp));
            if swizzled {
                k.line(format!("xor.b32 {tmp}, {tmp}, {rr};"));
            }
            k.line(format!("mad.lo.u32 {col}, {tmp}, 16, {base};"));
        }
        let load_values = |k: &mut KernelBuilder, kk: usize, ndp: u32| {
            let off = kk as u32 * 16 * pitch;
            k.line(format!("add.u32 {vaddr}, {}, {off};", vcol[ndp as usize]));
            k.line(format!(
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{},{},{},{}}}, [{vaddr}];",
                bfr[0], bfr[1], bfr[2], bfr[3]
            ));
        };
        // the tile's product: every row of the mma tile reads the tile's values as they are
        let plain = |k: &mut KernelBuilder| -> Result<(), EmitError> {
            for (kk, frag) in pfr.iter().enumerate() {
                for ndp in 0..npw {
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
            Ok(())
        };
        if let Some((count, low_last)) = stack_last {
            // **a stack's row never multiplies a value it leaves out** (a zero weight times a value that is not a
            // number is not a number): a tile holding a position some row of the stack leaves out (past its first
            // row's length, or below its last row's first visible position) whose values the warp reads hold one that
            // is not finite takes one product a row of the stack, each over the values that row's own block holds
            // (a position it leaves out zero, as its copy zero-fills it) and kept only in that row's accumulators; a
            // row that does not walk the tile alone keeps its accumulators. Every other tile is the one product.
            let (ragged, bad, any, inside, walks, short, sel0, sel1) = (
                p(&mut k),
                p(&mut k),
                p(&mut k),
                p(&mut k),
                p(&mut k),
                p(&mut k),
                p(&mut k),
                p(&mut k),
            );
            let (e, part, s_row, own, ln, lw, first, last, pos, mlo, mhi) = (
                r(&mut k),
                r(&mut k),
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
            let window = k.ld_param("window")?;
            k.line(format!("add.u32 {tmp}, {ts}, {key_tile};"));
            k.line(format!("setp.gt.u32 {ragged}, {tmp}, {len};"));
            k.line(format!(
                "setp.lt.or.u32 {ragged}, {ts}, {low_last}, {ragged};"
            ));
            k.line(format!("@!{ragged} bra PV_PLAIN;"));
            k.line(format!("setp.ne.u32 {bad}, 0, 0;"));
            for kk in 0..pfr.len() {
                for ndp in 0..npw {
                    load_values(&mut k, kk, ndp);
                    for b in bfr {
                        k.line(format!("and.b32 {e}, {b}, 0x7C007C00;"));
                        k.line(format!("and.b32 {part}, {e}, 0xFFFF;"));
                        k.line(format!("setp.eq.or.u32 {bad}, {part}, 0x7C00, {bad};"));
                        k.line(format!("and.b32 {part}, {e}, 0xFFFF0000;"));
                        k.line(format!("setp.eq.or.u32 {bad}, {part}, 0x7C000000, {bad};"));
                    }
                }
            }
            k.line(format!("vote.sync.any.pred {any}, {bad}, 0xffffffff;"));
            k.line(format!("@!{any} bra PV_PLAIN;"));
            k.line(format!("mov.u32 {s_row}, 0;"));
            k.label("PV_ROW")?;
            k.line(format!("add.u32 {own}, {row}, {s_row};"));
            k.line(format!("mad.wide.u32 {at}, {own}, 4, {lens};"));
            k.line(format!("ld.global.u32 {ln}, [{at}];"));
            k.line(format!("sub.u32 {lw}, {ln}, {window};"));
            k.line(format!("setp.ne.u32 {short}, {window}, 0;"));
            k.line(format!("setp.gt.and.u32 {short}, {ln}, {window}, {short};"));
            k.line(format!("selp.b32 {lw}, {lw}, 0, {short};"));
            if let Some(slice) = slice {
                super::paged_flash_split::emit_slice_positions(&mut k, ln, slice);
                super::paged_flash_split::emit_slice_positions(&mut k, lw, slice);
            }
            k.line(format!("and.b32 {first}, {lw}, {};", !(key_tile - 1)));
            k.line(format!("max.u32 {first}, {first}, {start};"));
            k.line(format!("add.u32 {last}, {start}, {split};"));
            k.line(format!("min.u32 {last}, {last}, {ln};"));
            k.line(format!("setp.ge.u32 {walks}, {ts}, {first};"));
            k.line(format!("setp.lt.and.u32 {walks}, {ts}, {last}, {walks};"));
            k.line(format!("@!{walks} bra PV_ROW_NEXT;"));
            k.line(format!("setp.eq.u32 {sel0}, {row0}, {own};"));
            k.line(format!("setp.eq.u32 {sel1}, {row1}, {own};"));
            for (kk, frag) in pfr.iter().enumerate() {
                // the lane's two pairs of positions (`2t`, `2t + 1` and eight on), each half kept where the row sees it
                for (past, mask) in [(0u32, mlo), (8, mhi)] {
                    k.line(format!("mad.lo.u32 {pos}, {t}, 2, {ts};"));
                    k.line(format!("add.u32 {pos}, {pos}, {};", kk as u32 * 16 + past));
                    k.line(format!("setp.ge.u32 {inside}, {pos}, {lw};"));
                    k.line(format!("setp.lt.and.u32 {inside}, {pos}, {ln}, {inside};"));
                    k.line(format!("selp.b32 {mask}, 0xFFFF, 0, {inside};"));
                    k.line(format!("add.u32 {pos}, {pos}, 1;"));
                    k.line(format!("setp.ge.u32 {inside}, {pos}, {lw};"));
                    k.line(format!("setp.lt.and.u32 {inside}, {pos}, {ln}, {inside};"));
                    k.line(format!("selp.b32 {part}, 0xFFFF0000, 0, {inside};"));
                    k.line(format!("or.b32 {mask}, {mask}, {part};"));
                }
                for ndp in 0..npw {
                    load_values(&mut k, kk, ndp);
                    for (b, mask) in bfr.iter().zip([mlo, mhi, mlo, mhi]) {
                        k.line(format!("and.b32 {b}, {b}, {mask};"));
                    }
                    for (f, b) in [
                        (2 * ndp as usize, [bfr[0], bfr[1]]),
                        (2 * ndp as usize + 1, [bfr[2], bfr[3]]),
                    ] {
                        k.mma_f16_m16n8k16_to(tq, *frag, b, o[f])?;
                        for (i, (dst, src)) in o[f].iter().zip(tq).enumerate() {
                            let sel = if i < 2 { sel0 } else { sel1 };
                            k.line(format!("selp.f32 {dst}, {src}, {dst}, {sel};"));
                        }
                    }
                }
            }
            k.label("PV_ROW_NEXT")?;
            k.line(format!("add.u32 {s_row}, {s_row}, 1;"));
            k.line(format!("setp.lt.u32 {walks}, {s_row}, {count};"));
            k.line(format!("@{walks} bra PV_ROW;"));
            k.line("bra PV_DONE;");
            k.label("PV_PLAIN")?;
            plain(&mut k)?;
            k.label("PV_DONE")?;
        } else {
            plain(&mut k)?;
        }
    }
    k.line("bar.sync 0;");
    if let Some(sel) = &selection {
        // the next tile the row attends a position of, whose keys are on their way
        k.line(format!("mov.u32 {ts}, {next_ts};"));
        k.line(format!("mov.b32 {}, {};", sel.cur, sel.next));
    } else {
        k.line(format!("add.u32 {ts}, {ts}, {key_tile};"));
    }
    k.line("bra TILES;");

    // ---- the sums over the quad, the output divided, stored for the rows the tile holds ----
    k.label("FINISH")?;
    if !e4m3 {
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
        super::paged_flash_split::emit_record_fold(&mut k, folded, (&o, &o16), fold.folds[1]);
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
    let column = record.bytes();
    {
        let (a0, a1, o0, o1) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
        let first_lane = p(&mut k);
        // the rows' own heads (any warp) store the columns it owns; the lead warp alone stores m and l
        let (okc0, okc1) = if split_columns {
            let (c0, c1) = (p(&mut k), p(&mut k));
            if stacked {
                k.line(format!("mov.pred {c0}, {valid0};"));
                k.line(format!("mov.pred {c1}, {valid1};"));
            } else {
                k.line(format!("setp.lt.u32 {c0}, {g}, {group};"));
                k.line(format!("add.u32 {tmp}, {g}, 8;"));
                k.line(format!("setp.lt.u32 {c1}, {tmp}, {group};"));
            }
            (c0, c1)
        } else {
            (ok0, ok1)
        };
        k.line(format!("setp.eq.u32 {first_lane}, {t}, 0;"));
        k.line(format!("mad.lo.u32 {tmp2}, {t}, {}, 16;", 2 * column));
        for (hd, a, oa, rr) in [(head0, a0, o0, row0), (head1, a1, o1, row1)] {
            k.line(format!("mad.lo.u32 {tmp}, {rr}, {q_heads}, {hd};"));
            k.line(format!("mad.lo.u32 {tmp}, {tmp}, {splits}, {z};"));
            k.line(format!(
                "mul.lo.u32 {tmp}, {tmp}, {};",
                super::paged_flash_split::record_floats(d, record)
            ));
            k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {partial};"));
            k.line(format!("mad.wide.u32 {oa}, {tmp2}, 1, {a};"));
            if split_columns {
                k.line(format!(
                    "mad.wide.u32 {oa}, {wid}, {}, {oa};",
                    npw * 16 * column
                ));
            }
        }
        let both = p(&mut k);
        for (ok, a, m, l) in [(ok0, a0, m0, l0), (ok1, a1, m1, l1)] {
            k.line(format!("and.pred {both}, {ok}, {first_lane};"));
            k.line(format!("@{both} st.global.v2.f32 [{a}], {{{m},{l}}};"));
        }
        super::paged_flash_split::emit_record_columns(
            &mut k,
            record,
            (&o, &o16),
            [(okc0, o0), (okc1, o1)],
        );
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_is_built_for_every_supported_head_width() {
        for d in [64, 128, 256] {
            let kernel = paged_flash_decode_split_f16(Target::Sm86, d, AttentionAccumulate::F32)
                .expect("a kernel");
            assert_eq!(
                kernel.descriptor.name,
                format!("paged_flash_decode_split_f16_d{d}")
            );
        }
        assert!(paged_flash_decode_split_f16(Target::Sm86, 72, AttentionAccumulate::F32).is_err());
        for d in [64, 128, 256] {
            let kernel = paged_flash_decode_split_e4m3(Target::Sm86, d, AttentionAccumulate::F32)
                .expect("a kernel");
            assert_eq!(
                kernel.descriptor.name,
                format!("paged_flash_decode_split_e4m3_d{d}")
            );
            // portable integer decode: no E4M3 conversion instruction, no copy engine
            let text = kernel.image.text();
            assert!(!text.contains("e4m3x2") && !text.contains("cp.async"));
            let gb10 = paged_flash_decode_split_e4m3(Target::Sm121a, d, AttentionAccumulate::F32)
                .expect("a kernel");
            assert!(gb10.image.text().contains("cvt.rn.f16x2.e4m3x2"));
        }
    }

    /// The host model of the rule the kernels emit: a row's split is a function of its own length and the rank's key
    /// heads, and any row up to the window fits the launch's grid.
    #[test]
    fn a_rows_split_is_a_function_of_its_length_and_fits_the_grid() {
        let effective =
            |kv_heads, len| paged_flash_decode_effective_split(Target::Sm86, kv_heads, len);
        assert_eq!(effective(1, 2048), 64);
        assert_eq!(effective(1, 4096), 64);
        assert_eq!(effective(1, 4097), 128);
        assert_eq!(effective(1, 8192), 128);
        assert_eq!(effective(1, 32_768), 512);
        // past the long-row length the cap is the grid's 128 splits
        assert_eq!(effective(1, 32_769), 512);
        assert_eq!(effective(1, 65_536), 512);
        assert_eq!(effective(1, 65_537), 1024);
        assert_eq!(effective(1, 131_072), 1024);
        assert_eq!(effective(2, 32_768), 512);
        assert_eq!(effective(2, 32_769), 1024);
        assert_eq!(effective(2, 131_072), 2048);
        // four key heads: at most 48 splits, the split doubling until the row fits
        assert_eq!(effective(4, 12_288), 256);
        assert_eq!(effective(4, 12_289), 512);
        assert_eq!(effective(4, 131_072), 4096);
        assert_eq!(effective(8, 6_144), 256);
        assert_eq!(effective(8, 6_145), 512);
        assert_eq!(effective(8, 131_072), 8192);
        for kv_heads in [1, 2, 4, 8] {
            for len in (0..300_000).step_by(97) {
                let split = effective(kv_heads, len);
                assert!(
                    len.div_ceil(split) <= paged_flash_decode_max_splits(Target::Sm86, kv_heads)
                );
                assert!(split.is_multiple_of(64));
                // up to the long-row length the cap is the earlier 64 splits (the rank's own with many key heads)
                if len <= PAGED_FLASH_DECODE_LONG_ROW {
                    let cap = if kv_heads <= 2 {
                        64
                    } else {
                        paged_flash_decode_max_splits(Target::Sm86, kv_heads)
                    };
                    let mut earlier = paged_flash_decode_split_positions(Target::Sm86, kv_heads);
                    while len.div_ceil(earlier) > cap {
                        earlier *= 2;
                    }
                    assert_eq!(split, earlier);
                }
            }
        }
    }

    /// The GB10's rule: at most 8 splits a row whatever the key heads, a function of the row's length and the key heads
    /// alone; every other target keeps its caps.
    #[test]
    fn the_gb10_cuts_a_row_into_at_most_eight_splits() {
        let gb10 =
            |kv_heads, len| paged_flash_decode_effective_split(Target::Sm121a, kv_heads, len);
        for kv_heads in [1, 2, 4, 8] {
            assert_eq!(paged_flash_decode_max_splits(Target::Sm121a, kv_heads), 8);
            for len in (1..300_000).step_by(89) {
                let split = gb10(kv_heads, len);
                assert!(len.div_ceil(split) <= 8, "kv{kv_heads} len {len}");
                assert!(split.is_multiple_of(64));
                // never finer than the earlier rule: the cap only coarsens
                assert!(split >= paged_flash_decode_effective_split(Target::Sm86, kv_heads, len));
            }
        }
        // 4 key heads: 256 positions a split up to 2,048, then 512 up to 4,096, and so on
        assert_eq!(gb10(4, 2048), 256);
        assert_eq!(gb10(4, 2049), 512);
        assert_eq!(gb10(4, 16_384), 2048);
        assert_eq!(
            paged_flash_decode_effective_split(Target::Sm86, 4, 16_384),
            512
        );
    }

    /// The table rows are the architectures' own: sm_86 caps a rank of many key heads by blocks and accumulates in half
    /// precision, the GB10 caps every rank at 8 splits and accumulates in single precision.
    #[test]
    fn every_architecture_has_its_own_row_of_the_split_table() {
        let sm86 = flash_split_rule(Target::Sm86);
        assert_eq!((sm86.base, sm86.base_few_heads), (256, 64));
        assert_eq!(sm86.max_splits, [128, 64, 512]);
        assert_eq!(sm86.split_blocks, 192);
        assert_eq!(sm86.accumulate, AttentionAccumulate::F16);
        assert_eq!(
            flash_split_rule(Target::Sm121a).accumulate,
            AttentionAccumulate::F32
        );
        assert_eq!(flash_split_rule(Target::Sm121a).split_blocks, 0);
        assert_eq!(
            (sm86.decode_blocks_per_sm, sm86.tile_blocks_per_sm),
            (0, [0, 0])
        );
        let gb10 = flash_split_rule(Target::Sm121a);
        assert_eq!(
            (gb10.base, gb10.base_few_heads, gb10.max_splits),
            (256, 256, [8, 8, 8])
        );
        // the GB10 keeps 12 MiB of records in flight; sm_86's and sm_89's launches take what the workspace holds
        assert_eq!(gb10.prompt_records_in_flight, 12 << 20);
        assert_eq!(flash_split_rule(Target::Sm89).prompt_records_in_flight, 0);
        assert_eq!(sm86.prompt_records_in_flight, 0);
        // sm_86's blocks of heads of 512 walk three splits; the GB10 and sm_89 keep one a block
        assert_eq!(sm86.wide_prompt_walk, 3);
        assert_eq!(
            (
                gb10.wide_prompt_walk,
                flash_split_rule(Target::Sm89).wide_prompt_walk
            ),
            (1, 1)
        );
    }

    #[test]
    fn the_group_of_a_key_head_is_at_most_sixteen() {
        // Qwen 3.8 27B: 24 query heads over 4 key heads; Bielik: 32 over 8
        assert!(paged_flash_decode_supports(256, 24, 4));
        assert!(paged_flash_decode_supports(128, 32, 8));
        assert!(!paged_flash_decode_supports(128, 34, 2));
        assert!(!paged_flash_decode_supports(128, 24, 5));
        assert!(!paged_flash_decode_supports(72, 24, 4));
        assert!(!paged_flash_decode_supports(128, 24, 0));
    }

    #[test]
    fn a_launch_covers_the_key_heads_the_rows_and_the_splits() {
        let launch = paged_flash_decode_launch_config(3, 4, 9).expect("a launch");
        assert_eq!((launch.grid, launch.block), ([4, 3, 9], [128, 1, 1]));
        assert!(paged_flash_decode_launch_config(0, 4, 9).is_none());
        assert!(paged_flash_decode_launch_config(1, 4, 0).is_none());
        assert_eq!(paged_flash_decode_splits(1), 1);
        assert_eq!(paged_flash_decode_splits(PAGED_FLASH_DECODE_SPLIT + 1), 2);
        assert_eq!(paged_flash_decode_split_positions(Target::Sm86, 1), 64);
        assert_eq!(paged_flash_decode_split_positions(Target::Sm86, 2), 64);
        assert_eq!(paged_flash_decode_max_splits(Target::Sm86, 1), 128);
        assert_eq!(paged_flash_decode_max_splits(Target::Sm86, 2), 64);
        assert_eq!(paged_flash_decode_max_splits(Target::Sm86, 3), 64);
        assert_eq!(paged_flash_decode_max_splits(Target::Sm86, 4), 48);
        assert_eq!(paged_flash_decode_max_splits(Target::Sm86, 8), 24);
        assert_eq!(paged_flash_decode_max_splits(Target::Sm86, 16), 12);
        assert_eq!(paged_flash_decode_max_splits(Target::Sm86, 200), 1);
        assert_eq!(
            paged_flash_decode_split_positions(Target::Sm86, 4),
            PAGED_FLASH_DECODE_SPLIT
        );
    }

    /// **sm_89 (the RTX 4090) keeps the rule and the arithmetic the Ampere profile had before the sm_86 row moved**: the
    /// earlier caps, single-precision accumulators, and kernels whose text is the sm_86 profile's `f32` text byte for byte.
    #[test]
    fn sm_89_keeps_the_earlier_rule_and_the_earlier_kernels() {
        let rule = flash_split_rule(Target::Sm89);
        assert_eq!((rule.base, rule.base_few_heads), (256, 64));
        assert_eq!(rule.max_splits, [128, 64, 512]);
        assert_eq!(rule.split_blocks, 0);
        assert_eq!(rule.accumulate, AttentionAccumulate::F32);
        for kv_heads in [3, 4, 8, 16] {
            assert_eq!(paged_flash_decode_max_splits(Target::Sm89, kv_heads), 512);
        }
        // the split of a row is the earlier doubling of 256 positions until the row fits 512 splits
        for kv_heads in [3, 4, 8] {
            for len in (1_u32..400_000).step_by(89) {
                let mut split = 256;
                while len.div_ceil(split) > 512 {
                    split *= 2;
                }
                assert_eq!(
                    paged_flash_decode_effective_split(Target::Sm89, kv_heads, len),
                    split
                );
            }
        }
        for d in [64, 128, 256] {
            assert_eq!(
                paged_flash_decode_split_f16(Target::Sm89, d, AttentionAccumulate::F32)
                    .expect("builds")
                    .image
                    .text(),
                paged_flash_decode_split_f16(Target::Sm86, d, AttentionAccumulate::F32)
                    .expect("builds")
                    .image
                    .text()
            );
        }
    }

    /// **A half accumulator that overflowed is saturated and a NaN kept, a single-precision kernel carries no such
    /// code.**
    #[test]
    fn half_precision_accumulators_are_saturated_when_converted() {
        for d in [64, 128, 256] {
            let half = paged_flash_decode_split_f16(Target::Sm86, d, AttentionAccumulate::F16)
                .expect("builds");
            let text = half.image.text();
            assert!(text.contains("0f477FE000") && text.contains("0fC77FE000"));
            for line in text
                .lines()
                .filter(|l| l.contains("0f477FE000") || l.contains("0fC77FE000"))
            {
                assert!(
                    line.contains("min.NaN.f32") || line.contains("max.NaN.f32"),
                    "{line}"
                );
            }
            let single = paged_flash_decode_split_f16(Target::Sm86, d, AttentionAccumulate::F32)
                .expect("builds");
            assert!(!single.image.text().contains("0f477FE000"));
        }
    }

    #[test]
    fn rows_a_launch_keep_the_workspace_within_the_budget() {
        // 24 heads x 8 splits x (256 + 4) floats x 4 B = 199,680 B a row
        assert_eq!(paged_flash_decode_rows_per_launch(1 << 20, 24, 256, 8), 5);
        // never fewer than one row
        assert_eq!(paged_flash_decode_rows_per_launch(1, 24, 256, 512), 1);
    }
}
