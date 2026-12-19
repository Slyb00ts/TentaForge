// =============================================================================
// File: mod.rs
// Description: VoxCPM2 on NVIDIA (ADR-0071): the shared served load (`tenta_voxcpm2::served`, one reading for every
//              backend) placed on the card, both LMs' passes over a seat's cached positions, the patch of a round of seats
//              fused on the device (mu, the condition, every guided LocDiT pass pair with CFG-Zero* and the Euler step, the
//              stop head, LocEnc, both LMs' step), and the VAE chunk.
// Example: let model = VoxModel::load(&card, target, &metadata, &arena_bytes)?;
// =============================================================================

//! **The load.** The shape, the planes, the host's folds (the weight norms, the transposed convolutions' phase
//! matrices, the rotation table, the 64-wide in-projections dequantised) and a seat's record are the shared load's
//! ([`VoxResident`]); NVIDIA places them: the Q8 step planes alone on the card, in a span of their own ([`CardSpan`]),
//! read there in place, every other plane and fold laid out again from its host copy.
//!
//! **Products.** Every 256-wide `Q8_0` plane is the arena's ADR-0016 Q8 step and runs the shared step product on the
//! matrix unit (`q8_step_gemm_f16`, its tiny, small-token and wide tiles: one order, the same bits at any row count), the
//! `F16` projections NVIDIA's half product (`f16_gemm_tiled` / `f16_matvec_tiled`, the same bits), both on half
//! operands with `f32` sums (ADR-0071 §6 as amended: VoxCPM2's GPU road). What no shared product takes (the 64-column
//! in-projections, the VAE's `f32` pointwise planes) runs this module's `f32` row product
//! ([`crate::emitter::kernels::voxcpm2::vox_rows`]). Every product answers a row's bits whatever rows share its launch,
//! so a seat's patch is its own alone and in any batch.
//!
//! **The cache.** Each stack's layer holds its keys and values in blocks of 16 positions, `f16`
//! (`[block][key head][16][128]`); a seat's positions are its block list's, the same list for both LMs (their positions
//! are equal, ADR-0071 §4).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, Function, LoadedModule, Stream};
use crate::emitter::kernels::q8_gemm_f16::{StepEpilogue, StepTile};
use crate::emitter::kernels::voxcpm2::{self as vk, Activation};
use crate::emitter::kernels::{f16_gemm, paged_flash, q8_gemm_f16};
use crate::engine::held::{self, Held, HeldKind};
use crate::engine::{EngineError, f, fail, load_kernel};
use crate::kernel::{LaunchConfig, Target};
use tenta_execution_artifact::{INTERLEAVE_ROWS, ResidentMetadata, VoxPlaneForm};
use tenta_tts::TtsRefusal;
use tenta_tts::voxcpm2::layout::Position;
use tenta_tts::voxcpm2::stream_state::{DILATIONS, KERNEL, VaeShape, decoder_contexts};
use tenta_voxcpm2::served::{
    Conv, Floats, FloatsIn, Linear, PlaneAt, ReferencePlanes, SmallLinear, StackPlanes, UnitPlanes,
    VOX_HEAD_WIDTH, VaePlanes, VoxProduct, VoxResident, WeightBytes, planes_by_name,
};
use tenta_voxcpm2::shape::{StackShape, VoxShape};

mod engine;
mod price;
mod step;
#[cfg(test)]
use engine::VoxPatch;
pub(crate) use engine::{VoxEngine, VoxPrompt, VoxRow};
pub(crate) use price::{GRAPHS, GraphBudget, PROMPT_CHUNK, VoxPrice, graph_budget};
pub(crate) use tenta_voxcpm2::served::REFERENCE_WINDOW_PATCHES;

#[cfg(test)]
mod tests;

type R<T> = Result<T, EngineError>;

fn invalid(reason: impl Into<String>) -> EngineError {
    EngineError(format!("voxcpm2: {}", reason.into()))
}

/// **Where a target runs the tiny step tile** ([`tiny_step`]): on a plane of at most `most_rows` rows, from `from` tokens to
/// `to`, to `large_to` on a plane of at least [`TINY_PAST_16_VALUES`] weights and to `narrow_to` on a plane of at most
/// 1,024 rows. All four tiles answer the same bits
/// (`the_step_tiles_answer_the_same_bits`), so a row is speed alone; the bounds are a function of a product's own token
/// count, never of who asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TinyRows {
    from: u32,
    to: u32,
    large_to: u32,
    most_rows: u32,
    narrow_to: u32,
}

/// **The tiny tile's rows by target** (`the_step_tiles_timed_on_the_release`, the release's layers, L2 cold).
///
/// The GB10 (sm_121a): to 16 tokens always, and to [`q8_gemm_f16::F16_TINY_LIMIT`] on a large plane. At 22 tokens (the
/// DiT's rows of one seat) the DiT's gate|up 53.3 against 57.6 us and its down 27.1 against 28.9, an LM's gate|up 151.2
/// against 198.2 and its down 77.7 against 93.9; the DiT's qkv (2.6M weights) 29.4 against 20.9 and its o (2.1M) 16.5
/// against 12.8. sm_89 is not measured and keeps the GB10's row.
///
/// The 3090 (sm_86, 2026-12-18): 1 to 8 tokens on every plane. With a block's tokens past `m` zero-filled rather than
/// re-read (`q8_gemm_f16`), its one-warp blocks win to 8 tokens (an LM's qkv, o, gate|up and down at one token 9.9, 11.0,
/// 39.5 and 27.6 us against the small tile's 14.2, 18.6, 46.4 and 56.0; at 8 12.7, 9.7, 46.1 and 26.3 against 14.3, 12.3,
/// 44.4 and 32.9); the small tile wins at 12 to 32 on an LM's planes (at 16 13.0, 12.4, 47.3 and 33.3 against 16.5, 14.7,
/// 75.6 and 39.8).
const fn tiny_rows(target: Target) -> TinyRows {
    match target {
        Target::Sm86 => TinyRows {
            from: 1,
            to: 8,
            large_to: 8,
            most_rows: u32::MAX,
            narrow_to: 0,
        },
        Target::Sm89 | Target::Sm121a => TinyRows {
            from: 1,
            to: 16,
            large_to: q8_gemm_f16::F16_TINY_LIMIT,
            most_rows: u32::MAX,
            narrow_to: 0,
        },
    }
}

/// **Whether a step product of `n` rows of `k` over `m` tokens runs the tiny tile** on a target whose row is `rows`
/// ([`tiny_rows`]): its many one-warp blocks read a few tokens' plane faster than the small tile where the row says so.
const fn tiny_step(rows: TinyRows, n: u32, k: u32, m: u32) -> bool {
    m >= rows.from
        && m <= q8_gemm_f16::F16_TINY_LIMIT
        && n <= rows.most_rows
        && (m <= rows.to
            || (m <= rows.large_to && n as u64 * k as u64 >= TINY_PAST_16_VALUES)
            || (n <= 1024 && m <= rows.narrow_to))
}

/// The weights from which a plane runs the tiny tile past 16 tokens ([`tiny_step`]): 1,024 x 4,096.
const TINY_PAST_16_VALUES: u64 = 4 << 20;

/// **Whether a step product of `n` rows over `m` tokens runs the small-token tile** (past [`tiny_step`]) on a target whose
/// row is `rows` ([`pairs_rows`]): to `small_to` tokens, and to `small_narrow_to` on a plane of at most 1,024 rows, whose
/// pairs blocks are too few to fill the card. Every row but sm_86's `Q4_K` row runs it to 64 and to 96, measured on the
/// GB10 over the release's layers, L2 cold: at 44 tokens the small tile is the fastest on every plane, at 88 on the DiT's
/// o (24.6 against the half pairs tile's 27.9 us) and down (47.4 against 52.0) alone.
const fn small_step(rows: PairsRows, n: u32, m: u32) -> bool {
    q8_gemm_f16::f16_small(m) && (m <= rows.small_to || (m <= rows.small_narrow_to && n <= 1024))
}

/// **Where a target runs the pairs step tiles** ([`pairs_step`]): to `to` tokens on a plane of at most `most_rows` rows,
/// and on a plane of at least 2,048 rows over at least 2,048 columns (the LMs' qkv, o and down) to `large_to` only, but
/// for a plane of at most 2,048 rows over at least 2,048 columns (the LMs' o and down) to `square_to` whatever `to`; the
/// half tile where a plane has at most 2,560 rows (twice its blocks) to `half_to` tokens, and at most 1,024 rows to
/// `half_narrow_to`. Every tile answers the same bits (`the_step_tiles_answer_the_same_bits`), so a row is speed alone;
/// the bounds are a function of a product's own shape and token count, never of who asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PairsRows {
    /// The most rows and columns of a plane the long pairs tile runs where it saves a wave ([`pairs_long`]), zero none.
    long_rows: u32,
    long_k: u32,
    /// The most tokens the small-token tile runs, on every plane and on a plane of at most 1,024 rows ([`small_step`]).
    small_to: u32,
    small_narrow_to: u32,
    short_to: u32,
    short_narrow_to: u32,
    large_to: u32,
    square_to: u32,
    to: u32,
    most_rows: u32,
    half_to: u32,
    half_narrow_to: u32,
}

/// **The pairs tiles' rows by target** (`the_step_tiles_timed_on_the_release`, the release's layers, L2 cold).
///
/// The GB10 (sm_121a, re-timed on 2026-12-18 once a step tile read no token past `m`): the pairs tiles to 128 tokens on
/// planes of at most 8,192 rows, the half tile on planes of at most 1,024 rows (the DiT's o and down) alone, to 384.
/// - Past 128 the wide tile wins every plane of more than 1,024 rows: at 176 tokens (eight seats' DiT) its qkv 31.1 us
///   against the half tile's 38.5 and its gate|up 86.2 against the pairs tile's 94.3; at 256 the LMs' qkv, o and down
///   61.8, 58.0 and 170.7 against 81.5, 84.6 and 231.5.
/// - On 2,048 to 2,560 rows the pairs tile wins the half at 88 and 128 (the LMs' qkv 48.6 and 49.1 against 54.5 and
///   54.0, their down 122.6 and 131.0 against 129.1 and 154.2, the DiT's qkv 23.8 and 24.6 against 24.2 and 26.1).
/// - On 1,024 rows the half tile wins to 256 (the DiT's o and down at 176 29.2 and 56.7 against the pairs tile's 34.4
///   and 64.7) and is level at 352, 16 seats (49.0 and 96.3 against the pairs tile's 48.6 and 94.5 and the narrow's 49.6
///   and 95.8); at 512 the wide tile wins (56.6 and 106.4 against 94.3 and 150.5).
/// - The LMs' o and down keep the pairs tile to 176 tokens (`square_to`; at 129, 47.7 and 124.0 us against the wide
///   tile's 59.7 and 163.0, at 176 47.3 and 141.1 against 55.3 and 156.7; at 256 the wide tile wins, 58.0 and 170.7
///   against 84.6 and 231.5): one seat's prompt of 129 positions 21.02-21.37 -> 19.28-19.49 ms, of 161 20.72-21.68 ->
///   20.15-20.20, 177 and past level, a round level (no round's LM passes 32 rows).
///
/// With [`wide_before_a_tail`]'s one-wave rule, against the rows before (`a_round_timed`, `a_prompt_timed`, diagnostic):
/// eight seats' round 47.62 -> 46.44 ms (a repeat 46.36), sixteen 71.47 -> 71.46 (70.93); one seat's prompt of 129
/// positions 26.60-28.02 -> 21.13-21.97 ms, 257 31.07-33.32 -> 26.15-28.29, 385 41.35-43.65 -> 37.56-37.95, 641
/// 64.86-65.77 -> 60.17-62.65. sm_89 is not measured and keeps the GB10's row.
///
/// The 3090 (sm_86, 2026-12-18, 82 SMs): the pairs tiles to 704 tokens (a prompt pass's and a round's most rows) on every
/// plane of the DiT, and to 512 on the LMs' planes, their gate|up of 12,288 rows included. Below 512 its wide tile and
/// the narrow tile it falls back to (where the wide's blocks would not fill the card) lose:
/// - an LM layer's qkv, o, gate|up and down at 257 tokens, the pairs tiles 72.0, 50.1, 243.8 and 134.6 us against the
///   tiles chosen before (wide, narrow, wide behind its tail, narrow) 176.0, 91.7, about 400 and 236.7;
/// - at 385, 79.6, 74.9, 398.8 and 208.0 against 181.8, 143.8, about 480 and 335.4;
/// - one seat's prompt and first patch (`a_prompt_timed`): 129 positions 38.6 to 29.8 ms, 257 48.2 to 39.4, 385 59.5 to
///   50.1;
/// - the DiT's qkv and gate|up at 352 (16 seats) 43.4 and 117.1 against 49.3 and 142.0, at 704 (32 seats) 81.5 and
///   217.2 against 98.5 and 284.0.
///
/// Past 512 the LMs' planes keep the wide tile: at 641 tokens it runs the o and down behind its one-token tail (about 115
/// and 300 us against the pairs tiles' 139.2 and 408.3), and with the pairs tiles to 704 a prompt of 641 positions took
/// 73.9 against 71.8 ms (one of 513 60.3 against 65.1: the crossover between is not measured, and 512 is the bound that
/// loses nowhere measured).
///
/// The short half tile ([`q8_gemm_f16::q8_step_gemm_f16_pairs_half_short`], 32 tokens a block) runs a plane of at most
/// 2,560 rows to 128 tokens and one of at most 1,024 rows to 256, twice the half tile's blocks (L2 cold, 2026-12-18): the
/// DiT's o and down at 176 tokens (eight seats) 25.0 and 52.2 us against the half tile's 34.5 and 69.0, at 256 32.3 and
/// 61.8 against 36.6 and 70.0; at 88 the DiT's qkv 16.3 against 19.1; the LMs' qkv, o and down at 88 (a short prompt)
/// 30.1, 25.0 and 82.9. At 352 the half tile wins the DiT's o and down again (37.4 and 75.9). The GB10's row keeps it off,
/// unmeasured there.
///
/// The half tile keeps to 256 tokens on 2,560 rows (the LMs' qkv at 385 92.6 against the pairs tile's 79.6, their down at
/// 385 256.7 against 208.0) and runs to 512 on 1,024 rows (the DiT's o and down at 512 43.7 and 87.2 against 47.3 and
/// 93.8; at 640 the pairs tile wins, 49.6 and 97.2 against 54.3 and 114.3).
const fn pairs_rows(target: Target) -> PairsRows {
    match target {
        Target::Sm86 => PairsRows {
            long_rows: 8192,
            long_k: 2048,
            small_to: 64,
            small_narrow_to: 96,
            short_to: 128,
            short_narrow_to: 256,
            large_to: 512,
            square_to: 0,
            to: 704,
            most_rows: u32::MAX,
            half_to: 256,
            half_narrow_to: 512,
        },
        Target::Sm89 | Target::Sm121a => PairsRows {
            long_rows: 0,
            long_k: 0,
            small_to: 64,
            small_narrow_to: 96,
            short_to: 0,
            short_narrow_to: 0,
            large_to: 128,
            square_to: 176,
            to: 128,
            most_rows: 8192,
            half_to: 0,
            half_narrow_to: 384,
        },
    }
}

/// **The `Q4_K` step tiles' tiny rows by target** (the `Q4_K` form of [`tiny_rows`];
/// `the_q4k_step_tiles_timed_on_the_release`, the release's layers, L2 cold).
///
/// The GB10 (sm_121a, 2026-12-18): one token on every plane and to 16 on a large plane. A `Q4_K` step is half a Q8 step's
/// bytes, so the small tile's fewer blocks read the narrow planes as fast: the LMs' qkv at 8 tokens 23.7 us on the tiny
/// tile against 21.4 on the small, their down 55.5 against 48.6, while the gate|ups keep the tiny tile (the LMs' at 16
/// 85.3 against 105.9, the DiT's 32.8 against 36.3) and at one token every large plane does (the LMs' down 50.4 against
/// 56.6). sm_89 keeps the GB10's row.
///
/// The 3090 (sm_86, 2026-12-18, two runs): to 8 tokens on a plane of at most 2,560 rows and to 22 on one of at most 1,024,
/// never on a gate|up. Its `Q4_K` one-warp blocks pay the dequantisation's arithmetic for fewer tokens than the small
/// tile's, so the gate|ups read faster on the small tile from one token (the LMs' at 1 and 8 31.5 and 32.4 us against
/// 36.5 and 42.6, the DiT's 12.6 and 14.0 against 15.6 and 26.1), while the narrow planes keep the tiny tile (the LMs'
/// qkv, o and down at 8 11.3, 10.1 and 25.2 against 12.1, 12.1 and 32.3; the DiT's o and down at 22, one seat's DiT,
/// 11.1 and 18.6 against 12.5 and 22.7).
const fn q4k_tiny_rows(target: Target) -> TinyRows {
    match target {
        Target::Sm86 => TinyRows {
            from: 1,
            to: 8,
            large_to: 8,
            most_rows: 2560,
            narrow_to: 22,
        },
        Target::Sm89 | Target::Sm121a => TinyRows {
            from: 1,
            to: 1,
            large_to: 16,
            most_rows: u32::MAX,
            narrow_to: 0,
        },
    }
}

/// **The `Q4_K` step tiles' pairs rows by target** (the `Q4_K` form of [`pairs_rows`];
/// `the_q4k_step_tiles_timed_on_the_release`, the release's layers, L2 cold).
///
/// The GB10 (sm_121a, 2026-12-18): the pairs tiles to 704 tokens on every plane, the short half tile on a plane of at most
/// 2,560 rows to 128 tokens and of at most 1,024 to 256, never the half tile. A `Q4_K` step's dequantisation costs more
/// arithmetic a byte than a Q8 step's, so the wide tile's 128 tokens a block no longer pay: at 176 tokens (eight seats'
/// DiT) the DiT's gate|up 80.8 us on the pairs tile against the wide's 116.1, its o and down 31.2 and 54.3 on the short
/// half tile against the half tile's 47.4 and 121.8; at 385 (a prompt) the LMs' qkv, o, gate|up and down 115.8, 116.6,
/// 538.6 and 318.7 on the pairs tile against the wide's 150.5, 147.2, 607.2 and 440.5. Summed over every timed shape and
/// token count the row costs 20.05 ms against 19.83 for the fastest tile of each cell, where the Q8 rows cost 22.52.
/// sm_89 keeps the GB10's row.
///
/// The 3090 (sm_86, 2026-12-18, 82 SMs, two runs): the small tile to 176 tokens on a plane of at most 1,024 rows, the
/// short half tile to 256 on 2,560 rows and to 704 on 1,024, the pairs tile on every other plane to 704, never the half
/// tile, the long pairs tile or the wide tile. Summed over every timed shape and token count the row costs 14.99 ms
/// against 14.83 for the fastest tile of each cell, where the Q8 rows cost 16.66 on the `Q4_K` planes:
/// - the half tile (two warps by 64 tokens) loses everywhere: the DiT's o and down at 352 (16 seats) 61.9 and 123.2 us
///   against the short half tile's 46.6 and 89.1, the LMs' down at 129 185.2 against 89.3;
/// - the small tile runs the DiT's o and down to 176 (eight seats) 27.2 and 51.4 against the short half tile's 29.9 and
///   57.0, at 129 19.5 and 35.6 against 28.3 and 54.7;
/// - the DiT's qkv at 176 runs the short half tile level with the pairs tile (27.2) where the Q8 rows' half tile took
///   35.0;
/// - the LMs' planes keep the pairs tile past 512, where the Q8 rows run the wide tile: their qkv, o, gate|up and down
///   at 704 139.1, 131.3, 623.6 and 389.6 against 195.7, 181.5, 768.0 and 516.9;
/// - the long pairs tile's `Q4_K` form holds 58,368 B of dynamic shared memory, one block an SM: the DiT's gate|up at 385
///   203.6 against the pairs tile's 153.1; it is the fastest tile of one cell alone, the DiT's o at 704 by 0.6 %.
const fn q4k_pairs_rows(target: Target) -> PairsRows {
    match target {
        Target::Sm86 => PairsRows {
            long_rows: 0,
            long_k: 0,
            small_to: 64,
            small_narrow_to: 176,
            short_to: 256,
            short_narrow_to: 704,
            large_to: 704,
            square_to: 0,
            to: 704,
            most_rows: u32::MAX,
            half_to: 0,
            half_narrow_to: 0,
        },
        Target::Sm89 | Target::Sm121a => PairsRows {
            long_rows: 0,
            long_k: 0,
            small_to: 64,
            small_narrow_to: 96,
            short_to: 128,
            short_narrow_to: 256,
            large_to: 704,
            square_to: 0,
            to: 704,
            most_rows: u32::MAX,
            half_to: 0,
            half_narrow_to: 0,
        },
    }
}

/// **The pairs tile a step product runs** ([`pairs_step`]): two warps of two fragments by 64 tokens (the half tile),
/// by 32 (the short half tile), or four warps by 64 (the pairs tile). All answer the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PairsTile {
    Pairs,
    Half,
    HalfShort,
}

/// **The pairs tile a step product of `n` rows of `k` over `m` tokens runs** on a target whose row is `rows`
/// ([`pairs_rows`]), past [`small_step`]; `None` past the row's bounds, where the wide tile's 128 tokens a block run (or
/// the narrow tile, where the wide's blocks do not fill the card).
const fn pairs_step(rows: PairsRows, n: u32, k: u32, m: u32) -> Option<PairsTile> {
    let half = (n <= 2560 && m <= rows.half_to) || (n <= 1024 && m <= rows.half_narrow_to);
    let short = (n <= 2560 && m <= rows.short_to) || (n <= 1024 && m <= rows.short_narrow_to);
    let tile = if short {
        PairsTile::HalfShort
    } else if half {
        PairsTile::Half
    } else {
        PairsTile::Pairs
    };
    let square = n <= 2048 && k >= 2048 && m <= rows.square_to;
    if m > rows.large_to && n >= 2048 && k >= 2048 && !square {
        None
    } else if (m <= rows.to && n <= rows.most_rows) || short || half || square {
        Some(tile)
    } else {
        None
    }
}

/// **Whether a product the pairs tile would run takes the long pairs tile** ([`StepTile::PairsLong`], 88 tokens a block
/// where the pairs tile takes 64) on a card of `multiprocessors`: on a plane of at most the target's `long_rows` rows of
/// at most `long_k` columns, where the pairs tile's blocks take more than 4/3 of the long tile's waves of the card. A
/// block's time is its plane rows' copy and dequantisation more than its tokens' `mma`, so a product's time follows its
/// busiest multiprocessor's blocks, and a long block costs 1.2 to 1.4 pairs blocks on such a plane (the 3090,
/// `the_step_tiles_timed_on_the_release`, L2 cold, 82 SMs, two runs):
/// - the DiT's gate|up of 8,192 rows at 88, 129, 176, 385 and 512 tokens 38.4-38.5, 63.4-63.8, 64.5-65.5, 131.4-138.1
///   and 162.4-166.8 us against 45.2-45.4, 69.7-70.1, 73.2-73.3, 153.9-163.7 and 170.4-180.5; at 257, 352 and 704, where
///   the waves are 4/3 or level, the pairs tile keeps it (92.6-93.3, 121.1-122.9 and 211.1-212.5 against 96.3-96.7,
///   133.0-143.1 and 237.4-243.1);
/// - the qkv of 2,560 rows at 257 and 352 (the LMs' 68.8-69.0 and 73.9-75.5 against the pairs tile's 77.7-79.6 and
///   79.0-79.8, the DiT's 34.7-37.3 and 37.4-37.6 against 40.9-41.6 and 44.7-45.5) and the DiT's at 704 (64.7-65.8
///   against 81.1-81.7); the LMs' o of 2,048 rows at 352 and 385 (71.5 and 72.5 against 75.8 and 82.7); the DiT's o and
///   down of 1,024 rows at 704 (69.3 and 127.4-129.8 against 77.7 and 146.7-148.4).
///
/// Past those bounds a long block costs more than the wave it saves: the LMs' gate|up of 12,288 rows at 88 and 257
/// 141.7-167.1 and 278.0-281.8 against 128.9-131.1 and 252.6-260.0, their down of 6,144 columns at 352 and 385
/// 208.6-208.7 and 223.7-230.3 against 204.9-205.1 and 216.3-216.4 (the DiT's down of 4,096 columns at 704, 127.4-129.8
/// against 146.7-148.4, is left out with them: 32 seats' rounds alone reach it). Every tile answers the same bits
/// (`the_step_tiles_answer_the_same_bits`), so the choice is speed alone, a function of the product's own shape and
/// token count.
const fn pairs_long(rows: PairsRows, n: u32, k: u32, m: u32, multiprocessors: u32) -> bool {
    if n > rows.long_rows || k > rows.long_k || multiprocessors == 0 {
        return false;
    }
    let row = n.div_ceil(q8_gemm_f16::F16_TILE_ROWS);
    let pairs = (row * m.div_ceil(q8_gemm_f16::STEP_PAIRS_TOKENS)).div_ceil(multiprocessors);
    let long = (row * m.div_ceil(q8_gemm_f16::STEP_PAIRS_LONG_TOKENS)).div_ceil(multiprocessors);
    3 * pairs > 4 * long
}

/// **The tokens a step product runs wide before a short tail** ([`q8_gemm_f16::q8_step_gemm_f16_wide`], one block an
/// SM): where `m` passes a multiple of 128 by at most 64 tokens, the whole 128s fit one wave of wide blocks on a card of
/// `multiprocessors` and that tail's block row would make it two, the whole 128s run wide and the tail its own tile (at
/// most 64 tokens: the small or tiny tile), so a prompt pass of 385 rows pays no second wave on the LMs' o and down (16
/// blocks a row of 128 tokens, 48 SMs on the GB10). `None` where the product runs another tile, the tail adds no wave or
/// the 128s already take more than one: there the tail's own read of the plane costs more than the wave it saves (the
/// GB10, L2 cold: the LMs' gate|up of 12,288 rows at 129 tokens 246.4 and 158.9 us split against 239.2 whole, at 385
/// 369.5 and 158.9 against 460.6; one seat's prompt of 129 positions 26.60-28.02 -> 21.13-21.97 ms with that split
/// gone). Every tile answers a row's bits whatever its launch holds.
fn wide_before_a_tail(
    pairs: PairsRows,
    n: u32,
    k: u32,
    m: u32,
    multiprocessors: u32,
) -> Option<u32> {
    let tail = m % q8_gemm_f16::STEP_WIDE_TOKENS;
    let main = m - tail;
    if tail == 0
        || tail > 64
        || main == 0
        || multiprocessors == 0
        || small_step(pairs, n, m)
        || pairs_step(pairs, n, k, m).is_some()
        || !q8_gemm_f16::step_wide(n, m, multiprocessors)
    {
        return None;
    }
    let row = n.div_ceil(q8_gemm_f16::F16_TILE_ROWS);
    let waves = |tokens: u32| {
        (row * tokens.div_ceil(q8_gemm_f16::STEP_WIDE_TOKENS)).div_ceil(multiprocessors)
    };
    if waves(main) == 1 && waves(m) > 1 {
        Some(main)
    } else {
        None
    }
}

/// The boundary a plane starts on, in the image's span and the card's.
const PLANE_BOUNDARY: usize = tenta_execution_artifact::VOX_PLANE_ALIGNMENT as usize;

// the shared load refuses heads of another width than every engine's attention is written for: this engine's too
const _: () = assert!(vk::HEAD_WIDTH as usize == VOX_HEAD_WIDTH);

/// **The card's span of a load's planes**: its Q8 step planes alone, the only ones the products read where a span lays
/// them, in the weights span's order and each on a plane boundary. Two that lay side by side in the weights span (a plane
/// ends on a boundary there) lie side by side here, so a product over both still reads one run. The weights span also
/// holds the planes laid out again (half, `Q8_0` and `f32` planes, 414 MB of the release), which the card would hold
/// unread beside their own layouts.
#[derive(Clone, Debug)]
pub(crate) struct CardSpan {
    /// Each step plane's offset in the weights span, its offset in the card's span and its bytes, in the span's order.
    planes: Vec<(usize, usize, usize)>,
}

impl CardSpan {
    /// **The card's span of `planes`** (the shared load's planes by name, ADR-0016 amendment of 2026-12-18's places).
    pub(crate) fn of(planes: &BTreeMap<String, PlaneAt>) -> Self {
        let mut steps: Vec<(usize, usize)> = planes
            .values()
            .filter(|plane| is_step(plane.form))
            .map(|plane| (plane.offset, plane.bytes))
            .collect();
        steps.sort_unstable();
        let mut end = 0_usize;
        let planes = steps
            .into_iter()
            .map(|(offset, bytes)| {
                let start = end.next_multiple_of(PLANE_BOUNDARY);
                end = start + bytes;
                (offset, start, bytes)
            })
            .collect();
        Self { planes }
    }

    /// **The bytes the card holds**: whole boundaries, at least one.
    pub(crate) fn bytes(&self) -> usize {
        self.planes
            .iter()
            .map(|&(_, at, bytes)| at + bytes)
            .max()
            .unwrap_or(0)
            .next_multiple_of(PLANE_BOUNDARY)
            .max(PLANE_BOUNDARY)
    }

    /// **Where the run of `bytes` at `offset` of the weights span lies in the card's**: `None` unless the run is whole
    /// step planes that lie together in both spans.
    pub(crate) fn at(&self, offset: usize, bytes: usize) -> Option<usize> {
        let first = self
            .planes
            .binary_search_by_key(&offset, |&(from, _, _)| from)
            .ok()?;
        let end = offset.checked_add(bytes)?;
        let card = self.planes.get(first)?.1;
        let (mut span_at, mut card_at) = (offset, card);
        for &(from, at, own) in self.planes.get(first..)? {
            if span_at >= end {
                break;
            }
            if from != span_at || at != card_at {
                return None;
            }
            span_at += own;
            card_at += own;
        }
        (span_at == end).then_some(card)
    }
}

/// Whether a plane of `form` is a step plane the card's span holds and a step product reads in place: the Q8 step or the
/// `Q4_K` step.
const fn is_step(form: VoxPlaneForm) -> bool {
    matches!(form, VoxPlaneForm::Q8Step | VoxPlaneForm::Q4kStep)
}

/// **The product forms this engine computes**: the Q8 and `Q4_K` steps and the half planes. The shared load refuses any
/// other product plane by its name and type ([`VoxResident::of_planes`]).
pub(crate) const PRODUCTS: &[VoxPlaneForm] = &[
    VoxPlaneForm::Q8Step,
    VoxPlaneForm::Q4kStep,
    VoxPlaneForm::F16,
];

/// **What the engine runs, read off the shared load's metadata** before anything is allocated: the shape its VoxCPM2
/// block states, every plane by name and the card's span of them.
///
/// # Errors
/// Metadata without the block or of a shape this engine does not run ([`admit`]), or a plane past this host.
fn admitted(metadata: &ResidentMetadata) -> R<(VoxShape, BTreeMap<String, PlaneAt>, CardSpan)> {
    let vox = metadata
        .vox
        .as_ref()
        .ok_or_else(|| invalid("metadata without the VoxCPM2 block"))?;
    let shape = VoxShape::of_metadata(vox).map_err(refused)?;
    admit(&shape)?;
    let planes = planes_by_name(metadata).map_err(refused)?;
    let span = CardSpan::of(&planes);
    Ok((shape, planes, span))
}

/// **Whether this engine runs `shape`**: heads of [`VOX_HEAD_WIDTH`], a decoder whose convolutions are per-channel, a
/// patch whose DiT segment the segment attention takes ([`vk::SEGMENT_MAX`]) and whose values are one guided step's block
/// ([`vk::PATCH_ELEMENTS`]).
///
/// # Errors
/// The first of them `shape` breaks, by name.
fn admit(shape: &VoxShape) -> R<()> {
    for stack in [
        &shape.base_lm,
        &shape.residual_lm,
        &shape.encoder,
        &shape.dit,
    ] {
        if stack.head_dim != VOX_HEAD_WIDTH {
            return Err(invalid(format!(
                "`{}` has heads of {}, not {VOX_HEAD_WIDTH}",
                stack.stem, stack.head_dim
            )));
        }
    }
    if !shape.vae.depthwise {
        return Err(invalid("a VAE whose convolutions are not per-channel"));
    }
    // the DiT's segment (the time and dt rows, the conditioning patch and the patch's frames) is one block's rows of the
    // segment attention
    let segment = shape.dit_segment();
    if segment > vk::SEGMENT_MAX as usize {
        return Err(invalid(format!(
            "a patch of {} frames makes a DiT segment of {segment} rows, past the {} the segment attention takes",
            shape.patch_frames,
            vk::SEGMENT_MAX
        )));
    }
    // the guided Euler step takes one seat's patch a block of PATCH_ELEMENTS threads
    let patch = shape.patch_values();
    if patch != vk::PATCH_ELEMENTS as usize {
        return Err(invalid(format!(
            "a patch of {} frames of {} latents ({patch} values): the guided step takes {} a seat",
            shape.patch_frames,
            shape.latent_width,
            vk::PATCH_ELEMENTS
        )));
    }
    Ok(())
}

/// A refusal of the shared load as this engine's.
fn refused(refusal: TtsRefusal) -> EngineError {
    invalid(refusal.0)
}

/// **The sizes NVIDIA's buffers are cut by**, read off the shared shape.
pub(crate) trait VoxSizes {
    /// A DiT segment's rows: `mu` (2), the time, the condition's frames and the flow's.
    fn dit_segment(&self) -> usize;
    /// A LocEnc segment's rows: `cls` and the patch's frames.
    fn encoder_segment(&self) -> usize;
    /// The bytes of a schedule slot's time rows: the most steps' rows and the delta's, of the DiT's width.
    fn time_slot_bytes(&self) -> usize;
    /// The bytes of every schedule slot's time rows.
    fn time_rows_bytes(&self) -> usize;
    /// **The reference encoder's one window** ([`REFERENCE_WINDOW_PATCHES`] patches): the buffers a window runs in and
    /// where each convolution's left context lies in the contexts buffer, the one layout the load allocates, the encoder
    /// walks and the price counts.
    fn reference_layout(&self) -> ReferenceLayout;
}

impl VoxSizes for VoxShape {
    fn dit_segment(&self) -> usize {
        3 + 2 * self.patch_frames
    }

    fn encoder_segment(&self) -> usize {
        1 + self.patch_frames
    }

    fn time_slot_bytes(&self) -> usize {
        (tenta_tts::voxcpm2::flow::MAX_STEPS as usize + 1) * self.dit.width * 4
    }

    fn time_rows_bytes(&self) -> usize {
        SCHEDULE_SLOTS * self.time_slot_bytes()
    }

    fn reference_layout(&self) -> ReferenceLayout {
        let samples = REFERENCE_WINDOW_PATCHES * self.reference_patch_samples();
        let padded = |k: usize| k.next_multiple_of(32);
        let mut contexts = 0;
        let mut take = |floats: usize| {
            let at = contexts;
            contexts += floats;
            at
        };
        let first = take(KERNEL - 1);
        let (mut channels, mut frames) = (self.vae_encoder_dim, samples);
        let (mut most, mut rows) = (frames * channels, frames * padded(KERNEL));
        let (mut margin, mut widest) = (KERNEL - 1, KERNEL - 1);
        let mut blocks = Vec::new();
        for &stride in &self.vae_encoder_rates {
            most = most.max(frames * channels);
            let units = DILATIONS
                .iter()
                .map(|&dilation| {
                    widest = widest.max((KERNEL - 1) * dilation * channels);
                    take((KERNEL - 1) * dilation * channels)
                })
                .collect();
            let down = take(stride * channels);
            margin = margin.max(stride * channels);
            widest = widest.max(stride * channels);
            frames /= stride;
            rows = rows.max(frames * padded(channels * 2 * stride));
            channels *= 2;
            blocks.push((units, down));
        }
        let mu = take(2 * channels);
        margin = margin.max(2 * channels);
        widest = widest.max(2 * channels);
        rows = rows.max(frames * padded(channels * 3));
        most = most.max(frames * channels).max(frames * self.latent_width);
        ReferenceLayout {
            samples,
            most,
            rows,
            margin,
            contexts,
            widest,
            first,
            blocks,
            mu,
        }
    }
}

/// **Where a reference window runs** ([`VoxSizes::reference_layout`]), in floats.
pub(crate) struct ReferenceLayout {
    /// A window's samples.
    pub(crate) samples: usize,
    /// The widest stage's activations, and a convolution's widest input rows.
    pub(crate) most: usize,
    pub(crate) rows: usize,
    /// The context a convolution reads in front of its input.
    pub(crate) margin: usize,
    /// The contexts buffer, and its widest context.
    pub(crate) contexts: usize,
    pub(crate) widest: usize,
    /// The contexts' offsets: the first convolution's, each block's units' and strided convolution's, `fc_mu`'s.
    first: usize,
    blocks: Vec<(Vec<usize>, usize)>,
    mu: usize,
}

impl ReferenceLayout {
    /// Every buffer's floats: the samples and the activations each behind a margin, two more activations, the rows, the
    /// contexts and the scratch a context is moved through.
    pub(crate) fn floats(&self) -> [usize; 7] {
        [
            self.margin + self.samples,
            self.most,
            self.most,
            self.margin + self.most,
            self.rows,
            self.contexts,
            self.widest,
        ]
    }
}

/// **The reference encoder's buffers**, allocated at the load ([`VoxSizes::reference_layout`]); one call at a time.
struct ReferenceScratch {
    layout: ReferenceLayout,
    input: DeviceBuffer,
    out: DeviceBuffer,
    b: DeviceBuffer,
    x: DeviceBuffer,
    cols: DeviceBuffer,
    contexts: DeviceBuffer,
    tmp: DeviceBuffer,
    busy: std::sync::Mutex<()>,
}

impl ReferenceScratch {
    fn new(card: &Arc<Card>, shape: &VoxShape) -> R<Self> {
        let layout = shape.reference_layout();
        let [input, out, b, x, cols, contexts, tmp] = layout.floats();
        let alloc = |floats: usize| held::step_zeros(card, floats.max(1) * 4);
        Ok(Self {
            input: alloc(input)?,
            out: alloc(out)?,
            b: alloc(b)?,
            x: alloc(x)?,
            cols: alloc(cols)?,
            contexts: alloc(contexts)?,
            tmp: alloc(tmp)?,
            layout,
            busy: std::sync::Mutex::new(()),
        })
    }
}

/// The kernels the model launches.
struct Kernels {
    rows: Function,
    /// The row product of a depth from [`vk::TILED_FROM_K`] ([`vk::vox_rows_tiled`], the same bits).
    rows_tiled: Function,
    step: Function,
    step_tiny: Function,
    step_small: Function,
    step_wide: Function,
    step_pairs: Function,
    step_pairs_half: Function,
    step_pairs_half_short: Function,
    step_pairs_long: Function,
    /// The step tiles with the fused gate's activation and with the fused rotation and cache stores
    /// ([`q8_gemm_f16::StepEpilogue`]), in [`q8_gemm_f16::StepTile::ALL`]'s order.
    step_silu_gate: Vec<Function>,
    step_rope_store: Vec<Function>,
    half: Function,
    half_matvec: [Function; 3],
    multiprocessors: u32,
    /// The target's row of [`tiny_rows`].
    tiny: TinyRows,
    /// The target's row of [`pairs_rows`].
    pairs: PairsRows,
    /// The target's graph budget ([`graph_budget`]).
    graphs: GraphBudget,
    /// The `Q4_K` step tiles, where the release's step planes are `Q4_K`.
    q4k: Option<Q4kTiles>,
    rope_store: Function,
    cache_attend: Function,
    /// A prompt pass's attention on the matrix unit ([`paged_flash::paged_flash_prompt_tiles_f16`]).
    prompt_attend: Function,
    segment_attend: Function,
    silu_gate: Function,
    add_rms: Function,
    bias_act: Function,
    /// The token table's gather, in the table's form ([`vk::vox_embed_step`], [`vk::vox_embed_q4k`]).
    embed: Function,
    dit_tokens: Function,
    regroup: Function,
    move_rows: Function,
    cfg_euler: Function,
    act: Function,
    depthwise: Function,
    im2col: Function,
    keep: Function,
    put: Function,
    up_rows: Function,
    last: Function,
    /// The decoder's fused residual units ([`vk::vox_unit`]), one a channel count of [`vk::UNIT_CHANNELS`].
    units: Vec<(usize, Function)>,
    _modules: Vec<Arc<LoadedModule>>,
}

/// **The `Q4_K` step tiles** ([`q8_gemm_f16::q4k_step_gemm_f16`]) of a release whose step planes are `Q4_K`, in
/// [`StepTile::ALL`]'s order: the plain ones, those with the fused gate's activation and those with the fused rotation and
/// cache stores; and the target's rows that pick one ([`q4k_tiny_rows`], [`q4k_pairs_rows`]). Every tile answers the Q8
/// form's order of a row's blocks, so the same bits at any row count.
struct Q4kTiles {
    tiles: Vec<Function>,
    silu_gate: Vec<Function>,
    rope_store: Vec<Function>,
    tiny: TinyRows,
    pairs: PairsRows,
}

impl Kernels {
    /// The kernels of a release whose step planes are `Q4_K` where `q4k`, and whose token table is of `embed`'s form.
    fn load(card: &Arc<Card>, target: Target, q4k: bool, embed: VoxPlaneForm) -> R<Self> {
        let mut keep = Vec::new();
        let e = |r: Result<crate::emitter::PtxKernel, crate::emitter::EmitError>| r.map_err(fail);
        Ok(Self {
            rows: load_kernel(card, e(vk::vox_rows(target))?, &mut keep)?,
            rows_tiled: load_kernel(card, e(vk::vox_rows_tiled(target))?, &mut keep)?,
            step: load_kernel(card, e(q8_gemm_f16::q8_step_gemm_f16(target))?, &mut keep)?,
            step_tiny: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_tiny(target))?,
                &mut keep,
            )?,
            step_small: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_small(target))?,
                &mut keep,
            )?,
            step_pairs: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_pairs(target))?,
                &mut keep,
            )?,
            step_pairs_half: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_pairs_half(target))?,
                &mut keep,
            )?,
            step_pairs_half_short: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_pairs_half_short(target))?,
                &mut keep,
            )?,
            step_wide: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_wide(target))?,
                &mut keep,
            )?,
            step_pairs_long: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_fused(
                    target,
                    StepTile::PairsLong,
                    StepEpilogue::Store,
                ))?,
                &mut keep,
            )?,
            step_silu_gate: StepTile::ALL
                .iter()
                .map(|&tile| {
                    load_kernel(
                        card,
                        e(q8_gemm_f16::q8_step_gemm_f16_fused(
                            target,
                            tile,
                            StepEpilogue::SiluGate,
                        ))?,
                        &mut keep,
                    )
                })
                .collect::<R<Vec<_>>>()?,
            step_rope_store: StepTile::ALL
                .iter()
                .map(|&tile| {
                    load_kernel(
                        card,
                        e(q8_gemm_f16::q8_step_gemm_f16_fused(
                            target,
                            tile,
                            StepEpilogue::RopeStore,
                        ))?,
                        &mut keep,
                    )
                })
                .collect::<R<Vec<_>>>()?,
            half: load_kernel(card, e(f16_gemm::f16_gemm_tiled(target))?, &mut keep)?,
            half_matvec: [
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(target, 1))?, &mut keep)?,
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(target, 2))?, &mut keep)?,
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(target, 4))?, &mut keep)?,
            ],
            multiprocessors: card.info().multiprocessors,
            tiny: tiny_rows(target),
            pairs: pairs_rows(target),
            graphs: graph_budget(Some(target)),
            q4k: if q4k {
                Some(Q4kTiles {
                    tiles: StepTile::ALL
                        .iter()
                        .map(|&tile| {
                            load_kernel(
                                card,
                                e(q8_gemm_f16::q4k_step_gemm_f16(
                                    target,
                                    tile,
                                    StepEpilogue::Store,
                                ))?,
                                &mut keep,
                            )
                        })
                        .collect::<R<Vec<_>>>()?,
                    silu_gate: StepTile::ALL
                        .iter()
                        .map(|&tile| {
                            load_kernel(
                                card,
                                e(q8_gemm_f16::q4k_step_gemm_f16(
                                    target,
                                    tile,
                                    StepEpilogue::SiluGate,
                                ))?,
                                &mut keep,
                            )
                        })
                        .collect::<R<Vec<_>>>()?,
                    rope_store: StepTile::ALL
                        .iter()
                        .map(|&tile| {
                            load_kernel(
                                card,
                                e(q8_gemm_f16::q4k_step_gemm_f16(
                                    target,
                                    tile,
                                    StepEpilogue::RopeStore,
                                ))?,
                                &mut keep,
                            )
                        })
                        .collect::<R<Vec<_>>>()?,
                    tiny: q4k_tiny_rows(target),
                    pairs: q4k_pairs_rows(target),
                })
            } else {
                None
            },
            rope_store: load_kernel(card, e(vk::vox_rope_store(target))?, &mut keep)?,
            cache_attend: load_kernel(card, e(vk::vox_cache_attend(target))?, &mut keep)?,
            prompt_attend: load_kernel(
                card,
                e(paged_flash::paged_flash_prompt_tiles_f16(
                    target,
                    vk::HEAD_WIDTH,
                ))?,
                &mut keep,
            )?,
            segment_attend: load_kernel(card, e(vk::vox_segment_attend(target))?, &mut keep)?,
            silu_gate: load_kernel(card, e(vk::vox_silu_gate(target))?, &mut keep)?,
            add_rms: load_kernel(card, e(vk::vox_add_rms(target))?, &mut keep)?,
            bias_act: load_kernel(card, e(vk::vox_bias_act(target))?, &mut keep)?,
            embed: match embed {
                VoxPlaneForm::Q4kStep => {
                    load_kernel(card, e(vk::vox_embed_q4k(target))?, &mut keep)?
                }
                _ => load_kernel(card, e(vk::vox_embed_step(target))?, &mut keep)?,
            },
            dit_tokens: load_kernel(card, e(vk::vox_dit_tokens(target))?, &mut keep)?,
            regroup: load_kernel(card, e(vk::vox_regroup(target))?, &mut keep)?,
            move_rows: load_kernel(card, e(vk::vox_move_rows(target))?, &mut keep)?,
            cfg_euler: load_kernel(card, e(vk::vox_cfg_euler(target))?, &mut keep)?,
            act: load_kernel(card, e(vk::vox_act(target))?, &mut keep)?,
            depthwise: load_kernel(card, e(vk::vox_depthwise(target))?, &mut keep)?,
            im2col: load_kernel(card, e(vk::vox_im2col(target))?, &mut keep)?,
            keep: load_kernel(card, e(vk::vox_keep(target))?, &mut keep)?,
            put: load_kernel(card, e(vk::vox_put(target))?, &mut keep)?,
            up_rows: load_kernel(card, e(vk::vox_up_rows(target))?, &mut keep)?,
            last: load_kernel(card, e(vk::vox_last(target))?, &mut keep)?,
            units: vk::UNIT_CHANNELS
                .iter()
                .map(|&channels| {
                    Ok((
                        channels as usize,
                        load_kernel(card, e(vk::vox_unit(target, channels))?, &mut keep)?,
                    ))
                })
                .collect::<R<Vec<_>>>()?,
            _modules: keep,
        })
    }

    /// **The step tile a product of `m` tokens against `n` rows of `k` runs**: the tiny tile within its target's row, the
    /// small one, a pairs tile within its target's row, the wide tile where its grid fills the card, else the narrow
    /// one. Every tile answers a row's bits whatever its launch holds.
    fn step_tile(&self, (tiny, pairs): (TinyRows, PairsRows), n: u32, k: u32, m: u32) -> StepTile {
        if tiny_step(tiny, n, k, m) && q8_gemm_f16::f16_tiny_launch_config(k, n, m).is_some() {
            StepTile::Tiny
        } else if small_step(pairs, n, m) && q8_gemm_f16::f16_small_launch_config(k, n, m).is_some()
        {
            StepTile::Small
        } else if let Some(tile) = pairs_step(pairs, n, k, m) {
            match tile {
                PairsTile::Pairs if pairs_long(pairs, n, k, m, self.multiprocessors) => {
                    StepTile::PairsLong
                }
                PairsTile::Pairs => StepTile::Pairs,
                PairsTile::Half => StepTile::PairsHalf,
                PairsTile::HalfShort => StepTile::PairsHalfShort,
            }
        } else if q8_gemm_f16::step_wide(n, m, self.multiprocessors) {
            StepTile::Wide
        } else {
            StepTile::Narrow
        }
    }

    /// The rows that pick a step tile ([`Kernels::step_tile`]): the `Q4_K` form's where `q4k`, else the Q8 form's.
    fn step_rows(&self, q4k: bool) -> R<(TinyRows, PairsRows)> {
        if q4k {
            let tiles = self.q4k_tiles()?;
            Ok((tiles.tiny, tiles.pairs))
        } else {
            Ok((self.tiny, self.pairs))
        }
    }

    fn q4k_tiles(&self) -> R<&Q4kTiles> {
        self.q4k
            .as_ref()
            .ok_or_else(|| invalid("a Q4_K step product with no Q4_K tiles loaded"))
    }

    /// **The kernel of step tile `tile` with `epilogue`** over a `Q4_K` step plane where `q4k`, else a Q8 one.
    fn step_kernel(&self, q4k: bool, tile: StepTile, epilogue: StepEpilogue) -> R<&Function> {
        if !q4k {
            return Ok(self.step_function(tile, epilogue));
        }
        let tiles = self.q4k_tiles()?;
        let set = match epilogue {
            StepEpilogue::Store => &tiles.tiles,
            StepEpilogue::SiluGate => &tiles.silu_gate,
            StepEpilogue::RopeStore => &tiles.rope_store,
        };
        let at = StepTile::ALL.iter().position(|&t| t == tile).unwrap_or(0);
        set.get(at)
            .ok_or_else(|| invalid("a step tile with no Q4_K kernel"))
    }

    /// The kernel of step tile `tile` with `epilogue` over a Q8 step plane.
    fn step_function(&self, tile: StepTile, epilogue: StepEpilogue) -> &Function {
        let at = StepTile::ALL.iter().position(|&t| t == tile).unwrap_or(0);
        match epilogue {
            StepEpilogue::SiluGate => &self.step_silu_gate[at],
            StepEpilogue::RopeStore => &self.step_rope_store[at],
            StepEpilogue::Store => match tile {
                StepTile::Narrow => &self.step,
                StepTile::Small => &self.step_small,
                StepTile::Tiny => &self.step_tiny,
                StepTile::Pairs => &self.step_pairs,
                StepTile::PairsHalf => &self.step_pairs_half,
                StepTile::PairsHalfShort => &self.step_pairs_half_short,
                StepTile::Wide => &self.step_wide,
                StepTile::PairsLong => &self.step_pairs_long,
            },
        }
    }

    /// The fused residual unit of `channels` channels, where one is built.
    fn unit(&self, channels: usize) -> Option<&Function> {
        self.units
            .iter()
            .find(|(c, _)| *c == channels)
            .map(|(_, function)| function)
    }
}

/// **A cache pool's layer buffer of `blocks` blocks for `kv_heads` key heads fits the cache's 32-bit indices**, or is
/// refused by name: the rope epilogue's store and the attention's reads form an element's index
/// `((block kv_heads + head) 16 + cell) 128 + i` in 32 bits, so a layer of more than 2^32 halves would wrap onto block 0's
/// ([`VoxModel::cache_pool`]).
fn cache_blocks_fit(blocks: usize, kv_heads: usize) -> R<()> {
    let block = kv_heads.max(1) as u64 * u64::from(vk::CACHE_BLOCK) * u64::from(vk::HEAD_WIDTH);
    let most = (1u64 << 32) / block;
    if blocks as u64 > most {
        return Err(invalid(format!(
            "a cache pool of {blocks} blocks: a layer's element index passes 32 bits past {most} blocks of {kv_heads} key heads"
        )));
    }
    Ok(())
}

fn launch(
    function: &Function,
    config: Option<LaunchConfig>,
    args: &[Arg<'_>],
    stream: &Stream,
) -> R<()> {
    let config = config.ok_or_else(|| invalid("an empty launch"))?;
    function
        .launch(
            config.grid,
            config.block,
            config.dynamic_shared_bytes,
            args,
            Some(stream),
        )
        .map_err(fail)
}

/// `bytes` on `card`: a weight, counted on the card's ledger, where a build on this thread counts its weights
/// ([`held::upload_weight`]); a call's own rows elsewhere.
fn upload(card: &Arc<Card>, bytes: &[u8]) -> R<DeviceBuffer> {
    held::upload_weight(card, bytes)
}

fn floats_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn words_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn word(value: usize) -> R<u32> {
    u32::try_from(value).map_err(|_| invalid(format!("{value} does not fit a kernel word")))
}

/// **The step plane a fused epilogue reads**: `product`'s place and form where it is a step plane, Q8 or `Q4_K`, of
/// exactly `n` rows, a multiple of `unit` (a head of a `[q | k | v]` plane, or twice a group of a gate and up plane: the up
/// rows start a group), with no bias left to add; `None` runs the product and its element-wise kernel apart (a half plane).
/// On the GB10 a `Q4_K` plane's fused tiles are level or ahead at every row count: one round of the release (recorded
/// graphs, diagnostic) at 1, 2, 4, 8 and 16 seats took 18.77, 20.55, 29.49, 40.48 and 70.97 ms apart and 18.50, 19.85,
/// 28.94, 38.29 and 66.56 fused.
fn fused_step(product: &Product, n: usize, unit: usize) -> Option<(u64, bool)> {
    match product {
        Product::Step {
            at, n: rows, q4k, ..
        } if *rows == n && n.is_multiple_of(unit) && product.bias_left() == 0 => Some((*at, *q4k)),
        _ => None,
    }
}

/// **What a step product's epilogue writes** ([`StepEpilogue`]).
enum StepWrite {
    /// Its sums, `f32`, `n` a row.
    Store,
    /// A gate and up plane's `silu(gate) up`, `f16`, `n / 2` a row.
    SiluGate,
    /// A `[q | k | v]` plane rotated and stored ([`vk::vox_rope_store`]'s work).
    RopeStore(RopeWrite),
}

/// The operands of [`StepWrite::RopeStore`]: the rotation table (0: none), the rows' positions and places (`u32` a row),
/// the layer's key and value blocks (0: a segment's pass, stored in place) and the heads.
#[derive(Clone, Copy)]
struct RopeWrite {
    rope: u64,
    positions: u64,
    places: u64,
    keys: u64,
    values: u64,
    q_heads: u32,
    kv_heads: u32,
}

impl StepWrite {
    const fn epilogue(&self) -> StepEpilogue {
        match self {
            Self::Store => StepEpilogue::Store,
            Self::SiluGate => StepEpilogue::SiluGate,
            Self::RopeStore(_) => StepEpilogue::RopeStore,
        }
    }

    /// The bytes of a row of `out` for a plane of `n` rows.
    fn row_bytes(&self, n: u32) -> u64 {
        match self {
            Self::SiluGate => u64::from(n / 2) * 2,
            Self::Store | Self::RopeStore(_) => u64::from(n) * 4,
        }
    }

    /// The write of the rows past the first `rows` (their positions and places).
    fn past(&self, rows: u64) -> Self {
        match self {
            Self::Store => Self::Store,
            Self::SiluGate => Self::SiluGate,
            Self::RopeStore(rope) => Self::RopeStore(RopeWrite {
                positions: rope.positions + rows * 4,
                places: if rope.places == 0 {
                    0
                } else {
                    rope.places + rows * 4
                },
                ..*rope
            }),
        }
    }
}

/// **A product on the card.**
enum Product {
    /// A resident Q8 or `Q4_K` step plane (or several side by side, `q4k` naming the form): half operands, `f32` out
    /// `[m][n]`, `n` the padded rows; the bias is the caller's ([`VoxModel::bias_act`]).
    Step {
        at: u64,
        n: usize,
        k: usize,
        q4k: bool,
        bias: Option<DeviceBuffer>,
    },
    /// An `F16` plane in the half product's tile-major copy: half operands, `f32` out `[m][n]`, the bias in the product.
    Half {
        tiles: DeviceBuffer,
        n: usize,
        k: usize,
        bias: Option<DeviceBuffer>,
    },
    /// This module's `f32` row product: `f32` operands, the bias in the product.
    Rows {
        values: DeviceBuffer,
        bias: Option<DeviceBuffer>,
        n: usize,
        k: usize,
    },
}

impl Product {
    fn n(&self) -> usize {
        match self {
            Self::Step { n, .. } | Self::Half { n, .. } | Self::Rows { n, .. } => *n,
        }
    }

    fn k(&self) -> usize {
        match self {
            Self::Step { k, .. } | Self::Half { k, .. } | Self::Rows { k, .. } => *k,
        }
    }

    fn bias(&self) -> u64 {
        match self {
            Self::Step { bias, .. } | Self::Half { bias, .. } | Self::Rows { bias, .. } => {
                bias.as_ref().map_or(0, DeviceBuffer::address)
            }
        }
    }

    /// **The bias a caller of [`VoxModel::product_leaving_bias`] adds**: a step product's (its kernel adds none), zero
    /// for a half or row product, whose kernel adds its own. So a projection's bias is added once in every encoding.
    fn bias_left(&self) -> u64 {
        match self {
            Self::Step { .. } => self.bias(),
            Self::Half { .. } | Self::Rows { .. } => 0,
        }
    }
}

/// **The planes a load keeps on the host** (every one but a Q8 step's, which the card holds), by their offset in the
/// weights span: what the shared load folds and the build lays out again. A run may cross planes that lie together.
struct HostPlanes(BTreeMap<usize, Vec<u8>>);

impl WeightBytes for HostPlanes {
    fn read(&self, offset: usize, bytes: usize) -> Result<Vec<u8>, TtsRefusal> {
        let missing = || {
            TtsRefusal(format!(
                "{bytes} bytes at {offset} are not kept on the host"
            ))
        };
        let end = offset.checked_add(bytes).ok_or_else(missing)?;
        let mut out = Vec::with_capacity(bytes);
        let mut at = offset;
        while at < end {
            let (&from, plane) = self.0.range(..=at).next_back().ok_or_else(missing)?;
            let own = plane
                .get(at - from..)
                .filter(|rest| !rest.is_empty())
                .ok_or_else(missing)?;
            let take = own.len().min(end - at);
            out.extend_from_slice(own.get(..take).ok_or_else(missing)?);
            at += take;
        }
        Ok(out)
    }
}

/// **The weights the build reads**: the card's span of step planes, counted as a weight ([`held::weight_of`]), and the
/// host's copies of every other plane.
struct Arena {
    buffer: DeviceBuffer,
    held: u64,
    span: CardSpan,
    host: HostPlanes,
}

/// **The shared load's planes as the build lays them**: a Q8 step plane where the card's span holds it, every other run
/// of values from its host copy or the host's derived values ([`VoxResident::derived`]), uploaded.
struct Reader<'a> {
    card: &'a Arc<Card>,
    arena: &'a Arena,
    derived: &'a [f32],
}

impl Reader<'_> {
    /// The values `floats` names.
    fn floats(&self, floats: Floats) -> R<Vec<f32>> {
        match floats.of {
            FloatsIn::Weights => Ok(tenta_voxcpm2::served::floats_of(
                &self
                    .arena
                    .host
                    .read(floats.offset, floats.count * 4)
                    .map_err(refused)?,
            )),
            FloatsIn::Derived => self
                .derived
                .get(floats.offset / 4..floats.offset / 4 + floats.count)
                .map(<[f32]>::to_vec)
                .ok_or_else(|| invalid("derived values past the host's")),
        }
    }

    /// The values `floats` names, on the card.
    fn put(&self, floats: Floats) -> R<DeviceBuffer> {
        upload(self.card, &floats_bytes(&self.floats(floats)?))
    }

    /// A product plane with `bias`: a Q8 or `Q4_K` step plane read in the card's span, a half plane in the half product's
    /// tile-major copy.
    fn product(&self, product: VoxProduct, bias: Option<Floats>) -> R<Product> {
        let bias = bias.map(|bias| self.put(bias)).transpose()?;
        match product.form {
            VoxPlaneForm::Q8Step | VoxPlaneForm::Q4kStep => {
                if product.group_shift != INTERLEAVE_ROWS.trailing_zeros() {
                    return Err(invalid(format!(
                        "a step plane interleaved by {} rows, not {INTERLEAVE_ROWS}",
                        1_u64 << product.group_shift
                    )));
                }
                let at = self
                    .arena
                    .span
                    .at(product.offset, product.bytes)
                    .ok_or_else(|| invalid("a step product the card's span does not hold whole"))?;
                Ok(Product::Step {
                    at: self.arena.buffer.address() + at as u64,
                    n: product.rows.next_multiple_of(INTERLEAVE_ROWS),
                    k: product.cols,
                    q4k: product.form == VoxPlaneForm::Q4kStep,
                    bias,
                })
            }
            VoxPlaneForm::F16 => {
                let bytes = self
                    .arena
                    .host
                    .read(product.offset, product.bytes)
                    .map_err(refused)?;
                let tiles = upload(
                    self.card,
                    &f16_gemm::f16_tile_major_repack(&bytes, product.rows, product.cols),
                )?;
                Ok(Product::Half {
                    tiles,
                    n: product.rows,
                    k: product.cols,
                    bias,
                })
            }
            form => Err(invalid(format!("a product plane of {form:?}"))),
        }
    }

    fn linear(&self, linear: &Linear) -> R<Product> {
        self.product(linear.product, Some(linear.bias))
    }

    /// A row product of `n × k` `f32` weights and `n` biases.
    fn rows(&self, weight: Floats, bias: Floats, n: usize, k: usize) -> R<Product> {
        rows_f32(self.card, &self.floats(weight)?, &self.floats(bias)?, n, k)
    }

    /// A 64-wide in-projection, dequantised on the host, as a row product.
    fn small(&self, small: &SmallLinear) -> R<Product> {
        self.rows(small.weight, small.bias, small.rows, small.cols)
    }
}

/// A `f32` row product of `n × k` weights (row-major) and `n` biases.
fn rows_f32(card: &Arc<Card>, weights: &[f32], bias: &[f32], n: usize, k: usize) -> R<Product> {
    if weights.len() != n * k || bias.len() != n {
        return Err(invalid("a product of another shape"));
    }
    Ok(Product::Rows {
        values: upload(card, &floats_bytes(weights))?,
        bias: Some(upload(card, &floats_bytes(bias))?),
        n,
        k,
    })
}

/// A residual unit of a decoder block: Snake, the per-channel convolution (its Snake after it), the pointwise mix.
struct VaeUnit {
    alpha_in: DeviceBuffer,
    conv: DeviceBuffer,
    conv_bias: DeviceBuffer,
    alpha_mid: DeviceBuffer,
    mix: Product,
    dilation: usize,
    /// Its context's offset in a seat's decoder record, in floats.
    context: usize,
}

impl VaeUnit {
    /// The unit `unit` of `channels` channels, its context at `context` of a seat's decoder record.
    fn load(read: &Reader<'_>, unit: &UnitPlanes, channels: usize, context: usize) -> R<Self> {
        Ok(Self {
            alpha_in: read.put(unit.alpha_in)?,
            conv: read.put(unit.dw)?,
            conv_bias: read.put(unit.dw_bias)?,
            alpha_mid: read.put(unit.alpha_mid)?,
            mix: read.rows(unit.mix, unit.mix_bias, channels, channels)?,
            dilation: unit.dilation,
            context,
        })
    }
}

/// A decoder block: the sample-rate condition and Snake, the transposed convolution as one phase product, three units.
struct VaeBlock {
    inputs: usize,
    outputs: usize,
    stride: usize,
    scale: DeviceBuffer,
    shift: DeviceBuffer,
    alpha: DeviceBuffer,
    up: Product,
    context: usize,
    units: Vec<VaeUnit>,
}

/// **The AudioVAE decoder on the card**, weight norm folded (the shared load's), every plane `f32`.
struct Vae {
    first: DeviceBuffer,
    first_bias: DeviceBuffer,
    first_context: usize,
    widen: Product,
    blocks: Vec<VaeBlock>,
    last_alpha: DeviceBuffer,
    last: DeviceBuffer,
    last_bias: DeviceBuffer,
    last_context: usize,
    /// A seat's decoder record (every context), in floats.
    record: usize,
}

impl Vae {
    /// The decoder `vae` of `shape`, its contexts the floats from `parts.contexts` of a seat's record.
    fn load(read: &Reader<'_>, vae: &VaePlanes, shape: &VaeShape, parts: &StateParts) -> R<Self> {
        let record = parts.floats - parts.contexts;
        let context = |at: usize| -> R<usize> {
            at.checked_sub(parts.contexts)
                .filter(|&context| context < record)
                .ok_or_else(|| invalid("a decoder context outside the record's contexts"))
        };
        let mut blocks = Vec::with_capacity(vae.blocks.len());
        for block in &vae.blocks {
            let bias = read.floats(block.up_bias)?;
            let tiled: Vec<f32> = (0..block.stride)
                .flat_map(|_| bias.iter().copied())
                .collect();
            let up = rows_f32(
                read.card,
                &read.floats(block.up)?,
                &tiled,
                block.stride * block.outputs,
                2 * block.inputs,
            )?;
            let units = block
                .units
                .iter()
                .map(|unit| VaeUnit::load(read, unit, block.outputs, context(unit.context)?))
                .collect::<R<Vec<_>>>()?;
            blocks.push(VaeBlock {
                inputs: block.inputs,
                outputs: block.outputs,
                stride: block.stride,
                scale: read.put(block.scale)?,
                shift: read.put(block.shift)?,
                alpha: read.put(block.alpha)?,
                up,
                context: context(block.up_context)?,
                units,
            });
        }
        Ok(Self {
            first: read.put(vae.first)?,
            first_bias: read.put(vae.first_bias)?,
            first_context: context(vae.first_context)?,
            widen: read.rows(
                vae.widen,
                vae.widen_bias,
                shape.decoder_dim,
                shape.latent_dim,
            )?,
            blocks,
            last_alpha: read.put(vae.last_alpha)?,
            last: read.put(vae.last)?,
            last_bias: upload(read.card, &floats_bytes(&[vae.last_bias]))?,
            last_context: context(vae.last_context)?,
            record,
        })
    }

    /// The most floats a seat's activations take at any stage (`[frames][channels]`, and the transposed rows).
    fn stage_floats(shape: &VaeShape, frames: usize) -> (usize, usize) {
        let (mut most, mut rows) = (frames * shape.decoder_dim, 0);
        let (mut frames, mut channels) = (frames, shape.decoder_dim);
        for &stride in &shape.decoder_rates {
            rows = rows.max(frames * 2 * channels);
            frames *= stride;
            channels /= 2;
            most = most.max(frames * channels);
        }
        (most, rows)
    }
}

/// An encoder block: three residual units over zero contexts, Snake (read by the strided convolution's rows) and the
/// strided convolution as one row product.
struct VaeDown {
    units: Vec<VaeUnit>,
    alpha: DeviceBuffer,
    down: Product,
    channels: usize,
    stride: usize,
}

/// **The AudioVAE encoder on the card** (a reference's 16 kHz samples to latent frames), weight norm folded (the shared
/// load's), every plane `f32`, each dense convolution a row product over [`vk::vox_im2col`]'s rows (its rows padded with
/// zeros to the product's 32).
struct VaeEncoder {
    first: Product,
    blocks: Vec<VaeDown>,
    mu: Product,
    width: usize,
}

impl VaeEncoder {
    fn load(read: &Reader<'_>, reference: &ReferencePlanes) -> R<Self> {
        let conv = |conv: &Conv| read.rows(conv.weight, conv.bias, conv.outputs, conv.row);
        let mut blocks = Vec::with_capacity(reference.blocks.len());
        for block in &reference.blocks {
            blocks.push(VaeDown {
                units: block
                    .units
                    .iter()
                    .map(|unit| VaeUnit::load(read, unit, block.channels, 0))
                    .collect::<R<Vec<_>>>()?,
                alpha: read.put(block.alpha)?,
                down: conv(&block.down)?,
                channels: block.channels,
                stride: block.down.stride,
            });
        }
        Ok(Self {
            first: conv(&reference.first)?,
            blocks,
            mu: conv(&reference.mu)?,
            width: reference.mu.inputs,
        })
    }
}

/// **The decoder's records and scratch for a round of at most `seats` seats.**
pub(crate) struct VaeScratch {
    seats: usize,
    /// `[seat][record]`: every context of a seat's decoder stream.
    pub(crate) records: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    x: DeviceBuffer,
    rows: DeviceBuffer,
    tmp: DeviceBuffer,
    /// `[seat][samples]`.
    pub(crate) samples: DeviceBuffer,
}

/// One layer of a stack.
struct Layer {
    attn_norm: DeviceBuffer,
    qkv: Product,
    o: Product,
    ffn_norm: DeviceBuffer,
    gate_up: Product,
    down: Product,
}

/// **A stack on the card.**
struct Stack {
    shape: StackShape,
    layers: Vec<Layer>,
    output_norm: DeviceBuffer,
}

impl Stack {
    fn load(read: &Reader<'_>, planes: &StackPlanes) -> R<Self> {
        let shape = &planes.shape;
        let mut layers = Vec::with_capacity(planes.layers.len());
        for (index, layer) in planes.layers.iter().enumerate() {
            let built = Layer {
                attn_norm: read.put(layer.attn_norm)?,
                qkv: read.product(layer.qkv, None)?,
                o: read.product(layer.o, None)?,
                ffn_norm: read.put(layer.ffn_norm)?,
                gate_up: read.product(layer.gate_up, None)?,
                down: read.product(layer.down, None)?,
            };
            if built.qkv.n() != shape.q_width() + 2 * shape.kv_width()
                || built.qkv.k() != shape.width
                || built.o.n() != shape.width
                || built.gate_up.n() != 2 * shape.ffn
                || built.down.k() != shape.ffn
                || [&built.qkv, &built.o, &built.gate_up, &built.down]
                    .iter()
                    .any(|p| !matches!(p, Product::Step { .. }))
            {
                return Err(invalid(format!(
                    "{}: layer {index} is not of the stack's shape",
                    shape.stem
                )));
            }
            layers.push(built);
        }
        Ok(Self {
            shape: shape.clone(),
            layers,
            output_norm: read.put(planes.output_norm)?,
        })
    }

    fn qkv_width(&self) -> usize {
        self.shape.q_width() + 2 * self.shape.kv_width()
    }
}

/// **The model on the card**: its weights span, products and kernels.
pub(crate) struct VoxModel {
    card: Arc<Card>,
    kernels: Kernels,
    pub(crate) shape: VoxShape,
    /// Where a seat's record holds each of its parts (the shared load's layout).
    parts: StateParts,
    /// The card's span the Q8 step products and the token table read in place (the host's copies are dropped once built).
    _weights: DeviceBuffer,
    base: Stack,
    residual: Stack,
    encoder: Stack,
    dit: Stack,
    embed: u64,
    fsq_in: Product,
    fsq_out: Product,
    fusion: Product,
    enc_in: Product,
    enc_to_lm: Product,
    cls: DeviceBuffer,
    lm_to_dit: Product,
    res_to_dit: Product,
    dit_in: Product,
    dit_cond: Product,
    dit_out: Product,
    time_mlp: [Product; 2],
    dt_mlp: [Product; 2],
    stop_proj: Product,
    stop_head: Product,
    rope: DeviceBuffer,
    vae: Vae,
    reference: VaeEncoder,
    reference_scratch: ReferenceScratch,
    /// The bytes the weights (the span and every plane laid again) and the step buffers of the build take on the card,
    /// each an account of the card's ledger; declared last, so every buffer that lies in a reservation drops first.
    pub(crate) weights_held: u64,
    pub(crate) steps_held: u64,
    _small_weights: Option<crate::driver::GrowableBuffer>,
    _small_steps: Option<crate::driver::GrowableBuffer>,
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
}

/// **Rows of one pass of an LM**: each row's position, its cache place, its table's first entry and its length (the
/// positions it attends), on the card; a prompt pass's also its tiles of one seat's rows
/// ([`paged_flash::paged_flash_tiles`]) and their count, which its attention runs on the matrix unit.
pub(crate) struct PassRows {
    positions: DeviceBuffer,
    places: DeviceBuffer,
    firsts: DeviceBuffer,
    lens: DeviceBuffer,
    tiles: Option<(DeviceBuffer, u32)>,
    pub(crate) m: usize,
}

impl PassRows {
    /// Writes the rows' new contents in place (the same count), the buffers a recorded round reads.
    ///
    /// # Errors
    /// Another count, or the card's refusal.
    pub(crate) fn rewrite(&self, rows: &[(u32, u32, u32, u32)]) -> R<()> {
        if rows.len() != self.m {
            return Err(invalid("rows of another count"));
        }
        for (buffer, pick) in [
            (
                &self.positions,
                (|r: &(u32, u32, u32, u32)| r.0) as fn(&(u32, u32, u32, u32)) -> u32,
            ),
            (&self.places, |r| r.1),
            (&self.firsts, |r| r.2),
            (&self.lens, |r| r.3),
        ] {
            buffer
                .write(&words_bytes(&rows.iter().map(pick).collect::<Vec<_>>()))
                .map_err(fail)?;
        }
        Ok(())
    }
}

/// **A prompt on the card** ([`VoxModel::prompt_rows`]).
pub(crate) struct PromptRows {
    ids: DeviceBuffer,
    latents: Option<DeviceBuffer>,
    patches: usize,
    audio_rows: Option<DeviceBuffer>,
    audio_patches: Option<DeviceBuffer>,
    audio: usize,
    m: usize,
}

/// **A seat whose prompt ends in a pass** ([`VoxModel::prefill`]): the pass's row of its last position, its record, and
/// the pass's patch its last position names (`None` after text).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PromptEnd {
    pub row: usize,
    pub record: usize,
    pub patch: Option<u32>,
}

/// **Work recorded as one graph** ([`VoxModel::record`]): a round's patch or its walk, replayed over the contents the
/// host rewrites before each replay ([`PassRows::rewrite`], [`Slots::rewrite`]).
pub(crate) struct RecordedGraph {
    graph: crate::driver::ffi::CapturedGraph,
}

/// **The most rows a stop head writes a seat** (a step product's two rows padded to its 32): a seat's logits lie
/// [`VoxModel::stop_stride`] apart within a slot of this many.
pub(crate) const STOP_LOGITS: usize = 32;

impl RecordedGraph {
    /// **A captured graph instantiated on its card**, where it takes its card memory.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn instantiate(template: crate::driver::ffi::GraphTemplate) -> R<Self> {
        Ok(Self {
            graph: template.instantiate().map_err(fail)?,
        })
    }

    /// The nodes the capture recorded: what the graph's card memory grows with.
    pub(crate) const fn nodes(&self) -> usize {
        self.graph.nodes()
    }

    /// Replays the work on `stream`.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn launch(&self, stream: &Stream) -> R<()> {
        self.graph.launch(stream).map_err(fail)
    }
}

/// **The seats' records**: each slot's stream state, `[lm row | residual row | previous patch | decoder contexts]`
/// (`f32`, the shared load's layout, [`VoxResident::record_floats`]).
pub(crate) struct SeatStates {
    pub(crate) buffer: DeviceBuffer,
    pub(crate) slots: usize,
}

/// A record's parts, in floats from its start.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StateParts {
    pub(crate) lm: usize,
    pub(crate) residual: usize,
    pub(crate) previous: usize,
    /// The decoder's contexts, to the record's end ([`VoxResident::contexts`]).
    pub(crate) contexts: usize,
    pub(crate) floats: usize,
}

impl StateParts {
    /// The parts of a record of `resident`'s.
    fn of(resident: &VoxResident) -> Self {
        let previous = resident.record_previous_patch();
        Self {
            lm: 0,
            residual: resident.record_residual_row(),
            previous,
            contexts: previous + resident.shape.patch_values(),
            floats: resident.record_floats,
        }
    }
}

/// **The slots of a round's rows**: row `r` reads and writes the record `slots[r]`, every slot distinct.
pub(crate) struct Slots {
    slots: DeviceBuffer,
    limit: usize,
    pub(crate) m: usize,
}

impl Slots {
    fn admit(slots: &[u32], limit: usize) -> R<()> {
        let mut seen = std::collections::HashSet::new();
        if slots
            .iter()
            .any(|&slot| slot as usize >= limit || !seen.insert(slot))
        {
            return Err(invalid("a slot past the records or named twice"));
        }
        Ok(())
    }

    /// Writes the rows' new slots in place (the same count), the buffer a recorded round reads.
    ///
    /// # Errors
    /// Another count, a slot past the records or named twice, or the card's refusal.
    pub(crate) fn rewrite(&self, slots: &[u32]) -> R<()> {
        if slots.len() != self.m {
            return Err(invalid("slots of another count"));
        }
        Self::admit(slots, self.limit)?;
        self.slots.write(&words_bytes(slots)).map_err(fail)
    }
}

/// **The cache of both LMs**: per stack and layer, the keys and the values of the pool's blocks, each its own buffer of
/// `blocks × block_bytes`; under the one budget each a reservation mapped as the table rows name blocks
/// ([`crate::engine::map_pools_through`], the dense engine's road).
pub(crate) struct CachePool {
    /// Per stack (base, residual), per layer: its keys and its values.
    layers: [Vec<[DeviceBuffer; 2]>; 2],
    /// The reservations of the one budget (none in a plain pool) and the blocks mapped in each.
    maps: Vec<crate::driver::GrowableBuffer>,
    mapped: usize,
    blocks: usize,
    block_bytes: usize,
    /// The plain pool's one allocation, every layer's keys and values an alias of it.
    _arena: Option<DeviceBuffer>,
    pub(crate) table: DeviceBuffer,
}

impl CachePool {
    /// **Maps the blocks below `top`** (the one budget; nothing in a plain pool).
    ///
    /// # Errors
    /// A block past the pool, [`crate::engine::POOL_FULL`], or a driver refusal.
    pub(crate) fn map_through(&mut self, card: &Arc<Card>, top: usize) -> R<()> {
        if top > self.blocks {
            return Err(invalid(format!(
                "pool block {} is outside the {} blocks of the pool",
                top - 1,
                self.blocks
            )));
        }
        if self.maps.is_empty() {
            return Ok(());
        }
        crate::engine::map_pools_through(
            card,
            &mut self.maps,
            &mut self.mapped,
            top,
            self.block_bytes,
        )
    }

    /// The blocks mapped now (all of them outside the one budget).
    pub(crate) fn mapped(&self) -> usize {
        if self.maps.is_empty() {
            self.blocks
        } else {
            self.mapped
        }
    }

    /// **The bytes the pool holds mapped now**: under the one budget each reservation's granules as the card maps them
    /// (a frontier inside a granule holds the whole granule in every reservation, never its blocks at `block_bytes`;
    /// the review of `3befc3ee0`), outside it every block at `block_bytes`.
    pub(crate) fn mapped_bytes(&self, block_bytes: u64) -> u64 {
        if self.maps.is_empty() {
            u64::try_from(self.blocks)
                .unwrap_or(u64::MAX)
                .saturating_mul(block_bytes)
        } else {
            self.maps
                .iter()
                .map(|map| u64::try_from(map.mapped_bytes()).unwrap_or(u64::MAX))
                .fold(0, u64::saturating_add)
        }
    }
}

/// How a pass's rows see each other.
enum Mixing<'a> {
    /// Over the seat's cached positions (an LM): the rows, the pool and the stack's index in it.
    Cache {
        rows: &'a PassRows,
        pool: &'a CachePool,
        which: usize,
    },
    /// Within segments of `length` rows, positions counted from zero in a segment.
    Segments {
        length: usize,
        positions: &'a DeviceBuffer,
    },
}

/// **The scratch of a round**: passes of at most `rows` rows, rounds of at most `seats` seats.
pub(crate) struct VoxScratch {
    rows: usize,
    seats: usize,
    pub(crate) hidden: DeviceBuffer,
    half: DeviceBuffer,
    qkv: DeviceBuffer,
    gate_up: DeviceBuffer,
    pub(crate) branch: DeviceBuffer,
    pub(crate) out: DeviceBuffer,
    pub(crate) out_half: DeviceBuffer,
    pub(crate) fused_in: DeviceBuffer,
    small: DeviceBuffer,
    /// The DiT's segment positions (`row % 11`) and LocEnc's (`row % 5`).
    dit_positions: DeviceBuffer,
    enc_positions: DeviceBuffer,
    // a round's seats
    pub(crate) lm_hidden: DeviceBuffer,
    pub(crate) res_hidden: DeviceBuffer,
    lm_half: DeviceBuffer,
    res_half: DeviceBuffer,
    mu_a: DeviceBuffer,
    mu_b: DeviceBuffer,
    pub(crate) previous: DeviceBuffer,
    cond: DeviceBuffer,
    /// `[seat][frame][latent]`: the round's noise, the host's.
    pub(crate) noise: DeviceBuffer,
    pub(crate) flow: DeviceBuffer,
    flow_rows: DeviceBuffer,
    pub(crate) velocity: DeviceBuffer,
    pub(crate) cfg: DeviceBuffer,
    pub(crate) logits: DeviceBuffer,
    pub(crate) embed: DeviceBuffer,
}

/// The distinct flow schedules an engine holds time rows for at once (a slot each, [`VoxSizes::time_rows_bytes`]).
pub(crate) const SCHEDULE_SLOTS: usize = 32;

/// **A schedule's time rows on the card**: `time_mlp(sinusoid(t_j)) + delta_time_mlp(sinusoid(0))` for each step, and
/// the steps' `(dt, guided)`.
pub(crate) struct ScheduleRows {
    rows: DeviceBuffer,
    steps: Vec<(f32, bool)>,
}

impl VoxModel {
    /// **The model cut before its weights arrive** (a plugin load, profile `voxcpm2`, metadata version 11): the card's
    /// span of step planes allocated and every plane named at its place (each arriving run lands where it lies), a step
    /// plane on the card, every other on the host alone; once every plane is whole the shared load reads them and the
    /// products are built from it.
    ///
    /// # Errors
    /// Metadata without the block, of a shape this engine does not run or with a plane past this host, or the card's
    /// refusal.
    pub(crate) fn cut(
        card: &Arc<Card>,
        target: Target,
        metadata: &ResidentMetadata,
    ) -> R<crate::weight_fill::EngineCut<Self>> {
        use crate::weight_fill::{EngineCut, Pull, WeightFill};
        // a shape this engine does not run (heads of another width, a decoder that is not per-channel) is refused by
        // name before anything is allocated
        let (shape, planes, span) = admitted(metadata)?;
        let count = Held::open(card, HeldKind::Weights);
        let buffer = held::weight_of(card, span.bytes())?;
        let (span_held, _) = count.close();
        let mut fill = WeightFill::default();
        let copy = (crate::weight_fill::WeightForm::Copy, Pull::Record);
        // a step plane lands on the card where the products read it, every other plane on the host alone (its product
        // lays it out again)
        for (name, plane) in &planes {
            match span.at(plane.offset, plane.bytes) {
                Some(at) => fill.name(name, &buffer, (at, plane.bytes), copy)?,
                None => fill.name_host(name, plane.bytes, copy)?,
            }
        }
        let card = card.clone();
        Ok(EngineCut::new(fill, move |fill| {
            let host = planes
                .iter()
                .filter(|(_, plane)| !is_step(plane.form))
                .map(|(name, plane)| {
                    fill.take_host(name)
                        .map(|bytes| (plane.offset, bytes))
                        .ok_or_else(|| invalid(format!("`{name}` was not kept")))
                })
                .collect::<R<_>>()?;
            let arena = Arena {
                buffer,
                held: span_held,
                span,
                host: HostPlanes(host),
            };
            Self::build(&card, target, shape, &planes, arena)
        }))
    }

    #[cfg(test)]
    /// Loads the weights span `bytes` that `metadata` lays out and builds every product.
    ///
    /// # Errors
    /// [`Self::cut`]'s, a plane past `bytes`, or the shared load's refusal.
    pub fn load(
        card: &Arc<Card>,
        target: Target,
        metadata: &ResidentMetadata,
        bytes: &[u8],
    ) -> R<Self> {
        let (shape, planes, span) = admitted(metadata)?;
        let own = |plane: &PlaneAt| -> R<&[u8]> {
            plane
                .offset
                .checked_add(plane.bytes)
                .and_then(|end| bytes.get(plane.offset..end))
                .ok_or_else(|| invalid("a plane lies past the weights span"))
        };
        let mut host = BTreeMap::new();
        let mut card_bytes = vec![0; span.bytes()];
        for plane in planes.values() {
            match span.at(plane.offset, plane.bytes) {
                Some(at) => card_bytes[at..at + plane.bytes].copy_from_slice(own(plane)?),
                None => {
                    host.insert(plane.offset, own(plane)?.to_vec());
                }
            }
        }
        let count = Held::open(card, HeldKind::Weights);
        let buffer = upload(card, &card_bytes)?;
        let (span_held, _) = count.close();
        let arena = Arena {
            buffer,
            held: span_held,
            span,
            host: HostPlanes(host),
        };
        Self::build(card, target, shape, &planes, arena)
    }

    /// **Every product built over `arena`**: the shared load reads `planes` (the host's copies for its folds), and
    /// each plane and fold is laid out on the card as its product reads it.
    fn build(
        card: &Arc<Card>,
        target: Target,
        shape: VoxShape,
        planes: &BTreeMap<String, PlaneAt>,
        arena: Arena,
    ) -> R<Self> {
        let resident =
            VoxResident::of_planes(shape, planes, &arena.host, PRODUCTS).map_err(refused)?;
        let parts = StateParts::of(&resident);
        // every product laid again, the rotation table and the reference encoder's scratch are counted on the card's
        // ledger (the span already was, at the cut)
        let weights_held = Held::open(card, HeldKind::Weights);
        let steps_held = Held::open(card, HeldKind::Steps);
        let q4k = planes
            .values()
            .any(|plane| plane.form == VoxPlaneForm::Q4kStep);
        let kernels = Kernels::load(card, target, q4k, resident.planes.embed.form)?;
        let p = &resident.planes;
        let read = Reader {
            card,
            arena: &arena,
            derived: &resident.derived,
        };
        let embed = arena
            .span
            .at(p.embed.offset, p.embed.bytes)
            .filter(|_| p.embed.group_shift == INTERLEAVE_ROWS.trailing_zeros())
            .ok_or_else(|| invalid("the token table is not a step table the card's span holds"))?;
        let base = Stack::load(&read, &p.base)?;
        let residual = Stack::load(&read, &p.residual)?;
        let encoder = Stack::load(&read, &p.encoder)?;
        let dit = Stack::load(&read, &p.dit)?;
        let fsq_in = read.linear(&p.fsq_in)?;
        let fsq_out = read.linear(&p.fsq_out)?;
        let fusion = read.linear(&p.fusion)?;
        let enc_in = read.small(&p.enc_in)?;
        let enc_to_lm = read.linear(&p.enc_to_lm)?;
        let cls = read.put(p.cls)?;
        let lm_to_dit = read.linear(&p.lm_to_dit)?;
        let res_to_dit = read.linear(&p.res_to_dit)?;
        let dit_in = read.small(&p.dit_in)?;
        let dit_cond = read.small(&p.dit_cond)?;
        let dit_out = read.linear(&p.dit_out)?;
        let time_mlp = [read.linear(&p.time[0])?, read.linear(&p.time[1])?];
        let dt_mlp = [read.linear(&p.dt[0])?, read.linear(&p.dt[1])?];
        let stop_proj = read.linear(&p.stop_proj)?;
        let stop_head = read.product(p.stop_head, None)?;
        let rope = read.put(p.rope)?;
        let vae = Vae::load(&read, &p.vae, &resident.shape.vae, &parts)?;
        let reference = VaeEncoder::load(&read, &p.reference)?;
        let reference_scratch = ReferenceScratch::new(card, &resident.shape)?;
        let Arena {
            buffer,
            held: span_held,
            ..
        } = arena;
        let mut model = Self {
            card: card.clone(),
            kernels,
            embed: buffer.address() + embed as u64,
            fsq_in,
            fsq_out,
            fusion,
            enc_in,
            enc_to_lm,
            cls,
            lm_to_dit,
            res_to_dit,
            dit_in,
            dit_cond,
            dit_out,
            time_mlp,
            dt_mlp,
            stop_proj,
            stop_head,
            rope,
            vae,
            reference,
            reference_scratch,
            shape: resident.shape,
            parts,
            _weights: buffer,
            base,
            residual,
            encoder,
            dit,
            weights_held: 0,
            steps_held: 0,
            _small_weights: None,
            _small_steps: None,
            _class_accounts: Vec::new(),
        };
        let (weights, small_weights) = weights_held.close();
        let (steps, small_steps) = steps_held.close();
        model.weights_held = span_held + weights;
        model.steps_held = steps;
        model._class_accounts = held::class_accounts(card, model.weights_held, steps);
        model._small_weights = small_weights;
        model._small_steps = small_steps;
        // the stop head's logits lie `stop_head.n()` apart a seat in a slot of [`STOP_LOGITS`]: go and stop first
        if !(2..=STOP_LOGITS).contains(&model.stop_head.n()) {
            return Err(invalid(format!(
                "a stop head of {} rows: its logits are go and stop within {STOP_LOGITS}",
                model.stop_head.n()
            )));
        }
        Ok(model)
    }

    /// **A cache pool of `blocks` blocks of 16 positions for both LMs** and a table of `table_len` entries: allocated
    /// whole, or under the one budget (`one_budget`) every layer's keys and values reserved with nothing mapped.
    ///
    /// # Errors
    /// The card's refusal.
    pub fn cache_pool(&self, blocks: usize, table_len: usize, one_budget: bool) -> R<CachePool> {
        cache_blocks_fit(blocks, self.shape.base_lm.kv_heads)?;
        let block_bytes =
            self.shape.base_lm.kv_heads * vk::CACHE_BLOCK as usize * vk::HEAD_WIDTH as usize * 2;
        let bytes = blocks.max(1) * block_bytes;
        let counts = [self.shape.base_lm.layers, self.shape.residual_lm.layers];
        let (mut maps, mut arena) = (Vec::new(), None);
        let layers = if one_budget {
            let mut stack = |layers: usize| -> R<Vec<[DeviceBuffer; 2]>> {
                (0..layers)
                    .map(|_| {
                        let mut half = || -> R<DeviceBuffer> {
                            let pool = crate::engine::reserve_pool(&self.card, bytes, block_bytes)?;
                            let view = pool.buffer();
                            maps.push(pool);
                            Ok(view)
                        };
                        Ok([half()?, half()?])
                    })
                    .collect()
            };
            [stack(counts[0])?, stack(counts[1])?]
        } else {
            let whole = self
                .card
                .alloc(2 * (counts[0] + counts[1]) * bytes)
                .map_err(fail)?;
            whole.fill(0).map_err(fail)?;
            let mut at = 0;
            let mut stack = |layers: usize| -> R<Vec<[DeviceBuffer; 2]>> {
                (0..layers)
                    .map(|_| {
                        let keys = whole.alias(at, bytes).map_err(fail)?;
                        let values = whole.alias(at + bytes, bytes).map_err(fail)?;
                        at += 2 * bytes;
                        Ok([keys, values])
                    })
                    .collect()
            };
            let layers = [stack(counts[0])?, stack(counts[1])?];
            arena = Some(whole);
            layers
        };
        Ok(CachePool {
            layers,
            maps,
            mapped: 0,
            blocks,
            block_bytes,
            _arena: arena,
            table: self.card.alloc(table_len.max(1) * 4).map_err(fail)?,
        })
    }

    /// **The schedules' time rows**: [`SCHEDULE_SLOTS`] slots of the most steps' rows.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn time_rows(&self) -> R<DeviceBuffer> {
        held::step_zeros(&self.card, self.shape.time_rows_bytes())
    }

    /// Scratch for passes of at most `rows` rows (an LM's prompt) and rounds of at most `seats` seats.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn scratch(&self, rows: usize, seats: usize) -> R<VoxScratch> {
        let d = &self.shape;
        let rows = rows.max(2 * seats * d.dit_segment()).max(1);
        let seats = seats.max(1);
        let width = d.base_lm.width.max(d.residual_lm.width).max(d.dit.width);
        let qkv = self
            .base
            .qkv_width()
            .max(self.residual.qkv_width())
            .max(self.dit.qkv_width())
            .max(self.encoder.qkv_width());
        let ffn = d
            .base_lm
            .ffn
            .max(d.residual_lm.ffn)
            .max(d.dit.ffn)
            .max(d.encoder.ffn);
        let a = |count: usize, bytes: usize| held::step_zeros(&self.card, count.max(1) * bytes);
        let positions = |length: usize| -> R<DeviceBuffer> {
            held::step_upload(
                &self.card,
                &words_bytes(
                    &(0..rows as u32)
                        .map(|r| r % length as u32)
                        .collect::<Vec<_>>(),
                ),
            )
        };
        let lm = d.base_lm.width;
        let local = d.dit.width;
        let patch = d.patch_values();
        let a = |count: usize, bytes: usize| -> R<DeviceBuffer> {
            let buffer = a(count, bytes)?;
            buffer.fill(0).map_err(fail)?;
            Ok(buffer)
        };
        Ok(VoxScratch {
            rows,
            seats,
            hidden: a(rows * width, 4)?,
            half: a(rows * ffn.max(width).max(2 * lm), 2)?,
            qkv: a(rows * qkv, 4)?,
            gate_up: a(rows * 2 * ffn, 4)?,
            branch: a(rows * width, 4)?,
            out: a(rows * width, 4)?,
            out_half: a(rows * width, 2)?,
            fused_in: a(rows * 2 * lm, 2)?,
            small: a(rows * width, 4)?,
            dit_positions: positions(d.dit_segment())?,
            enc_positions: positions(d.encoder_segment())?,
            lm_hidden: a(seats * lm, 4)?,
            res_hidden: a(seats * lm, 4)?,
            lm_half: a(seats * lm, 2)?,
            res_half: a(seats * lm, 2)?,
            mu_a: a(seats * local, 4)?,
            mu_b: a(seats * local, 4)?,
            previous: a(seats * patch, 4)?,
            cond: a(seats * d.patch_frames * local, 4)?,
            noise: a(seats * patch, 4)?,
            flow: a(seats * patch, 4)?,
            flow_rows: a(seats * d.patch_frames * local, 4)?,
            velocity: a(2 * seats * patch, 4)?,
            cfg: a(seats, 4)?,
            logits: a(seats * STOP_LOGITS, 4)?,
            embed: a(seats * lm, 4)?,
        })
    }

    /// The rows of a pass: `(position, place, first table entry, length)` each.
    pub(crate) fn pass_rows(&self, rows: &[(u32, u32, u32, u32)]) -> R<PassRows> {
        let column = |pick: fn(&(u32, u32, u32, u32)) -> u32| -> R<DeviceBuffer> {
            upload(
                &self.card,
                &words_bytes(&rows.iter().map(pick).collect::<Vec<_>>()),
            )
        };
        Ok(PassRows {
            positions: column(|r| r.0)?,
            places: column(|r| r.1)?,
            firsts: column(|r| r.2)?,
            lens: column(|r| r.3)?,
            tiles: None,
            m: rows.len(),
        })
    }

    /// **The rows of a prompt pass** ([`Self::pass_rows`]): each seat's rows consecutive and in ascending positions, its
    /// attention the tiles' ([`paged_flash::paged_flash_prompt_tiles_f16`]: half queries and probabilities on the matrix
    /// unit; a row's bits its own query's and its seat's keys', whatever tile or pass it sits in).
    ///
    /// # Errors
    /// A seat whose rows are not consecutive, or the card's refusal.
    pub(crate) fn prompt_pass_rows(&self, rows: &[(u32, u32, u32, u32)]) -> R<PassRows> {
        let firsts: Vec<u32> = rows.iter().map(|r| r.2).collect();
        let tiles = paged_flash::paged_flash_tiles(&firsts)
            .ok_or_else(|| invalid("a prompt pass whose seat's rows are not consecutive"))?;
        let words: Vec<u32> = tiles.iter().flatten().copied().collect();
        let mut pass = self.pass_rows(rows)?;
        pass.tiles = Some((
            upload(&self.card, &words_bytes(&words))?,
            word(tiles.len())?,
        ));
        Ok(pass)
    }

    /// **A product over `m` rows with its bias added once, whatever its encoding**: [`Self::product_leaving_bias`], then
    /// a step product's bias (which its kernel does not add) in place.
    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        stream: &Stream,
        product: &Product,
        x: u64,
        x_stride: usize,
        m: usize,
        residual: Option<u64>,
        out: u64,
        out_stride: usize,
    ) -> R<()> {
        self.product_leaving_bias(stream, product, x, x_stride, m, residual, out, out_stride)?;
        let left = product.bias_left();
        if left == 0 {
            return Ok(());
        }
        self.bias_act(
            stream,
            (out, out_stride),
            left,
            Activation::None,
            (out, 0, out_stride),
            product.n(),
            m,
        )
    }

    /// **A step product** of the plane at `at` (`k` columns, `n` rows) over `m` half rows of `x` into `out`, its sums
    /// written by `write`'s epilogue ([`StepWrite`]): the tile [`Kernels::step_tile`] picks, or the whole 128s wide and the
    /// tail on its own tile ([`wide_before_a_tail`]). Every tile and epilogue answers a row's bits whatever its launch holds.
    fn step_product(
        &self,
        stream: &Stream,
        (at, k, n, q4k): (u64, u32, u32, bool),
        x: u64,
        m: u32,
        out: u64,
        write: &StepWrite,
    ) -> R<()> {
        let rows = self.kernels.step_rows(q4k)?;
        if let Some(main) = wide_before_a_tail(rows.1, n, k, m, self.kernels.multiprocessors) {
            // the whole 128s wide, then the tail's rows (`f16` in) on their own tile
            self.step_product(stream, (at, k, n, q4k), x, main, out, write)?;
            let rows = u64::from(main);
            return self.step_product(
                stream,
                (at, k, n, q4k),
                x + rows * u64::from(k) * 2,
                m - main,
                out + rows * write.row_bytes(n),
                &write.past(rows),
            );
        }
        let tile = self.kernels.step_tile(rows, n, k, m);
        let config = if q4k {
            tile.q4k_launch_config(k, n, m)
        } else {
            tile.launch_config(k, n, m)
        };
        if let Some(index) = q8_gemm_f16::wrapping_index(k, n, m) {
            return Err(invalid(format!(
                "a step product of {m} tokens against {n} rows of {k}: its {index} passes 32 bits"
            )));
        }
        let function = self.kernels.step_kernel(q4k, tile, write.epilogue())?;
        let mut args = vec![Arg::U64(at), Arg::U64(x), Arg::U64(out)];
        if let StepWrite::RopeStore(rope) = write {
            args.extend([
                Arg::U64(rope.rope),
                Arg::U64(rope.positions),
                Arg::U64(rope.places),
                Arg::U64(rope.keys),
                Arg::U64(rope.values),
            ]);
        }
        args.extend([Arg::U32(k), Arg::U32(n), Arg::U32(m)]);
        if let StepWrite::RopeStore(rope) = write {
            args.extend([Arg::U32(rope.q_heads), Arg::U32(rope.kv_heads)]);
        }
        launch(function, config, &args, stream)
    }

    /// **A product over `m` rows**: `x` half rows of `k` (a step or half product) or `f32` rows `x_stride` apart (the row
    /// product), into `out` (`f32`; `out_stride` floats a row for the row product, `n` for the others). The row product
    /// adds its bias and `residual`; the half product its bias; a step product's bias is left to the caller
    /// ([`Product::bias_left`]), who adds it in its own activation.
    #[allow(clippy::too_many_arguments)]
    fn product_leaving_bias(
        &self,
        stream: &Stream,
        product: &Product,
        x: u64,
        x_stride: usize,
        m: usize,
        residual: Option<u64>,
        out: u64,
        out_stride: usize,
    ) -> R<()> {
        let (k, n, m32) = (word(product.k())?, word(product.n())?, word(m)?);
        match product {
            Product::Step { at, q4k, .. } => {
                if residual.is_some() || out_stride != product.n() {
                    return Err(invalid("a step product writes dense rows of its own"));
                }
                self.step_product(stream, (*at, k, n, *q4k), x, m32, out, &StepWrite::Store)
            }
            Product::Half { tiles, bias, .. } => {
                if residual.is_some() || out_stride != product.n() {
                    return Err(invalid("a half product writes dense rows of its own"));
                }
                let flags = if bias.is_some() {
                    f16_gemm::FLAG_BIAS
                } else {
                    0
                };
                let args = [
                    Arg::Ptr(tiles),
                    Arg::U64(x),
                    Arg::U64(product.bias()),
                    Arg::U64(out),
                    Arg::U32(k),
                    Arg::U32(n),
                    Arg::U32(m32),
                    Arg::U32(flags),
                    Arg::U32(n),
                    Arg::U32(0),
                ];
                if let Some((groups, config)) = f16_gemm::f16_matvec_launch_config(k, n, m32) {
                    let function = match groups {
                        1 => &self.kernels.half_matvec[0],
                        2 => &self.kernels.half_matvec[1],
                        _ => &self.kernels.half_matvec[2],
                    };
                    launch(function, Some(config), &args, stream)
                } else {
                    launch(
                        &self.kernels.half,
                        f16_gemm::f16_gemm_launch_config(k, n, m32),
                        &args,
                        stream,
                    )
                }
            }
            Product::Rows { values, .. } => {
                let args = [
                    Arg::U64(x),
                    Arg::Ptr(values),
                    Arg::U64(product.bias()),
                    Arg::U64(residual.unwrap_or(0)),
                    Arg::U64(out),
                    Arg::U32(k),
                    Arg::U32(n),
                    Arg::U32(m32),
                    Arg::U32(word(x_stride)?),
                    Arg::U32(word(out_stride)?),
                    Arg::U32(u32::from(vk::rows_first(n, k, m32))),
                ];
                // a deep product on the block-tiled kernel, the same bits
                if k >= vk::TILED_FROM_K {
                    launch(
                        &self.kernels.rows_tiled,
                        vk::rows_tiled_launch(n, k, m32),
                        &args,
                        stream,
                    )
                } else {
                    launch(
                        &self.kernels.rows,
                        vk::rows_launch(n, k, m32),
                        &args,
                        stream,
                    )
                }
            }
        }
    }

    /// `y = act(x + bias)` over `m` rows of `cols` into `out_f32` and/or `out_half` (0: not written).
    #[allow(clippy::too_many_arguments)]
    fn bias_act(
        &self,
        stream: &Stream,
        (x, x_stride): (u64, usize),
        bias: u64,
        act: Activation,
        (out_f32, out_half, out_stride): (u64, u64, usize),
        cols: usize,
        m: usize,
    ) -> R<()> {
        launch(
            &self.kernels.bias_act,
            vk::flat_launch(word(m * cols)?),
            &[
                Arg::U64(x),
                Arg::U64(bias),
                Arg::U64(out_f32),
                Arg::U64(out_half),
                Arg::U32(word(cols)?),
                Arg::U32(word(m)?),
                Arg::U32(word(x_stride)?),
                Arg::U32(word(out_stride)?),
                Arg::U32(act as u32),
                f(self.shape.fsq_scale),
            ],
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn add_rms(
        &self,
        stream: &Stream,
        x: u64,
        add: u64,
        gain: &DeviceBuffer,
        (out_f32, out_half): (u64, u64),
        m: usize,
        width: usize,
        eps: f32,
    ) -> R<()> {
        launch(
            &self.kernels.add_rms,
            Some(LaunchConfig {
                grid: [word(m)?, 1, 1],
                block: [256, 1, 1],
                dynamic_shared_bytes: 0,
            }),
            &[
                Arg::U64(x),
                Arg::U64(add),
                Arg::Ptr(gain),
                Arg::U64(out_f32),
                Arg::U64(out_half),
                Arg::U32(word(width)?),
                f(eps),
            ],
            stream,
        )
    }

    /// `rows` rows of `width` regrouped ([`vk::vox_regroup`]).
    #[allow(clippy::too_many_arguments)]
    fn regroup(
        &self,
        stream: &Stream,
        src: u64,
        dst: u64,
        width: usize,
        rows: usize,
        (src_seg, src_from): (usize, usize),
        (dst_seg, dst_from): (usize, usize),
        per: usize,
    ) -> R<()> {
        launch(
            &self.kernels.regroup,
            vk::flat_launch(word(rows * width)?),
            &[
                Arg::U64(src),
                Arg::U64(dst),
                Arg::U32(word(width)?),
                Arg::U32(word(rows)?),
                Arg::U32(word(src_seg)?),
                Arg::U32(word(src_from)?),
                Arg::U32(word(dst_seg)?),
                Arg::U32(word(dst_from)?),
                Arg::U32(word(per)?),
            ],
            stream,
        )
    }

    /// **One stack's pass** over `m` rows of `scratch.hidden` (its residual stream, updated in place), the final norm
    /// into `out_f32` and as half into `out_half` (either 0: not written).
    fn run_stack(
        &self,
        stream: &Stream,
        stack: &Stack,
        scratch: &VoxScratch,
        m: usize,
        mixing: &Mixing<'_>,
        (out_f32, out_half): (u64, u64),
    ) -> R<()> {
        let d = &stack.shape;
        if m > scratch.rows {
            return Err(invalid("a pass past its scratch"));
        }
        let (width, qkv_width) = (d.width, stack.qkv_width());
        let scale = 1.0 / (vk::HEAD_WIDTH as f32).sqrt();
        let (h, half, branch) = (
            scratch.hidden.address(),
            scratch.half.address(),
            scratch.branch.address(),
        );
        for (index, layer) in stack.layers.iter().enumerate() {
            let add = if index == 0 { 0 } else { branch };
            self.add_rms(stream, h, add, &layer.attn_norm, (0, half), m, width, d.eps)?;
            let (rope, positions, places, keys, values) = match mixing {
                Mixing::Cache { rows, pool, which } => {
                    let [keys, values] = &pool.layers[*which][index];
                    (
                        d.rope,
                        &rows.positions,
                        rows.places.address(),
                        keys.address(),
                        values.address(),
                    )
                }
                Mixing::Segments { positions, .. } => (d.rope, *positions, 0, 0, 0),
            };
            let rope = if rope { self.rope.address() } else { 0 };
            if let Some((at, q4k)) = fused_step(&layer.qkv, qkv_width, vk::HEAD_WIDTH as usize) {
                // the product's epilogue rotates and stores (`vox_rope_store`'s instructions, its bits)
                let write = StepWrite::RopeStore(RopeWrite {
                    rope,
                    positions: positions.address(),
                    places,
                    keys,
                    values,
                    q_heads: word(d.heads)?,
                    kv_heads: word(d.kv_heads)?,
                });
                let (k, n) = (word(layer.qkv.k())?, word(qkv_width)?);
                self.step_product(
                    stream,
                    (at, k, n, q4k),
                    half,
                    word(m)?,
                    scratch.qkv.address(),
                    &write,
                )?;
            } else {
                self.product(
                    stream,
                    &layer.qkv,
                    half,
                    width,
                    m,
                    None,
                    scratch.qkv.address(),
                    qkv_width,
                )?;
                launch(
                    &self.kernels.rope_store,
                    vk::rope_store_launch(word(m)?, word(d.heads)?, word(d.kv_heads)?),
                    &[
                        Arg::Ptr(&scratch.qkv),
                        Arg::U64(rope),
                        Arg::Ptr(positions),
                        Arg::U64(places),
                        Arg::U64(keys),
                        Arg::U64(values),
                        Arg::U32(word(d.heads)?),
                        Arg::U32(word(d.kv_heads)?),
                        Arg::U32(word(qkv_width)?),
                        Arg::U32(word(m)?),
                    ],
                    stream,
                )?;
            }
            match mixing {
                Mixing::Cache { rows, pool, .. } => match &rows.tiles {
                    Some((tiles, count)) => launch(
                        &self.kernels.prompt_attend,
                        paged_flash::paged_flash_tiles_launch_config(*count, word(d.heads)?),
                        &[
                            Arg::Ptr(&scratch.qkv),
                            Arg::U64(keys),
                            Arg::U64(values),
                            Arg::Ptr(&pool.table),
                            Arg::Ptr(&rows.lens),
                            Arg::U64(half),
                            Arg::Ptr(&rows.firsts),
                            Arg::Ptr(tiles),
                            Arg::U32(word(d.heads)?),
                            Arg::U32(word(d.kv_heads)?),
                            Arg::U32(word(qkv_width)?),
                            f(scale),
                        ],
                        stream,
                    )?,
                    None => launch(
                        &self.kernels.cache_attend,
                        vk::cache_attend_launch(word(m)?, word(d.heads)?),
                        &[
                            Arg::Ptr(&scratch.qkv),
                            Arg::U64(keys),
                            Arg::U64(values),
                            Arg::Ptr(&pool.table),
                            Arg::Ptr(&rows.firsts),
                            Arg::Ptr(&rows.lens),
                            Arg::U64(half),
                            Arg::U32(word(d.heads)?),
                            Arg::U32(word(d.kv_heads)?),
                            Arg::U32(word(qkv_width)?),
                            f(scale),
                        ],
                        stream,
                    )?,
                },
                Mixing::Segments { length, .. } => launch(
                    &self.kernels.segment_attend,
                    Some(LaunchConfig {
                        grid: [word(m)?, word(d.heads)?, 1],
                        block: [32, 1, 1],
                        dynamic_shared_bytes: 0,
                    }),
                    &[
                        Arg::Ptr(&scratch.qkv),
                        Arg::U64(half),
                        Arg::U32(word(d.heads)?),
                        Arg::U32(word(d.kv_heads)?),
                        Arg::U32(word(qkv_width)?),
                        Arg::U32(word(*length)?),
                        f(scale),
                    ],
                    stream,
                )?,
            }
            let q_width = d.heads * vk::HEAD_WIDTH as usize;
            self.product(stream, &layer.o, half, q_width, m, None, branch, width)?;
            self.add_rms(
                stream,
                h,
                branch,
                &layer.ffn_norm,
                (0, half),
                m,
                width,
                d.eps,
            )?;
            let down_in = if let Some((at, q4k)) = fused_step(&layer.gate_up, 2 * d.ffn, 64) {
                // the product's epilogue writes silu(gate) up as the down product's half operand (`vox_silu_gate`'s
                // bits), beside the operand it reads
                let (k, n) = (word(layer.gate_up.k())?, word(2 * d.ffn)?);
                let gated = scratch.gate_up.address();
                self.step_product(
                    stream,
                    (at, k, n, q4k),
                    half,
                    word(m)?,
                    gated,
                    &StepWrite::SiluGate,
                )?;
                gated
            } else {
                self.product(
                    stream,
                    &layer.gate_up,
                    half,
                    width,
                    m,
                    None,
                    scratch.gate_up.address(),
                    2 * d.ffn,
                )?;
                launch(
                    &self.kernels.silu_gate,
                    vk::flat_launch(word(m * d.ffn)?),
                    &[
                        Arg::Ptr(&scratch.gate_up),
                        Arg::U64(half),
                        Arg::U32(word(d.ffn)?),
                        Arg::U32(word(m)?),
                    ],
                    stream,
                )?;
                half
            };
            self.product(stream, &layer.down, down_in, d.ffn, m, None, branch, width)?;
        }
        self.add_rms(
            stream,
            h,
            branch,
            &stack.output_norm,
            (out_f32, out_half),
            m,
            width,
            d.eps,
        )
    }

    /// The token table's rows of `ids` into `out` (`[m][width]`, `f32`).
    fn embed_ids(&self, stream: &Stream, ids: &DeviceBuffer, m: usize, out: u64) -> R<()> {
        let width = self.shape.base_lm.width;
        launch(
            &self.kernels.embed,
            vk::flat_launch(word(m * width)?),
            &[
                Arg::Ptr(ids),
                Arg::U64(self.embed),
                Arg::U64(out),
                Arg::U32(word(width)?),
                Arg::U32(word(m)?),
            ],
            stream,
        )
    }

    /// FSQ of `m` half rows (`x_half`) into `lm_out` (`f32`, the next patch's conditioning row) and as half into the
    /// fusion's input rows (`fused`, `2 width` a row).
    fn fsq(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        x_half: u64,
        m: usize,
        lm_out: u64,
        fused: u64,
    ) -> R<()> {
        let (latent, width) = (self.fsq_in.n(), self.shape.base_lm.width);
        self.product_leaving_bias(
            stream,
            &self.fsq_in,
            x_half,
            width,
            m,
            None,
            scratch.small.address(),
            latent,
        )?;
        let codes = scratch.half.address();
        self.bias_act(
            stream,
            (scratch.small.address(), latent),
            self.fsq_in.bias_left(),
            Activation::Fsq,
            (0, codes, latent),
            latent,
            m,
        )?;
        self.product_leaving_bias(
            stream,
            &self.fsq_out,
            codes,
            latent,
            m,
            None,
            scratch.out.address(),
            width,
        )?;
        self.bias_act(
            stream,
            (scratch.out.address(), width),
            self.fsq_out.bias_left(),
            Activation::None,
            (lm_out, 0, width),
            width,
            m,
        )?;
        self.bias_act(
            stream,
            (lm_out, width),
            0,
            Activation::None,
            (0, fused, 2 * width),
            width,
            m,
        )
    }

    /// **A prompt on the card**: its positions' token ids (an audio position's 0), its latent patches (frame-major) and
    /// its audio positions with the patch each names.
    ///
    /// # Errors
    /// A patch past the latents, latents not whole patches, or the card's refusal.
    pub(crate) fn prompt_rows(&self, positions: &[Position], latents: &[f32]) -> R<PromptRows> {
        let width = self.shape.patch_values();
        if positions.is_empty() || !latents.len().is_multiple_of(width) {
            return Err(invalid("an empty prompt or latents not whole patches"));
        }
        let patches = latents.len() / width;
        let mut ids = Vec::with_capacity(positions.len());
        let (mut audio_rows, mut audio_patches) = (Vec::new(), Vec::new());
        for (row, position) in positions.iter().enumerate() {
            match *position {
                Position::Text(id) => {
                    if id as usize >= self.shape.vocab {
                        return Err(invalid(format!("token {id} is past the vocabulary")));
                    }
                    ids.push(id);
                }
                Position::Audio(patch) => {
                    if patch as usize >= patches {
                        return Err(invalid(format!(
                            "audio patch {patch} is past the prompt's {patches}"
                        )));
                    }
                    ids.push(0);
                    audio_rows.push(word(row)?);
                    audio_patches.push(patch);
                }
            }
        }
        let some = |bytes: Vec<u8>| -> R<Option<DeviceBuffer>> {
            if bytes.is_empty() {
                Ok(None)
            } else {
                upload(&self.card, &bytes).map(Some)
            }
        };
        Ok(PromptRows {
            ids: upload(&self.card, &words_bytes(&ids))?,
            latents: some(floats_bytes(latents))?,
            patches,
            audio: audio_rows.len(),
            audio_rows: some(words_bytes(&audio_rows))?,
            audio_patches: some(words_bytes(&audio_patches))?,
            m: positions.len(),
        })
    }

    /// `rows` rows of `width` floats moved by [`vk::vox_move_rows`] (`from`, `to` 0: row `r`).
    #[allow(clippy::too_many_arguments)]
    fn move_rows(
        &self,
        stream: &Stream,
        (src, from, src_stride): (u64, u64, usize),
        (dst, to, dst_stride): (u64, u64, usize),
        width: usize,
        rows: usize,
        half: bool,
    ) -> R<()> {
        launch(
            &self.kernels.move_rows,
            vk::flat_launch(word(rows * width)?),
            &[
                Arg::U64(src),
                Arg::U64(dst),
                Arg::U64(from),
                Arg::U64(to),
                Arg::U32(word(width)?),
                Arg::U32(word(rows)?),
                Arg::U32(word(src_stride)?),
                Arg::U32(word(dst_stride)?),
                Arg::U32(u32::from(half)),
            ],
            stream,
        )
    }

    /// **LocEnc of `count` patches** (`latents`, `[patch][frame][latent]`) into `out` (`[patch][base width]`, `f32`): each
    /// patch's segment `[cls, in_proj(frames)]`, the encoder, its first row through `enc_to_lm`.
    fn encode_patches(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        latents: u64,
        count: usize,
        out: u64,
    ) -> R<()> {
        let d = &self.shape;
        let (enc, latent, frames) = (d.encoder.width, d.latent_width, d.patch_frames);
        let segment = d.encoder_segment();
        if segment * count > scratch.rows {
            return Err(invalid("patches past the scratch's rows"));
        }
        let small = scratch.small.address();
        self.product(
            stream,
            &self.enc_in,
            latents,
            latent,
            frames * count,
            None,
            small,
            enc,
        )?;
        let h = scratch.hidden.address();
        self.regroup(
            stream,
            self.cls.address(),
            h,
            enc,
            count,
            (0, 0),
            (segment, 0),
            1,
        )?;
        self.regroup(
            stream,
            small,
            h,
            enc,
            frames * count,
            (frames, 0),
            (segment, 1),
            frames,
        )?;
        let mixing = Mixing::Segments {
            length: segment,
            positions: &scratch.enc_positions,
        };
        self.run_stack(
            stream,
            &self.encoder,
            scratch,
            segment * count,
            &mixing,
            (scratch.out.address(), 0),
        )?;
        self.regroup(
            stream,
            scratch.out.address(),
            small,
            enc,
            count,
            (segment, 0),
            (1, 0),
            1,
        )?;
        self.bias_act(
            stream,
            (small, enc),
            0,
            Activation::None,
            (0, scratch.out_half.address(), enc),
            enc,
            count,
        )?;
        self.product(
            stream,
            &self.enc_to_lm,
            scratch.out_half.address(),
            enc,
            count,
            None,
            out,
            d.base_lm.width,
        )
    }

    /// **A prompt pass of one or more seats** (`prompt`, `rows` its pass; each row names its own seat's position, cache
    /// place, table and causal bound, so a row's bits are its own whatever stands beside it): a text position its token's
    /// row, an audio position its patch through LocEnc; the base LM, FSQ of its audio positions' rows; the fusion
    /// `[lm | embed]` (a text position's embed half zero) and the residual LM. Each seat whose prompt ends in the pass
    /// (`ends`) has its record of `states` take both LMs' rows of its last position, its previous patch (the last
    /// position's, zeros after text) and a fresh decoder (every context zero).
    ///
    /// # Errors
    /// A prompt past the scratch, an end past the pass or the records, or the card's refusal.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        (states, ends): (&SeatStates, &[PromptEnd]),
        prompt: &PromptRows,
        rows: &PassRows,
        pool: &CachePool,
    ) -> R<()> {
        let (m, width, patch) = (rows.m, self.shape.base_lm.width, self.shape.patch_values());
        if m != prompt.m
            || m > scratch.rows
            || ends.iter().any(|end| {
                end.row >= m
                    || end.record >= states.slots
                    || end.patch.is_some_and(|at| at as usize >= prompt.patches)
            })
        {
            return Err(invalid(
                "a prompt of another length, past its scratch, or an end past the pass or the records",
            ));
        }
        let parts = self.state_parts();
        let record = |slot: usize, part: usize| {
            states.buffer.address() + ((slot * parts.floats + part) * 4) as u64
        };
        let address =
            |buffer: &Option<DeviceBuffer>| buffer.as_ref().map_or(0, DeviceBuffer::address);
        let (h, fused) = (scratch.hidden.address(), scratch.fused_in.address());
        let (audio_rows, audio_patches) =
            (address(&prompt.audio_rows), address(&prompt.audio_patches));
        // the patches' embeddings first (LocEnc runs over the scratch), held in the fusion's embed half
        scratch
            .fused_in
            .view(0, m * 2 * width * 2)
            .map_err(fail)?
            .fill_async(0, stream)
            .map_err(fail)?;
        if prompt.audio > 0 {
            let embeds = scratch.gate_up.address();
            self.encode_patches(
                stream,
                scratch,
                address(&prompt.latents),
                prompt.patches,
                embeds,
            )?;
            let half_offset = (width * 2) as u64;
            self.move_rows(
                stream,
                (embeds, audio_patches, width),
                (fused + half_offset, audio_rows, 2 * width),
                width,
                prompt.audio,
                true,
            )?;
            self.embed_ids(stream, &prompt.ids, m, h)?;
            self.move_rows(
                stream,
                (embeds, audio_patches, width),
                (h, audio_rows, width),
                width,
                prompt.audio,
                false,
            )?;
        } else {
            self.embed_ids(stream, &prompt.ids, m, h)?;
        }
        let lm = scratch.gate_up.address();
        self.run_stack(
            stream,
            &self.base,
            scratch,
            m,
            &Mixing::Cache {
                rows,
                pool,
                which: 0,
            },
            (lm, scratch.out_half.address()),
        )?;
        if prompt.audio > 0 {
            let quantized = scratch.qkv.address();
            self.fsq(
                stream,
                scratch,
                scratch.out_half.address(),
                m,
                quantized,
                fused,
            )?;
            self.move_rows(
                stream,
                (quantized, audio_rows, width),
                (lm, audio_rows, width),
                width,
                prompt.audio,
                false,
            )?;
        }
        let last = |end: &PromptEnd| (end.row * width * 4) as u64;
        for end in ends {
            self.move_rows(
                stream,
                (lm + last(end), 0, width),
                (record(end.record, parts.lm), 0, width),
                width,
                1,
                false,
            )?;
        }
        self.bias_act(
            stream,
            (lm, width),
            0,
            Activation::None,
            (0, fused, 2 * width),
            width,
            m,
        )?;
        self.product(stream, &self.fusion, fused, 2 * width, m, None, h, width)?;
        let out = scratch.out.address();
        self.run_stack(
            stream,
            &self.residual,
            scratch,
            m,
            &Mixing::Cache {
                rows,
                pool,
                which: 1,
            },
            (out, 0),
        )?;
        for end in ends {
            self.move_rows(
                stream,
                (out + last(end), 0, width),
                (record(end.record, parts.residual), 0, width),
                width,
                1,
                false,
            )?;
            let at = end.record * parts.floats * 4;
            states
                .buffer
                .view(at + parts.contexts * 4, self.vae.record * 4)
                .map_err(fail)?
                .fill_async(0, stream)
                .map_err(fail)?;
            match end.patch {
                Some(from) => {
                    let source = address(&prompt.latents) + (from as usize * patch * 4) as u64;
                    self.move_rows(
                        stream,
                        (source, 0, patch),
                        (record(end.record, parts.previous), 0, patch),
                        patch,
                        1,
                        false,
                    )?;
                }
                None => states
                    .buffer
                    .view(at + parts.previous * 4, patch * 4)
                    .map_err(fail)?
                    .fill_async(0, stream)
                    .map_err(fail)?,
            }
        }
        Ok(())
    }

    /// **The LMs' step of `m` seats** (seat `s` row `s` of `rows`), each fed its patch's embedding (`scratch.embed`,
    /// `[seat][width]`): the base LM, FSQ into `scratch.lm_hidden`, the fusion `[lm | embed]`, the residual LM into
    /// `scratch.res_hidden`.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn step_lms(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        rows: &PassRows,
        pool: &CachePool,
    ) -> R<()> {
        let (m, width) = (rows.m, self.shape.base_lm.width);
        let h = scratch.hidden.address();
        self.regroup(
            stream,
            scratch.embed.address(),
            h,
            width,
            m,
            (0, 0),
            (0, 0),
            m,
        )?;
        self.run_stack(
            stream,
            &self.base,
            scratch,
            m,
            &Mixing::Cache {
                rows,
                pool,
                which: 0,
            },
            (0, scratch.out_half.address()),
        )?;
        let fused = scratch.fused_in.address();
        self.fsq(
            stream,
            scratch,
            scratch.out_half.address(),
            m,
            scratch.lm_hidden.address(),
            fused,
        )?;
        self.bias_act(
            stream,
            (scratch.embed.address(), width),
            0,
            Activation::None,
            (0, fused + (width * 2) as u64, 2 * width),
            width,
            m,
        )?;
        self.product(stream, &self.fusion, fused, 2 * width, m, None, h, width)?;
        self.run_stack(
            stream,
            &self.residual,
            scratch,
            m,
            &Mixing::Cache {
                rows,
                pool,
                which: 1,
            },
            (scratch.res_hidden.address(), 0),
        )
    }

    /// **A schedule's time rows**: `time_mlp(sinusoid(t))` of each step plus `delta_time_mlp(sinusoid(0))`, computed on
    /// the card once a schedule.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn schedule_rows(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        steps: &[tenta_tts::voxcpm2::flow::EulerStep],
        rows: DeviceBuffer,
    ) -> R<ScheduleRows> {
        use tenta_tts::voxcpm2::tables::time_sinusoid;
        let local = self.shape.dit.width;
        let count = steps.len() + 1;
        if count > scratch.rows || count * local * 4 > rows.len() {
            return Err(invalid("a schedule past the scratch or its slot"));
        }
        let mut sinusoids: Vec<f32> = steps
            .iter()
            .flat_map(|step| time_sinusoid(step.t, local))
            .collect();
        sinusoids.extend(time_sinusoid(0.0, local));
        // the sinusoids are written into the scratch's residual stream once the stream holds no pass
        stream.synchronize().map_err(fail)?;
        scratch
            .hidden
            .view(0, sinusoids.len() * 4)
            .map_err(fail)?
            .write(&floats_bytes(&sinusoids))
            .map_err(fail)?;
        let input = scratch.hidden.address();
        let (half, hidden_half, small) = (
            scratch.half.address(),
            scratch.out_half.address(),
            scratch.small.address(),
        );
        self.bias_act(
            stream,
            (input, local),
            0,
            Activation::None,
            (0, half, local),
            local,
            count,
        )?;
        let mlp = |pair: &[Product; 2], at: usize, m: usize| -> R<()> {
            let x = half + (at * local * 2) as u64;
            let out = rows.address() + (at * local * 4) as u64;
            self.product_leaving_bias(stream, &pair[0], x, local, m, None, small, pair[0].n())?;
            self.bias_act(
                stream,
                (small, pair[0].n()),
                pair[0].bias_left(),
                Activation::Silu,
                (0, hidden_half, pair[0].n()),
                pair[0].n(),
                m,
            )?;
            self.product_leaving_bias(
                stream,
                &pair[1],
                hidden_half,
                pair[0].n(),
                m,
                None,
                out,
                local,
            )?;
            self.bias_act(
                stream,
                (out, local),
                pair[1].bias_left(),
                Activation::None,
                (out, 0, local),
                local,
                m,
            )
        };
        mlp(&self.time_mlp, 0, steps.len())?;
        mlp(&self.dt_mlp, steps.len(), 1)?;
        let delta = rows.address() + (steps.len() * local * 4) as u64;
        self.bias_act(
            stream,
            (rows.address(), local),
            delta,
            Activation::None,
            (rows.address(), 0, local),
            local,
            steps.len(),
        )?;
        stream.synchronize().map_err(fail)?;
        Ok(ScheduleRows {
            rows,
            steps: steps.iter().map(|s| (s.dt, s.guided)).collect(),
        })
    }

    /// **The patch of `seats` seats**, every seat's flow from its noise (`scratch.noise`, `[seat][frame][latent]`) to its
    /// latents (`scratch.flow`), its CFG weight `scratch.cfg[seat]`, conditioned on `scratch.lm_hidden`, `scratch.res_hidden`
    /// and `scratch.previous`; the stop head's logits into `scratch.logits` (`[seat][32]`, go and stop first).
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn patch_round(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        seats: usize,
        schedule: &ScheduleRows,
    ) -> R<()> {
        let d = &self.shape;
        let (lm, local, latent, frames) =
            (d.base_lm.width, d.dit.width, d.latent_width, d.patch_frames);
        let segment = d.dit_segment();
        if seats > scratch.seats || 2 * seats * segment > scratch.rows {
            return Err(invalid("a round past its scratch"));
        }
        let (lm_half, res_half) = (scratch.lm_half.address(), scratch.res_half.address());
        self.bias_act(
            stream,
            (scratch.lm_hidden.address(), lm),
            0,
            Activation::None,
            (0, lm_half, lm),
            lm,
            seats,
        )?;
        self.bias_act(
            stream,
            (scratch.res_hidden.address(), lm),
            0,
            Activation::None,
            (0, res_half, lm),
            lm,
            seats,
        )?;
        self.product(
            stream,
            &self.lm_to_dit,
            lm_half,
            lm,
            seats,
            None,
            scratch.mu_a.address(),
            local,
        )?;
        self.product(
            stream,
            &self.res_to_dit,
            res_half,
            lm,
            seats,
            None,
            scratch.mu_b.address(),
            local,
        )?;
        self.product(
            stream,
            &self.dit_cond,
            scratch.previous.address(),
            latent,
            frames * seats,
            None,
            scratch.cond.address(),
            local,
        )?;
        // the stop head on the row that conditions this patch
        let small = scratch.small.address();
        self.product_leaving_bias(stream, &self.stop_proj, lm_half, lm, seats, None, small, lm)?;
        self.bias_act(
            stream,
            (small, lm),
            self.stop_proj.bias_left(),
            Activation::Silu,
            (0, scratch.half.address(), lm),
            lm,
            seats,
        )?;
        self.product(
            stream,
            &self.stop_head,
            scratch.half.address(),
            lm,
            seats,
            None,
            scratch.logits.address(),
            self.stop_head.n(),
        )?;
        let rows = 2 * seats * segment;
        let x_rows = 2 * seats * frames;
        self.regroup(
            stream,
            scratch.noise.address(),
            scratch.flow.address(),
            latent,
            frames * seats,
            (0, 0),
            (0, 0),
            frames * seats,
        )?;
        for (index, &(dt, guided)) in schedule.steps.iter().enumerate() {
            if !guided {
                continue;
            }
            self.product(
                stream,
                &self.dit_in,
                scratch.flow.address(),
                latent,
                frames * seats,
                None,
                scratch.flow_rows.address(),
                local,
            )?;
            launch(
                &self.kernels.dit_tokens,
                vk::flat_launch(word(rows * local)?),
                &[
                    Arg::Ptr(&scratch.mu_a),
                    Arg::Ptr(&scratch.mu_b),
                    Arg::U64(schedule.rows.address() + (index * local * 4) as u64),
                    Arg::Ptr(&scratch.cond),
                    Arg::Ptr(&scratch.flow_rows),
                    Arg::Ptr(&scratch.hidden),
                    Arg::U32(word(local)?),
                    Arg::U32(word(frames)?),
                    Arg::U32(word(seats)?),
                ],
                stream,
            )?;
            let mixing = Mixing::Segments {
                length: segment,
                positions: &scratch.dit_positions,
            };
            self.run_stack(
                stream,
                &self.dit,
                scratch,
                rows,
                &mixing,
                (scratch.out.address(), 0),
            )?;
            self.regroup(
                stream,
                scratch.out.address(),
                small,
                local,
                x_rows,
                (segment, segment - frames),
                (frames, 0),
                frames,
            )?;
            self.bias_act(
                stream,
                (small, local),
                0,
                Activation::None,
                (0, scratch.out_half.address(), local),
                local,
                x_rows,
            )?;
            let velocity = scratch.velocity.address();
            self.product_leaving_bias(
                stream,
                &self.dit_out,
                scratch.out_half.address(),
                local,
                x_rows,
                None,
                velocity,
                latent,
            )?;
            self.bias_act(
                stream,
                (velocity, latent),
                self.dit_out.bias_left(),
                Activation::None,
                (velocity, 0, latent),
                latent,
                x_rows,
            )?;
            launch(
                &self.kernels.cfg_euler,
                Some(LaunchConfig {
                    grid: [word(seats)?, 1, 1],
                    block: [vk::PATCH_ELEMENTS, 1, 1],
                    dynamic_shared_bytes: 0,
                }),
                &[
                    Arg::Ptr(&scratch.velocity),
                    Arg::Ptr(&scratch.flow),
                    Arg::Ptr(&scratch.cfg),
                    f(dt),
                ],
                stream,
            )?;
        }
        Ok(())
    }

    /// A record's parts.
    pub(crate) const fn state_parts(&self) -> StateParts {
        self.parts
    }

    /// `slots` records, every one zero.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn seat_states(&self, slots: usize) -> R<SeatStates> {
        let buffer = self
            .card
            .alloc(slots.max(1) * self.state_parts().floats * 4)
            .map_err(fail)?;
        buffer.fill(0).map_err(fail)?;
        Ok(SeatStates { buffer, slots })
    }

    /// The slots of a round's rows on the card.
    ///
    /// # Errors
    /// A slot past `states` or named twice, or the card's refusal.
    pub(crate) fn slots(&self, states: &SeatStates, slots: &[u32]) -> R<Slots> {
        Slots::admit(slots, states.slots)?;
        Ok(Slots {
            slots: upload(&self.card, &words_bytes(slots))?,
            limit: states.slots,
            m: slots.len(),
        })
    }

    /// The part `(at, width)` of each round row's record into `dst` (`[row][width]`).
    fn gather(
        &self,
        stream: &Stream,
        states: &SeatStates,
        slots: &Slots,
        (at, width): (usize, usize),
        dst: u64,
    ) -> R<()> {
        let floats = self.state_parts().floats;
        let src = states.buffer.address() + (at * 4) as u64;
        self.move_rows(
            stream,
            (src, slots.slots.address(), floats),
            (dst, 0, width),
            width,
            slots.m,
            false,
        )
    }

    /// `src` (`[row][width]`) into the part `(at, width)` of each round row's record.
    fn scatter(
        &self,
        stream: &Stream,
        src: u64,
        states: &SeatStates,
        slots: &Slots,
        (at, width): (usize, usize),
    ) -> R<()> {
        let floats = self.state_parts().floats;
        let dst = states.buffer.address() + (at * 4) as u64;
        self.move_rows(
            stream,
            (src, 0, width),
            (dst, slots.slots.address(), floats),
            width,
            slots.m,
            false,
        )
    }

    /// **The patch of a round's seats** (`slots`, the records they read and write): each seat's flow from its noise
    /// (`scratch.noise`, row `r` the seat of `slots[r]`) with its CFG weight (`scratch.cfg`), conditioned on its
    /// record's LM rows and previous patch; the stop head's logits into `scratch.logits`, the latents into
    /// `scratch.flow` and the samples into `vae.samples`; the record keeps the patch and its decoder's contexts.
    ///
    /// # Errors
    /// A round past its scratch, or the card's refusal.
    pub(crate) fn patch(
        &self,
        stream: &Stream,
        (scratch, vae): (&VoxScratch, &VaeScratch),
        states: &SeatStates,
        slots: &Slots,
        schedule: &ScheduleRows,
    ) -> R<()> {
        let (m, parts) = (slots.m, self.state_parts());
        let (patch, width, record) = (
            self.shape.patch_values(),
            self.shape.base_lm.width,
            self.vae.record,
        );
        if m > vae.seats {
            return Err(invalid("a round past its decoder's scratch"));
        }
        self.gather(
            stream,
            states,
            slots,
            (parts.previous, patch),
            scratch.previous.address(),
        )?;
        self.gather(
            stream,
            states,
            slots,
            (parts.lm, width),
            scratch.lm_hidden.address(),
        )?;
        self.gather(
            stream,
            states,
            slots,
            (parts.residual, width),
            scratch.res_hidden.address(),
        )?;
        self.gather(
            stream,
            states,
            slots,
            (parts.contexts, record),
            vae.records.address(),
        )?;
        self.patch_round(stream, scratch, m, schedule)?;
        self.decode(stream, vae, scratch.flow.address(), m)?;
        self.scatter(
            stream,
            vae.records.address(),
            states,
            slots,
            (parts.contexts, record),
        )?;
        self.scatter(
            stream,
            scratch.flow.address(),
            states,
            slots,
            (parts.previous, patch),
        )
    }

    /// **The walk of the seats that go on** (`slots`, `rows` their LM rows) back into the LMs: LocEnc of each record's
    /// last patch, both LMs' step, the records' LM rows written over.
    ///
    /// # Errors
    /// Rows and slots of other counts, or the card's refusal.
    pub(crate) fn walk(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        states: &SeatStates,
        slots: &Slots,
        rows: &PassRows,
        pool: &CachePool,
    ) -> R<()> {
        let (m, parts) = (slots.m, self.state_parts());
        let (patch, width) = (self.shape.patch_values(), self.shape.base_lm.width);
        if rows.m != m || m > scratch.seats {
            return Err(invalid(
                "a walk's rows and slots of other counts, or past its scratch",
            ));
        }
        self.gather(
            stream,
            states,
            slots,
            (parts.previous, patch),
            scratch.flow.address(),
        )?;
        self.encode_patches(
            stream,
            scratch,
            scratch.flow.address(),
            m,
            scratch.embed.address(),
        )?;
        self.step_lms(stream, scratch, rows, pool)?;
        self.scatter(
            stream,
            scratch.lm_hidden.address(),
            states,
            slots,
            (parts.lm, width),
        )?;
        self.scatter(
            stream,
            scratch.res_hidden.address(),
            states,
            slots,
            (parts.residual, width),
        )
    }

    /// **`work` recorded as one graph** ([`Self::patch`] or [`Self::walk`]); `None` where the card's capture gate was not
    /// free, nothing recorded and nothing queued.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn capture(
        stream: &Stream,
        work: impl FnOnce() -> R<()>,
    ) -> R<Option<crate::driver::ffi::GraphTemplate>> {
        let Some(capture) = stream.begin_capture().map_err(fail)? else {
            return Ok(None);
        };
        let launched = work();
        let template = capture.end();
        launched?;
        template.map(Some).map_err(fail)
    }

    /// [`Self::capture`]'s graph instantiated at once (the tests' road; the engine instantiates within its budget).
    #[cfg(test)]
    pub(crate) fn record(
        stream: &Stream,
        work: impl FnOnce() -> R<()>,
    ) -> R<Option<RecordedGraph>> {
        Self::capture(stream, work)?
            .map(RecordedGraph::instantiate)
            .transpose()
    }

    /// Decoder records and scratch for rounds of at most `seats` seats, every context zero.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn vae_scratch(&self, seats: usize) -> R<VaeScratch> {
        let seats = seats.max(1);
        let (most, rows) = Vae::stage_floats(&self.shape.vae, self.shape.patch_frames);
        let a = |floats: usize| held::step_zeros(&self.card, floats.max(1) * 4);
        let tmp = decoder_contexts(&self.shape.vae)
            .iter()
            .map(|c| c.floats())
            .max()
            .unwrap_or(1);
        let records = a(seats * self.vae.record)?;
        records.fill(0).map_err(fail)?;
        Ok(VaeScratch {
            seats,
            records,
            a: a(seats * most)?,
            b: a(seats * most)?,
            x: a(seats * most)?,
            rows: a(seats * rows)?,
            tmp: a(seats * tmp)?,
            samples: a(seats * self.shape.patch_frames * self.shape.vae.samples_per_frame())?,
        })
    }

    /// The next context of every seat (the last `ctx_frames` frames of `[context | x]`, a frame of `x` Snake by `alpha`
    /// where it is not 0) written over the old one.
    #[allow(clippy::too_many_arguments)]
    fn keep_context(
        &self,
        stream: &Stream,
        vae: &VaeScratch,
        (x, alpha): (u64, u64),
        context: usize,
        channels: usize,
        frames: usize,
        ctx_frames: usize,
        seats: usize,
    ) -> R<()> {
        let ctx = vae.records.address() + (context * 4) as u64;
        let record = word(self.vae.record)?;
        let n = ctx_frames * channels;
        launch(
            &self.kernels.keep,
            vk::flat_launch(word(seats * n)?),
            &[
                Arg::U64(x),
                Arg::U64(ctx),
                Arg::Ptr(&vae.tmp),
                Arg::U64(alpha),
                Arg::U32(word(channels)?),
                Arg::U32(word(frames)?),
                Arg::U32(word(ctx_frames)?),
                Arg::U32(word(seats)?),
                Arg::U32(record),
            ],
            stream,
        )?;
        launch(
            &self.kernels.put,
            vk::flat_launch(word(seats * n)?),
            &[
                Arg::Ptr(&vae.tmp),
                Arg::U64(ctx),
                Arg::U32(word(n)?),
                Arg::U32(word(seats)?),
                Arg::U32(record),
            ],
            stream,
        )
    }

    /// A per-channel causal convolution of every seat over its context, then its context moved on.
    #[allow(clippy::too_many_arguments)]
    fn depthwise(
        &self,
        stream: &Stream,
        vae: &VaeScratch,
        (x, out): (u64, u64),
        (weight, bias, alpha_out): (&DeviceBuffer, &DeviceBuffer, u64),
        context: usize,
        (channels, frames, dilation, seats): (usize, usize, usize, usize),
    ) -> R<()> {
        let ctx = vae.records.address() + (context * 4) as u64;
        self.depthwise_over(
            stream,
            (x, out),
            (weight, bias, alpha_out),
            (ctx, self.vae.record),
            (channels, frames, dilation, seats),
        )?;
        self.keep_context(
            stream,
            vae,
            (x, 0),
            context,
            channels,
            frames,
            (KERNEL - 1) * dilation,
            seats,
        )
    }

    /// **A decoder residual unit of every seat in one launch** ([`vk::vox_unit`], the bits of Snake, the depthwise
    /// convolution, the context's keep and the mix with its residual): `x` into `out` (never `x`), then the unit's
    /// context moved on to the Snake of the frames it keeps.
    #[allow(clippy::too_many_arguments)]
    fn fused_unit(
        &self,
        stream: &Stream,
        vae: &VaeScratch,
        function: &Function,
        unit: &VaeUnit,
        (x, out): (u64, u64),
        (channels, frames, seats): (usize, usize, usize),
    ) -> R<()> {
        let Product::Rows { values, .. } = &unit.mix else {
            return Err(invalid("a unit's mix that is not a row product"));
        };
        let ctx = vae.records.address() + (unit.context * 4) as u64;
        let (config, tile) = vk::unit_launch(
            word(channels)?,
            word(frames)?,
            word(unit.dilation)?,
            word(seats)?,
            self.kernels.multiprocessors,
        )
        .ok_or_else(|| invalid("a unit the fused kernel does not take"))?;
        launch(
            function,
            Some(config),
            &[
                Arg::U64(x),
                Arg::U64(ctx),
                Arg::U64(out),
                Arg::Ptr(&unit.conv),
                Arg::Ptr(&unit.conv_bias),
                Arg::Ptr(&unit.alpha_in),
                Arg::Ptr(&unit.alpha_mid),
                Arg::Ptr(values),
                Arg::U64(unit.mix.bias()),
                Arg::U32(word(frames)?),
                Arg::U32(word(unit.dilation)?),
                Arg::U32(word(self.vae.record)?),
                Arg::U32(tile),
            ],
            stream,
        )?;
        self.keep_context(
            stream,
            vae,
            (x, unit.alpha_in.address()),
            unit.context,
            channels,
            frames,
            (KERNEL - 1) * unit.dilation,
            seats,
        )
    }

    /// A per-channel causal convolution of every seat over its context at `ctx + seat · record`, the context left as
    /// it was.
    #[allow(clippy::too_many_arguments)]
    fn depthwise_over(
        &self,
        stream: &Stream,
        (x, out): (u64, u64),
        (weight, bias, alpha_out): (&DeviceBuffer, &DeviceBuffer, u64),
        (ctx, record): (u64, usize),
        (channels, frames, dilation, seats): (usize, usize, usize, usize),
    ) -> R<()> {
        launch(
            &self.kernels.depthwise,
            vk::flat_launch(word(seats * frames * channels)?),
            &[
                Arg::U64(x),
                Arg::U64(ctx),
                Arg::U64(out),
                Arg::Ptr(weight),
                Arg::Ptr(bias),
                Arg::U64(alpha_out),
                Arg::U32(word(channels)?),
                Arg::U32(word(frames)?),
                Arg::U32(word((KERNEL - 1) * dilation)?),
                Arg::U32(word(dilation)?),
                Arg::U32(word(seats)?),
                Arg::U32(word(record)?),
            ],
            stream,
        )
    }

    /// A dense convolution's input rows ([`vk::vox_im2col`]) of `x` (`[frames_in][inputs]`) into `out`, `frames_out`
    /// rows of `width`.
    #[allow(clippy::too_many_arguments)]
    fn im2col(
        &self,
        stream: &Stream,
        (x, out): (u64, u64),
        alpha: u64,
        (inputs, kernel, stride, pad): (usize, usize, usize, usize),
        (frames_in, frames_out): (usize, usize),
        width: usize,
    ) -> R<()> {
        launch(
            &self.kernels.im2col,
            vk::flat_launch(word(frames_out * width)?),
            &[
                Arg::U64(x),
                Arg::U64(out),
                Arg::U64(alpha),
                Arg::U32(word(inputs)?),
                Arg::U32(word(kernel)?),
                Arg::U32(word(stride)?),
                Arg::U32(word(pad)?),
                Arg::U32(word(frames_in)?),
                Arg::U32(word(frames_out)?),
                Arg::U32(word(width)?),
            ],
            stream,
        )
    }

    /// **A reference recording** (16 kHz mono, whole patches of [`VoxShape::reference_patch_samples`]) to its latent
    /// frames (`frames × latent`, frame-major), as the oracle's `encode_reference` over samples already padded: the
    /// first convolution, each block's residual units over zero contexts, Snake and the strided convolution (its left
    /// padding its stride), `fc_mu` (kernel 3).
    ///
    /// # Errors
    /// Samples not whole patches, or the card's refusal.
    pub(crate) fn encode_reference(&self, stream: &Stream, samples: &[f32]) -> R<Vec<f32>> {
        self.encode_reference_in(stream, samples, REFERENCE_WINDOW_PATCHES)
    }

    /// [`Self::encode_reference`] in windows of `window` patches (at most the load's), the bits the same at every window.
    pub(crate) fn encode_reference_in(
        &self,
        stream: &Stream,
        samples: &[f32],
        window: usize,
    ) -> R<Vec<f32>> {
        let d = &self.shape;
        let e = &self.reference;
        let unit = d.reference_patch_samples();
        if samples.is_empty() || unit == 0 || !samples.len().is_multiple_of(unit) {
            return Err(invalid("a reference that is not whole patches"));
        }
        let scratch = &self.reference_scratch;
        let _one = scratch
            .busy
            .lock()
            .map_err(|_| invalid("the reference encoder was poisoned"))?;
        let l = &scratch.layout;
        if window == 0 || window * unit > l.samples {
            return Err(invalid("a reference window past the load's"));
        }
        let floats = |count: usize| (count * 4) as u64;
        let (a, b, cols) = (
            scratch.out.address(),
            scratch.b.address(),
            scratch.cols.address(),
        );
        let x = scratch.x.address() + floats(l.margin);
        let input = scratch.input.address() + floats(l.margin);
        let context = |at: usize| scratch.contexts.address() + floats(at);
        // every context starts as zeros, the left padding of the first window
        scratch.contexts.fill(0).map_err(fail)?;
        let mut latents =
            Vec::with_capacity(samples.len() / unit * d.patch_frames * d.latent_width);
        for piece in samples.chunks(window * unit) {
            let mut frames = piece.len();
            scratch
                .input
                .view(floats(l.margin) as usize, piece.len() * 4)
                .map_err(fail)?
                .write(&floats_bytes(piece))
                .map_err(fail)?;
            self.conv_over(
                stream,
                (input, cols),
                (context(l.first), 0),
                (1, KERNEL, 1, KERNEL - 1),
                frames,
                e.first.k(),
            )?;
            self.product(
                stream,
                &e.first,
                cols,
                e.first.k(),
                frames,
                None,
                x,
                d.vae_encoder_dim,
            )?;
            for (block, (units, down)) in e.blocks.iter().zip(&l.blocks) {
                let channels = block.channels;
                for (unit, &at) in block.units.iter().zip(units) {
                    launch(
                        &self.kernels.act,
                        vk::flat_launch(word(frames * channels)?),
                        &[
                            Arg::U64(x),
                            Arg::U64(a),
                            Arg::U64(0),
                            Arg::U64(0),
                            Arg::Ptr(&unit.alpha_in),
                            Arg::U32(word(channels)?),
                            Arg::U32(word(frames * channels)?),
                        ],
                        stream,
                    )?;
                    let span = (KERNEL - 1) * unit.dilation;
                    self.depthwise_over(
                        stream,
                        (a, b),
                        (&unit.conv, &unit.conv_bias, unit.alpha_mid.address()),
                        (context(at), span * channels),
                        (channels, frames, unit.dilation, 1),
                    )?;
                    self.carry(stream, a, context(at), (channels, frames, span))?;
                    self.product(stream, &unit.mix, b, channels, frames, Some(x), x, channels)?;
                }
                let next = frames / block.stride;
                self.conv_over(
                    stream,
                    (x, cols),
                    (context(*down), block.alpha.address()),
                    (channels, 2 * block.stride, block.stride, block.stride),
                    frames,
                    block.down.k(),
                )?;
                frames = next;
                self.product(
                    stream,
                    &block.down,
                    cols,
                    block.down.k(),
                    frames,
                    None,
                    x,
                    2 * channels,
                )?;
            }
            self.conv_over(
                stream,
                (x, cols),
                (context(l.mu), 0),
                (e.width, 3, 1, 2),
                frames,
                e.mu.k(),
            )?;
            self.product(
                stream,
                &e.mu,
                cols,
                e.mu.k(),
                frames,
                None,
                a,
                d.latent_width,
            )?;
            stream.synchronize().map_err(fail)?;
            let mut bytes = vec![0u8; frames * d.latent_width * 4];
            scratch
                .out
                .view(0, bytes.len())
                .map_err(fail)?
                .read(&mut bytes)
                .map_err(fail)?;
            latents.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b)),
            );
        }
        Ok(latents)
    }

    /// **A causal convolution's rows over its context** (`(inputs, kernel, stride, pad)`, `frames` input frames): the
    /// context's `pad` frames written in front of `x` (the margin the buffer keeps there), the rows over `[context | x]`
    /// (Snake with `alpha` as they are read, none at zero), then the context moved on to the last `pad` frames.
    #[allow(clippy::too_many_arguments)]
    fn conv_over(
        &self,
        stream: &Stream,
        (x, cols): (u64, u64),
        (ctx, alpha): (u64, u64),
        (inputs, kernel, stride, pad): (usize, usize, usize, usize),
        frames: usize,
        width: usize,
    ) -> R<()> {
        let front = x - (pad * inputs * 4) as u64;
        self.copy_floats(stream, ctx, front, pad * inputs)?;
        self.im2col(
            stream,
            (front, cols),
            alpha,
            (inputs, kernel, stride, 0),
            (frames + pad, frames / stride),
            width,
        )?;
        self.carry(stream, x, ctx, (inputs, frames, pad))
    }

    /// `ctx` moved on to the last `span` frames of `[ctx | x]` (`x` `frames` frames of `channels`).
    fn carry(
        &self,
        stream: &Stream,
        x: u64,
        ctx: u64,
        (channels, frames, span): (usize, usize, usize),
    ) -> R<()> {
        let n = span * channels;
        let tmp = self.reference_scratch.tmp.address();
        launch(
            &self.kernels.keep,
            vk::flat_launch(word(n)?),
            &[
                Arg::U64(x),
                Arg::U64(ctx),
                Arg::U64(tmp),
                Arg::U64(0),
                Arg::U32(word(channels)?),
                Arg::U32(word(frames)?),
                Arg::U32(word(span)?),
                Arg::U32(1),
                Arg::U32(word(n)?),
            ],
            stream,
        )?;
        self.copy_floats(stream, tmp, ctx, n)
    }

    /// `n` floats from `from` to `to`.
    fn copy_floats(&self, stream: &Stream, from: u64, to: u64, n: usize) -> R<()> {
        if n == 0 {
            return Ok(());
        }
        launch(
            &self.kernels.put,
            vk::flat_launch(word(n)?),
            &[
                Arg::U64(from),
                Arg::U64(to),
                Arg::U32(word(n)?),
                Arg::U32(1),
                Arg::U32(word(n)?),
            ],
            stream,
        )
    }

    /// `out = snake(x · scale + shift, alpha)` over `n` values (`scale` 0: no condition).
    #[allow(clippy::too_many_arguments)]
    fn snake(
        &self,
        stream: &Stream,
        x: u64,
        out: u64,
        (scale, shift): (u64, u64),
        alpha: &DeviceBuffer,
        channels: usize,
        n: usize,
    ) -> R<()> {
        launch(
            &self.kernels.act,
            vk::flat_launch(word(n)?),
            &[
                Arg::U64(x),
                Arg::U64(out),
                Arg::U64(scale),
                Arg::U64(shift),
                Arg::Ptr(alpha),
                Arg::U32(word(channels)?),
                Arg::U32(word(n)?),
            ],
            stream,
        )
    }

    /// **The decoder over a round's patches**: each seat's latents (`latents`, `[seat][frame][latent]`) to its samples
    /// (`vae.samples`, `[seat][samples]`), each seat's stream moved on in its record.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn decode(
        &self,
        stream: &Stream,
        vae: &VaeScratch,
        latents: u64,
        seats: usize,
    ) -> R<()> {
        if seats > vae.seats {
            return Err(invalid("a decode past its scratch"));
        }
        let shape = &self.shape.vae;
        let d = &self.vae;
        let (a, b, x) = (vae.a.address(), vae.b.address(), vae.x.address());
        let mut frames = self.shape.patch_frames;
        self.depthwise(
            stream,
            vae,
            (latents, b),
            (&d.first, &d.first_bias, 0),
            d.first_context,
            (shape.latent_dim, frames, 1, seats),
        )?;
        self.product(
            stream,
            &d.widen,
            b,
            shape.latent_dim,
            seats * frames,
            None,
            x,
            shape.decoder_dim,
        )?;
        // where the stage's activations lie: `x`, or `b` after an odd count of fused units
        let mut now = x;
        for block in &d.blocks {
            let (inputs, outputs) = (block.inputs, block.outputs);
            self.snake(
                stream,
                now,
                a,
                (block.scale.address(), block.shift.address()),
                &block.alpha,
                inputs,
                seats * frames * inputs,
            )?;
            launch(
                &self.kernels.up_rows,
                vk::flat_launch(word(seats * frames * 2 * inputs)?),
                &[
                    Arg::U64(a),
                    Arg::U64(vae.records.address() + (block.context * 4) as u64),
                    Arg::Ptr(&vae.rows),
                    Arg::U32(word(inputs)?),
                    Arg::U32(word(frames)?),
                    Arg::U32(word(seats)?),
                    Arg::U32(word(d.record)?),
                ],
                stream,
            )?;
            self.keep_context(stream, vae, (a, 0), block.context, inputs, frames, 1, seats)?;
            self.product(
                stream,
                &block.up,
                vae.rows.address(),
                2 * inputs,
                seats * frames,
                None,
                x,
                block.stride * outputs,
            )?;
            frames *= block.stride;
            now = x;
            let n = seats * frames * outputs;
            for unit in &block.units {
                if let Some(fused) = self.kernels.unit(outputs) {
                    let next = if now == x { b } else { x };
                    self.fused_unit(
                        stream,
                        vae,
                        fused,
                        unit,
                        (now, next),
                        (outputs, frames, seats),
                    )?;
                    now = next;
                    continue;
                }
                self.snake(stream, x, a, (0, 0), &unit.alpha_in, outputs, n)?;
                self.depthwise(
                    stream,
                    vae,
                    (a, b),
                    (&unit.conv, &unit.conv_bias, unit.alpha_mid.address()),
                    unit.context,
                    (outputs, frames, unit.dilation, seats),
                )?;
                self.product(
                    stream,
                    &unit.mix,
                    b,
                    outputs,
                    seats * frames,
                    Some(x),
                    x,
                    outputs,
                )?;
            }
        }
        let channels = d
            .blocks
            .last()
            .map_or(shape.decoder_dim, |block| block.outputs);
        self.snake(
            stream,
            now,
            a,
            (0, 0),
            &d.last_alpha,
            channels,
            seats * frames * channels,
        )?;
        launch(
            &self.kernels.last,
            vk::flat_launch(word(seats * frames)?),
            &[
                Arg::U64(a),
                Arg::U64(vae.records.address() + (d.last_context * 4) as u64),
                Arg::Ptr(&vae.samples),
                Arg::Ptr(&d.last),
                Arg::Ptr(&d.last_bias),
                Arg::U32(word(channels)?),
                Arg::U32(word(frames)?),
                Arg::U32(word(seats)?),
                Arg::U32(word(d.record)?),
            ],
            stream,
        )?;
        self.keep_context(
            stream,
            vae,
            (a, 0),
            d.last_context,
            channels,
            frames,
            KERNEL - 1,
            seats,
        )
    }

    /// The card.
    #[must_use]
    /// **How far apart the stop head writes a seat's logits**: its product's rows (two, or 32 as a step product pads them).
    pub(crate) fn stop_stride(&self) -> usize {
        self.stop_head.n()
    }

    pub fn card(&self) -> &Arc<Card> {
        &self.card
    }

    /// The graph budget of the target the model's kernels were built for.
    pub(crate) const fn graph_budget(&self) -> GraphBudget {
        self.kernels.graphs
    }
}
