// =============================================================================
// File: dense_muse_glimmer.rs
// Description: Muse Glimmer 1.5 30B's text decoder as a program of the dense engine (`DenseProgram::MuseGlimmer`,
//              profile kind 18 `muse-glimmer-text`, ADR-0016 amendment of 2026-12-19): its rank share, its layers read
//              off the resident metadata (every matrix a one-run `Q4_K` plane repacked for the per-token INT8 product,
//              the q|k|v|gate and gate|up planes fused), its kernels, its step buffers and its pricing. The pool, its
//              lanes and rings, the angle table and the attention are the layered programs' (`dense_layered.rs`).
// Example: let cut = DenseEngine::cut_muse_glimmer(&card, &metadata, limits, (true, None), None)?;
// =============================================================================

//! **What the program reads.** Meta's INT4 `Q4_K` GGUF, kept as stored: every matrix `Q4_K` whose every super-block is
//! one affine run of 256 (the quantization-aware-trained weights), every norm and gain `F32`. Each matrix is repacked at
//! its arrival into the runs `q4k_token_gemm` reads ([`WeightForm::Q4kRuns`]); a block that is not one run (unsloth's
//! re-rounded `UD-Q4_K_XL`) is refused by row and block as it lands. A layer's query, key, value and output-gate rows
//! lie in one plane of `q + 2 kv + gate` rows (8,704 on the 30B: q at row 0, k at 4,096, v at 4,352, the gate at 4,608),
//! read by one product of the attention norm's codes; its feed-forward's gate and up rows in one plane of `2 ff` rows
//! (39,936) laid by `interleave_gate_up` (a 16-row tile the gate's eight rows over the up's same eight) before the run
//! repack ([`WeightFill::name_gate_up`]), the layout the SwiGLU epilogue reads.
//!
//! **Every product is the per-token INT8 one** (meta's `INT8a`, the owner's default of 2026-12-19): the 3090's
//! `q4k_token_gemm` tile (`evidence/TF-P02-141/sm86-decode-chain-cut-20261219.md`) fed by its fused norm quantisers
//! (`token_norm_quantize`'s entry, plain and sandwich norms). The SwiGLU is the gate|up product's
//! `TileEpilogue::Silu` at every token count; the attention's output gate is the gate rows' `TileEpilogue::Sigmoid` in a
//! pass of at most [`ROWS_INPUT_TOKENS_MOST`] tokens and `token_sigmoid_gate_quantize` over the fused plane's gate rows
//! past it. A gated epilogue raises each token's maximum into its word (one memset of every layer's words a step), and
//! the next product (o_proj, down) quantises those rows itself (`TileInput::Rows`) up to
//! [`ROWS_INPUT_TOKENS_MOST`] tokens, past it reads the codes of `q4k_token_quantize_known`: the same bits either way
//! ([`muse_glimmer_step_plan`]). The exact road (`f32` activations) has no `Q4_K` product here and is refused by name at
//! the load ([`MUSE_GLIMMER_EXACT_REFUSED`]).
//!
//! **A rank's share** ([`MuseGlimmerShare`]): the layer code takes its query heads, key/value heads, projected heads and
//! feed-forward columns from it, never from the block. One card is the whole share; a tensor group's ranks (the 3090's
//! TP2 and TP4 grid, ADR-0049 amendment of 2026-12-19) take theirs from [`rank_heads`] and `feed_forward_shares`.
//!
//! **The forward pass** ([`step`]) walks [`muse_glimmer_step_plan`]'s launches in order: the plan is the one statement of
//! which kernel runs where, and the walk adds only each launch's operands.

use std::ops::Range;
use std::sync::Arc;

use tenta_execution_artifact::{
    CONSTANTS_SPAN_KIND, MUSE_GLIMMER_F32, MUSE_GLIMMER_FULL_ATTENTION, MUSE_GLIMMER_PAIRS_HALVES,
    MUSE_GLIMMER_PAIRS_INTERLEAVED, MUSE_GLIMMER_Q4_K, MuseGlimmerMetadata, ResidentMetadata,
    ResidentMetadataSource, WEIGHTS_SPAN_KIND,
};
use tenta_pool_runtime::KvRows;
use tenta_schedule::rotary::half_frequencies;
use tenta_schedule::shared_kv::skip_from;
use tenta_tensor_parallel::partition::{AttentionPlace, attention_places, feed_forward_shares};

use super::layered::{
    AngleTable, LAYERED_BLOCK_OFFSET, LayeredLanes, LayeredProgram, angle_table, angle_table_bytes,
    decode_grid_of, lane_table_blocks, layer_lanes, layered_flash, layered_pools, words,
};
use super::{DenseBuffers, DenseEngine, DenseProgram, DenseShape, R};
use crate::driver::{Card, DeviceBuffer, Function, LoadedModule};
use crate::emitter::kernels::gemma4_kernels::ActivationBlocks;
use crate::emitter::kernels::q4k_token_gemm::{
    RUN_TILE_BYTES, TileEpilogue, TileInput, TokenNorm, q4k_token_gemm, q4k_token_quantize_known,
    tile_launch_config, token_norm_quantize, token_sigmoid_gate_quantize,
};
use crate::emitter::kernels::{elementwise, greedy_pick, kquant_gemm, muse_glimmer_kernels};
use crate::engine::{
    CUDA_POOL_BLOCK_POSITIONS, EngineError, EngineLimits, FlashDecode, e, fail,
    flash_decode_allocation, flash_decode_bytes, held, load_kernel, target_of,
};
use crate::kernel::Target;
use crate::weight_fill::{EngineCut, Pull, WeightFill, WeightForm};

#[path = "dense_muse_glimmer_step.rs"]
mod step;

/// **The refusal of a staged pass on Muse Glimmer's program** (a request served from the disk tier): the program takes
/// no store below the card, so no pass of it is staged.
pub(crate) const MUSE_GLIMMER_STAGED_PASS_REFUSED: &str =
    "Muse Glimmer's program takes no staged pass: it takes no store below the card";

/// **The refusal of the exact road on Muse Glimmer's program** (`--prompt-precision exact`, `--decode-precision
/// exact`): its matrices are read by the per-token INT8 product alone, and no `f32`-activation `Q4_K` product is built
/// on this road.
pub(crate) const MUSE_GLIMMER_EXACT_REFUSED: &str = "Muse Glimmer's program reads its Q4_K matrices with per-token INT8 \
     activations (meta's INT8a) alone: the exact road (f32 activations) has no Q4_K product on NVIDIA";

/// **The refusal of a road below the card** (a store, the disk tier, a staged pass) on Muse Glimmer's program, until its
/// forward pass is written and served over them.
pub(crate) const MUSE_GLIMMER_ROAD_REFUSED: &str = "Muse Glimmer's program takes no";

/// **The refusal of a rank place Muse Glimmer's program does not take**: a group's rank holds its pools whole for the
/// seats (no one-budget pool, no pass scratch grown from `P`), projects its own columns of every row-parallel product
/// (no gathered attention) and caches its own key heads (none replicated).
pub(crate) const MUSE_GLIMMER_RANK_REFUSED: &str = "a Muse Glimmer rank holds its pools whole for the seats, projects \
     its own columns of the output and down products and caches its own key heads: no one-budget pool, no gathered \
     attention and no replicated key head";

/// The elements a pool row's place is a whole number of.
const KV_ALIGN_ELEMENTS: u32 = 8;

/// The columns of one `Q4_K` run and the bytes a row of it arrives in.
const RUN: (u32, u32) = (256, 144);

/// **The bytes a row of `k` columns lands in as one-run tiles** ([`WeightForm::Q4kRuns`]): 136 a run.
const fn runs_row_bytes(k: u32) -> u64 {
    k as u64 / RUN.0 as u64 * (RUN_TILE_BYTES as u64 / 16)
}

/// **The tilings of the per-token INT8 tile a target's passes run**, `(row tiles, token groups)`, by target: a pass of at
/// most [`DECODE_TOKENS_MOST`] tokens runs the first step of its target's row whose most tokens reach it, every wider
/// pass [`PROMPT_TILING`]. Every tiling answers the same bits (the tile's integer sums; `tests/q4k_token_gemm.rs` runs
/// the tile at every tiling and alone on the card's own target), so the choice by a pass's rows and target
/// ([`product_tiling`]) moves no bit.
///
/// - **sm_86 and sm_89**: four row tiles over one group of eight tokens to eight tokens, over two to sixteen (the sm_86
///   report, `evidence/TF-P02-141/sm86-q4k-token-tile-*.md`; sm_89 unmeasured, the 3090's row).
/// - **sm_121a**: two row tiles over two groups at every count to sixteen (the GB10 bench of 2026-12-20 at 1c7230148,
///   `evidence/TF-P02-141/raw/gb10-table-and-probes-20261220/tiling/bench.txt`, the plain codes tile): at one to eight
///   tokens `r2_g2` takes 575 to 595 us on the head's quarter (39,936 by 6,656) against `r4_g1`'s 673 to 682, 292 to 297
///   on the down plane (6,656 by 19,968) against 347 to 368, 114 to 120 on the q|k|v|gate plane (8,704 by 6,656) against
///   139 to 154 and 2,919 to 2,972 on the untied head (202,048 by 6,656) against 3,449 to 3,529: 16.9 to 31.0 % faster
///   on every product past the card's cache; at nine to sixteen it is 0.7 to 2.7 % ahead of `r4_g2` on every such
///   shape. `r4_g4` is behind it on the down and q|k|v|gate planes and level or up to 2.6 % ahead on the head's two
///   shapes at some counts (8 tokens on its quarter, 12 and 16 on the whole head): one tiling for every product is kept.
pub(crate) const MUSE_DECODE_TILINGS: [(Target, [DecodeStep; 2]); 3] = [
    (Target::Sm86, [(8, (4, 1)), (DECODE_TOKENS_MOST, (4, 2))]),
    (Target::Sm89, [(8, (4, 1)), (DECODE_TOKENS_MOST, (4, 2))]),
    (
        Target::Sm121a,
        [(DECODE_TOKENS_MOST, (2, 2)), (DECODE_TOKENS_MOST, (2, 2))],
    ),
];

/// One step of a target's row of [`MUSE_DECODE_TILINGS`]: the most tokens it takes and its `(row tiles, token groups)`.
pub(crate) type DecodeStep = (u32, (u32, usize));

/// The most tokens of a pass on a decode tiling ([`MUSE_DECODE_TILINGS`]).
pub(crate) const DECODE_TOKENS_MOST: u32 = 16;

/// The tiling of every pass past [`DECODE_TOKENS_MOST`] tokens: the sm_86 report's prompt tiling (eight by eight).
pub(crate) const PROMPT_TILING: (u32, usize) = (8, 8);

/// **The tiling of a product over `m` tokens on `target`**: the first step of the target's row of
/// [`MUSE_DECODE_TILINGS`] whose most tokens reach `m`, [`PROMPT_TILING`] past them.
pub(crate) fn product_tiling(target: Target, m: u32) -> (u32, usize) {
    MUSE_DECODE_TILINGS
        .iter()
        .find(|(of, _)| *of == target)
        .and_then(|(_, steps)| steps.iter().find(|(most, _)| m <= *most))
        .map_or(PROMPT_TILING, |&(_, tiling)| tiling)
}

/// **Every tiling a pass on `target` runs** ([`product_tiling`] at every token count), each once.
pub(crate) fn muse_tilings(target: Target) -> Vec<(u32, usize)> {
    let mut tilings = Vec::new();
    for m in 1..=DECODE_TOKENS_MOST + 1 {
        let tiling = product_tiling(target, m);
        if !tilings.contains(&tiling) {
            tilings.push(tiling);
        }
    }
    tilings
}

/// **The most tokens of a pass whose gated rows the next product quantises itself** (`TileInput::Rows`, at
/// [`ROWS_TILING`]); past them the codes tile reads `q4k_token_quantize_known`'s codes, and the attention's gate is the
/// fused plane's gate rows behind `token_sigmoid_gate_quantize`. The sm_86 report's rule (the rows tile is level with the
/// codes tile and its quantiser to four tokens and behind from eight); both roads answer the same bits.
pub(crate) const ROWS_INPUT_TOKENS_MOST: u32 = 4;

/// The tiling of the tile that quantises its own rows (`r8_g1`, the report's decode tiling of that input).
pub(crate) const ROWS_TILING: (u32, usize) = (8, 1);

/// **One per-token INT8 tile the program loads**: its tiling, what it writes and what it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MuseTile {
    pub(crate) tiling: (u32, usize),
    pub(crate) epilogue: TileEpilogue,
    pub(crate) input: TileInput,
}

impl MuseTile {
    const fn codes(tiling: (u32, usize), epilogue: TileEpilogue) -> Self {
        Self {
            tiling,
            epilogue,
            input: TileInput::Codes,
        }
    }
}

/// **Every tile the program loads on `target`**: the plain and the SwiGLU tile reading codes at each of its tilings
/// ([`muse_tilings`]), the sigmoid gate's at the tiling of a pass of at most [`ROWS_INPUT_TOKENS_MOST`] tokens (one
/// tiling for all of them on every target, `a_passs_tiling_is_one_the_program_loads`), and the plain tile reading a
/// gated epilogue's rows at [`ROWS_TILING`].
pub(crate) fn muse_tiles(target: Target) -> Vec<MuseTile> {
    let tilings = muse_tilings(target);
    let mut tiles: Vec<MuseTile> = [TileEpilogue::Plain, TileEpilogue::Silu]
        .into_iter()
        .flat_map(|epilogue| {
            tilings
                .iter()
                .map(move |&tiling| MuseTile::codes(tiling, epilogue))
        })
        .collect();
    tiles.push(MuseTile::codes(
        product_tiling(target, 1),
        TileEpilogue::Sigmoid,
    ));
    tiles.push(MuseTile {
        tiling: ROWS_TILING,
        epilogue: TileEpilogue::Plain,
        input: TileInput::Rows,
    });
    tiles
}

/// **The rows of a layer's plane a product reads.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MusePlane {
    /// The q|k|v|gate plane's q, k and v rows (its first `q + 2 kv`): a pass whose gate is its own product.
    QueryKeyValue,
    /// The whole q|k|v|gate plane: a pass whose gate rows are quantised by `token_sigmoid_gate_quantize`.
    QueryKeyValueGate,
    /// The q|k|v|gate plane's gate rows (from `q + 2 kv`, whole 16-row tiles), under the sigmoid epilogue.
    Gate,
    Output,
    /// The interleaved gate|up plane, under the SwiGLU epilogue.
    GateUp,
    Down,
    /// The untied head (after the last layer's sandwich, whose norm is the output norm).
    Head,
}

/// **One launch of a pass**, in the order [`muse_glimmer_step_plan`] lays them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MuseLaunch {
    /// The step's one memset of every layer's maximum words, which the gated epilogues raise.
    ZeroMaxima,
    /// The word table's rows gathered, the weightless embedding norm written back, the first attention norm quantised.
    Entry,
    /// A product of `plane` by `tile`.
    Product { plane: MusePlane, tile: MuseTile },
    /// The q and k norms (the q gain 3.87, ADR-0016 amendment), the rotation by the block's pairs on a rotating layer,
    /// and the key/value rows written to the pool.
    HeadPrep,
    /// The attention over the layer's lane (its window on a sliding layer).
    Attention,
    /// **A sliced rank's fold of its attention's slice records** into its own heads' attended rows (TP4's, the 3090's
    /// `muse_glimmer_fold_slices`); nothing on one card or an unsliced rank.
    FoldSlices,
    /// The fused plane's gate rows over the attended rows, sigmoid-gated and quantised (`token_sigmoid_gate_quantize`).
    SigmoidGateQuantize,
    /// The SwiGLU's rows quantised by their raised maxima (`q4k_token_quantize_known`).
    KnownQuantize,
    /// **A group's sum of a rank's partial update** (an output or down product over the rank's own columns; the 3090's
    /// `muse_glimmer_group_sum`), before the sandwich reads it; nothing on one card.
    GroupSum,
    /// A post norm added to the residual, then the next norm quantised (the last layer's next norm the output norm).
    Sandwich,
    /// **The drafter's tap of layer `layer`'s output** (the residual after its feed-forward sandwich), after every layer:
    /// `DenseEngine::muse_glimmer_capture`, which taps the drafter's target layers alone and nothing without a drafter.
    Capture { layer: usize },
    /// **The rows the head reads**: a prompt pass reading each seat's last row gathers those rows of the state and norms
    /// them by the output norm (the last sandwich's second norm, the same bits); every other reading's rows are the
    /// pass's, already normed. A pass that reads no row stops here.
    HeadRows,
    /// The head's `m · z`, one multiply after its product, then the model's suppressed words out of every row.
    LogitScale,
}

/// **The launches of a pass of `m` tokens over `layers` layers**: one memset of the maximum words, the entry, each
/// layer's attention and feed-forward (a group's sum before each sandwich, the drafter's tap after the layer), the head's
/// rows and the head (the pick is the engine's). A pass of at most [`ROWS_INPUT_TOKENS_MOST`] tokens gates
/// the attention in the gate rows' epilogue and reads both gated rows by the rows tile; a wider one runs the fused plane
/// whole, the sigmoid gate's quantiser and the known-maximum quantiser before the codes tile.
pub(crate) fn muse_glimmer_step_plan(target: Target, m: u32, layers: usize) -> Vec<MuseLaunch> {
    use MuseLaunch::{
        Attention, Capture, Entry, FoldSlices, GroupSum, HeadPrep, HeadRows, KnownQuantize,
        LogitScale, Product, Sandwich, SigmoidGateQuantize, ZeroMaxima,
    };
    let tiling = product_tiling(target, m);
    let codes = |epilogue| MuseTile::codes(tiling, epilogue);
    let rows = MuseTile {
        tiling: ROWS_TILING,
        epilogue: TileEpilogue::Plain,
        input: TileInput::Rows,
    };
    let product = |plane, tile| Product { plane, tile };
    let few = m <= ROWS_INPUT_TOKENS_MOST;
    let mut plan = vec![ZeroMaxima, Entry];
    for layer in 0..layers {
        if few {
            plan.extend([
                product(MusePlane::QueryKeyValue, codes(TileEpilogue::Plain)),
                HeadPrep,
                Attention,
                FoldSlices,
                product(MusePlane::Gate, codes(TileEpilogue::Sigmoid)),
                product(MusePlane::Output, rows),
            ]);
        } else {
            plan.extend([
                product(MusePlane::QueryKeyValueGate, codes(TileEpilogue::Plain)),
                HeadPrep,
                Attention,
                FoldSlices,
                SigmoidGateQuantize,
                product(MusePlane::Output, codes(TileEpilogue::Plain)),
            ]);
        }
        plan.extend([
            GroupSum,
            Sandwich,
            product(MusePlane::GateUp, codes(TileEpilogue::Silu)),
        ]);
        if few {
            plan.push(product(MusePlane::Down, rows));
        } else {
            plan.extend([
                KnownQuantize,
                product(MusePlane::Down, codes(TileEpilogue::Plain)),
            ]);
        }
        plan.extend([GroupSum, Sandwich, Capture { layer }]);
    }
    plan.extend([
        HeadRows,
        product(MusePlane::Head, codes(TileEpilogue::Plain)),
        LogitScale,
    ]);
    plan
}

/// **A rank's share of the model** (one card: the whole): the query heads it attends, the key/value heads it caches,
/// the heads whose output columns (and output-gate rows) it projects, its sequence slice of its key-head group, and the
/// feed-forward columns its gate, up and down products hold. The layer code reads its widths here and nowhere else.
///
/// **Row-parallel inputs** (ADR-0049 amendment of 2026-12-19, rule 3): the attention output projection reads the
/// [`AttentionPlace::output`] heads' columns of the gated row and the down projection the [`Self::feed_forward`] columns
/// of the SwiGLU's row; their quantisers read those columns alone, so each takes one INT8 scale over the rank's slice
/// (on one card, the whole row) and the product's partial sums are scaled by it in the epilogue, before a group's
/// all-reduce. A column-parallel input (the attention norm's and the feed-forward norm's row, the head's) is the whole
/// residual row every rank holds, one scale a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MuseGlimmerShare {
    /// This rank and the group's ranks (`0` of `1` on one card).
    pub(crate) rank: usize,
    pub(crate) ranks: usize,
    /// The heads this rank attends, caches and projects ([`rank_heads`]).
    pub(crate) attention: AttentionPlace,
    /// The feed-forward columns of this rank (`feed_forward_shares` over runs of 256: on four ranks of the 30B,
    /// 4,864, 5,120, 4,864 and 5,120).
    pub(crate) feed_forward: Range<usize>,
    /// The width of a head (128 on every layer).
    pub(crate) head_width: u32,
}

/// **The heads rank `rank` of `ranks` takes of `block`'s attention**: the shared partition's place
/// (`tenta_tensor_parallel::partition::attention_places`), a key-head split up to the key heads and past them (the 30B's
/// four ranks over two key heads) a grid of key-head groups cut in sequence slices, group `k` the ranks `{2k, 2k + 1}`.
///
/// # Errors
/// A rank past the group, or a group the shared partition refuses.
pub(crate) fn rank_heads(
    block: &MuseGlimmerMetadata,
    ranks: usize,
    rank: usize,
) -> R<AttentionPlace> {
    attention_places(
        block.query_heads as usize,
        block.kv_heads as usize,
        block.head_width as usize,
        ranks,
    )
    .map_err(|error| EngineError(format!("Muse Glimmer's heads over {ranks} ranks: {error}")))?
    .into_iter()
    .nth(rank)
    .ok_or_else(|| EngineError(format!("rank {rank} is past a group of {ranks}")))
}

impl MuseGlimmerShare {
    /// **The whole model**, one card's share.
    ///
    /// # Errors
    /// A block the shared partition refuses.
    pub(crate) fn whole(block: &MuseGlimmerMetadata) -> R<Self> {
        Self::of(block, 1, 0)
    }

    /// **Rank `rank`'s share of a group of `ranks`**: its heads ([`rank_heads`]) and its feed-forward columns, whole
    /// runs of 256 (`feed_forward_shares` at the product's 16-row tile).
    ///
    /// # Errors
    /// A rank past the group, or a width the shared partition refuses.
    pub(crate) fn of(block: &MuseGlimmerMetadata, ranks: usize, rank: usize) -> R<Self> {
        let attention = rank_heads(block, ranks, rank)?;
        let feed_forward = feed_forward_shares(block.feed_forward as usize, 16, ranks)
            .map_err(|error| {
                EngineError(format!(
                    "Muse Glimmer's feed-forward over {ranks} ranks: {error}"
                ))
            })?
            .into_iter()
            .nth(rank)
            .ok_or_else(|| EngineError(format!("rank {rank} is past a group of {ranks}")))?;
        Ok(Self {
            rank,
            ranks,
            attention,
            feed_forward,
            head_width: block.head_width,
        })
    }

    /// **The rank whose slice records this rank's slice is folded with** (a key-head group of two sequence slices): the
    /// other slice of the pair, `(rank & 1) ^ 1` within it.
    pub(crate) const fn peer_slice(&self) -> usize {
        (self.rank & 1) ^ 1
    }

    /// The query heads this rank attends.
    pub(crate) const fn query_heads(&self) -> u32 {
        (self.attention.query.end - self.attention.query.start) as u32
    }

    /// The key/value heads this rank caches.
    pub(crate) const fn kv_heads(&self) -> u32 {
        (self.attention.key.end - self.attention.key.start) as u32
    }

    /// The heads whose output columns and output-gate rows this rank projects.
    pub(crate) const fn projected_heads(&self) -> u32 {
        (self.attention.output.end - self.attention.output.start) as u32
    }

    /// The feed-forward columns this rank holds.
    pub(crate) const fn feed_forward_width(&self) -> u32 {
        (self.feed_forward.end - self.feed_forward.start) as u32
    }

    /// **The rank's sequence slice on the grid** (`None` where the group is cut by key heads alone, and on one card): its
    /// slice of its key-head group's two, and the heads whose slices' records it folds and projects; every layer is cut
    /// alike (Muse Glimmer's two kinds have one key-head count), so both kinds are sliced.
    pub(crate) fn rank_slice(&self) -> Option<super::RankSlice> {
        let place = &self.attention;
        place.sliced().then(|| super::RankSlice {
            slice: place.slice as u32,
            slices: place.slices as u32,
            own_first: (place.output.start - place.query.start) as u32,
            own_heads: self.projected_heads(),
            kinds: [true, true],
        })
    }

    /// **The rows of the q|k|v|gate plane and where each part begins**: `(rows, key, value, gate)` (on one card of the
    /// 30B: 8,704, 4,096, 4,352 and 4,608).
    pub(crate) const fn query_plane(&self) -> (u32, u32, u32, u32) {
        let head = self.head_width;
        let (queries, keys) = (self.query_heads() * head, self.kv_heads() * head);
        let gate = queries + 2 * keys;
        (
            gate + self.projected_heads() * head,
            queries,
            queries + keys,
            gate,
        )
    }
}

/// **A one-run `Q4_K` plane on the card** ([`WeightForm::Q4kRuns`]): `n` rows of `k` columns in the per-token tile's
/// runs, read by `q4k_token_gemm` as its `w`.
pub(crate) struct RunsPlane {
    pub(crate) weights: DeviceBuffer,
    pub(crate) n: u32,
    pub(crate) k: u32,
}

/// **One layer of the program**: its attention kind and rotation, its place in the pool (lane, slot, element offset in a
/// row), its four planes and its six vectors.
pub(crate) struct MuseGlimmerLayerPlanes {
    /// A sliding layer attends the last `window` positions (a ring lane); a full layer every earlier one.
    pub(crate) sliding: bool,
    /// Whether the layer rotates its queries and keys (a sliding layer; a full layer is NoPE).
    pub(crate) rotates: bool,
    pub(crate) lane: usize,
    pub(crate) slot: usize,
    pub(crate) offset: u32,
    /// The q|k|v|gate plane ([`MuseGlimmerShare::query_plane`]).
    pub(crate) query: RunsPlane,
    /// The attention output projection: the hidden rows over the projected heads' columns.
    pub(crate) output: RunsPlane,
    /// The gate|up plane: the share's gate and up rows interleaved eight by eight (`interleave_gate_up`).
    pub(crate) gate_up: RunsPlane,
    /// The down projection: the hidden rows over the share's feed-forward columns.
    pub(crate) down: RunsPlane,
    pub(crate) attention_norm: DeviceBuffer,
    /// `attn_q_norm`'s gain (the 30B's 3.87 a value: the query's `qk_scale_factor`, ADR-0016 amendment's paragraph).
    pub(crate) query_gain: DeviceBuffer,
    /// `attn_k_norm`'s gain (1 a value in the 30B).
    pub(crate) key_gain: DeviceBuffer,
    pub(crate) post_attention_norm: DeviceBuffer,
    pub(crate) feed_forward_norm: DeviceBuffer,
    pub(crate) post_feed_forward_norm: DeviceBuffer,
}

/// **The program's kernels**, every one built for the card's target: the per-token INT8 tiles of its target ([`muse_tiles`])
/// and its quantisers, the word gather of the table's stored rows, the row gathers, the head's multiplier, the pick and
/// the chained ids, and the layered programs' attention over heads of 128.
pub(crate) struct MuseGlimmerKernels {
    _modules: Vec<Arc<LoadedModule>>,
    /// `x = rms(x)` (the weightless embedding norm) written back, then the first layer's attention norm, quantised.
    pub(crate) entry_norm: Function,
    /// `rms(x) · gain`, quantised: a layer's feed-forward norm and the output norm before the head.
    pub(crate) norm: Function,
    /// `x += rms(u, 1e-8) · post_gain` written back, then `rms(x) · gain`, quantised: after each output and down product.
    pub(crate) sandwich: Function,
    /// The attention's output gate `attn · sigmoid(gate)` over the fused plane's gate rows, quantised for the output
    /// projection: a pass past [`ROWS_INPUT_TOKENS_MOST`] tokens.
    pub(crate) sigmoid_gate: Function,
    /// The quantiser of a known maximum: the SwiGLU's rows past [`ROWS_INPUT_TOKENS_MOST`] tokens.
    pub(crate) quantize_known: Function,
    /// Each of [`muse_tiles`] for the card's target.
    pub(crate) tiles: Vec<(MuseTile, Function)>,
    /// The word table's stored `Q4_K` rows gathered as `f32` (`kquant_q4k_gather_f32`).
    pub(crate) word_gather: Function,
    pub(crate) gather_rows: Function,
    pub(crate) gather_last: Function,
    /// The q and k norms, the rotary and the key/value write of heads of 128
    /// (`muse_glimmer_kernels::muse_glimmer_head_prep_f32`).
    pub(crate) head_prep: Function,
    /// The head's `m · z`, one multiply after its product ([`muse_glimmer_kernels`]).
    pub(crate) logit_scale: Function,
    pub(crate) greedy_pick: Function,
    pub(crate) chain_ids: Function,
    /// The attention of every layer (heads of 128, 32 over 2 on one card), windowed: a sliding layer at its window, a
    /// full layer at 0.
    pub(crate) attention: FlashDecode,
    /// The card's target: the tiling a pass of a token count runs ([`product_tiling`]).
    pub(crate) target: Target,
}

impl MuseGlimmerKernels {
    /// The kernels for a share of `query_heads` over `kv_heads` heads of `head_width` on `card` at `limits`, the
    /// attention's slice forms where the share is `sliced` (a grid rank's, [`MuseGlimmerShare::rank_slice`]).
    fn load(
        card: &Arc<Card>,
        (head_width, query_heads, kv_heads): (u32, u32, u32),
        sliced: bool,
        limits: &EngineLimits,
    ) -> R<Self> {
        let t = target_of(card)?;
        let mut keep = Vec::new();
        let attention = layered_flash(
            card,
            (head_width, query_heads, kv_heads),
            (true, sliced, false),
            ActivationBlocks::F32,
            limits,
            &mut keep,
        )?;
        let mut load = |kernel| load_kernel(card, e(kernel)?, &mut keep);
        let tiles = muse_tiles(t)
            .into_iter()
            .map(|tile| {
                let (
                    (row_tiles, groups),
                    MuseTile {
                        epilogue, input, ..
                    },
                ) = (tile.tiling, tile);
                // the builder asserts its stages fit a block: a tiling whose stages do not is refused by name first
                tile_launch_config(RUN.0, 16, 1, row_tiles, groups, input).map_err(|refusal| {
                    EngineError(format!("Muse Glimmer's tile {tile:?}: {refusal:?}"))
                })?;
                Ok((
                    tile,
                    load(q4k_token_gemm(t, row_tiles, groups, epilogue, input))?,
                ))
            })
            .collect::<R<Vec<_>>>()?;
        Ok(Self {
            entry_norm: load(token_norm_quantize(t, TokenNorm::Entry))?,
            norm: load(token_norm_quantize(t, TokenNorm::Plain))?,
            sandwich: load(token_norm_quantize(t, TokenNorm::Sandwich))?,
            sigmoid_gate: load(token_sigmoid_gate_quantize(t))?,
            quantize_known: load(q4k_token_quantize_known(t))?,
            tiles,
            word_gather: load(kquant_gemm::q4k_embedding_gather(t))?,
            gather_rows: load(elementwise::gather_indexed_rows_f32(t))?,
            gather_last: load(elementwise::gather_last_rows_f32(t))?,
            head_prep: load(muse_glimmer_kernels::head_prep(t, sliced))?,
            logit_scale: load(muse_glimmer_kernels::muse_glimmer_logit_scale_f32(t))?,
            greedy_pick: load(greedy_pick::greedy_pick_f32(t))?,
            chain_ids: load(elementwise::chain_ids_u32(t))?,
            attention,
            target: t,
            _modules: keep,
        })
    }
}

/// **The widths the program cuts its step buffers by**, a share's ([`MuseGlimmerShare`]): the hidden width, the attended,
/// cached and projected heads of one head width, the feed-forward columns and the vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MuseGlimmerWidths {
    hidden: u32,
    head_width: u32,
    query_heads: u32,
    kv_heads: u32,
    projected_heads: u32,
    feed_forward: u32,
    vocabulary: u32,
    layers: u32,
}

impl MuseGlimmerWidths {
    /// The widths of `share` of `block`.
    fn of(block: &MuseGlimmerMetadata, share: &MuseGlimmerShare) -> Self {
        Self {
            hidden: block.hidden,
            head_width: block.head_width,
            query_heads: share.query_heads(),
            kv_heads: share.kv_heads(),
            projected_heads: share.projected_heads(),
            feed_forward: share.feed_forward_width(),
            vocabulary: block.vocabulary,
            layers: u32::try_from(block.layers.len()).unwrap_or(u32::MAX),
        }
    }

    /// The widest row a product reads (its `K`): the hidden width, the projected heads' or the feed-forward columns.
    fn widest_k(&self) -> u32 {
        self.hidden
            .max(self.projected_heads * self.head_width)
            .max(self.feed_forward)
    }
}

/// The step buffers of [`MuseGlimmerBuffers`], one a field in its order.
const MUSE_GLIMMER_BUFFERS: usize = 13;

/// **The program's step buffers**: the residual row and the update a product writes, the q|k|v|gate product's rows, the
/// prepared queries, the attended rows, the SwiGLU's rows, the per-token INT8 codes, run sums and scales one quantiser
/// writes and one product reads, every layer's maximum words (its sigmoid gate's and its SwiGLU's, a token each, zeroed
/// by one memset a step), a pass's angle rows, the attention's workspace and lane 0's origins.
struct MuseGlimmerBuffers {
    x: DeviceBuffer,
    update: DeviceBuffer,
    planes: DeviceBuffer,
    query: DeviceBuffer,
    attention: DeviceBuffer,
    gate_up: DeviceBuffer,
    codes: DeviceBuffer,
    sums: DeviceBuffer,
    scales: DeviceBuffer,
    maxima: DeviceBuffer,
    angles: DeviceBuffer,
    work: DeviceBuffer,
    origins: DeviceBuffer,
}

impl MuseGlimmerBuffers {
    /// The buffers of `sizes` ([`buffer_sizes`]) at the widest word, in its order, each with its tail past `floor`.
    fn new(
        card: &Arc<Card>,
        floor: &[u64; MUSE_GLIMMER_BUFFERS],
        sizes: &[u64; MUSE_GLIMMER_BUFFERS],
        tails: &mut held::StepTails,
    ) -> R<Self> {
        let mut buffers = floor
            .iter()
            .zip(sizes)
            .map(|(low, bytes)| tails.zeros(card, *low, *bytes));
        let mut next =
            || -> R<DeviceBuffer> { buffers.next().ok_or("a step buffer past the sizes")? };
        Ok(Self {
            x: next()?,
            update: next()?,
            planes: next()?,
            query: next()?,
            attention: next()?,
            gate_up: next()?,
            codes: next()?,
            sums: next()?,
            scales: next()?,
            maxima: next()?,
            angles: next()?,
            work: next()?,
            origins: next()?,
        })
    }
}

/// **The bytes of [`MuseGlimmerBuffers`]' buffers for `rows` rows**, in its fields' order: the one definition the build
/// allocates them by and the working set prices them by. The attention's workspace is `target`'s at `limits`, or the
/// widest target's where none is named.
fn buffer_sizes(
    widths: &MuseGlimmerWidths,
    limits: &EngineLimits,
    target: Option<Target>,
    rows: usize,
) -> [u64; MUSE_GLIMMER_BUFFERS] {
    let rows = rows as u64;
    let floats = |n: u32| u64::from(n) * 4 * rows;
    let MuseGlimmerWidths {
        hidden,
        head_width,
        query_heads,
        kv_heads,
        projected_heads,
        feed_forward,
        layers,
        ..
    } = *widths;
    let plane = query_heads * head_width + 2 * kv_heads * head_width + projected_heads * head_width;
    let widest_k = u64::from(widths.widest_k());
    let work = match target {
        Some(t) => flash_decode_allocation(t, head_width, query_heads, kv_heads, limits),
        None => flash_decode_bytes(head_width, query_heads, kv_heads, limits),
    }
    .max(16);
    [
        floats(hidden),
        floats(hidden),
        floats(plane),
        floats(query_heads * head_width),
        floats(query_heads * head_width),
        // the SwiGLU epilogue's rows: one a feed-forward column
        floats(feed_forward),
        // the codes: a byte an element of the widest `K`, 16-byte pieces
        widest_k * rows,
        // the run sums: an `f32` a run of the widest `K`
        widest_k / u64::from(RUN.0) * 4 * rows,
        // the scales: an `f32` a token
        4 * rows,
        // the maximum words: two a layer a token (the sigmoid gate's and the SwiGLU's)
        2 * u64::from(layers) * 4 * rows,
        floats(head_width),
        work,
        floats(1),
    ]
}

/// **Every step buffer a dense engine running Muse Glimmer's program allocates at its build**, for the text shape
/// `shape` (a rank's pool shape in a group, `residency::layered_pool_shape`) and its `block` under `limits` on `target`
/// (the widest target's attention workspace where `None`), each at `rows` rows, for `share` (a group's rank, or the
/// whole model where `None`): the program's ([`buffer_sizes`]), each lane past the first's ([`LayeredLanes`]) and the
/// engine's own ([`DenseBuffers`]); what the working set prices as the pass scratch. `None` for a shape that states no
/// key/value rows or a block the shared partition refuses.
pub(crate) fn muse_glimmer_step_buffer_sizes(
    shape: &tenta_core_types::ModelShape,
    block: &MuseGlimmerMetadata,
    limits: &EngineLimits,
    target: Option<Target>,
    (rows, share): (usize, Option<&MuseGlimmerShare>),
) -> Option<Vec<u64>> {
    let share = match share {
        Some(share) => share.clone(),
        None => MuseGlimmerShare::whole(block).ok()?,
    };
    let widths = MuseGlimmerWidths::of(block, &share);
    let lanes = KvRows::of(shape)?.lanes();
    let stride = |lane: usize| lane_table_blocks(&lanes, lane, limits, 1);
    let at = EngineLimits {
        max_rows: rows,
        ..*limits
    };
    let mut sizes = buffer_sizes(&widths, limits, target, rows).to_vec();
    sizes.extend(slice_buffer_sizes(&share, rows));
    for lane in 1..lanes.lanes().len() {
        sizes.extend(super::layered::lane_buffer_sizes(&at, stride(lane)?));
    }
    sizes.extend(DenseBuffers::sizes(&at, widths.vocabulary, stride(0)?));
    sizes.push(crate::sampled_picker::SampledPicker::judge_bytes(rows) as u64);
    Some(sizes)
}

/// **The angle table Muse Glimmer's program holds in mapped host memory** ([`AngleTable`]): the rotating layers' one
/// table at every position `limits`' block table reaches (the full layers rotate nothing); host bytes the working set's
/// host part prices.
pub(crate) fn muse_glimmer_angle_table_pieces(
    block: &MuseGlimmerMetadata,
    limits: &EngineLimits,
) -> [u64; 1] {
    let positions = limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize;
    [angle_table_bytes(block.head_width, positions)]
}

/// **The plane a layer's matrix lies in**, by its source name: `(layer, 0)` for the q|k|v|gate plane, `(layer, 1)` for
/// the gate|up plane, `None` for a matrix of its own.
fn fused_plane(name: &str) -> Option<(usize, u8)> {
    let (index, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
    let plane = match suffix {
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_gate.weight" => 0,
        "ffn_gate.weight" | "ffn_up.weight" => 1,
        _ => return None,
    };
    Some((index.parse().ok()?, plane))
}

/// **The weights Muse Glimmer's program uploads, a buffer each**, from the manifest's records as the build cuts them:
/// the word table's `Q4_K` rows as stored, every other matrix in its one-run tiles (136 bytes a run a row), a layer's
/// q|k|v|gate and gate|up matrices summed into their one plane each, and every `F32` vector. `None` for a record of
/// another encoding or shape.
pub(crate) fn muse_glimmer_weight_sizes(
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
) -> Option<Vec<u64>> {
    let mut sizes = Vec::with_capacity(tensors.len());
    let mut planes = std::collections::BTreeMap::<(usize, u8), u64>::new();
    for source in tensors {
        match source.encoding {
            MUSE_GLIMMER_F32 => sizes.push(source.length),
            MUSE_GLIMMER_Q4_K if source.name == "token_embd.weight" => sizes.push(source.length),
            MUSE_GLIMMER_Q4_K => {
                let [k, n] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
                let (k, n) = (u32::try_from(k?).ok()?, n?);
                if !k.is_multiple_of(RUN.0) {
                    return None;
                }
                let landed = n.checked_mul(runs_row_bytes(k))?;
                match fused_plane(&source.name) {
                    Some(plane) => *planes.entry(plane).or_default() += landed,
                    None => sizes.push(landed),
                }
            }
            _ => return None,
        }
    }
    sizes.extend(planes.into_values());
    Some(sizes)
}

/// **The most host bytes a load's gate|up planes hold at once while the weights stream in** (`WeightFill::name_gate_up`):
/// the weights span's records walked in the order the load writes them (ascending offset, the order
/// `plugin::placing::Placing` places in), each arriving whole; a layer's `ffn_gate` or `ffn_up` whose partner has not
/// arrived is held from its arrival until the partner's same rows arrive, at its arriving bytes, and the answer is the
/// most held over the walk. A file storing each layer's gate before its up (Meta's) holds one matrix at most; one storing
/// every gate before any up holds every gate. On a card that shares the host's memory it is priced in the load's peak
/// (`plugin::models::plan_workspace`), so a file's order is priced, never refused.
pub(crate) fn muse_glimmer_gate_up_staging(
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
) -> u64 {
    let mut order: Vec<&tenta_execution_artifact::ManifestTensorDescriptor> = tensors
        .iter()
        .filter(|tensor| tensor.span == WEIGHTS_SPAN_KIND)
        .collect();
    order.sort_by_key(|tensor| tensor.offset);
    // each layer's half that arrived first, and its bytes, until its partner arrives
    let mut waiting = std::collections::BTreeMap::<usize, (bool, u64)>::new();
    let (mut held, mut most) = (0_u64, 0_u64);
    for tensor in order {
        let Some((layer, 1)) = fused_plane(&tensor.name) else {
            continue;
        };
        let gate = tensor.name.ends_with(".ffn_gate.weight");
        match waiting.get(&layer) {
            Some(&(first, bytes)) if first != gate => {
                held -= bytes;
                waiting.remove(&layer);
            }
            _ => {
                held += tensor.length;
                *waiting.entry(layer).or_default() = (gate, tensor.length);
                most = most.max(held);
            }
        }
    }
    most
}

/// **A grid rank's slice records and their fold** (ADR-0049 amendment of 2026-12-19, decision 1): each layer's attention
/// over the rank's slice leaves every (row, head)'s record of its key-head group's sixteen query heads, the heads it
/// projects in `own` (`[row][own_heads][record]`) and its pair peer's in `peer`; the pair's gather by columns lays both
/// ranks' `peer` rows side by side in `whole` (rank `2k + c`'s at `c` times a `peer` row), and the fold
/// (`paged_flash_split::paged_flash_fold_slices_f32`, `fold`) reads the rank's own heads of each slice in slice order.
struct MuseGlimmerSlices {
    rank: super::RankSlice,
    own: DeviceBuffer,
    peer: DeviceBuffer,
    whole: DeviceBuffer,
    fold: Function,
    _modules: Vec<Arc<LoadedModule>>,
}

/// **The bytes of a grid rank's record arrays for `rows` rows** ([`MuseGlimmerSlices`]: `own`, `peer`, `whole`), a
/// record a head of the share's width (`paged_flash_split::slice_record_floats`), the share's attended query heads less
/// the heads it projects its peer's; none for a share that is not sliced. What the build allocates and the working set
/// prices beside [`buffer_sizes`].
fn slice_buffer_sizes(share: &MuseGlimmerShare, rows: usize) -> Vec<u64> {
    if !share.attention.sliced() {
        return Vec::new();
    }
    let record = 4 * u64::from(
        crate::emitter::kernels::paged_flash_split::slice_record_floats(share.head_width),
    );
    let own = u64::from(share.projected_heads());
    let peer = u64::from(share.query_heads()).saturating_sub(own);
    let rows = rows as u64;
    let slices = share.attention.slices as u64;
    vec![
        rows * own * record,
        rows * peer * record,
        rows * peer * record * slices,
    ]
}

/// **Muse Glimmer's own part of a dense engine** ([`DenseProgram::MuseGlimmer`]).
pub(super) struct MuseGlimmerPart {
    #[cfg(test)]
    witness: Option<std::cell::RefCell<MuseWitness>>,
    #[cfg(test)]
    fail_before_codes: std::cell::Cell<bool>,
    token_prompts: bool,
    rows: Option<Arc<MuseRows>>,
    kernels: MuseGlimmerKernels,
    /// The rank's share of the model (one card: the whole).
    share: MuseGlimmerShare,
    layers: Vec<MuseGlimmerLayerPlanes>,
    /// The word table's `Q4_K` rows as stored (`kquant_q4k_gather_f32` reads them).
    word_table: DeviceBuffer,
    /// The untied head (`output.weight`): the vocabulary's rows over the hidden width, one-run tiles.
    head: RunsPlane,
    output_norm: DeviceBuffer,
    /// The rotating layers' angles at every position the table reaches.
    angles: AngleTable,
    /// [`MUSE_GLIMMER_PAIRS_INTERLEAVED`] (a GGUF: pairs `(2i, 2i + 1)`) or [`MUSE_GLIMMER_PAIRS_HALVES`]: the head
    /// preparation reads it (the rows stay as the file lays them).
    rotary_pairs: u32,
    window: u32,
    pitch: u32,
    epsilon: f32,
    post_epsilon: f32,
    /// The head's multiplier `m` (`logit_scale`), one multiply after the head's product.
    logit_scale: f32,
    skip_from: usize,
    buffers: MuseGlimmerBuffers,
    /// A grid rank's slice records and fold (`None` on one card and on a pair).
    slices: Option<MuseGlimmerSlices>,
    lanes: LayeredLanes,
    shape: DenseShape,
    /// **Meta's DFlash 2 drafter, where one is attached** (`dense::LayeredDrafter`, the dense engine's one drafter): the
    /// pass captures its taps ([`DenseEngine::muse_glimmer_capture`]), and its draft reads the program's raw word rows
    /// ([`Self::draft_word_rows`]) and its head ([`Self::draft_head`]).
    pub(super) drafter: Option<Box<super::LayeredDrafter>>,
}

/// One physical prompt schedule shared by all ranks. Each sandwich scatters
/// updates to these owners, then gathers codes and both metadata arrays.
/// Restore the full residual at the listed layers, including the last one.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct MuseRows {
    ranges: Vec<Range<u32>>,
    restore: Vec<bool>,
    width: u32,
    rows: u32,
}

impl MuseRows {
    const UNIT: u32 = 4;
    fn units(&self) -> u32 {
        self.rows / Self::UNIT
    }

    // A scale is four bytes. Four consecutive tokens align every field to
    // sixteen bytes. Cut these units (including uneven cuts) in every kernel.
    fn ranges(rows: u32, width: u32, ranks: usize, space: (u32, u32)) -> Option<Vec<Range<u32>>> {
        let elements = rows.checked_mul(width)?;
        let units = rows / Self::UNIT;
        if !rows.is_multiple_of(Self::UNIT)
            || !width.is_multiple_of(RUN.0)
            || elements < crate::tp::PUSH_TWO_SHOT_FROM
            || elements > space.0.min(space.1)
            || elements.checked_mul(4).is_none()
            || ranks < 2
            || ranks > units as usize
        {
            return None;
        }
        let ranges = (0..ranks)
            .map(|rank| {
                let (lo, hi) = crate::tp::owned_rows(rank, ranks, units).ok()?;
                Some(Self::UNIT * lo..Self::UNIT * hi)
            })
            .collect::<Option<Vec<_>>>()?;
        let mut ordered = ranges.clone();
        ordered.sort_unstable_by_key(|r| r.start);
        let mut next = 0;
        for r in ordered {
            if r.start != next || r.is_empty() || r.end > rows {
                return None;
            }
            next = r.end;
        }
        (next == rows).then_some(ranges)
    }
}

#[cfg(test)]
pub(crate) type MuseWitness = Vec<(usize, bool, Vec<u8>)>;

#[cfg(test)]
impl DenseEngine {
    /// One-shot refusal after the scatter, just before publishing codes.
    pub(crate) fn replace_codes_fault(&self, armed: bool) -> bool {
        let DenseProgram::MuseGlimmer(muse) = &self.program else {
            panic!("expected a Muse rank")
        };
        muse.fail_before_codes.replace(armed)
    }

    /// Enable readback for the next chunk and return the previous chunk.
    pub(crate) fn take_muse_witness(&mut self) -> MuseWitness {
        let DenseProgram::MuseGlimmer(muse) = &mut self.program else {
            panic!("expected a Muse rank")
        };
        assert!(muse.rows.is_none(), "a row schedule survived its prompt");
        muse.witness
            .replace(Default::default())
            .unwrap_or_default()
            .into_inner()
    }
}

impl DenseEngine {
    /// The sealed activation plan controls eligibility.
    pub(crate) fn set_muse_token_prompts(&mut self, enabled: bool) {
        if let DenseProgram::MuseGlimmer(muse) = &mut self.program {
            muse.token_prompts = enabled;
        }
    }

    /// Check the actual allocations before any rank enters the exchange.
    pub(crate) fn muse_rows(
        &self,
        rank: usize,
        ranks: usize,
        rows: usize,
        per: usize,
    ) -> Option<MuseRows> {
        let DenseProgram::MuseGlimmer(muse) = &self.program else {
            return None;
        };
        let group = self.group.as_ref()?;
        let share = &muse.share;
        let width = muse.shape.hidden;
        if !muse.token_prompts
            || muse.slices.is_none()
            || per <= 1
            || !rows.is_multiple_of(per)
            || rank != share.rank
            || group.rank != rank
            || ranks != share.ranks
            || rows > self.limits.max_rows
        {
            return None;
        }
        let rows = u32::try_from(rows).ok()?;
        let exchange = group.exchange.borrow();
        if exchange.ranks() != ranks || exchange.owned_rows(rows).is_none() {
            return None;
        }
        let ranges = MuseRows::ranges(rows, width, ranks, exchange.row_space()?)?;
        let b = &muse.buffers;
        let words = (rows * width) as usize;
        if b.update.len() < words * 4
            || b.x.len() < words * 4
            || b.codes.len() < words
            || b.sums.len() < words / RUN.0 as usize * 4
            || b.scales.len() < rows as usize * 4
        {
            return None;
        }
        // Full FP32 restoration bounds all three receives. Every array uses the
        // existing exchange parity and level areas, already charged at seal.
        let restore = (0..muse.layers.len())
            .map(|layer| {
                layer + 1 == muse.layers.len()
                    || muse
                        .drafter
                        .as_deref()
                        .is_some_and(|d| d.captures_layer(layer))
            })
            .collect();
        Some(MuseRows {
            ranges,
            restore,
            width,
            rows,
        })
    }

    /// Install or retire a single meeting's schedule.
    pub(crate) fn set_muse_rows(&mut self, plan: Option<Arc<MuseRows>>) {
        if let DenseProgram::MuseGlimmer(muse) = &mut self.program {
            muse.rows = plan;
        }
    }
}

impl MuseGlimmerPart {
    /// The program's layers.
    pub(super) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// **A draft's input rows**: the word table's raw `Q4_K` rows of the `m` ids in `ids`, `f32`, into `out` (the drafter
    /// embeds without the norm, `transformers`' note on Meta's DFlash 2 drafter; the pass's entry norms them, the drafter
    /// does not).
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn draft_word_rows(
        &self,
        ids: &DeviceBuffer,
        out: &DeviceBuffer,
        m: u32,
        stream: &crate::driver::Stream,
    ) -> R<()> {
        use crate::driver::Arg;
        let (hidden, vocabulary) = (self.shape.hidden, self.shape.vocabulary);
        let c = kquant_gemm::gather_launch_config(m, hidden)
            .map_err(|refusal| EngineError(format!("a draft's word gather: {refusal:?}")))?;
        self.kernels.word_gather.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&self.word_table),
                Arg::Ptr(ids),
                Arg::Ptr(out),
                Arg::U32(hidden),
                Arg::U32(vocabulary),
            ],
            Some(stream),
        )?;
        Ok(())
    }

    /// **A draft's logits**: the program's untied head over `m` proposal rows already quantised to per-token INT8
    /// (`codes`: the codes, their runs' sums and their scales, `q4k_token_quantize`'s), on the plain codes tile at the rows'
    /// tiling ([`product_tiling`]), into `logits` (`[m][vocabulary]`). **They leave for the selector as the raw head
    /// `W · h`, before the model's `logit_scale` and any cap** (the catalogue's Meta drafter: "the target's raw embedding
    /// and its head before the logit scale and the cap"): the selector adds its path scores to them, so a scale moves the
    /// proposals (the Apple GPU measured 2.44 greedy tokens a draft on `W · h` against 1.60 on `m · z`; the coordinator,
    /// 2026-12-19). **No cap is applied, as no drafter of any backend caps** (Gemma 4's of cap 30 included): at `T = 0` a
    /// cap is monotonic, so it would move no draft token, and the target decides acceptance; at `T > 0` rejection sampling
    /// holds for any draft distribution `q` as long as the `q` the acceptance ratio reads is the one the draft was drawn
    /// from, and the walk proposes greedily, so that `q` is one-hot at the proposed token (the host's shared rule).
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn draft_head(
        &self,
        [codes, sums, scales]: [&DeviceBuffer; 3],
        logits: &DeviceBuffer,
        m: u32,
        stream: &crate::driver::Stream,
    ) -> R<()> {
        use crate::driver::Arg;
        let tile = MuseTile {
            tiling: product_tiling(self.kernels.target, m),
            epilogue: TileEpilogue::Plain,
            input: TileInput::Codes,
        };
        let (_, kernel) = self
            .kernels
            .tiles
            .iter()
            .find(|(of, _)| *of == tile)
            .ok_or("the head's tile")?;
        let head = &self.head;
        let (row_tiles, groups) = tile.tiling;
        let c = tile_launch_config(head.k, head.n, m, row_tiles, groups, TileInput::Codes)
            .map_err(|refusal| EngineError(format!("a draft's head of {m} rows: {refusal:?}")))?;
        kernel.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&head.weights),
                Arg::Ptr(codes),
                Arg::Ptr(sums),
                Arg::Ptr(scales),
                Arg::Ptr(logits),
                Arg::U32(head.k),
                Arg::U32(head.n),
                Arg::U32(m),
            ],
            Some(stream),
        )?;
        Ok(())
    }
}

impl LayeredProgram for MuseGlimmerPart {
    fn dense_shape(&self) -> &DenseShape {
        &self.shape
    }

    fn layered_lanes(&self) -> &LayeredLanes {
        &self.lanes
    }

    fn step_origins(&self) -> &DeviceBuffer {
        &self.buffers.origins
    }

    fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn skip_from(&self) -> usize {
        self.skip_from
    }

    fn query_heads(&self) -> u32 {
        self.share.query_heads()
    }

    /// A pool of halves.
    fn element_bytes(&self) -> usize {
        2
    }

    /// The first full layer's lane, pool pair, key heads and head width.
    fn full_lane(&self) -> Option<(usize, usize, u32, u32)> {
        self.layers
            .iter()
            .find(|layer| !layer.sliding)
            .map(|layer| {
                (
                    layer.lane,
                    layer.slot,
                    self.share.kv_heads(),
                    self.share.head_width,
                )
            })
    }

    fn full_attention(&self) -> &FlashDecode {
        &self.kernels.attention
    }

    /// The one attention's grid (every layer's heads are one width and count).
    fn decode_grid(&self, longest: u32) -> u32 {
        let kv_heads = self.share.kv_heads();
        decode_grid_of(
            [
                (&self.kernels.attention, kv_heads),
                (&self.kernels.attention, kv_heads),
            ],
            longest,
        )
    }

    fn greedy_pick(&self) -> &Function {
        &self.kernels.greedy_pick
    }

    fn chain_ids(&self) -> &Function {
        &self.kernels.chain_ids
    }

    fn table_block_positions(&self) -> usize {
        CUDA_POOL_BLOCK_POSITIONS as usize * self.widest_slices()
    }

    fn widest_slices(&self) -> usize {
        self.share.attention.slices
    }

    /// No packed prompt pass while the forward pass is not written.
    fn packs_prompt_runs(&self) -> bool {
        false
    }
}

/// **The records of a Muse Glimmer image**, each held to its span, encoding and dimensions as the profile keeps it.
struct Records<'a> {
    metadata: &'a ResidentMetadata,
}

impl Records<'_> {
    fn source(&self, name: &str) -> R<&ResidentMetadataSource> {
        self.metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .ok_or_else(|| EngineError(format!("the Muse Glimmer image has no `{name}`")))
    }

    /// **The arriving bytes of the `Q4_K` matrix `name`**, held to `rows` rows of `columns` columns row-major in the
    /// weights span; a matrix of another encoding refused by tensor and encoding.
    fn matrix(&self, name: &str, rows: u32, columns: u32) -> R<usize> {
        let source = self.source(name)?;
        if source.destination_encoding != MUSE_GLIMMER_Q4_K {
            return Err(EngineError(format!(
                "`{name}` is stored in encoding {}: Muse Glimmer's program reads Q4_K matrices of one-run super-blocks \
                 alone",
                source.destination_encoding
            )));
        }
        let length = u64::from(rows) * u64::from(columns / RUN.0) * u64::from(RUN.1);
        if source.destination_span != WEIGHTS_SPAN_KIND
            || source.destination_rows != rows
            || source.destination_columns != columns
            || source.destination_row_padding != 0
            || !columns.is_multiple_of(RUN.0)
            || !rows.is_multiple_of(16)
            || source.destination_length != length
        {
            return Err(EngineError(format!(
                "`{name}` is not {rows} rows of {columns} Q4_K columns row-major in the weights span, whole 16-row tiles"
            )));
        }
        usize::try_from(length).map_err(fail)
    }

    /// **The `F32` vector `name` of `count` values on the card**, allocated unwritten and named in `fill`.
    fn vector_on(
        &self,
        card: &Arc<Card>,
        fill: &mut WeightFill,
        name: &str,
        count: u32,
    ) -> R<DeviceBuffer> {
        let source = self.source(name)?;
        let bytes = count as usize * 4;
        if source.destination_span != CONSTANTS_SPAN_KIND
            || source.destination_encoding != MUSE_GLIMMER_F32
            || source.destination_length != bytes as u64
        {
            return Err(EngineError(format!(
                "`{name}` is not {count} F32 values in the constants span"
            )));
        }
        let buffer = held::weight_of(card, bytes)?;
        fill.name(name, &buffer, (0, bytes), (WeightForm::Copy, Pull::F32s))?;
        Ok(buffer)
    }

    /// **The one-run plane of `parts`** (each a matrix's name and rows, in the plane's row order) over `columns`, on the
    /// card: allocated unwritten, each matrix named in `fill` at its rows' place, repacked as it arrives.
    fn plane(
        &self,
        card: &Arc<Card>,
        fill: &mut WeightFill,
        parts: &[(String, u32)],
        columns: u32,
    ) -> R<RunsPlane> {
        let row_bytes = usize::try_from(runs_row_bytes(columns)).map_err(fail)?;
        let rows: u32 = parts.iter().map(|(_, rows)| rows).sum();
        let weights = held::weight_of(card, rows as usize * row_bytes)?;
        let mut at = 0;
        for (name, part) in parts {
            self.matrix(name, *part, columns)?;
            let length = *part as usize * row_bytes;
            fill.name(
                name,
                &weights,
                (at, length),
                (WeightForm::Q4kRuns { k: columns }, Pull::Record),
            )?;
            at += length;
        }
        Ok(RunsPlane {
            weights,
            n: rows,
            k: columns,
        })
    }
}

impl Records<'_> {
    /// **The SwiGLU's gate|up plane** of `gate` and `up` (`rows` rows of `columns` each) on the card: allocated
    /// unwritten, both matrices named in `fill` as one interleaved plane ([`WeightFill::name_gate_up`]).
    fn gate_up_plane(
        &self,
        card: &Arc<Card>,
        fill: &mut WeightFill,
        (gate, up): (&str, &str),
        (rows, columns): (u32, u32),
    ) -> R<RunsPlane> {
        let row_bytes = usize::try_from(runs_row_bytes(columns)).map_err(fail)?;
        self.matrix(gate, rows, columns)?;
        self.matrix(up, rows, columns)?;
        let weights = held::weight_of(card, 2 * rows as usize * row_bytes)?;
        fill.name_gate_up(
            (gate, up),
            &weights,
            (0, rows as usize, columns as usize),
            Pull::Record,
        )?;
        Ok(RunsPlane {
            weights,
            n: 2 * rows,
            k: columns,
        })
    }
}

impl DenseEngine {
    /// **The drafter's capture of layer `layer`'s output** (ADR-0016 amendment of 2026-12-19): the pass's `m` rows of the
    /// residual after the layer's feed-forward sandwich, copied to the drafter's tap where the drafter reads that layer
    /// (`LayeredDrafter::capture`, queued in the pass, so a recorded decode graph carries it); nothing where no drafter is
    /// attached or it reads no such layer. The forward pass calls it after each layer's second sandwich, with that layer's
    /// own index.
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn muse_glimmer_capture(
        &self,
        muse: &MuseGlimmerPart,
        layer: usize,
        m: u32,
    ) -> R<()> {
        match muse.drafter.as_deref() {
            Some(drafter) => drafter.capture(layer, &muse.buffers.x, m, &self.stream),
            None => Ok(()),
        }
    }

    /// **The group's sum of a rank's partial `elements` values** in place (`partial`, a row-parallel product over the
    /// rank's own columns: the output projection's or the down product's, each scaled by its own rank's slice scale in
    /// its epilogue, ADR-0049 amendment of 2026-12-19 decision 3), queued behind the step's launches at the rank's
    /// exchange; nothing on one card. The forward pass calls it after the output and the down products, before the
    /// sandwich reads the update.
    ///
    /// # Errors
    /// What the exchange or the driver refuses.
    pub(super) fn muse_glimmer_group_sum(&self, partial: &DeviceBuffer, elements: u32) -> R<()> {
        match &self.group {
            Some(rank) => {
                rank.exchange
                    .borrow_mut()
                    .all_reduce(partial, elements, Some(&self.stream))
            }
            None => Ok(()),
        }
    }

    /// **A grid rank's fold of a layer's attention** (ADR-0049 amendment of 2026-12-19, decision 1) over `m` rows: the
    /// pair's gather by columns of each rank's records of the other's heads (ranks `2k` and `2k + 1` alone), then the
    /// fold of the rank's own heads' records of both slices in slice order
    /// (`paged_flash_split::paged_flash_fold_slices_f32`) into its attended rows (`[m][own_heads · head]` of the
    /// attention buffer), the bits of the shared rule's `partition::combine_slice_records` over the base-2 maxima, as a
    /// Gemma 4 pair's. The forward pass calls it after a layer's sliced attention, before the gate product.
    ///
    /// # Errors
    /// A rank not cut in slices, or what the exchange or the driver refuses.
    pub(super) fn muse_glimmer_fold_slices(&self, muse: &MuseGlimmerPart, m: u32) -> R<()> {
        use crate::driver::Arg;
        use crate::emitter::kernels::paged_flash_split;
        let records = muse
            .slices
            .as_ref()
            .ok_or("a fold of slices on a rank not cut in sequence slices")?;
        let group = self
            .group
            .as_ref()
            .ok_or("a layer cut in sequence slices off a tensor group")?;
        let head = muse.share.head_width;
        let words = paged_flash_split::slice_record_floats(head);
        let own_heads = records.rank.own_heads;
        let peer_heads = muse.share.query_heads() - own_heads;
        let peer_bytes = peer_heads * words * 4;
        group.exchange.borrow_mut().gather_columns(
            &[crate::engine::ColumnField {
                own: &records.peer,
                whole: &records.whole,
                bytes: peer_bytes,
            }],
            m,
            Some(&self.stream),
        )?;
        // the pair peer's records of this rank's heads: its block of each gathered row
        let theirs = super::layered::view_from(
            &records.whole,
            muse.share.peer_slice() * peer_bytes as usize,
        )?;
        let own = super::layered::view_from(&records.own, 0)?;
        let (own_pitch, whole_pitch) = (own_heads * words, 2 * peer_heads * words);
        let ((first, first_pitch), (second, second_pitch)) = if records.rank.slice == 0 {
            ((&own, own_pitch), (&theirs, whole_pitch))
        } else {
            ((&theirs, whole_pitch), (&own, own_pitch))
        };
        let config = paged_flash_split::paged_flash_combine_launch_config(m, own_heads, head)
            .ok_or("the fold of slices' launch")?;
        records.fold.launch(
            config.grid,
            config.block,
            0,
            &[
                Arg::View(first),
                Arg::View(second),
                Arg::Ptr(&muse.buffers.attention),
                Arg::U32(first_pitch),
                Arg::U32(second_pitch),
                Arg::U32(own_heads),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// **Muse Glimmer's program cut, for its weights to be placed as they arrive** ([`EngineCut`]): every buffer
    /// allocated and the engine assembled on `card` under `limits`, its matrices named in the cut's fill as one-run
    /// planes (the q|k|v|gate and gate|up planes fused), its word table as stored and its vectors as `f32`; a pool of
    /// halves laid out by the shape's lanes (`KvRows::lanes`, the sliding layers' rings), a pair a slot, whole or under
    /// the one byte budget (`one_budget`), its step buffers' tails past `scratch_floor`'s rows grown from `P`. Nothing
    /// is read from the image's spans: every record arrives into the fill.
    ///
    /// **A rank of a tensor group** (`place`, the 3090's groups, ADR-0049 amendment of 2026-12-19): its share of the
    /// heads and the feed-forward ([`MuseGlimmerShare::of`]) over `metadata`, the rank's (its split records the pieces it
    /// holds, its shape its pool's: `tp::layered_group::LayeredRankCut`); its pools whole for the seats, its partial
    /// sums met at the place's exchange ([`Self::muse_glimmer_group_sum`]). A sliced rank folds its pair's records before the gate.
    ///
    /// # Errors
    /// Limits that hold no step, metadata without a Muse Glimmer block that admits, a pool whose rows the program does
    /// not place, a record missing or of another encoding or shape, a rank place the program does not take, or a driver
    /// refusal.
    pub(crate) fn cut_muse_glimmer(
        card: &Arc<Card>,
        metadata: &ResidentMetadata,
        limits: EngineLimits,
        (one_budget, scratch_floor): (bool, Option<usize>),
        place: Option<super::DenseRankPlace>,
    ) -> R<EngineCut<Self>> {
        let weights_held = held::Held::open(card, held::HeldKind::Weights);
        let steps_held = held::Held::open(card, held::HeldKind::Steps);
        let t = target_of(card)?;
        if limits.seats == 0 || limits.max_rows == 0 || limits.max_blocks == 0 {
            return Err(EngineError(format!("limits {limits:?} hold no step")));
        }
        let block = metadata
            .muse_glimmer
            .as_ref()
            .ok_or("a Muse Glimmer image carries the Muse Glimmer text block")?;
        block
            .admit()
            .map_err(|error| EngineError(format!("the Muse Glimmer block: {error}")))?;
        if ![MUSE_GLIMMER_PAIRS_INTERLEAVED, MUSE_GLIMMER_PAIRS_HALVES]
            .contains(&block.rotary_pairs)
        {
            return Err(EngineError(format!(
                "the Muse Glimmer block names rotary pairs {}, neither interleaved nor halves",
                block.rotary_pairs
            )));
        }
        let share = match place.as_ref() {
            Some(place) => {
                if one_budget
                    || scratch_floor.is_some()
                    || place.whole_attention.is_some()
                    || place.replicated_key_heads
                {
                    return Err(EngineError(MUSE_GLIMMER_RANK_REFUSED.to_owned()));
                }
                let share = MuseGlimmerShare::of(block, place.exchange.ranks(), place.rank)?;
                if place.slice != share.rank_slice() {
                    return Err(EngineError(format!(
                        "rank {} of {} is placed in slice {:?}, not its share's {:?}",
                        place.rank,
                        place.exchange.ranks(),
                        place.slice,
                        share.rank_slice()
                    )));
                }
                share
            }
            None => MuseGlimmerShare::whole(block)?,
        };
        let rows =
            KvRows::of(&metadata.shape).ok_or("the Muse Glimmer shape states no key/value rows")?;
        let lanes = rows.lanes();
        let count = block.layers.len();
        let lane_slots = layer_lanes(&rows, &lanes, count)?;
        let pitch = u32::try_from(rows.row_elements()).map_err(fail)?;
        // a block is placed in 64 bits ([`LAYERED_BLOCK_OFFSET`]): its bytes one 32-bit word, the pool's blocks the
        // table's
        if !pitch.is_multiple_of(KV_ALIGN_ELEMENTS)
            || u64::from(pitch) * CUDA_POOL_BLOCK_POSITIONS as u64 * 2 >= 1 << 32
            || limits.pool_blocks > LAYERED_BLOCK_OFFSET.addressable_blocks(&[])
        {
            return Err(EngineError(format!(
                "Muse Glimmer's pool rows take a pitch of whole {KV_ALIGN_ELEMENTS}-element pieces, a block under 2^32 \
                 bytes and the blocks a table addresses, not a pitch of {pitch} over {} blocks",
                limits.pool_blocks
            )));
        }
        let (hidden, head) = (block.hidden, block.head_width);
        if !hidden.is_multiple_of(RUN.0) || block.sliding_window == 0 {
            return Err(EngineError(format!(
                "Muse Glimmer's program reads a hidden width of whole 256-column runs beside a window, not {hidden}"
            )));
        }
        let records = Records { metadata };
        let mut fill = WeightFill::default();
        let (query_rows, _, _, _) = share.query_plane();
        let (queries, keys, projected) = (
            share.query_heads() * head,
            share.kv_heads() * head,
            share.projected_heads() * head,
        );
        let feed_forward = share.feed_forward_width();
        let mut layers = Vec::with_capacity(count);
        for ((index, row), &(lane, slot)) in block.layers.iter().enumerate().zip(&lane_slots) {
            let name = |suffix: &str| format!("blk.{index}.{suffix}");
            let place = rows
                .place(index)
                .filter(|place| place.width == keys as usize)
                .ok_or("a Muse Glimmer layer has no place of its width in the pool's rows")?;
            if !place.offset.is_multiple_of(KV_ALIGN_ELEMENTS as usize) {
                return Err(EngineError(format!(
                    "layer {index}: its place begins at element {}, not at a whole {KV_ALIGN_ELEMENTS}-element piece",
                    place.offset
                )));
            }
            let query = records.plane(
                card,
                &mut fill,
                &[
                    (name("attn_q.weight"), queries),
                    (name("attn_k.weight"), keys),
                    (name("attn_v.weight"), keys),
                    (name("attn_gate.weight"), projected),
                ],
                hidden,
            )?;
            debug_assert_eq!(query.n, query_rows);
            layers.push(MuseGlimmerLayerPlanes {
                sliding: row.attention != MUSE_GLIMMER_FULL_ATTENTION,
                rotates: row.rotates != 0,
                lane,
                slot,
                offset: u32::try_from(place.offset).map_err(fail)?,
                query,
                output: records.plane(
                    card,
                    &mut fill,
                    &[(name("attn_output.weight"), hidden)],
                    projected,
                )?,
                gate_up: records.gate_up_plane(
                    card,
                    &mut fill,
                    (&name("ffn_gate.weight"), &name("ffn_up.weight")),
                    (feed_forward, hidden),
                )?,
                down: records.plane(
                    card,
                    &mut fill,
                    &[(name("ffn_down.weight"), hidden)],
                    feed_forward,
                )?,
                attention_norm: records.vector_on(
                    card,
                    &mut fill,
                    &name("attn_norm.weight"),
                    hidden,
                )?,
                query_gain: records.vector_on(
                    card,
                    &mut fill,
                    &name("attn_q_norm.weight"),
                    head,
                )?,
                key_gain: records.vector_on(card, &mut fill, &name("attn_k_norm.weight"), head)?,
                post_attention_norm: records.vector_on(
                    card,
                    &mut fill,
                    &name("post_attention_norm.weight"),
                    hidden,
                )?,
                feed_forward_norm: records.vector_on(
                    card,
                    &mut fill,
                    &name("ffn_norm.weight"),
                    hidden,
                )?,
                post_feed_forward_norm: records.vector_on(
                    card,
                    &mut fill,
                    &name("post_ffw_norm.weight"),
                    hidden,
                )?,
            });
        }
        // the word table's rows as stored, gathered a token at a time (a run of rows of any length lands as it is)
        let vocabulary = block.vocabulary;
        let table_bytes = records.matrix("token_embd.weight", vocabulary, hidden)?;
        let word_table = held::weight_of(card, table_bytes)?;
        fill.name(
            "token_embd.weight",
            &word_table,
            (0, table_bytes),
            (
                WeightForm::Plain {
                    step: RUN.1,
                    k: hidden,
                },
                Pull::Record,
            ),
        )?;
        let head_plane = records.plane(
            card,
            &mut fill,
            &[("output.weight".to_owned(), vocabulary)],
            hidden,
        )?;
        let output_norm = records.vector_on(card, &mut fill, "output_norm.weight", hidden)?;
        let kernels = MuseGlimmerKernels::load(
            card,
            (head, share.query_heads(), share.kv_heads()),
            share.attention.sliced(),
            &limits,
        )?;
        let widths = MuseGlimmerWidths::of(block, &share);
        let tiles = vec![1; lanes.lanes().len()];
        let stride = |lane: usize| {
            lane_table_blocks(&lanes, lane, &limits, 1)
                .ok_or_else(|| EngineError(format!("lane {lane} is past the pool's lanes")))
        };
        let mut tails =
            held::StepTails::new(scratch_floor.unwrap_or(limits.max_rows), limits.max_rows);
        let floor = EngineLimits {
            max_rows: tails.floor_rows().min(limits.max_rows),
            ..limits
        };
        let at = |rows: usize| buffer_sizes(&widths, &limits, Some(t), rows);
        let buffers =
            MuseGlimmerBuffers::new(card, &at(floor.max_rows), &at(limits.max_rows), &mut tails)?;
        let slices = share
            .rank_slice()
            .map(|rank| -> R<MuseGlimmerSlices> {
                let (low, high) = (
                    slice_buffer_sizes(&share, floor.max_rows),
                    slice_buffer_sizes(&share, limits.max_rows),
                );
                let mut each = low
                    .iter()
                    .zip(&high)
                    .map(|(low, bytes)| tails.zeros(card, *low, *bytes));
                let mut next =
                    || -> R<DeviceBuffer> { each.next().ok_or("a record array past the sizes")? };
                let (own, peer, whole) = (next()?, next()?, next()?);
                let mut modules = Vec::new();
                let fold = load_kernel(
                    card,
                    e(
                        crate::emitter::kernels::paged_flash_split::paged_flash_fold_slices_f32(
                            t, head,
                        ),
                    )?,
                    &mut modules,
                )?;
                Ok(MuseGlimmerSlices {
                    rank,
                    own,
                    peer,
                    whole,
                    fold,
                    _modules: modules,
                })
            })
            .transpose()?;
        let layered_lanes = LayeredLanes::cut(card, &lanes, tiles, (&floor, &limits), &mut tails)?;
        let positions = limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize;
        let frequencies = half_frequencies(head as usize, f32::from_bits(block.rope_base_bits));
        let shape = DenseShape {
            layers: lanes.width(),
            hidden,
            q_heads: share.query_heads(),
            kv_heads: 1,
            head_dim: pitch,
            rope_base: f32::from_bits(block.rope_base_bits),
            eps: f32::from_bits(block.epsilon_bits),
            feed_forward,
            vocabulary,
        };
        let part = MuseGlimmerPart {
            #[cfg(test)]
            witness: None,
            #[cfg(test)]
            fail_before_codes: std::cell::Cell::new(false),
            token_prompts: false,
            rows: None,
            kernels,
            share,
            layers,
            word_table,
            head: head_plane,
            output_norm,
            angles: AngleTable::mapped(card, &words(&angle_table(&frequencies, positions)))?,
            rotary_pairs: block.rotary_pairs,
            window: block.sliding_window,
            pitch,
            epsilon: f32::from_bits(block.epsilon_bits),
            post_epsilon: f32::from_bits(block.post_epsilon_bits),
            logit_scale: f32::from_bits(block.logit_scale_bits),
            skip_from: skip_from(&metadata.shape).unwrap_or(count),
            buffers,
            slices,
            lanes: layered_lanes,
            shape,
            drafter: None,
        };
        let mut maps = Vec::new();
        let (pools, pool_arena) = layered_pools(
            card,
            lanes.width(),
            (pitch as usize, part.element_bytes()),
            &limits,
            (one_budget, place.is_some()),
            &mut maps,
        )?;
        // a rank's place: its exchange, no gathered attention and no fused norms (each partial is summed, then the
        // program's own sandwich reads it)
        let group = place
            .map(|place| {
                super::DenseRank::of(
                    card,
                    place,
                    (0, &part.buffers.gate_up, limits.max_rows),
                    ("u", &|_| Ok(Vec::new())),
                )
            })
            .transpose()?;
        let mut buffers = DenseBuffers::new(card, &limits, vocabulary, stride(0)?, &mut tails)?;
        // (its drafter's proposals are drawn, so its verify rows are judged on the card)
        buffers.sampler.judging(card, target_of(card)?)?;
        // every buffer is cut and nothing is launched: the weights are written into `fill` before anything reads them
        let mut engine = Self::assemble(
            card,
            limits,
            DenseProgram::MuseGlimmer(Box::new(part)),
            (pools, maps),
            (buffers, None, tails),
            (weights_held, steps_held),
        )?;
        engine.pool_arena = pool_arena;
        engine.group = group;
        Ok(EngineCut::of(engine, fill))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_execution_artifact::muse_glimmer_30b_block;

    #[test]
    fn residual_groups_follow_the_tree_in_whole_aligned_units() {
        let width = 6656;
        let space = (1024 * width, 1024 * width);
        let ranges = |rows| MuseRows::ranges(rows, width, 4, space);
        for rows in [0, 1, 16, 24, 31, 33, 1025, 1028] {
            assert!(ranges(rows).is_none());
        }
        assert_eq!(ranges(32).unwrap(), [0..8, 16..24, 8..16, 24..32]);
        assert_eq!(ranges(36).unwrap(), [0..8, 16..24, 8..16, 24..36]);
        assert_eq!(ranges(44).unwrap(), [0..8, 20..32, 8..20, 32..44]);
        assert_eq!(ranges(128).unwrap(), [0..32, 64..96, 32..64, 96..128]);
        for ranks in [2, 4, 8] {
            for rows in (32..=1024).step_by(4) {
                let cuts = MuseRows::ranges(rows, width, ranks, space).unwrap();
                for (rank, cut) in cuts.iter().enumerate() {
                    let bits = ranks.trailing_zeros();
                    let i = rank.reverse_bits() >> (usize::BITS - bits);
                    let edge = |j| 4 * ((rows as usize / 4 * j) / ranks) as u32;
                    assert_eq!(*cut, edge(i)..edge(i + 1));
                    for pitch in [width, width / 256 * 4, 4, width * 4] {
                        assert_eq!(cut.start * pitch % 16, 0);
                        assert_eq!(cut.end * pitch % 16, 0);
                    }
                }
            }
        }
        assert!(MuseRows::ranges(128, width, 3, space).is_none());
        assert!(MuseRows::ranges(128, width - 1, 4, space).is_none());
        for limited in [(32 * width - 1, 32 * width), (32 * width, 32 * width - 1)] {
            assert!(MuseRows::ranges(32, width, 4, limited).is_none());
        }
    }

    /// **The 30B's shares**: one card is the whole (32 query heads over 2, an 8,704-row q|k|v|gate plane with k at 4,096,
    /// v at 4,352 and the gate at 4,608, 19,968 feed-forward columns); a pair splits the two key heads; four ranks are the
    /// grid of two key-head groups by two slices (each rank 16 query heads over its group's one key head, eight projected),
    /// their feed-forward 4,864, 5,120, 4,864 and 5,120 columns, and each rank's slice peer the other of its pair.
    ///
    /// **Mutation.** Cut the feed-forward at the 16-row tile alone (no 256-column runs): the four shares are 4,992 each.
    #[test]
    fn the_30bs_shares_are_the_whole_a_pair_and_a_grid_of_four() {
        let block = muse_glimmer_30b_block();
        let whole = MuseGlimmerShare::whole(&block).expect("one card");
        assert_eq!(
            (
                whole.query_heads(),
                whole.kv_heads(),
                whole.projected_heads()
            ),
            (32, 2, 32)
        );
        assert_eq!(whole.query_plane(), (8_704, 4_096, 4_352, 4_608));
        assert_eq!(whole.feed_forward, 0..19_968);
        let pair: Vec<MuseGlimmerShare> = (0..2)
            .map(|rank| MuseGlimmerShare::of(&block, 2, rank).expect("a pair"))
            .collect();
        for share in &pair {
            assert_eq!((share.query_heads(), share.kv_heads()), (16, 1));
        }
        let four: Vec<MuseGlimmerShare> = (0..4)
            .map(|rank| MuseGlimmerShare::of(&block, 4, rank).expect("a grid of four"))
            .collect();
        let widths: Vec<u32> = four
            .iter()
            .map(MuseGlimmerShare::feed_forward_width)
            .collect();
        assert_eq!(widths, [4_864, 5_120, 4_864, 5_120]);
        assert_eq!(widths.iter().sum::<u32>(), 19_968);
        assert_eq!(
            four.iter()
                .map(|share| share.rank_slice().unwrap().own_first)
                .collect::<Vec<_>>(),
            [0, 8, 0, 8]
        );
        for share in &four {
            assert_eq!(share.kv_heads(), 1);
            assert_eq!(share.attention.slices, 2);
            assert_eq!(share.peer_slice(), (share.rank & 1) ^ 1);
            assert_eq!(share.projected_heads(), 8);
        }
        assert!(MuseGlimmerShare::of(&block, 4, 4).is_err());
    }

    /// **The weights are priced at the planes the build cuts**: the 30B's records (every matrix `Q4_K`, every vector
    /// `F32`) give one q|k|v|gate plane and one gate|up plane a layer at 136 bytes a run a row, the word table at its
    /// stored 144, and every vector at its bytes; a record of another encoding prices nothing.
    ///
    /// **Mutation.** Price a plane's matrices at their arriving 144 bytes a run: the planes' sums move.
    #[test]
    fn the_weights_are_priced_at_the_planes_the_build_cuts() {
        let block = muse_glimmer_30b_block();
        let names = tenta_execution_artifact::muse_glimmer_source_names(&block);
        let tensors: Vec<tenta_execution_artifact::ManifestTensorDescriptor> = names
            .iter()
            .map(|name| {
                let (dimensions, encoding) =
                    tenta_execution_artifact::muse_glimmer_source_tensor(&block, name)
                        .expect("a name");
                let length = match encoding {
                    MUSE_GLIMMER_F32 => dimensions[0] * 4,
                    _ => dimensions[1] * dimensions[0] / 256 * 144,
                };
                tenta_execution_artifact::ManifestTensorDescriptor {
                    role: 0,
                    name: name.clone(),
                    dimensions,
                    encoding,
                    span: 0,
                    offset: 0,
                    length,
                    alignment: 256,
                    chunks: Vec::new(),
                    hash: tenta_core_types::hash::ContentHash::new(
                        tenta_core_types::hash::SchemaId::new("tentaforge-model-tensor", 2)
                            .expect("a schema"),
                        [0; 32],
                    ),
                    provenance: "fixture".to_owned(),
                }
            })
            .collect();
        let sizes = muse_glimmer_weight_sizes(&tensors).expect("priced");
        let layers = block.layers.len();
        // fourteen records a layer: six vectors, the output and down planes, and the two fused planes
        assert_eq!(sizes.len(), layers * 10 + 3);
        let run = 136_u64;
        let hidden = 6_656_u64;
        let plane = 8_704 * hidden / 256 * run;
        let gate_up = 39_936 * hidden / 256 * run;
        assert_eq!(
            sizes.iter().filter(|&&bytes| bytes == plane).count(),
            layers
        );
        assert_eq!(
            sizes.iter().filter(|&&bytes| bytes == gate_up).count(),
            layers
        );
        assert!(sizes.contains(&(202_048 * hidden / 256 * 144)));
        assert!(sizes.contains(&(202_048 * hidden / 256 * run)));
        let mut other = tensors.clone();
        other[0].encoding = 8;
        assert_eq!(muse_glimmer_weight_sizes(&other), None);
    }

    /// **The gate|up staging is priced by the file's order** ([`muse_glimmer_gate_up_staging`]): the 30B's records laid
    /// in a layer's gate, down and up order hold one gate matrix at most; every gate before any up holds every gate; a
    /// record of the constants span is never walked.
    ///
    /// **Mutation.** Release a half at its own arrival, or price only the first layer: the all-gates-first peak is one
    /// matrix.
    #[test]
    fn the_gate_up_staging_is_the_files_order() {
        let block = muse_glimmer_30b_block();
        let layers = block.layers.len();
        let matrix = 19_968_u64 * 6_656 / 256 * 144;
        let record =
            |name: String, offset: u64| tenta_execution_artifact::ManifestTensorDescriptor {
                role: 0,
                name,
                dimensions: vec![6_656, 19_968],
                encoding: MUSE_GLIMMER_Q4_K,
                span: 0,
                offset,
                length: matrix,
                alignment: 256,
                chunks: Vec::new(),
                hash: tenta_core_types::hash::ContentHash::new(
                    tenta_core_types::hash::SchemaId::new("tentaforge-model-tensor", 2)
                        .expect("a schema"),
                    [0; 32],
                ),
                provenance: "fixture".to_owned(),
            };
        let laid = |names: Vec<String>| -> Vec<_> {
            // listed in reverse, so the walk's order is the offsets', never the list's
            let mut records: Vec<_> = names
                .into_iter()
                .enumerate()
                .map(|(at, name)| record(name, at as u64 * matrix))
                .collect();
            records.reverse();
            records
        };
        let by_layer = laid(
            (0..layers)
                .flat_map(|layer| {
                    ["ffn_gate", "ffn_down", "ffn_up"]
                        .map(|part| format!("blk.{layer}.{part}.weight"))
                })
                .collect(),
        );
        assert_eq!(muse_glimmer_gate_up_staging(&by_layer), matrix);
        let gates_first = laid(
            ["ffn_gate", "ffn_up"]
                .into_iter()
                .flat_map(|part| (0..layers).map(move |layer| format!("blk.{layer}.{part}.weight")))
                .collect(),
        );
        assert_eq!(
            muse_glimmer_gate_up_staging(&gates_first),
            layers as u64 * matrix
        );
        let mut constants = gates_first;
        for tensor in &mut constants {
            tensor.span = 1;
        }
        assert_eq!(muse_glimmer_gate_up_staging(&constants), 0);
    }

    /// **The tiling of a pass is its target's measured decode tile to sixteen tokens and the prompt tile past them**,
    /// each one the program loads: on sm_86 and sm_89 four row tiles over one group to eight tokens and two to sixteen, on
    /// sm_121a two over two at every count to sixteen; every pass of at most [`ROWS_INPUT_TOKENS_MOST`] tokens one tiling
    /// (the sigmoid gate's tile is loaded at it alone).
    ///
    /// **Mutation.** Give sm_121a the 3090's row, or end its decode tiling at eight tokens: the sm_121a checks fail.
    #[test]
    fn a_passs_tiling_is_one_the_program_loads() {
        for target in [Target::Sm86, Target::Sm89] {
            assert_eq!(product_tiling(target, 1), (4, 1));
            assert_eq!(product_tiling(target, 8), (4, 1));
            assert_eq!(product_tiling(target, 9), (4, 2));
            assert_eq!(product_tiling(target, 16), (4, 2));
            assert_eq!(muse_tilings(target), [(4, 1), (4, 2), (8, 8)]);
        }
        for m in [1, 4, 5, 8, 9, 16] {
            assert_eq!(product_tiling(Target::Sm121a, m), (2, 2), "{m}");
        }
        assert_eq!(muse_tilings(Target::Sm121a), [(2, 2), (8, 8)]);
        for target in Target::ALL {
            assert!(MUSE_DECODE_TILINGS.iter().any(|(of, _)| *of == target));
            assert_eq!(product_tiling(target, 17), PROMPT_TILING);
            assert_eq!(product_tiling(target, 2_048), PROMPT_TILING);
            let tiles = muse_tiles(target);
            for m in 1..=ROWS_INPUT_TOKENS_MOST {
                assert_eq!(product_tiling(target, m), product_tiling(target, 1));
            }
            for m in [1, 5, 9, 17] {
                let tiling = product_tiling(target, m);
                for epilogue in [TileEpilogue::Plain, TileEpilogue::Silu] {
                    assert!(tiles.contains(&MuseTile::codes(tiling, epilogue)), "{m}");
                }
            }
            // two epilogues at each tiling, the sigmoid gate's and the rows tile
            assert_eq!(tiles.len(), 2 * muse_tilings(target).len() + 2);
        }
    }

    /// **A pass's launches are the sm_86 chain's at its token count**: one memset of the maximum words first; to four
    /// tokens the gate rows' sigmoid epilogue and the rows tile behind both gated products, past four the fused plane
    /// whole, the sigmoid gate's and the known-maximum quantisers and the codes tile; the SwiGLU epilogue at every count;
    /// every tile one the program loads.
    ///
    /// **Mutation.** Read the rows at eight tokens, or drop the memset: the plan's checks below fail.
    #[test]
    fn a_passs_launches_are_the_chain_at_its_token_count() {
        let layers = 52;
        for (target, m) in Target::ALL
            .into_iter()
            .flat_map(|target| [1, 2, 4, 5, 8, 16, 17, 2_048].map(|m| (target, m)))
        {
            let plan = muse_glimmer_step_plan(target, m, layers);
            let count = |launch: MuseLaunch| plan.iter().filter(|&&l| l == launch).count();
            assert_eq!(plan[0], MuseLaunch::ZeroMaxima, "{m}");
            assert_eq!(count(MuseLaunch::ZeroMaxima), 1);
            assert_eq!(count(MuseLaunch::Sandwich), 2 * layers);
            assert_eq!(count(MuseLaunch::GroupSum), 2 * layers);
            assert_eq!(count(MuseLaunch::FoldSlices), layers);
            // the drafter's tap after each layer's second sandwich, naming that layer
            let captures: Vec<(usize, usize)> = plan
                .iter()
                .enumerate()
                .filter_map(|(at, launch)| match launch {
                    MuseLaunch::Capture { layer } => Some((at, *layer)),
                    _ => None,
                })
                .collect();
            assert_eq!(
                captures.iter().map(|&(_, layer)| layer).collect::<Vec<_>>(),
                (0..layers).collect::<Vec<_>>(),
                "{m}"
            );
            for &(at, layer) in &captures {
                assert_eq!(plan[at - 1], MuseLaunch::Sandwich, "{m}: {at}");
                let sandwiches = plan[..at]
                    .iter()
                    .filter(|&&launch| launch == MuseLaunch::Sandwich)
                    .count();
                assert_eq!(sandwiches, 2 * (layer + 1), "{m}: layer {layer}");
            }
            // every sandwich reads a summed update
            for (at, launch) in plan.iter().enumerate() {
                if *launch == MuseLaunch::Sandwich {
                    assert_eq!(plan[at - 1], MuseLaunch::GroupSum, "{m}: {at}");
                }
            }
            let few = m <= ROWS_INPUT_TOKENS_MOST;
            let quantisers = usize::from(!few) * layers;
            assert_eq!(count(MuseLaunch::KnownQuantize), quantisers, "{m}");
            assert_eq!(count(MuseLaunch::SigmoidGateQuantize), quantisers, "{m}");
            for launch in &plan {
                if let MuseLaunch::Product { plane, tile } = *launch {
                    assert!(muse_tiles(target).contains(&tile), "{m}: {tile:?}");
                    let reads_rows = matches!(plane, MusePlane::Output | MusePlane::Down) && few;
                    assert_eq!(tile.input == TileInput::Rows, reads_rows, "{m}: {plane:?}");
                    let epilogue = match plane {
                        MusePlane::GateUp => TileEpilogue::Silu,
                        MusePlane::Gate => TileEpilogue::Sigmoid,
                        _ => TileEpilogue::Plain,
                    };
                    assert_eq!(tile.epilogue, epilogue, "{m}: {plane:?}");
                    if matches!(
                        plane,
                        MusePlane::QueryKeyValue | MusePlane::QueryKeyValueGate | MusePlane::Gate
                    ) {
                        assert_eq!(plane != MusePlane::QueryKeyValueGate, few, "{m}: {plane:?}");
                    }
                }
            }
        }
    }

    /// **A layer's matrices are named into their planes**: q, k, v and the gate into the first, the feed-forward's gate
    /// and up into the second, every other matrix its own.
    #[test]
    fn a_layers_matrices_lie_in_their_planes() {
        assert_eq!(fused_plane("blk.0.attn_q.weight"), Some((0, 0)));
        assert_eq!(fused_plane("blk.51.attn_gate.weight"), Some((51, 0)));
        assert_eq!(fused_plane("blk.7.ffn_up.weight"), Some((7, 1)));
        assert_eq!(fused_plane("blk.7.ffn_down.weight"), None);
        assert_eq!(fused_plane("output.weight"), None);
        assert_eq!(runs_row_bytes(6_656), 26 * 136);
    }
}
