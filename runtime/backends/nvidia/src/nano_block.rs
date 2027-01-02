// =============================================================================
// File: nano_block.rs
// Description: Coordinator Nano products over the consecutive rows of a prompt block.
// Example: let at = products.dense_rows(layer, tokens)?;
// =============================================================================

//! A matrix reads `[tokens, columns]` and answers one `[tokens, rows]` plane, so it crosses the card once for
//! several rows. Under the exact plan every row has the bits of its own one-row call, a block holds two rows up
//! to those of the target's [`PromptShape`], and one row stays with the one-row calls and their scratch.
//!
//! Under the plan's INT8 prompt activations the matrices that [`codes`] names, if [`Int8Weights`] has their encoding,
//! read their input as blocks of INT8 codes on the matrix units (`int8`), and the others keep the exact products. A
//! prompt row then has the same bits alone and in any block, but not those of a decode row, so a block may hold one
//! row. The input is coded on the card once for all the matrices that read it. A block of values with no finite
//! magnitude raises the word of its row, which the end of the pass reads, so none of them is taken for a finite result.
//!
//! Under the plan's BF16 prompt activations the matrices that `bf16::reader` names read the rows rounded to BF16 instead, and
//! everything else here is the exact plan's: the streams, the rows in FP32 and the other matrices. A prompt row again has the same
//! bits alone and in any block. A value that the rounding does not take raises the word of its row, and the words that a block has
//! raised by then go to the host in front of the router's scores, so no expert reads such a row.
//!
//! Under the plan's 16-bit decode activations every matrix that [`Int8Weights`] has the encoding of reads a decode row in
//! codes of sixteen bits on the same units (`tenta_quant::block_int16`). A pass of several rows codes each input once,
//! and a row alone has launches that code it themselves, for the same bits.
//!
//! The scratch here is one allocation of [`work`] bytes, apart from the one-row scratch. The residual streams
//! of the block stay at its end, and the rows that they leave for the next operator at its start. An operator
//! reads its rows there and answers where its update lies, unread. That place is the start itself or clear of
//! the rows, because the next rows go there while the update is read. Each call places its planes from the
//! actual row count and resolves every view before the first launch.

use super::super::side::SideRoad;
use super::super::tables::LaneTable;
use super::{
    BLOCK, GDP_ROWS, GateRoute, HEAD_LAYER, INDEX_QUERIES, KEY_AT, LATENT_ROW, MEANS_AT, MERGED_AT,
    Matrices, Member, Merged, NanoFeedForward, NanoTurn, Product, Projection, QUERY_AT,
    QUERY_BYTES, RATED, ROUTER_ROWS, ROW_AT, ROW_BYTES, SHARED_ROWS, SPARSE_AT, SPARSE_ROWS,
    WEIGHTS_AT, WIDEST, WIDTH, handoff_bytes, is_finite, shaped, values_of,
};
use crate::driver::{
    Arg, CLASS_GRANULE, Card, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap, Stream,
};
use crate::emitter::kernels::nano_prefill::{
    BLOCKS, prefill_grid, prefill_parts, prefill_parts_grid, prefill_product, prefill_views,
};
use crate::emitter::kernels::nemochonk::bf16::{
    MatrixShare, Stored, nano_bf16_grid, nano_bf16_rows, nano_bf16_rows_grid, nano_bf16_words,
};
use crate::emitter::kernels::nemochonk::block::{MOST_RUNS, MOST_TOKENS};
use crate::emitter::kernels::nemochonk::int8::{
    Int8Box, Int8Codes, Int8Form, Int8Matrix, Int8Out, Int8Weights, int8_boxed, int8_boxes,
    int8_dense_grid, int8_lone_grid, int8_product, int8_rows, int8_rows_grid, int8_views,
};
use crate::emitter::kernels::nemochonk::join::NANO_JOINED;
use crate::emitter::kernels::nemochonk::residual::{
    CODE_ROW, HALF_ROW, NANO_PACKET_BYTES, ResidualRows,
};
use crate::emitter::kernels::nemochonk::route::ROUTE_SCORES;
use crate::emitter::kernels::nemochonk::router::{ROUTER_TOKENS, nano_router_rows_grid};
use crate::emitter::kernels::nemochonk::small::{RATE_ROWS, SmallRows, nano_small_rows_grid};
use crate::emitter::kernels::nemochonk::sparse as index;
use crate::engine::EngineError;
use crate::kernel::{LaunchConfig, Target};
use std::ops::Range;
use std::sync::Arc;
use tenta_schedule::nemochonk::expert_route;

/// Rows of a pass whose sparse attention shares the room of its answers.
const SPARSE_QUERY_LANES: usize = 16;
/// Fewest rows whose routes are worth starting host threads for, and the most of them.
const SPREAD: usize = 64;
const THREADS: usize = 8;

/// Most slices of a pass. The experts' room holds the lines and the coded latent rows of as many as a pass has, and the
/// activations of some of their rows at a time (`routed::work`).
pub(in crate::nano_arena) const MOST_SLICES: usize = 8;
/// The places of the streams of a prompt: those slices, and behind them a block's of its own, whose pass may run while the
/// slices stand between two of their steps.
const PLACES: usize = MOST_SLICES + 1;

/// How a target cuts its prompts. The cut bounds memory and waits, and never a row's bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::nano_arena) struct PromptShape {
    /// Most rows of one block.
    pub(in crate::nano_arena) rows: usize,
    /// Blocks of one pass whose rows read the experts together, each a slice of it.
    pub(in crate::nano_arena) slices: usize,
    /// Rows of a block whose sparse attention shares its uploads and waits.
    pub(in crate::nano_arena) lanes: usize,
    /// The codes that its products read, where the plan asked for any.
    pub(in crate::nano_arena) codes: Option<Int8Codes>,
    /// Whether the products that [`super::super::bf16::reader`] names round its rows to BF16. Their streams, and all that the
    /// other operators read, are those of the exact plan.
    pub(in crate::nano_arena) rounds: bool,
}

impl PromptShape {
    /// The exact products cost a row the same in a block of 256 as in a wider one, whose planes only leave the caches.
    /// A block reads every expert that one of its rows picked once, and 256 rows already pick most of the 512.
    pub(in crate::nano_arena) const EXACT: Self = Self {
        rows: 256,
        slices: 1,
        lanes: SPARSE_QUERY_LANES,
        codes: None,
        rounds: false,
    };
    /// The experts of a block are read from memory once, and 2,048 rows pick hardly more of the 512 than 1,024 do.
    pub(in crate::nano_arena) const CODED: Self = Self {
        rows: MOST_TOKENS,
        codes: Some(Int8Codes::Eight),
        ..Self::EXACT
    };
    /// Rows rounded to BF16, in as wide a block for the same reason.
    pub(in crate::nano_arena) const BF16: Self = Self {
        rows: MOST_TOKENS,
        rounds: true,
        ..Self::EXACT
    };

    /// The decode rows of one pass. A pass reads every matrix of the coordinator once for all of them, and more rows would
    /// leave the bytes that they share behind the experts of each. Their scratch has the room of the codes either way.
    pub(in crate::nano_arena) const ROWS: Self = Self {
        rows: MOST_RUNS,
        slices: 1,
        lanes: SPARSE_QUERY_LANES,
        codes: Some(Int8Codes::Sixteen),
        rounds: false,
    };

    /// The blocks in which the prediction head reads a prompt. It takes the keys and values of a row alone, so a wider block
    /// would save no more than a few launches and cost the card its scratch.
    pub(in crate::nano_arena) const HEAD: Self = Self {
        codes: Some(Int8Codes::Eight),
        ..Self::EXACT
    };

    /// The blocks of a whole target or of one whose experts are `cached`. An expert crosses the bus at most once a
    /// block, and the slots do not bound the rows, because a block that names more experts than they hold runs its jobs
    /// in turns. A wider scratch would take room from the slots, so a cached target keeps the exact width.
    pub(in crate::nano_arena) const fn of(cached: bool, coded: bool) -> Self {
        match (cached, coded) {
            (_, false) => Self::EXACT,
            (false, true) => Self::CODED,
            (true, true) => Self {
                codes: Some(Int8Codes::Eight),
                ..Self::EXACT
            },
        }
    }

    /// The same blocks, up to `slices` of them in a pass. Only a whole target whose prompt reads codes or rounded rows has more
    /// than one: the exact products wait for arithmetic and not for the experts' bytes.
    pub(in crate::nano_arena) const fn sliced(self, slices: usize) -> Self {
        let whole = self.rows == MOST_TOKENS && self.has_own_products();
        let slices = if !whole || slices == 0 {
            1
        } else if slices > MOST_SLICES {
            MOST_SLICES
        } else {
            slices
        };
        // A scan reads the index once for all rows that lie in the room of the answers. A card of a group or a span has less
        // memory, and its pool pays for the room, so it keeps the smaller one.
        let lanes = if slices > 1 {
            8 * SPARSE_QUERY_LANES
        } else {
            self.lanes
        };
        Self {
            slices,
            lanes,
            ..self
        }
    }

    /// How the residual streams of these blocks lie. A prompt whose products read codes rounds them too; decode rows and the
    /// exact plan keep the host's.
    pub(in crate::nano_arena) const fn streams(self) -> ResidualRows {
        match self.codes {
            Some(Int8Codes::Eight) => ResidualRows::Bf16,
            Some(Int8Codes::Sixteen) | None => ResidualRows::F32,
        }
    }

    /// The blocks of a card of a tensor group, whose own rows of a prompt pass are one in each of two lanes ([`super::super::owned`]).
    /// All cards' rows of a lane go through the experts together, and more than those of two whole blocks hardly pick more of
    /// them.
    pub(in crate::nano_arena) const fn owned(ranks: usize) -> Self {
        let rows = 2 * MOST_TOKENS / ranks;
        Self {
            rows: if rows < MOST_TOKENS {
                rows
            } else {
                MOST_TOKENS
            },
            slices: 2,
            ..Self::CODED
        }
    }

    /// Most rows of one pass.
    pub(in crate::nano_arena) const fn most(self) -> usize {
        self.rows * self.slices
    }

    /// The place of a pass that is one block, behind those of the slices.
    pub(in crate::nano_arena) const fn lone(self) -> usize {
        if self.slices > 1 { self.slices } else { 0 }
    }

    /// Fewest rows of a block: one prompt row has a road of its own only where its arithmetic is a decode row's.
    const fn least(self) -> usize {
        if self.has_own_products() { 1 } else { 2 }
    }

    /// Whether a prompt row has other bits than a decode row.
    pub(in crate::nano_arena) const fn has_own_products(self) -> bool {
        self.codes.is_some() || self.rounds
    }
}

/// The block programs of a matrix that reads rows of codes.
#[derive(Clone)]
pub(super) struct CodedPrograms {
    /// The program of each entry of [`entries`] and its form, whose tile may be narrower than the entry's.
    tiles: Vec<(Arc<LoadedKernel>, Int8Matrix)>,
    target: Target,
}
/// Eights of rows of codes of those programs' tiles, and whether a block of the entry is one of them. Such a block has one
/// reader of each byte of a matrix and waits for memory, so its programs read ahead. Two readers lose by that from 129
/// tokens on ([`dense_form`] has the ones that do not).
const WIDE: [(u32, bool); 7] = [
    (24, false),
    (16, false),
    (24, true),
    (16, true),
    (8, true),
    (4, true),
    (2, true),
];
/// The same for decode rows, two rows of codes each.
const ROWS_WIDE: [(u32, bool); 4] = [(8, true), (4, true), (2, true), (1, true)];

const fn entries(codes: Int8Codes) -> &'static [(u32, bool)] {
    match codes {
        Int8Codes::Eight => &WIDE,
        Int8Codes::Sixteen => &ROWS_WIDE,
    }
}

/// The dense form of an entry of [`entries`] for `weights` and what is stored. Where the entry is wider than their widest
/// tile, its blocks are several. A wide tile of rows that take little shared memory is tall too, and any that activates its
/// rows into a prompt's codes. The long tile of a prompt takes its stages as boxes where the card and the weights have that
/// program ([`int8_boxed`]). The programs of decode rows read ahead on the GB10 alone: the asks are a tenth to a
/// half of a launch of theirs on the RTX 3090, whose memory answers the copies as fast without them.
const fn dense_form(
    target: Target,
    (weights, codes, out): (Int8Weights, Int8Codes, Int8Out),
    (tiles, one): (u32, bool),
) -> Int8Form {
    let widest = weights.widest(target, out);
    let whole = tiles <= widest;
    let asks = matches!((codes, target), (Int8Codes::Eight, _) | (_, Target::Sm121a));
    let tiles = if whole { tiles } else { widest };
    if !one && matches!(codes, Int8Codes::Eight) && int8_boxed(target, weights, tiles) {
        return Int8Form::Boxes;
    }
    let small = matches!(
        weights,
        Int8Weights::Q8_0 | Int8Weights::Mxfp4 | Int8Weights::Spans | Int8Weights::Threads
    );
    Int8Form::Dense {
        tiles,
        ahead: one && whole && asks && weights.loads_ahead(tiles),
        tall: matches!((codes, out), (Int8Codes::Eight, Int8Out::Activated))
            || tiles >= 16 && small,
    }
}

/// The entry of [`entries`] for a block of `tokens`: the first tile that holds them, because every tile reads the whole
/// matrix again and the reads bound the product. A tile past the block's end multiplies rows that nobody stores, and one of
/// 192 tokens takes a fifth longer than one of 128, so two of these are the faster ones for up to 256. The bits of a row are
/// the same in every tile.
const fn wide(codes: Int8Codes, tokens: usize) -> usize {
    match (codes, tokens) {
        (Int8Codes::Eight, 0..=16) => 6,
        (Int8Codes::Eight, 17..=32) => 5,
        (Int8Codes::Eight, 33..=64) => 4,
        (Int8Codes::Eight, 65..=128) | (Int8Codes::Sixteen, 0..=4) => 3,
        (Int8Codes::Eight, 129..=192) | (Int8Codes::Sixteen, 5..=8) => 2,
        (Int8Codes::Eight, 193..=256) | (Int8Codes::Sixteen, 9..=16) => 1,
        _ => 0,
    }
}

/// The entry for one matrix of `rows` in a prompt's block of `tokens` whose rule is [`wide`]. A matrix of few rows has fewer
/// tiles than the RTX 3090 has units, so tiles of fewer tokens finish sooner there, though each reads the matrix again
/// (measured on sm_86 over [`Int8Weights::Threads`]: 768 rows over 128 tokens in 15 us, not 53). A block of 65 to 128 tokens
/// takes two tiles of 64 that read ahead on the GB10, whatever its rows: a quarter less time than one of 128. A block's tile
/// holds a whole number of the narrower ones, and a row has the same bits in all of them.
const fn wide_for(
    (target, weights): (Target, Int8Weights),
    entry: usize,
    [rows, tokens]: [u32; 2],
) -> usize {
    match (target, weights) {
        (Target::Sm86, Int8Weights::Threads) => {}
        (Target::Sm121a, Int8Weights::Q8_0 | Int8Weights::Spans) => {
            return if matches!(tokens, 65..=128) { 4 } else { entry };
        }
        _ => return entry,
    }
    // Most tokens of a block in tiles of 32 and in tiles of 64.
    let [short, middle] = match rows {
        0..=1024 => [128, 512],
        1025..=2048 => [128, 1024],
        2049..=3072 => [64, 192],
        3073..=4608 => [32, 128],
        _ => return entry,
    };
    match tokens {
        0..=16 => entry,
        _ if tokens <= short => 5,
        _ if tokens <= middle => 4,
        _ => entry,
    }
}

/// Whether a prompt's `name` may read rows of codes under the plan. The router's scores, the rates of the recurrence, the
/// index of the sparse attention and the vocabulary keep the exact products (ADR-0050 amendment of 2026-12-22).
pub(in crate::nano_arena) fn codes(name: &str) -> bool {
    [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_gate",
        "attn_output",
        "ffn_up",
        "ffn_down",
        "ffn_up_shexp",
        "ffn_down_shexp",
        "ffn_latent_down",
        "ffn_latent_up",
    ]
    .contains(&name)
}

/// One matrix's program for each entry of [`BLOCKS`].
pub(super) type Programs = [Arc<LoadedKernel>; BLOCKS.len()];

/// FP32 bytes of one GDP token: the mixed row, the rates, and the result or its gate.
const MIXED: usize = 4 * 16896;
const RATES: usize = 4 * 96;
const RESULT: usize = 4 * 1536;
const _: () = assert!(
    4 * (GDP_ROWS[0] + GDP_ROWS[1] + GDP_ROWS[2]) as usize == MIXED
        && 4 * (GDP_ROWS[3] + GDP_ROWS[4]) as usize == RATES
        && 4 * GDP_ROWS[5] as usize == RESULT
);

// Scratch offsets of one token. A block multiplies each of them by its row count. The result takes the place of the
// consumed input, and the update that of the consumed result. The gated rows lie between the update and the projections:
// the history reads those on the side road until the layer ends.
const QKV_AT: usize = MIXED;
const GATED_AT: usize = ROW_BYTES;
const _: () = assert!(GATED_AT + RESULT <= QKV_AT && RESULT <= ROW_BYTES);
const RATES_AT: usize = QKV_AT + MIXED + RATES + RESULT;
/// The router's rows of a routed layer, what the router answers for them while the attention operator runs, and then the
/// codes that the block's products read. The streams lie behind the widest block, at a place that no row count moves.
const KEPT_AT: usize = RATES_AT + RATES;
const ROUTED_AT: usize = KEPT_AT + ROW_BYTES;
const CODES_AT: usize = ROUTED_AT + 4 * (ROUTER_ROWS[0] + ROUTER_ROWS[1]) as usize;
/// Bytes of the widest input of one token in `codes`, the merged row of the sparse attention.
const fn code_bytes(codes: Int8Codes) -> usize {
    codes.row_bytes(4096)
}
const _: () = assert!(4096 >= WIDTH && 4096 >= GDP_ROWS[5] as usize);

/// Rows of codes that a block of `rows` has room for: the widest tile reads whole tiles, of which 192 tokens end behind a block
/// of the most rows.
const fn code_rows(codes: Int8Codes, rows: usize) -> usize {
    match codes {
        Int8Codes::Eight => rows.next_multiple_of(192),
        Int8Codes::Sixteen => rows,
    }
}

/// Scratch bytes of a block of `shape` before its streams, which the slices of a pass take in turns.
const fn shared_work(shape: PromptShape) -> usize {
    let codes = match shape.codes {
        Some(codes) => code_rows(codes, shape.rows) * code_bytes(codes),
        None => 0,
    };
    let rounded = if shape.rounds {
        words_room(shape.rows) + shape.rows * (ROUNDED_ROW + ROUNDED_LATENT)
    } else {
        0
    };
    shape.rows * CODES_AT + codes + rounded
}

/// Bytes of one token's widest rounded row, and of its latent row. The activation between two matrices lies in the place of its
/// FP32 form, and the latent rows wait for the experts beside the rows of other products.
const ROUNDED_ROW: usize = 2 * WIDTH;
const ROUNDED_LATENT: usize = 2 * LATENT_ROW as usize;
const _: () = assert!(ROUNDED_ROW >= 2 * GDP_ROWS[5] as usize && ROUNDED_ROW >= ROUNDED_LATENT);

/// Bytes of the fault words that cross to the host in front of the router's scores.
const fn words_room(rows: usize) -> usize {
    (4 * rows).next_multiple_of(16)
}

/// Where the rounded input of a block's products lies, behind what the router answers, and behind it the rounded latent rows.
const fn rounded_at(tokens: usize) -> usize {
    tokens * CODES_AT + words_room(tokens)
}
const fn rounded_latents_at(tokens: usize) -> usize {
    rounded_at(tokens) + tokens * ROUNDED_ROW
}

/// What a row of a slice of `shape` has in a place of its own while the other slices of its pass run: the update of the shared
/// branch, the latent row as the experts read it, and what the reduction leaves of their lines.
const fn waits(shape: PromptShape) -> [usize; 3] {
    let latent = if shape.rounds {
        ROUNDED_LATENT
    } else {
        Int8Codes::Eight.row_bytes(LATENT_ROW as usize)
    };
    [ROW_BYTES, latent, 4 * LATENT_ROW as usize]
}

/// Scratch bytes of a pass of `shape`: the block's, the streams of each place, and where a pass has several slices, what waits
/// of each.
pub(in crate::nano_arena) const fn work(shape: PromptShape) -> usize {
    let waits = if shape.slices > 1 {
        let [update, latent, sums] = waits(shape);
        shape.most() * (update + latent + sums)
    } else {
        0
    };
    shared_work(shape) + (shape.lone() + 1) * shape.rows * shape.streams().bytes() + waits
}

/// Bytes of the scores of every row of a pass of decode rows, where they lie in its scratch, and all of it with the words
/// that its coding raises. Nothing reads those: a row that meets no number has no finite score.
pub(in crate::nano_arena) const ROWS_SCORES: usize =
    4 * PromptShape::ROWS.rows * tenta_core_types::ModelShape::nemochonk_nano().vocabulary;
const SCORES_AT: usize = work(PromptShape::ROWS);
const RAISED_AT: usize = SCORES_AT + ROWS_SCORES;
/// What the experts' branch of a pass of decode rows has behind them: its reduced latent rows, their expansion and the packet
/// of the reduction, and then the codes that its products read. No other operator uses them, so the branch runs beside the
/// layer's attention.
const BESIDE_AT: usize = RAISED_AT + 4 * PromptShape::ROWS.rows;
const BESIDE_CODES_AT: usize =
    BESIDE_AT + PromptShape::ROWS.rows * (4 * LATENT_ROW as usize + ROW_BYTES + NANO_PACKET_BYTES);
pub(in crate::nano_arena) const ROWS_WORK: usize =
    BESIDE_CODES_AT + PromptShape::ROWS.rows * Int8Codes::Sixteen.row_bytes(WIDTH);
const _: () = assert!(BESIDE_AT.is_multiple_of(16) && BESIDE_CODES_AT.is_multiple_of(16));

/// The granules either form's scratch is charged as.
const _: () = assert!(
    (work(PromptShape::CODED) as u64).div_ceil(CLASS_GRANULE) == 179
        && (work(PromptShape::CODED.sliced(2)) as u64).div_ceil(CLASS_GRANULE) == 247
        && (work(PromptShape::CODED.sliced(4)) as u64).div_ceil(CLASS_GRANULE) == 314
        && (work(PromptShape::EXACT) as u64).div_ceil(CLASS_GRANULE) == 24
        && (work(PromptShape::BF16) as u64).div_ceil(CLASS_GRANULE) == 200
        && (work(PromptShape::BF16.sliced(4)) as u64).div_ceil(CLASS_GRANULE) == 410
        && (work(PromptShape::BF16.sliced(8)) as u64).div_ceil(CLASS_GRANULE) == 620
);

/// Scratch offset of the router's rows of a block. In FP16 the codes of them lie behind.
pub(super) const fn kept_at(tokens: usize) -> usize {
    tokens * KEPT_AT
}
const _: () = assert!(HALF_ROW + CODE_ROW <= ROW_BYTES);

/// Where a turn leaves the rows of a block that its products read in codes.
pub(in crate::nano_arena) struct CodedTurn<'a> {
    /// The router's rows in FP16.
    pub(in crate::nano_arena) kept: DeviceView<'a>,
    /// The codes of the operator's rows, and those of the router's.
    pub(in crate::nano_arena) codes: [DeviceView<'a>; 2],
    /// The words of the rows.
    pub(in crate::nano_arena) raised: DeviceView<'a>,
    /// Whether the operator reads its rows in FP32 too.
    pub(in crate::nano_arena) whole: bool,
}

// Behind the rows of one token: both dense planes, and the sparse planes up to the update.
const _: () = assert!(2 * ROW_BYTES + 4 * WIDEST <= KEPT_AT);
const _: () = assert!(MEANS_AT + index::SPREAD <= KEPT_AT);
// A joined row lies behind the row that it is projected to, and its codes behind it.
const _: () = assert!(ROW_BYTES + NANO_JOINED + Int8Codes::Eight.row_bytes(2 * WIDTH) <= KEPT_AT);

/// Load the block programs of one matrix class. A program keeps its row count out of the text, so
/// matrices that differ only there share it.
pub(super) fn programs(
    card: &Arc<Card>,
    target: Target,
    modules: &ModuleMap,
    [code, columns, rows]: [u32; 3],
    bytes: u64,
    up: bool,
) -> Result<Programs, EngineError> {
    let load = |tokens: u32| {
        let named = |e: String| {
            EngineError(format!(
                "Nano block product type {code} [{rows}, {columns}] over {tokens} tokens: {e}"
            ))
        };
        let [input, out] = [columns, rows].map(|n| 4 * u64::from(n) * u64::from(tokens));
        let (kernel, _) = prefill_product(
            target,
            code,
            columns,
            [rows, tokens],
            [bytes, input, out],
            up,
        )
        .map_err(|e| named(format!("{e:?}")))?;
        modules
            .load(card, &kernel.descriptor, &kernel.image)
            .map_err(|e| named(e.to_string()))
    };
    let [a, b, c, d, e] = BLOCKS;
    Ok([load(a)?, load(b)?, load(c)?, load(d)?, load(e)?])
}

/// The launches of a few rows in FP32 over the matrices of one encoding that read them together.
pub(super) struct Tiled {
    code: u32,
    columns: u32,
    /// The places of the matrices in the list, and the rows of each.
    members: Vec<usize>,
    rows: Vec<u32>,
    /// The program of each entry of [`BLOCKS`] that a pass of so few rows fills.
    programs: [Option<Arc<LoadedKernel>>; BLOCKS.len()],
}

impl Tiled {
    /// Load them, or answer nothing where one of the matrices has less rows than a tile.
    pub(super) fn load(
        card: &Arc<Card>,
        target: Target,
        modules: &ModuleMap,
        (code, columns): (u32, u32),
        members: Vec<usize>,
        rows: Vec<u32>,
    ) -> Result<Option<Self>, EngineError> {
        let mut programs = [const { None }; BLOCKS.len()];
        for (program, tokens) in programs.iter_mut().zip(BLOCKS) {
            if prefill_parts_grid(code, columns, &rows, tokens).is_none() {
                continue;
            }
            let named = |e: String| {
                EngineError(format!(
                    "Nano launch type {code} [{rows:?}, {columns}] over {tokens} tokens: {e}"
                ))
            };
            let kernel = prefill_parts(target, code, columns, &rows, tokens)
                .map_err(|e| named(format!("{e:?}")))?;
            let loaded = modules.load(card, &kernel.descriptor, &kernel.image);
            *program = Some(loaded.map_err(|e| named(e.to_string()))?);
        }
        let any = programs.iter().any(Option::is_some);
        Ok(any.then_some(Self {
            code,
            columns,
            members,
            rows,
            programs,
        }))
    }

    /// The program over so many rows, its launch, and the first block of each matrix.
    fn over(&self, tokens: u32) -> Option<(&LoadedKernel, LaunchConfig, Vec<u32>)> {
        let entry = BLOCKS.iter().position(|&least| least <= tokens)?;
        let program = self.programs[entry].as_deref()?;
        let (launch, starts) = prefill_parts_grid(self.code, self.columns, &self.rows, tokens)?;
        Some((program, launch, starts))
    }
}

/// Load the block programs of a matrix of these weights and columns that reads rows of codes and stores `out`.
pub(super) fn coded_programs(
    card: &Arc<Card>,
    target: Target,
    modules: &ModuleMap,
    (weights, columns): (Int8Weights, u32),
    codes: Int8Codes,
    out: Int8Out,
) -> Result<CodedPrograms, EngineError> {
    let load = |entry: &(u32, bool)| {
        let matrix = Int8Matrix {
            weights,
            form: dense_form(target, (weights, codes, out), *entry),
            codes,
        };
        let tiles = matrix.tiles();
        let named = |e: String| {
            EngineError(format!(
                "Nano product {weights:?} [{columns}] over {tiles} in codes {codes:?}: {e}"
            ))
        };
        let kernel =
            int8_product(target, matrix, columns, out).map_err(|e| named(format!("{e:?}")))?;
        modules
            .load(card, &kernel.descriptor, &kernel.image)
            .map(|program| (program, matrix))
            .map_err(|e| named(e.to_string()))
    };
    let tiles: Result<_, _> = entries(codes).iter().map(load).collect();
    Ok(CodedPrograms {
        tiles: tiles?,
        target,
    })
}

/// The launch of a few decode rows over the matrices of one encoding.
pub(super) struct LoneLaunch {
    pub(super) function: Arc<LoadedKernel>,
    pub(super) grid: LaunchConfig,
    /// The block that each matrix starts at.
    pub(super) starts: Vec<u32>,
    /// The turns of its blocks, where the program goes down the rows.
    pub(super) turns: Option<u32>,
}

impl LoneLaunch {
    pub(super) fn over(self, members: Vec<Member>) -> Merged {
        Merged {
            function: self.function,
            grid: self.grid,
            members,
            starts: Some(self.starts),
            turns: self.turns,
        }
    }
}

/// Load the launch in `form` of a few decode rows over `rows` of each matrix of `columns` that stores its weights so, and
/// the block that each starts at. The activation that one stores is coded by the down projection itself.
pub(super) fn lone_program(
    card: &Arc<Card>,
    target: Target,
    modules: &ModuleMap,
    ((weights, columns), form): ((Int8Weights, u32), Int8Form),
    rows: &[u32],
    out: Int8Out,
) -> Result<LoneLaunch, EngineError> {
    let named = |e: String| {
        EngineError(format!(
            "Nano row over {weights:?} [{rows:?}, {columns}]: {e}"
        ))
    };
    let matrix = Int8Matrix {
        weights,
        form,
        codes: Int8Codes::Sixteen,
    };
    let kernel = int8_product(target, matrix, columns, coded_out(out, matrix.codes))
        .map_err(|e| named(format!("{e:?}")))?;
    let function = modules
        .load(card, &kernel.descriptor, &kernel.image)
        .map_err(|e| named(e.to_string()))?;
    let units = card.info().multiprocessors;
    let (grid, starts, turns) = int8_lone_grid(matrix, columns, rows, units)
        .ok_or_else(|| named("no launch".to_owned()))?;
    Ok(LoneLaunch {
        function,
        grid,
        starts,
        turns,
    })
}

/// The tensor map of one kind of box of a program over so many rows of a view. What a box holds past them is zeros.
fn box_map(
    card: &Card,
    view: &DeviceView<'_>,
    own: &Int8Box,
    rows: u32,
) -> Result<[u8; 128], EngineError> {
    let [inner, stride, rows] = [own.inner, own.stride, rows].map(u64::from);
    card.encode_tensor_map_2d(view, inner, rows, stride, own.width, own.rows, own.swizzle)
        .map_err(|e| EngineError(e.to_string()))
}

/// Tokens that a tile of an entry of [`entries`] reads.
const fn tile_tokens(codes: Int8Codes, entry: usize) -> usize {
    let rows = 8 * entries(codes)[entry].0 as usize;
    match codes {
        Int8Codes::Eight => rows,
        Int8Codes::Sixteen => rows / 2,
    }
}

/// What a matrix's programs over such codes store. Decode rows leave FP32 planes, those of the exact order.
pub(super) const fn coded_out(out: Int8Out, codes: Int8Codes) -> Int8Out {
    match (out, codes) {
        (Int8Out::Halves, Int8Codes::Sixteen) => Int8Out::Plain,
        _ => out,
    }
}

/// What the products of a block read in place of FP32 rows.
#[derive(Clone, Copy)]
enum RowForm {
    Codes(Int8Codes),
    /// BF16, to nearest.
    Rounded,
}

impl RowForm {
    const fn row_bytes(self, columns: usize) -> usize {
        match self {
            Self::Codes(codes) => codes.row_bytes(columns),
            Self::Rounded => 2 * columns,
        }
    }
}

/// The program that turns rows into codes or rounds them, and the words of the rows of a pass, each raised by a block of its row
/// with no finite magnitude, or by a value that is not rounded.
pub(in crate::nano_arena) struct RowCoding {
    program: Arc<LoadedKernel>,
    form: RowForm,
    pub(super) raised: Option<DeviceBuffer>,
}

impl RowCoding {
    /// Queue the coding of contiguous FP32 rows of `columns`, whose codes take the lanes' order (`int8_place`) and whose rounded
    /// values keep the rows'.
    pub(in crate::nano_arena) fn queue(
        &self,
        columns: usize,
        from: &DeviceView<'_>,
        to: &DeviceView<'_>,
        stream: Option<&Stream>,
    ) -> Result<(), EngineError> {
        let tokens = from.len() / (4 * columns).max(1);
        let raised = self
            .raised
            .as_ref()
            .filter(|words| words.len() >= 4 * tokens)
            .ok_or("Nano rows to code without their fault words")?;
        let grid = match ([columns, tokens].map(u32::try_from), self.form) {
            ([Ok(columns), Ok(tokens)], RowForm::Codes(_)) => {
                int8_rows_grid([columns, tokens]).map(|g| (columns, g))
            }
            ([Ok(width), Ok(_)], RowForm::Rounded) => {
                let bytes = [from.len(), to.len(), raised.len()];
                nano_bf16_rows_grid(tokens, columns, bytes).map(|g| (width, g))
            }
            _ => None,
        };
        let (columns, grid) = grid
            .filter(|_| {
                let aligned = [from, to].iter().all(|v| v.address().is_multiple_of(16));
                let whole = from.len() == 4 * columns * tokens;
                aligned && whole && to.len() == self.form.row_bytes(columns) * tokens
            })
            .ok_or("invalid Nano rows to code")?;
        let args = [
            Arg::View(from),
            Arg::View(to),
            Arg::Ptr(raised),
            Arg::U32(columns),
        ];
        self.program
            .launch(&grid, &args, stream)
            .map_err(|e| EngineError(e.to_string()))
    }
}

/// The block scratch and the staged call, if one is queued and unread.
pub(super) struct Block {
    pub(super) scratch: DeviceBuffer,
    /// The blocks that the scratch was allocated for.
    shape: PromptShape,
    pub(super) coding: Option<RowCoding>,
    /// The slice of the pass whose rows the block has.
    slice: usize,
    staged: [Option<(usize, Projection, usize)>; PLACES],
    /// The layer and the rows that the router has scored, and the bytes on their way to the host.
    scored: Option<(usize, usize, usize)>,
}

impl Block {
    /// The scratch of a prompt's blocks. Its fault words are the caller's.
    pub(super) fn prompt(card: &Arc<Card>, shape: PromptShape) -> Result<Self, EngineError> {
        Self::new(card, shape, card.alloc(work(shape))?, None)
    }

    /// The scratch of a pass of decode rows with their scores, whose products read `codes`.
    pub(super) fn rows(card: &Arc<Card>, codes: Option<Int8Codes>) -> Result<Self, EngineError> {
        let scratch = card.alloc(ROWS_WORK)?;
        let raised = scratch.alias(RAISED_AT, BESIDE_AT - RAISED_AT)?;
        let shape = PromptShape {
            codes,
            ..PromptShape::ROWS
        };
        Self::new(card, shape, scratch, Some(raised))
    }

    fn new(
        card: &Arc<Card>,
        shape: PromptShape,
        scratch: DeviceBuffer,
        raised: Option<DeviceBuffer>,
    ) -> Result<Self, EngineError> {
        let code = |form| -> Result<RowCoding, EngineError> {
            let target = super::target_of(card)?;
            let kernel = match form {
                RowForm::Codes(codes) => int8_rows(target, codes),
                RowForm::Rounded => nano_bf16_rows(target),
            };
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            let program = ModuleMap::new()
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(|e| EngineError(e.to_string()))?;
            Ok(RowCoding {
                program,
                form,
                raised,
            })
        };
        let rounded = shape.rounds.then_some(RowForm::Rounded);
        let form = shape.codes.map(RowForm::Codes).or(rounded);
        let coding = form.map(code).transpose()?;
        Ok(Self {
            scratch,
            shape,
            coding,
            slice: 0,
            staged: [None; PLACES],
            scored: None,
        })
    }

    /// Queue the queries and the cache planes of a sparse layer, and its index weights where it selects. `left` is whether the
    /// turn before left the codes of the rows.
    pub(super) fn queue_sparse(
        &self,
        arena: &DeviceBuffer,
        sparse: &Matrices,
        weights: Option<&Matrices>,
        left: bool,
        tokens: usize,
    ) -> Result<(), EngineError> {
        let planes = |matrices, input: Input, at: usize| {
            Planes::resolve(matrices, arena, self, input, tokens * at, tokens)
        };
        // the cache planes lie behind the queries
        const { assert!(KEY_AT == QUERY_AT + QUERY_BYTES) };
        let input = if left {
            Input::Coded(ROW_AT)
        } else {
            Input::Rows(ROW_AT)
        };
        let sparse = planes(sparse, input, QUERY_AT)?;
        let input = match sparse.coding {
            Some(_) => Input::Coded(ROW_AT),
            None => input,
        };
        let weights = weights.map(|weights| planes(weights, input, WEIGHTS_AT));
        let weights = weights.transpose()?;
        sparse.submit()?;
        weights.map_or(Ok(()), |weights| weights.submit())
    }

    /// Queue the index queries of a block's rows, from the normalized rows at the scratch start to the place behind all of
    /// them. The one matrix leaves each row whole, so some of the rows are a block of their own.
    pub(super) fn queue_index_queries(
        &self,
        arena: &DeviceBuffer,
        matrices: &Matrices,
        (tokens, own): (usize, Range<usize>),
    ) -> Result<(), EngineError> {
        let input = Input::Some(ROW_AT + own.start * ROW_BYTES, tokens);
        let at = tokens * ROW_BYTES + own.start * 4 * INDEX_QUERIES as usize;
        Planes::resolve(matrices, arena, self, input, at, own.len())?.submit()
    }

    /// Queue the index weights of every row of a block.
    pub(super) fn queue_index_weights(
        &self,
        arena: &DeviceBuffer,
        matrices: &Matrices,
        tokens: usize,
    ) -> Result<(), EngineError> {
        let (input, at) = (Input::Rows(ROW_AT), tokens * WEIGHTS_AT);
        Planes::resolve(matrices, arena, self, input, at, tokens)?.submit()
    }

    /// The launches over several matrices of a pass of so many rows, where these blocks are decode rows in codes. They code
    /// the rows themselves.
    fn few<'a>(&self, matrices: &'a Matrices, tokens: usize) -> &'a [Merged] {
        match self.shape.codes {
            Some(Int8Codes::Sixteen) => matrices.few(tokens),
            _ => &[],
        }
    }

    /// The programs that read a matrix's rows in codes, where these blocks do.
    fn coded<'a>(&self, matrix: &'a Product) -> Option<&'a CodedPrograms> {
        match self.shape.codes? {
            Int8Codes::Eight => matrix.coded.as_ref(),
            Int8Codes::Sixteen => matrix.turns.as_ref(),
        }
    }

    /// The program that reads a matrix's rows rounded, where these blocks do, and what it stores.
    fn rounded<'a>(&self, matrix: &'a Product) -> Option<&'a (Stored, Arc<LoadedKernel>)> {
        matrix.rounded.as_ref().filter(|_| self.shape.rounds)
    }

    /// Whether the planes of a GDP layer's queries, keys and values are in FP16.
    fn halved(&self, matrices: &Matrices) -> bool {
        let halved = |matrix: &Product| {
            let out = self.shape.codes.map(|codes| coded_out(matrix.out, codes));
            self.coded(matrix).is_some() && out == Some(Int8Out::Halves)
        };
        matrices.list[..3].iter().all(halved)
    }

    /// Where the codes of the input that the block's products read last lie. The place ends behind the widest
    /// block, so a tile that reads past the last token still reads scratch.
    const fn coded_at(tokens: usize) -> usize {
        tokens * CODES_AT
    }

    /// Where the input of the products lies in the form that they read ([`Self::coded_at`], or the rounded rows).
    const fn read_at(&self, tokens: usize) -> usize {
        if self.shape.rounds {
            rounded_at(tokens)
        } else {
            Self::coded_at(tokens)
        }
    }

    /// Where the router leaves its scores and the latent rows behind them. The words of a block that rounds its rows lie in front.
    const fn routed_at(&self, tokens: usize) -> usize {
        tokens * ROUTED_AT
            + if self.shape.rounds {
                words_room(tokens)
            } else {
                0
            }
    }

    /// Round the latent rows that the router leaves, and bring the words that the block's rows have raised so far in front of the
    /// scores. Answer where the words start and how many bytes lie from there to the end of the scores.
    fn queue_words(&self, tokens: usize) -> Result<[usize; 2], EngineError> {
        let coding = self.coding.as_ref();
        let words = coding.and_then(|c| Some((c, c.raised.as_ref()?)));
        let (coding, raised) = words.ok_or("rounded Nano rows without their fault words")?;
        let latent = ROUTER_ROWS[1] as usize;
        let (at, scores) = (tokens * ROUTED_AT, tokens * 4 * ROUTER_ROWS[0] as usize);
        let from = self.routed_at(tokens) + scores;
        let from = self.scratch.view(from, tokens * 4 * latent)?;
        let to = self
            .scratch
            .view(self.latents_at(tokens), tokens * ROUNDED_LATENT)?;
        coding.queue(latent, &from, &to, None)?;
        let own = raised.view(0, 4 * tokens)?;
        self.scratch.view(at, 4 * tokens)?.copy_from(&own)?;
        Ok([at, words_room(tokens) + scores])
    }

    /// Where the streams of the slice lie.
    const fn streams_at(&self) -> usize {
        shared_work(self.shape) + self.slice * self.shape.rows * self.shape.streams().bytes()
    }

    /// Where the `part`-th of [`waits`] lies for the slice `slice` of a pass. A pass of one block has none.
    const fn waits_at(&self, slice: usize, part: usize) -> Option<usize> {
        let shape = self.shape;
        if shape.slices < 2 || slice >= shape.slices {
            return None;
        }
        let mut at = shared_work(shape) + (shape.lone() + 1) * shape.rows * shape.streams().bytes();
        let waits = waits(shape);
        let mut before = 0;
        while before < part {
            at += shape.most() * waits[before];
            before += 1;
        }
        Some(at + slice * shape.rows * waits[part])
    }

    /// Where the shared branch of a routed layer leaves its update: behind its activation, or in the slice's own place.
    const fn shared_at(&self, tokens: usize) -> usize {
        match self.waits_at(self.slice, 0) {
            Some(own) => own,
            // the second of [`routed_places`]
            None => tokens * (ROW_BYTES + 4 * SHARED_ROWS as usize),
        }
    }

    /// Where the rounded latent rows of a routed layer wait for the experts: in the slice's own place, or in the block's.
    const fn latents_at(&self, tokens: usize) -> usize {
        match self.waits_at(self.slice, 1) {
            Some(own) => own,
            None => rounded_latents_at(tokens),
        }
    }

    /// Where the reduced latent rows of a routed layer lie: behind that update, or in the slice's own place.
    fn reduced_at(&self, tokens: usize) -> usize {
        let [_, _, latent, ..] = routed_places(tokens);
        self.waits_at(self.slice, 2).unwrap_or(latent)
    }
}

/// Device views of one staged GDP block, whose projections are planes and whose other rows are contiguous.
/// The caller queues the rates, the mixed rows, the result and the gated rows in that order.
pub(in crate::nano_arena) struct GdpBlock<'a> {
    /// Whether `qkv` is in FP16.
    pub(in crate::nano_arena) halved: bool,
    pub(in crate::nano_arena) qkv: DeviceView<'a>,
    pub(in crate::nano_arena) projected: DeviceView<'a>,
    pub(in crate::nano_arena) gate: DeviceView<'a>,
    pub(in crate::nano_arena) mixed: DeviceView<'a>,
    pub(in crate::nano_arena) rates: DeviceView<'a>,
    pub(in crate::nano_arena) result: DeviceView<'a>,
    pub(in crate::nano_arena) gated: DeviceView<'a>,
}

/// What a card of a tensor group leaves of a recurrent layer for its own rows of a block: the codes that the products of the heads
/// read, the rates' rows in front of the gate and behind it, and the gate.
pub(in crate::nano_arena) struct GdpFront<'a> {
    pub(in crate::nano_arena) codes: DeviceView<'a>,
    pub(in crate::nano_arena) projected: DeviceView<'a>,
    pub(in crate::nano_arena) gate: DeviceView<'a>,
    pub(in crate::nano_arena) rates: DeviceView<'a>,
}

/// The products of the queries, the keys and the values of some heads of the recurrence over the codes of a prompt's rows, as a
/// card of a tensor group has them for the rows of all cards. Its share of the matrices lies in the lanes' order.
pub(crate) struct NanoHeadPlanes {
    programs: CodedPrograms,
}

impl NanoHeadPlanes {
    /// Bytes of a row's codes.
    pub(crate) const ROW: usize = CODE_ROW;

    /// Bytes of so many rows of codes with what the widest tile reads behind them.
    pub(crate) const fn codes(rows: usize) -> usize {
        code_rows(Int8Codes::Eight, rows) * Self::ROW
    }

    pub(crate) fn load(card: &Arc<Card>, modules: &ModuleMap) -> Result<Self, EngineError> {
        let weights = (Int8Weights::Threads, WIDTH as u32);
        let target = super::target_of(card)?;
        let codes = Int8Codes::Eight;
        coded_programs(card, target, modules, weights, codes, Int8Out::Halves)
            .map(|programs| Self { programs })
    }

    /// Queue the product of a matrix of `rows` rows at `weights` and the codes of `tokens` rows, whose planes go to `to` in FP16. The
    /// codes have what a tile reads behind the last row.
    pub(crate) fn queue(
        &self,
        weights: u64,
        [codes, to]: [&DeviceView<'_>; 2],
        [rows, tokens]: [usize; 2],
        stream: &Stream,
    ) -> Result<(), EngineError> {
        let invalid = || EngineError::from("invalid Nano planes of some heads");
        let CodedPrograms { tiles, target } = &self.programs;
        let (form, out) = (Int8Codes::Eight, Int8Out::Halves);
        let shape = [rows, tokens].map(|n| u32::try_from(n).unwrap_or(0));
        let entry = wide(form, tokens);
        let entry = wide_for((*target, tiles[entry].1.weights), entry, shape);
        let (program, matrix) = &tiles[entry];
        let reads = tokens.next_multiple_of(tile_tokens(form, entry)) * Self::ROW;
        let views = [weights, codes.address(), to.address()];
        let grid = int8_dense_grid(*matrix, out, shape).filter(|_| {
            int8_views(out, views)
                && codes.len() >= reads
                && to.len() == out.line(form, rows) * tokens
        });
        let args = [
            Arg::U64(weights),
            Arg::View(codes),
            Arg::View(to),
            Arg::U32(shape[0]),
            Arg::U32(shape[1]),
        ];
        program
            .launch(&grid.ok_or_else(invalid)?, &args, Some(stream))
            .map_err(|e| EngineError(e.to_string()))
    }
}

/// Scratch offsets of a routed block behind its rows: the shared activation and output, the reduced latent rows, their
/// expansion and the packet of the reduction.
fn routed_places(tokens: usize) -> [usize; 5] {
    let latent = 4 * LATENT_ROW as usize;
    let shared = 4 * SHARED_ROWS as usize;
    let mut end = 0;
    [ROW_BYTES, shared, ROW_BYTES, latent, ROW_BYTES].map(|bytes| {
        end += tokens * bytes;
        end
    })
}

/// [`routed_places`] of what the experts' branch of a pass of decode rows has to itself: the reduced latent rows, their
/// expansion and the packet of the reduction.
fn beside_places(tokens: usize) -> [usize; 3] {
    let mut end = BESIDE_AT;
    [4 * LATENT_ROW as usize, ROW_BYTES, NANO_PACKET_BYTES].map(|bytes| {
        end += tokens * bytes;
        end - tokens * bytes
    })
}

/// Where the input rows of a group lie, as scratch bytes.
#[derive(Clone, Copy)]
enum Input {
    /// FP32 rows, coded first where a matrix of the group reads codes.
    Rows(usize),
    /// The same for some of the rows of a pass of so many. Their codes lie behind the whole pass, whose other rows have planes
    /// that are still to be read.
    Some(usize, usize),
    /// Those of the experts' branch of a pass of decode rows, whose codes have a place of their own.
    Beside(usize),
    /// The joined rows of a pass of so many, whose codes lie right behind them: they are wider than the room of any others.
    Joined(usize),
    /// FP32 rows whose codes the turn or the group before left behind.
    Coded(usize),
    /// Rows in FP16 with their codes behind them.
    Halved(usize),
    /// The codes of an activation, or its rounded values.
    Activated(usize),
}

/// Which form of the rows a launch reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reads {
    Floats,
    Codes,
    Halves,
}

struct Job<'a> {
    /// Which matrices of the group it multiplies, in ascending order.
    members: Vec<usize>,
    program: &'a LoadedKernel,
    launch: LaunchConfig,
    weights: DeviceView<'a>,
    reads: Reads,
    output: DeviceView<'a>,
    /// The words behind the views, and the lane map of a one-row program.
    words: Vec<u32>,
    table: Option<DeviceView<'a>>,
    /// The other matrices of a launch over several: their weights, lines, rows and first blocks.
    further: Vec<(DeviceView<'a>, DeviceView<'a>, [u32; 2])>,
    /// The word behind them.
    turns: Option<u32>,
    /// The tensor maps of a program whose stages are boxes.
    maps: Vec<[u8; 128]>,
}

/// Matrices that read one input block and write consecutive planes.
pub(super) struct Planes<'a> {
    jobs: Vec<Job<'a>>,
    /// The FP32 rows, where there are any.
    input: Option<DeviceView<'a>>,
    /// The rows in FP16, with what a tile reads behind them.
    halves: Option<DeviceView<'a>>,
    /// The rows of codes, where a matrix reads them, with what a tile reads behind them, or the rounded rows.
    codes: Option<DeviceView<'a>>,
    /// What codes them first, the columns of a row, and their own place.
    coding: Option<(&'a RowCoding, usize, DeviceView<'a>)>,
    output: DeviceView<'a>,
    scratch: &'a DeviceBuffer,
}

impl<'a> Planes<'a> {
    /// Resolve every view and launch before the first one is queued. Offsets are scratch bytes.
    fn resolve(
        matrices: &'a Matrices,
        arena: &'a DeviceBuffer,
        block: &'a Block,
        input: Input,
        start: usize,
        tokens: usize,
    ) -> Result<Self, EngineError> {
        let invalid = || EngineError::from("invalid Nano block product");
        let scratch = &block.scratch;
        let few = block.few(matrices, tokens);
        let turned = matrices.turned.as_ref();
        let turned = turned.and_then(|t| Some((t, t.program(tokens)?)));
        let tiled = &matrices.tiled;
        let matrices = &matrices.list;
        let columns = matrices.first().ok_or_else(invalid)?.columns;
        let count = u32::try_from(tokens).map_err(|_| invalid())?;
        let row = columns as usize;
        let form = block.shape.codes.unwrap_or(Int8Codes::Eight);
        let tile = wide(form, tokens);
        let (rows, codes, coding) = match input {
            Input::Rows(at) => (Some(at), block.read_at(tokens), block.coding.as_ref()),
            Input::Some(at, pass) => (Some(at), Block::coded_at(pass), block.coding.as_ref()),
            Input::Beside(at) => (Some(at), BESIDE_CODES_AT, block.coding.as_ref()),
            Input::Joined(at) => {
                let codes = at + tokens * NANO_JOINED;
                (Some(at), codes, block.coding.as_ref())
            }
            Input::Coded(at) => (Some(at), Block::coded_at(tokens), None),
            Input::Halved(at) => (None, at + tokens * HALF_ROW, None),
            Input::Activated(at) => (None, at, None),
        };
        let floats = rows
            .map(|at| scratch.view(at, 4 * row * tokens))
            .transpose()?;
        let halves = match input {
            Input::Halved(at) if row == WIDTH => {
                let read = tokens.next_multiple_of(ROUTER_TOKENS) * HALF_ROW;
                Some(scratch.view(at, read)?)
            }
            Input::Halved(_) => return Err(invalid()),
            _ => None,
        };
        let launch_of = |i: usize| {
            let places = few.iter().find_map(|launch| {
                let at = launch.members.iter().position(|m| m.matrix == i)?;
                Some((launch, at))
            });
            places.filter(|_| rows.is_some())
        };
        let any = matrices.iter().enumerate().any(|(i, m)| {
            let own = block.coded(m).is_some() || block.rounded(m).is_some();
            launch_of(i).is_none() && own
        });
        let rounds = block.shape.rounds;
        let line = if rounds {
            RowForm::Rounded.row_bytes(row)
        } else {
            form.row_bytes(row)
        };
        let coding = coding
            .filter(|_| any)
            .map(|coding| Ok((coding, row, scratch.view(codes, line * tokens)?)))
            .transpose()
            .map_err(|e: crate::driver::DriverError| EngineError::from(e))?;
        // a product over rounded rows reads none behind the last
        let reads = if rounds {
            tokens
        } else {
            tokens.next_multiple_of(tile_tokens(form, tile))
        };
        let codes = any.then(|| scratch.view(codes, line * reads)).transpose()?;
        let together: Vec<_> = tiled
            .iter()
            .filter(|_| floats.is_some() && block.shape.codes.is_none())
            .filter(|tiled| {
                let mut members = tiled.members.iter();
                members.all(|&of| matrices.get(of).is_some_and(|m| block.rounded(m).is_none()))
            })
            .filter_map(|tiled| Some((tiled, tiled.over(count)?)))
            .collect();
        let mut end = start;
        let mut jobs: Vec<Job<'_>> = Vec::with_capacity(matrices.len());
        for (member, matrix) in matrices.iter().enumerate() {
            if matrix.columns != columns {
                return Err(invalid());
            }
            let weights = arena.view(matrix.start, matrix.bytes)?;
            let out = coded_out(matrix.out, form);
            let launch = launch_of(member);
            let programs = block.coded(matrix).filter(|_| launch.is_none());
            let rounded = block.rounded(matrix);
            let len = match (programs, rounded) {
                (Some(_), _) => out.line(form, matrix.rows as usize) * tokens,
                (None, Some((Stored::Activated, _))) => 2 * matrix.rows as usize * tokens,
                _ => 4 * matrix.rows as usize * tokens,
            };
            let output = scratch.view(end, len)?;
            end += len;
            if let Some((launch, at)) = launch {
                let starts = launch.starts.as_ref().ok_or_else(invalid)?;
                if at > 0 {
                    // its launch began with an earlier matrix of the list
                    let first = launch.members[0].matrix;
                    let job = jobs.iter_mut().find(|job| job.members[0] == first);
                    let job = job.ok_or_else(invalid)?;
                    job.members.push(member);
                    job.further
                        .push((weights, output, [matrix.rows, starts[at]]));
                    continue;
                }
                jobs.push(Job {
                    members: vec![member],
                    program: &launch.function,
                    launch: launch.grid,
                    weights,
                    reads: Reads::Floats,
                    output,
                    words: vec![matrix.rows],
                    table: None,
                    further: Vec::new(),
                    turns: launch.turns,
                    maps: Vec::new(),
                });
                continue;
            }
            let place = |v: &DeviceView<'_>| (v.address(), v.len() as u64);
            let shared = together.iter().find_map(|(tiled, launch)| {
                let at = tiled.members.iter().position(|&of| of == member)?;
                Some((tiled.members[0], at, launch))
            });
            if let (Some(from), Some((first, at, (program, grid, starts)))) = (&floats, shared) {
                if !prefill_views(matrix.code, [&weights, from, &output].map(place)) {
                    return Err(invalid());
                }
                if at > 0 {
                    let job = jobs.iter_mut().find(|job| job.members[0] == first);
                    let job = job.ok_or_else(invalid)?;
                    job.members.push(member);
                    job.further
                        .push((weights, output, [matrix.rows, starts[at]]));
                    continue;
                }
                jobs.push(Job {
                    members: vec![member],
                    program,
                    launch: *grid,
                    weights,
                    reads: Reads::Floats,
                    output,
                    words: vec![matrix.rows, count],
                    table: None,
                    further: Vec::new(),
                    turns: None,
                    maps: Vec::new(),
                });
                continue;
            }
            let small = matrix.small.as_ref();
            let small = small.filter(|_| block.shape.codes == Some(Int8Codes::Eight));
            let mut job = Job {
                members: vec![member],
                program: &matrix.function,
                launch: matrix.grid,
                weights,
                reads: Reads::Floats,
                output,
                words: vec![matrix.rows, count],
                table: None,
                further: Vec::new(),
                turns: None,
                maps: Vec::new(),
            };
            if let Some(CodedPrograms { tiles, target }) = programs {
                let from = codes.as_ref().ok_or_else(invalid)?;
                let copy = matrix.spans.as_ref();
                if let Some(copy) = copy.filter(|_| form == Int8Codes::Eight) {
                    job.weights = copy.view()?;
                }
                let views = [&job.weights, from, &job.output].map(|v| v.address());
                let weights = (*target, tiles[tile].1.weights);
                let entry = match form {
                    Int8Codes::Eight => wide_for(weights, tile, [matrix.rows, count]),
                    Int8Codes::Sixteen => tile,
                };
                let (program, form) = &tiles[entry];
                job.launch = int8_dense_grid(*form, out, [matrix.rows, count])
                    .filter(|_| int8_views(out, views))
                    .ok_or_else(invalid)?;
                job.program = program;
                let table = matrix.table.as_ref().filter(|_| form.weights.tabled());
                job.table = table.map(LaneTable::view).transpose()?;
                job.reads = Reads::Codes;
                if matches!(form.form, Int8Form::Boxes) {
                    let scales = from.part(row, line * tokens - row)?;
                    let views = [&job.weights, from, &scales];
                    let rows = [matrix.rows, count, count];
                    for (map, (view, rows)) in
                        int8_boxes(columns).iter().zip(views.into_iter().zip(rows))
                    {
                        job.maps.push(box_map(scratch.card(), view, map, rows)?);
                    }
                }
            } else if let Some((stored, program)) = rounded {
                let from = codes.as_ref().ok_or_else(invalid)?;
                let share = MatrixShare {
                    rows: matrix.rows,
                    columns,
                };
                let views = [&job.weights, from, &job.output];
                let aligned = views.iter().all(|v| v.address().is_multiple_of(16));
                let bytes = views.map(DeviceView::len);
                job.launch = nano_bf16_grid(share, tokens, bytes, *stored)
                    .filter(|_| aligned)
                    .ok_or_else(invalid)?;
                job.words = nano_bf16_words(share, count).ok_or_else(invalid)?.to_vec();
                job.program = program;
                job.reads = Reads::Codes;
            } else if let (Some(from), Some(program)) = (&halves, &matrix.halves) {
                let views = [&job.weights, from, &job.output].map(DeviceView::len);
                job.launch = nano_router_rows_grid(tokens, views).ok_or_else(invalid)?;
                job.program = program;
                job.words = vec![count];
                job.reads = Reads::Halves;
            } else if let (Some(from), Some((target, of, program))) = (&floats, small) {
                if (*of, matrix.rows) == (SmallRows::Rates, RATE_ROWS[1]) {
                    // the launch over the matrix before it has both
                    let both = jobs.last_mut().filter(|both| {
                        both.members == [member - 1] && both.words.first() == Some(&RATE_ROWS[0])
                    });
                    let both = both.ok_or_else(invalid)?;
                    both.members.push(member);
                    both.further
                        .push((job.weights, job.output, [matrix.rows, 0]));
                    continue;
                }
                let views = [&job.weights, from, &job.output].map(DeviceView::len);
                job.launch = nano_small_rows_grid(*target, *of, [matrix.rows, count], views)
                    .ok_or_else(invalid)?;
                job.program = program;
            } else if let (Some(_), Some((turned, program))) = (&floats, turned) {
                // The copy that a few rows read has the bits of the file's rows.
                job.weights = turned.weights()?;
                job.launch = turned.grid;
                job.program = program;
                job.words = vec![turned.rows];
            } else if tokens == 1 {
                // The decode program, whose bits the block programs repeat.
                if floats.is_none() {
                    return Err(invalid());
                }
                job.words = vec![columns];
                job.table = matrix.table.as_ref().map(LaneTable::view).transpose()?;
            } else {
                let from = floats.as_ref().ok_or_else(invalid)?;
                let tile = BLOCKS
                    .iter()
                    .position(|&t| t <= count)
                    .ok_or_else(invalid)?;
                let views = [&job.weights, from, &job.output].map(place);
                job.launch = prefill_grid(
                    matrix.code,
                    columns,
                    [matrix.rows, count],
                    views.map(|(_, bytes)| bytes),
                )
                .filter(|_| prefill_views(matrix.code, views))
                .ok_or_else(invalid)?;
                let block = matrix.block.as_ref().ok_or_else(invalid)?;
                job.program = &block[tile];
            }
            jobs.push(job);
        }
        Ok(Self {
            jobs,
            input: floats,
            halves,
            codes,
            coding,
            output: scratch.view(start, end - start)?,
            scratch,
        })
    }

    /// Queue every matrix on the default stream.
    fn submit(&self) -> Result<(), EngineError> {
        self.submit_on(None)
    }

    /// Queue every matrix on a stream. A refused launch waits for the work already queued.
    fn submit_on(&self, stream: Option<&Stream>) -> Result<(), EngineError> {
        self.settled(self.queue(stream))
    }

    /// Queue the matrices that `aside` names on a road that starts here, and the others on the default stream beside them.
    /// The road stays open for the caller's own launches.
    fn submit_beside(
        &self,
        side: &SideRoad,
        aside: impl Fn(usize) -> bool,
    ) -> Result<(), EngineError> {
        let aside = |members: &[usize]| members.iter().all(|&member| aside(member));
        self.settled((|| {
            self.code(None)?;
            side.fork()?;
            self.launch(side.stream()?.as_deref(), aside)?;
            self.launch(None, |members| !aside(members))
        })())
    }

    fn settled(&self, queued: Result<(), EngineError>) -> Result<(), EngineError> {
        if queued.is_err() {
            // A thread that records has nothing to wait for, and its wait is refused.
            let _ = self.scratch.card().synchronize();
        }
        queued
    }

    fn queue(&self, stream: Option<&Stream>) -> Result<(), EngineError> {
        self.code(stream)?;
        self.launch(stream, |_| true)
    }

    /// Queue the coding of the input rows, where a matrix reads codes that nothing left there before.
    fn code(&self, stream: Option<&Stream>) -> Result<(), EngineError> {
        if let (Some(from), Some((coding, columns, to))) = (&self.input, &self.coding) {
            coding.queue(*columns, from, to, stream)?;
        }
        Ok(())
    }

    /// Queue the launches over matrices whose places in the list are chosen.
    fn launch(
        &self,
        stream: Option<&Stream>,
        chosen: impl Fn(&[usize]) -> bool,
    ) -> Result<(), EngineError> {
        for job in self.jobs.iter().filter(|job| chosen(&job.members)) {
            let input = match job.reads {
                Reads::Floats => &self.input,
                Reads::Codes => &self.codes,
                Reads::Halves => &self.halves,
            };
            let input = input.as_ref().ok_or("missing Nano block input")?;
            let mut args = vec![
                Arg::View(&job.weights),
                Arg::View(input),
                Arg::View(&job.output),
            ];
            args.extend(job.words.iter().map(|&word| Arg::U32(word)));
            args.extend(job.table.as_ref().map(Arg::View));
            for (weights, output, words) in &job.further {
                args.extend([Arg::View(weights), Arg::View(output)]);
                args.extend(words.map(Arg::U32));
            }
            args.extend(job.turns.map(Arg::U32));
            args.extend(job.maps.iter().map(Arg::Map));
            job.program
                .launch(&job.launch, &args, stream)
                .map_err(|e| EngineError(e.to_string()))?;
        }
        Ok(())
    }
}

/// What the host has of a routed block.
pub(in crate::nano_arena) struct RoutedRows {
    pub(in crate::nano_arena) routes: Vec<GateRoute>,
    /// The latent rows, where it packs them.
    pub(in crate::nano_arena) latents: Option<Vec<f32>>,
    /// The rows whose words were raised by then, where the block rounds its rows. No expert may read one.
    pub(in crate::nano_arena) raised: Vec<bool>,
}

impl Block {
    fn stage(&mut self, call: (usize, Projection, usize)) {
        self.staged[self.slice] = Some(call);
    }

    fn unstage(&mut self) -> Option<(usize, Projection, usize)> {
        self.staged[self.slice].take()
    }
}

impl NanoFeedForward {
    /// Turn the prompt's block to a slice of the pass, whose rows raise `raised`.
    pub(in crate::nano_arena) fn on_slice(
        &mut self,
        slice: usize,
        raised: DeviceBuffer,
    ) -> Result<(), EngineError> {
        let block = &mut self.several[BLOCK];
        if slice > block.shape.lone() {
            return Err("invalid Nano slice".into());
        }
        block.slice = slice;
        self.raise_into(raised);
        Ok(())
    }

    /// The place of a pass that is one block.
    pub(in crate::nano_arena) const fn lone_place(&self) -> usize {
        self.several[BLOCK].shape.lone()
    }

    /// Let the other slices of a pass run between [`Self::route_rows`] of this one and its [`Self::expand_rows`], for which its
    /// stage, the shared branch's update and its latent rows wait in places of the slice's own. Rounded ones have lain there since
    /// [`Self::score_rows`].
    pub(in crate::nano_arena) fn wait_for_experts(
        &mut self,
        layer: usize,
        pass: NanoTurn,
    ) -> Result<(), EngineError> {
        let block = &self.several[pass.place()];
        let routed = Some((layer, Projection::Router, pass.tokens()));
        if block.staged[block.slice] != routed {
            return Err("no Nano slice that waits for its experts".into());
        }
        if !block.shape.rounds {
            self.code_latents(pass)?;
        }
        self.failed = false;
        Ok(())
    }

    /// Queue the coding of the latent rows that the router of a slice has left, into the slice's own place.
    pub(in crate::nano_arena) fn code_latents(&self, pass: NanoTurn) -> Result<(), EngineError> {
        let block = &self.several[pass.place()];
        let tokens = pass.tokens();
        let own = block.waits_at(block.slice, 1);
        let own = own.ok_or("a Nano block that waits for nothing")?;
        let (plane, coding) = self
            .latents(tokens)?
            .ok_or("Nano latent rows without codes")?;
        let codes = block.scratch.view(own, tokens * waits(block.shape)[1])?;
        coding.queue(LATENT_ROW as usize, &plane, &codes, None)
    }

    /// The latent rows of a slice that waits as the experts read them, `rows` of them.
    pub(in crate::nano_arena) fn waiting_latents(
        &self,
        slice: usize,
        rows: usize,
    ) -> Result<DeviceBuffer, EngineError> {
        let block = &self.several[BLOCK];
        let own = block.waits_at(slice, 1).ok_or("invalid Nano slice")?;
        Ok((block.scratch).alias(own, rows * waits(block.shape)[1])?)
    }

    /// Where the reduction leaves the latent rows of a slice that waits, `rows` of them.
    pub(in crate::nano_arena) fn waiting_sums(
        &self,
        slice: usize,
        rows: usize,
    ) -> Result<DeviceView<'_>, EngineError> {
        let block = &self.several[BLOCK];
        let own = block.waits_at(slice, 2).ok_or("invalid Nano slice")?;
        Ok((block.scratch).view(own, rows * waits(block.shape)[2])?)
    }

    /// Whether a pass of these rows may be queued. One decode row may be a pass too.
    pub(in crate::nano_arena) fn admits(&self, pass: NanoTurn) -> bool {
        let least = match pass {
            NanoTurn::Row => return !self.failed,
            NanoTurn::Rows(_) => 1,
            NanoTurn::Block(_) => self.several[pass.place()].shape.least(),
        };
        let shape = self.several[pass.place()].shape;
        !self.failed && (least..=shape.rows).contains(&pass.tokens())
    }

    /// The form of the rows that the turn before an operator, a layer's mixer or the feed-forward behind it, leaves for it:
    /// whether FP32 rows lie beside the codes, and nothing where there are no codes, as in every pass of decode rows. A
    /// router's rows that no program reads in FP16 keep every row of their turn in FP32. The index queries of a sparse layer
    /// read FP32 rows, and so does its index key, a matrix of the same group that never reads codes.
    fn coded(&self, (layer, feeds): (usize, bool), pass: NanoTurn) -> Option<bool> {
        let prompt = matches!(pass, NanoTurn::Block(_));
        let eight = prompt && self.several[pass.place()].shape.codes == Some(Int8Codes::Eight);
        let coded = |m: &Product| m.coded.is_some();
        let own = if feeds {
            self.blocks.get(&layer).map(|[up, _]| up)
        } else {
            self.projections.get(&(layer, Projection::Attention))
        };
        let own = own.filter(|own| eight && own.list.iter().any(coded))?;
        let kept = self.projections.get(&(layer, Projection::Router));
        let kept = kept.filter(|_| !feeds);
        let ready = |kept: &Matrices| kept.list.iter().all(|m| coded(m) || m.halves.is_some());
        let whole = !own.list.iter().all(coded);
        kept.is_none_or(ready).then_some(whole)
    }

    /// The rows of an operator as [`Self::coded`] says they lie.
    fn input(&self, operator: (usize, bool), pass: NanoTurn) -> Input {
        match self.coded(operator, pass) {
            Some(_) => Input::Coded(ROW_AT),
            None => Input::Rows(ROW_AT),
        }
    }

    /// Where the turn before an operator leaves codes, if it does.
    pub(in crate::nano_arena) fn coded_rows(
        &self,
        operator: (usize, bool),
        pass: NanoTurn,
    ) -> Result<Option<CodedTurn<'_>>, EngineError> {
        let Some(whole) = self.coded(operator, pass) else {
            return Ok(None);
        };
        let tokens = pass.tokens();
        let block = &self.several[pass.place()];
        let raised = block
            .coding
            .as_ref()
            .and_then(|coding| coding.raised.as_ref());
        let raised = raised.ok_or("Nano rows to code without their fault words")?;
        let kept = kept_at(tokens);
        let codes = [Block::coded_at(tokens), kept + tokens * HALF_ROW];
        let [own, others] = codes.map(|at| block.scratch.view(at, tokens * CODE_ROW));
        Ok(Some(CodedTurn {
            kept: block.scratch.view(kept, tokens * HALF_ROW)?,
            codes: [own?, others?],
            raised: raised.view(0, 4 * tokens)?,
            whole,
        }))
    }

    /// `dense` for a block. Every operator of a block starts from the rows at the scratch start.
    pub(in crate::nano_arena) fn dense_rows(
        &mut self,
        layer: usize,
        pass: NanoTurn,
    ) -> Result<usize, EngineError> {
        let tokens = pass.tokens();
        let [up, down] = self
            .blocks
            .get(&layer)
            .filter(|[up, _]| self.admits(pass) && up.list[0].rows as usize <= WIDEST)
            .ok_or("invalid Nano feed-forward block")?;
        let arena = &self.arenas.buffers[0];
        let block = &self.several[pass.place()];
        let mid = tokens * ROW_BYTES;
        let last = mid + 4 * up.list[0].rows as usize * tokens;
        let input = self.input((layer, true), pass);
        let [up, down] = pair([up, down], arena, block, input, [mid, last], tokens)?;
        self.failed = true;
        up.submit()?;
        down.submit()?;
        self.failed = false;
        Ok(last)
    }

    /// Queue the router over the rows that wait for it, and the copy of its scores to the host, with the latent rows where
    /// the host packs the `latents`. The operators up to `route_rows` for the same layer and row count run beside the
    /// copy. A block that rounds its rows rounds the latent rows here too, and its words go in front of the scores.
    pub(in crate::nano_arena) fn score_rows(
        &mut self,
        layer: usize,
        pass: NanoTurn,
        latents: bool,
    ) -> Result<(), EngineError> {
        let tokens = pass.tokens();
        let at = self.queue_routes(layer, pass)?;
        self.failed = true;
        let block = &self.several[pass.place()];
        let [at, read] = match latents {
            _ if block.shape.rounds => block.queue_words(tokens)?,
            true => [at, handoff_bytes(tokens)],
            false => [at, tokens * 4 * ROUTER_ROWS[0] as usize],
        };
        self.handoff.send(&block.scratch.view(at, read)?)?;
        self.several[pass.place()].scored = Some((layer, tokens, read));
        self.failed = false;
        Ok(())
    }

    /// Queue the router over the rows that wait for it, and answer where in the scratch its scores lie, one row behind
    /// another. The latent rows lie behind them.
    fn queue_routes(&mut self, layer: usize, pass: NanoTurn) -> Result<usize, EngineError> {
        let tokens = pass.tokens();
        let router = self
            .projections
            .get(&(layer, Projection::Router))
            .filter(|m| self.admits(pass) && shaped(m, WIDTH, &ROUTER_ROWS))
            .ok_or("invalid Nano routed block")?;
        let arena = &self.arenas.buffers[0];
        let block = &self.several[pass.place()];
        let kept = match self.coded((layer, false), pass) {
            Some(_) => Input::Halved(kept_at(tokens)),
            None => Input::Rows(kept_at(tokens)),
        };
        let at = block.routed_at(tokens);
        let router = Planes::resolve(router, arena, block, kept, at, tokens)?;
        self.failed = true;
        router.submit()?;
        self.failed = false;
        Ok(at)
    }

    /// [`Self::queue_routes`], behind which `pick` queues the choice of every row's experts from [`ROUTE_SCORES`] bytes a row.
    pub(in crate::nano_arena) fn pick_routes(
        &mut self,
        layer: usize,
        pass: NanoTurn,
        pick: impl FnOnce(&DeviceView<'_>) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let at = self.queue_routes(layer, pass)?;
        let scratch = &self.several[pass.place()].scratch;
        self.failed = true;
        pick(&scratch.view(at, pass.tokens() * ROUTE_SCORES)?)?;
        self.failed = false;
        Ok(())
    }

    /// Queue the shared branch of a routed block over the rows at the scratch start. Only `expand_rows` for the same layer and
    /// row count may follow.
    pub(in crate::nano_arena) fn queue_pair(
        &mut self,
        layer: usize,
        pass: NanoTurn,
    ) -> Result<(), EngineError> {
        let tokens = pass.tokens();
        let [up, down] = self
            .blocks
            .get(&layer)
            .filter(|[up, _]| self.admits(pass) && up.list[0].rows == SHARED_ROWS)
            .ok_or("invalid Nano routed block")?;
        let mid = routed_places(tokens)[0];
        let input = self.input((layer, true), pass);
        let block = &self.several[pass.place()];
        let places = [mid, block.shared_at(tokens)];
        let arena = &self.arenas.buffers[0];
        let [up, down] = pair([up, down], arena, block, input, places, tokens)?;
        self.failed = true;
        up.submit()?;
        down.submit()?;
        self.several[pass.place()].stage((layer, Projection::Router, tokens));
        Ok(())
    }

    /// `route` for the block that `score_rows` scored: the route of every row, and the latent rows where the host packs
    /// them. Only `expand_rows` for the same layer and row count may follow. A row whose word was raised takes the route of zeros.
    pub(in crate::nano_arena) fn route_rows(
        &mut self,
        layer: usize,
        pass: NanoTurn,
        bias: &[f32],
    ) -> Result<RoutedRows, EngineError> {
        let tokens = pass.tokens();
        let read = match self.several[pass.place()].scored.take() {
            Some((scored, rows, read)) if (scored, rows) == (layer, tokens) => read,
            _ => return Err("unscored Nano routed block".into()),
        };
        self.queue_pair(layer, pass)?;
        let row = 4 * ROUTER_ROWS[0] as usize;
        let words = if self.several[pass.place()].shape.rounds {
            words_room(tokens)
        } else {
            0
        };
        let (words, rest) = self.handoff.take(read)?.split_at(words);
        let words = words.as_chunks::<4>().0.iter().take(tokens);
        let raised: Vec<_> = words.map(|word| *word != [0; 4]).collect();
        let (rows, latent) = rest.split_at(tokens * row);
        let threads = match std::thread::available_parallelism() {
            Ok(n) if tokens >= SPREAD => n.get().min(THREADS),
            _ => 1,
        };
        let routes = spread(tokens, threads, |token| {
            let mut scores = values_of(&rows[token * row..][..row]);
            // A row that met no number takes the route of zeros. Its streams carry it to its own scores, and to no other row.
            if !is_finite(&scores) || raised.get(token) == Some(&true) {
                scores.fill(0.);
            }
            expert_route(&scores, bias).ok_or_else(|| "invalid Nano route".into())
        })?;
        let latents = (!latent.is_empty()).then(|| values_of(latent));
        Ok(RoutedRows {
            routes,
            latents,
            raised,
        })
    }

    /// The latent rows of a routed block that rounds them, `[tokens, 768]` in BF16. They stay until the block scores another layer.
    pub(in crate::nano_arena) fn rounded_latents(
        &self,
        tokens: usize,
    ) -> Result<Option<DeviceView<'_>>, EngineError> {
        let block = &self.several[BLOCK];
        if !block.shape.rounds {
            return Ok(None);
        }
        let own = (block.scratch).view(block.latents_at(tokens), tokens * ROUNDED_LATENT)?;
        Ok(Some(own))
    }

    /// `queue_router` for the decode rows of a pass. Return the router's planes and the packet of the reduction.
    pub(in crate::nano_arena) fn queue_router_rows(
        &mut self,
        layer: usize,
        pass: NanoTurn,
        stream: Option<&Stream>,
    ) -> Result<[DeviceView<'_>; 2], EngineError> {
        let tokens = pass.tokens();
        let router = self
            .projections
            .get(&(layer, Projection::Router))
            .filter(|m| self.admits(pass) && shaped(m, WIDTH, &ROUTER_ROWS))
            .ok_or("invalid Nano routed pass")?;
        let arena = &self.arenas.buffers[0];
        let block = &self.several[pass.place()];
        let (kept, at) = (Input::Beside(kept_at(tokens)), tokens * ROUTED_AT);
        let router = Planes::resolve(router, arena, block, kept, at, tokens)?;
        let [.., packet] = beside_places(tokens);
        let packet = block.scratch.view(packet, tokens * NANO_PACKET_BYTES)?;
        self.failed = true;
        router.submit_on(stream)?;
        self.failed = false;
        self.routed = Some(layer);
        Ok([router.output, packet])
    }

    /// `queue_shared` for the decode rows of a pass.
    pub(in crate::nano_arena) fn queue_shared_rows(
        &mut self,
        layer: usize,
        pass: NanoTurn,
    ) -> Result<usize, EngineError> {
        let tokens = pass.tokens();
        let [up, down] = self
            .blocks
            .get(&layer)
            .filter(|[up, _]| self.admits(pass) && up.list[0].rows == SHARED_ROWS)
            .ok_or("invalid Nano routed pass")?;
        let block = &self.several[pass.place()];
        let [mid, last] = [routed_places(tokens)[0], block.shared_at(tokens)];
        let [up, down] = pair(
            [up, down],
            &self.arenas.buffers[0],
            block,
            Input::Rows(ROW_AT),
            [mid, last],
            tokens,
        )?;
        self.failed = true;
        up.submit()?;
        down.submit()?;
        self.failed = false;
        Ok(last)
    }

    /// Where [`Self::expand_beside`] leaves the expanded rows of a pass.
    pub(in crate::nano_arena) fn expanded(&self, pass: NanoTurn) -> usize {
        let [_, expanded, _] = beside_places(pass.tokens());
        expanded
    }

    /// `expand` for the decode rows of a pass, after the caller queued the reduced latent rows.
    pub(in crate::nano_arena) fn expand_beside(
        &mut self,
        layer: usize,
        pass: NanoTurn,
        stream: Option<&Stream>,
    ) -> Result<usize, EngineError> {
        if !self.admits(pass) || self.routed.take() != Some(layer) {
            return Err("unrouted Nano latent rows".into());
        }
        let [latent, expanded, _] = beside_places(pass.tokens());
        self.queue_expansion(layer, pass, (Input::Beside(latent), expanded), stream)?;
        Ok(expanded)
    }

    /// Where the joined rows of a pass of the prediction head go, of twice the width, behind the place of their projection.
    pub(in crate::nano_arena) fn joined(
        &self,
        pass: NanoTurn,
    ) -> Result<DeviceView<'_>, EngineError> {
        let tokens = pass.tokens();
        let scratch = &self.several[pass.place()].scratch;
        Ok(scratch.view(tokens * ROW_BYTES, tokens * NANO_JOINED)?)
    }

    /// Queue the projection of the joined rows to the rows at the scratch start.
    pub(in crate::nano_arena) fn queue_join(&mut self, pass: NanoTurn) -> Result<(), EngineError> {
        let matrices = self
            .projections
            .get(&(HEAD_LAYER, Projection::Join))
            .filter(|_| self.admits(pass))
            .ok_or("no Nano join")?;
        let arena = &self.arenas.buffers[0];
        let block = &self.several[pass.place()];
        let tokens = pass.tokens();
        let input = Input::Joined(tokens * ROW_BYTES);
        let planes = Planes::resolve(matrices, arena, block, input, ROW_AT, tokens)?;
        self.failed = true;
        planes.submit()?;
        self.failed = false;
        Ok(())
    }

    /// Queue the scores of every row at the scratch start and return where they lie, `[tokens, vocabulary]`.
    pub(in crate::nano_arena) fn queue_scores_rows(
        &mut self,
        pass: NanoTurn,
    ) -> Result<(), EngineError> {
        let layers = tenta_core_types::ModelShape::nemochonk_nano().layers;
        let matrices = self
            .projections
            .get(&(layers, Projection::Logits))
            .filter(|_| self.admits(pass))
            .ok_or("invalid Nano scores")?;
        let arena = &self.arenas.buffers[0];
        let block = &self.several[pass.place()];
        let input = Input::Rows(ROW_AT);
        let planes = Planes::resolve(matrices, arena, block, input, SCORES_AT, pass.tokens())?;
        self.failed = true;
        planes.submit()?;
        self.failed = false;
        Ok(())
    }

    /// The scores of the rows of a pass, as a buffer that must not outlive this one.
    pub(in crate::nano_arena) fn scores_rows(&self) -> Result<DeviceBuffer, EngineError> {
        let block = &self.several[NanoTurn::Rows(1).place()];
        Ok(block.scratch.alias(SCORES_AT, ROWS_SCORES)?)
    }

    /// The latent plane of a routed block, unread and unchecked, and what codes it on the card.
    pub(in crate::nano_arena) fn latents(
        &self,
        tokens: usize,
    ) -> Result<Option<(DeviceView<'_>, &RowCoding)>, EngineError> {
        let [scored, latent] = ROUTER_ROWS.map(|rows| 4 * rows as usize);
        let at = self.several[BLOCK].routed_at(tokens) + tokens * scored;
        let plane = self.several[BLOCK].scratch.view(at, tokens * latent)?;
        Ok(self.several[BLOCK]
            .coding
            .as_ref()
            .map(|coding| (plane, coding)))
    }

    /// Where the packet of a routed block's reduction goes, and then its reduced latent rows.
    pub(in crate::nano_arena) fn reduction(
        &self,
        pass: NanoTurn,
    ) -> Result<[DeviceView<'_>; 2], EngineError> {
        let tokens = pass.tokens();
        let [latent, packet] = match pass {
            NanoTurn::Rows(_) => {
                let [latent, _, packet] = beside_places(tokens);
                [latent, packet]
            }
            NanoTurn::Row | NanoTurn::Block(_) => {
                let [.., latent, _, packet] = routed_places(tokens);
                [latent, packet]
            }
        };
        let scratch = &self.several[pass.place()].scratch;
        Ok([
            scratch.view(packet, tokens * NANO_PACKET_BYTES)?,
            scratch.view(latent, tokens * 4 * LATENT_ROW as usize)?,
        ])
    }

    /// `expand` for a block, after the caller queued the reduced latent rows.
    pub(in crate::nano_arena) fn expand_rows(
        &mut self,
        layer: usize,
        pass: NanoTurn,
    ) -> Result<[usize; 2], EngineError> {
        let tokens = pass.tokens();
        let block = &mut self.several[pass.place()];
        if block.unstage() != Some((layer, Projection::Router, tokens)) {
            return Err("unstaged Nano shared block".into());
        }
        let (shared, latent) = (block.shared_at(tokens), block.reduced_at(tokens));
        let [.., expanded, _] = routed_places(tokens);
        self.queue_expansion(layer, pass, (Input::Rows(latent), expanded), None)?;
        Ok([shared, expanded])
    }

    fn queue_expansion(
        &mut self,
        layer: usize,
        pass: NanoTurn,
        (latent, expanded): (Input, usize),
        stream: Option<&Stream>,
    ) -> Result<(), EngineError> {
        let matrices = self
            .projections
            .get(&(layer, Projection::Expand))
            .filter(|m| shaped(m, LATENT_ROW as usize, &[WIDTH as u32]))
            .ok_or("missing Nano product group")?;
        let arena = &self.arenas.buffers[0];
        let block = &self.several[pass.place()];
        let tokens = pass.tokens();
        let planes = Planes::resolve(matrices, arena, block, latent, expanded, tokens)?;
        self.failed = true;
        planes.submit_on(stream)?;
        self.failed = false;
        Ok(())
    }

    /// `stage_gdp` for a block. Only `finish_gdp_rows` for the same layer and row count may follow, after
    /// the caller queued the gated rows on the default stream.
    pub(in crate::nano_arena) fn stage_gdp_rows(
        &mut self,
        layer: usize,
        pass: NanoTurn,
        side: Option<&SideRoad>,
    ) -> Result<GdpBlock<'_>, EngineError> {
        let tokens = pass.tokens();
        let matrices = self
            .projections
            .get(&(layer, Projection::Attention))
            .filter(|m| self.admits(pass) && shaped(m, WIDTH, &GDP_ROWS))
            .ok_or("invalid Nano GDP block")?;
        let arena = &self.arenas.buffers[0];
        let scratch = &self.several[pass.place()].scratch;
        let input = self.input((layer, false), pass);
        let planes = Planes::resolve(
            matrices,
            arena,
            &self.several[pass.place()],
            input,
            tokens * QKV_AT,
            tokens,
        )?;
        let rows = |at: usize, bytes: usize| scratch.view(tokens * at, tokens * bytes);
        let halved = self.several[pass.place()].halved(matrices);
        let qkv = if halved { MIXED / 2 } else { MIXED };
        let views = GdpBlock {
            halved,
            qkv: rows(QKV_AT, qkv)?,
            projected: rows(QKV_AT + qkv, RATES)?,
            gate: rows(QKV_AT + qkv + RATES, RESULT)?,
            mixed: rows(ROW_AT, MIXED)?,
            rates: rows(RATES_AT, RATES)?,
            result: rows(QKV_AT, RESULT)?,
            gated: rows(GATED_AT, RESULT)?,
        };
        self.failed = true;
        match side {
            Some(side) => planes.submit_beside(side, |member| RATED.contains(&member))?,
            None => planes.submit()?,
        }
        let place = pass.place();
        self.several[place].staged[self.several[place].slice] =
            Some((layer, Projection::Attention, tokens));
        Ok(views)
    }

    /// [`Self::stage_gdp_rows`] for a card that owns the rows and has the planes of no head: the rates and the gate, and the codes
    /// that those planes are made of.
    pub(in crate::nano_arena) fn stage_gdp_front(
        &mut self,
        layer: usize,
        pass: NanoTurn,
    ) -> Result<GdpFront<'_>, EngineError> {
        let tokens = pass.tokens();
        let matrices = self
            .projections
            .get(&(layer, Projection::Attention))
            .filter(|m| self.admits(pass) && shaped(m, WIDTH, &GDP_ROWS[RATED.start..]))
            .ok_or("invalid Nano GDP front")?;
        let place = pass.place();
        let scratch = &self.several[place].scratch;
        let planes = Planes::resolve(
            matrices,
            &self.arenas.buffers[0],
            &self.several[place],
            self.input((layer, false), pass),
            tokens * QKV_AT,
            tokens,
        )?;
        // the gate is what reads the codes here, so they lie there whoever has left them
        if planes.codes.is_none() {
            return Err("a Nano GDP front without codes".into());
        }
        let rows = |at: usize, bytes: usize| scratch.view(tokens * at, tokens * bytes);
        let views = GdpFront {
            codes: scratch.view(Block::coded_at(tokens), tokens * CODE_ROW)?,
            projected: rows(QKV_AT, RATES)?,
            gate: rows(QKV_AT + RATES, RESULT)?,
            rates: rows(RATES_AT, RATES)?,
        };
        self.failed = true;
        planes.submit()?;
        self.several[place].staged[self.several[place].slice] =
            Some((layer, Projection::Attention, tokens));
        Ok(views)
    }

    /// Let the other slices of a pass run between [`Self::stage_gdp_front`] of this one and its [`Self::finish_gdp_rows`]. The
    /// caller has taken away all that it needs of the front.
    pub(in crate::nano_arena) fn wait_for_heads(&mut self) {
        self.failed = false;
    }

    /// Where the results of a staged GDP block go, and behind the gate its gated rows, once its slice goes on.
    pub(in crate::nano_arena) fn gdp_end(
        &self,
        pass: NanoTurn,
    ) -> Result<[DeviceView<'_>; 2], EngineError> {
        let scratch = &self.several[pass.place()].scratch;
        let rows = |at: usize| scratch.view(pass.tokens() * at, pass.tokens() * RESULT);
        Ok([rows(ROW_AT)?, rows(GATED_AT)?])
    }

    /// `finish_gdp` for a block. The update takes the place of the rows.
    pub(in crate::nano_arena) fn finish_gdp_rows(
        &mut self,
        layer: usize,
        pass: NanoTurn,
    ) -> Result<usize, EngineError> {
        let tokens = pass.tokens();
        let staged = self.several[pass.place()].unstage();
        if staged != Some((layer, Projection::Attention, tokens)) {
            return Err("unstaged Nano GDP block".into());
        }
        let matrices = self
            .projections
            .get(&(layer, Projection::Output))
            .filter(|m| shaped(m, GDP_ROWS[5] as usize, &[WIDTH as u32]))
            .ok_or("missing Nano product group")?;
        let arena = &self.arenas.buffers[0];
        let gated = Input::Rows(tokens * GATED_AT);
        Planes::resolve(
            matrices,
            arena,
            &self.several[pass.place()],
            gated,
            ROW_AT,
            tokens,
        )?
        .submit()?;
        self.failed = false;
        Ok(ROW_AT)
    }

    /// `output` for a block of merged sparse rows.
    pub(in crate::nano_arena) fn output_rows(
        &mut self,
        layer: usize,
        pass: NanoTurn,
    ) -> Result<usize, EngineError> {
        let tokens = pass.tokens();
        let matrices = self
            .projections
            .get(&(layer, Projection::Output))
            .filter(|m| self.admits(pass) && shaped(m, SPARSE_ROWS[0] as usize, &[WIDTH as u32]))
            .ok_or("invalid Nano sparse block")?;
        let arena = &self.arenas.buffers[0];
        let [merged, update] = [MERGED_AT, SPARSE_AT].map(|at| tokens * at);
        let merged = Input::Rows(merged);
        let planes = Planes::resolve(
            matrices,
            arena,
            &self.several[pass.place()],
            merged,
            update,
            tokens,
        )?;
        self.failed = true;
        planes.submit()?;
        self.failed = false;
        Ok(update)
    }

    /// How the residual streams of a pass lie.
    pub(in crate::nano_arena) fn stream_rows(&self, pass: NanoTurn) -> ResidualRows {
        match pass {
            NanoTurn::Row => ResidualRows::F32,
            _ => self.several[pass.place()].shape.streams(),
        }
    }

    /// The residual streams of a block, `[tokens, 3, hidden]`.
    pub(in crate::nano_arena) fn streams(
        &self,
        pass: NanoTurn,
    ) -> Result<DeviceView<'_>, EngineError> {
        let block = &self.several[pass.place()];
        let bytes = pass.tokens() * block.shape.streams().bytes();
        Ok(block.scratch.view(block.streams_at(), bytes)?)
    }

    /// Rows at the start of a block's scratch as a buffer, which must not outlive this one.
    pub(in crate::nano_arena) fn block_rows(
        &self,
        rows: Range<usize>,
    ) -> Result<DeviceBuffer, EngineError> {
        let scratch = &self.several[BLOCK].scratch;
        Ok(scratch.alias(ROW_AT + rows.start * ROW_BYTES, rows.len() * ROW_BYTES)?)
    }

    /// [`Self::streams`] as a buffer, which must not outlive this one.
    pub(in crate::nano_arena) fn streams_alias(
        &self,
        pass: NanoTurn,
    ) -> Result<DeviceBuffer, EngineError> {
        let block = &self.several[pass.place()];
        let bytes = pass.tokens() * block.shape.streams().bytes();
        Ok(block.scratch.alias(block.streams_at(), bytes)?)
    }

    /// Copy some rows at the start of a block's scratch to that of a decode pass of as many rows, on the card.
    pub(in crate::nano_arena) fn hand_rows(
        &mut self,
        tokens: usize,
        rows: &[usize],
    ) -> Result<(), EngineError> {
        let turn = match rows.len() {
            1 => NanoTurn::Row,
            rows => NanoTurn::Rows(rows),
        };
        let inside = rows.iter().all(|&row| row < tokens);
        if !inside
            || ![NanoTurn::Block(tokens), turn]
                .into_iter()
                .all(|pass| self.admits(pass))
        {
            return Err("invalid Nano block rows".into());
        }
        let into = match turn {
            NanoTurn::Row => &self.scratch,
            _ => &self.several[turn.place()].scratch,
        };
        for (at, row) in rows.iter().enumerate() {
            let from = ROW_AT + row * ROW_BYTES;
            let from = self.several[BLOCK].scratch.alias(from, ROW_BYTES)?;
            let into = into.view(ROW_AT + at * ROW_BYTES, ROW_BYTES)?;
            into.write_peer(0, &from)?;
        }
        Ok(())
    }
}

/// An up projection of the rows at the scratch start and the down projection of its activation, at `mid` and `last`.
fn pair<'a>(
    [up, down]: [&'a Matrices; 2],
    arena: &'a DeviceBuffer,
    block: &'a Block,
    input: Input,
    [mid, last]: [usize; 2],
    tokens: usize,
) -> Result<[Planes<'a>; 2], EngineError> {
    // Where launches over whole matrices run, both do (`NanoFeedForward::bind`).
    let few = [up, down].map(|m| !block.few(m, tokens).is_empty());
    let coded = [up, down].map(|m| {
        let own = &m.list[0];
        block.coded(own).is_some() || block.rounded(own).is_some()
    });
    let between = match (few, coded) {
        ([true, true], _) | (_, [false, false]) => Input::Rows(mid),
        ([false, false], [true, true]) => Input::Activated(mid),
        _ => return Err("a Nano feed-forward pair in two formats".into()),
    };
    let resolve = |matrices, input, at| Planes::resolve(matrices, arena, block, input, at, tokens);
    Ok([resolve(up, input, mid)?, resolve(down, between, last)?])
}

/// Answer `count` rows in row order, over at most `threads` host threads. `answer` sees one row, so no bit of
/// it depends on the threads. The first refused row is the one reported.
fn spread<T: Send>(
    count: usize,
    threads: usize,
    answer: impl Fn(usize) -> Result<T, EngineError> + Sync,
) -> Result<Vec<T>, EngineError> {
    let share = count.div_ceil(threads.max(1)).max(1);
    let run = |first: usize| {
        (first..count.min(first + share))
            .map(&answer)
            .collect::<Result<Vec<T>, EngineError>>()
    };
    if share >= count {
        return run(0);
    }
    let run = &run;
    std::thread::scope(|scope| {
        let others: Vec<_> = (share..count)
            .step_by(share)
            .map(|first| {
                std::thread::Builder::new()
                    .stack_size(2 << 20)
                    .spawn_scoped(scope, move || run(first))
            })
            .collect();
        // Always join every worker, including after an earlier row failed.
        // An unjoined panic would otherwise escape the scope during a refusal.
        let mut rows = run(0);
        for worker in others {
            let group = match worker {
                Ok(thread) => thread
                    .join()
                    .unwrap_or_else(|_| Err(EngineError::from("a Nano host thread panicked"))),
                Err(_) => Err(EngineError::from("could not start a Nano host thread")),
            };
            rows = rows.and_then(|mut done| {
                done.extend(group?);
                Ok(done)
            });
        }
        rows
    })
}

#[cfg(test)]
mod tests {
    use super::super::{
        BRANCH_END, GATE_AT, GDP_END, OPENING_AT, PLANES_AT, RATED_AT, ROUTER_AT, SHARED_OUT,
        SHORTCUT_AT, UPDATE_AT,
    };
    use super::*;

    #[test]
    fn spread_drains_a_panicking_worker_after_the_first_refusal() {
        let result = spread(3, 3, |row| match row {
            0 => Err(EngineError::from("first row refused")),
            1 => panic!("worker fault"),
            _ => Ok(row),
        });
        assert_eq!(result.unwrap_err().0, "first row refused");
    }

    /// The rows come back in order for any count of threads, and the first refused one is reported.
    #[test]
    fn spread_rows_keep_their_order() {
        for count in 0..=17 {
            for threads in 0..=9 {
                let rows = spread(count, threads, |row| Ok(row * row)).unwrap();
                assert!(rows.into_iter().eq((0..count).map(|row| row * row)));
                for bad in 0..count {
                    let answer = spread(count, threads, |row| {
                        if row >= bad {
                            return Err(EngineError(format!("row {row}")));
                        }
                        Ok(row)
                    });
                    assert_eq!(answer.unwrap_err().0, format!("row {bad}"));
                }
            }
        }
    }

    /// What a block reads behind its codes holds every narrower tile, and other weights and cards keep the block's own.
    #[test]
    fn a_matrix_of_few_rows_takes_a_tile_inside_the_blocks() {
        let codes = Int8Codes::Eight;
        for tokens in 1..=MOST_TOKENS {
            let entry = wide(codes, tokens);
            let read = tokens.next_multiple_of(tile_tokens(codes, entry));
            for rows in [768, 1536, 3072, 4096, 4608, 9216, 12288] {
                let at = [rows, tokens as u32];
                let own = wide_for((Target::Sm86, Int8Weights::Threads), entry, at);
                assert!(own >= entry, "{rows} rows over {tokens}");
                assert!(tokens.next_multiple_of(tile_tokens(codes, own)) <= read);
                if rows > 4608 {
                    assert_eq!(own, entry, "{rows} rows over {tokens}");
                }
                for other in [
                    (Target::Sm121a, Int8Weights::Threads),
                    (Target::Sm121a, Int8Weights::Mxfp4),
                    (Target::Sm86, Int8Weights::Q8_0),
                    (Target::Sm86, Int8Weights::Mxfp4),
                ] {
                    assert_eq!(wide_for(other, entry, at), entry);
                }
                for weights in [Int8Weights::Q8_0, Int8Weights::Spans] {
                    let own = wide_for((Target::Sm121a, weights), entry, at);
                    let halved = (65..=128).contains(&tokens);
                    assert_eq!(own, if halved { 4 } else { entry });
                }
            }
        }
        let few = |rows, tokens| {
            let entry = wide(codes, tokens as usize);
            let weights = (Target::Sm86, Int8Weights::Threads);
            tile_tokens(codes, wide_for(weights, entry, [rows, tokens]))
        };
        assert_eq!([few(768, 128), few(768, 129)], [32, 64]);
        assert_eq!([few(3072, 192), few(3072, 193)], [64, 128]);
        assert_eq!([few(9216, 65), few(9216, 1024)], [128, 192]);
    }

    #[test]
    fn a_block_of_one_tile_reads_ahead_and_a_longer_one_does_not() {
        let prompts = (1..=MOST_TOKENS).map(|n| (Int8Codes::Eight, n));
        let passes = (1..=MOST_RUNS).map(|n| (Int8Codes::Sixteen, n));
        for (codes, tokens) in prompts.chain(passes) {
            let entry = wide(codes, tokens);
            let most = tile_tokens(codes, entry);
            for (target, weights, widest) in [
                (Target::Sm121a, Int8Weights::Q8_0, 24),
                (Target::Sm121a, Int8Weights::Mxfp4, 16),
                (Target::Sm86, Int8Weights::Q8_0, 16),
                (Target::Sm86, Int8Weights::Q4K, 8),
            ] {
                let out = Int8Out::Plain;
                let form = dense_form(target, (weights, codes, out), entries(codes)[entry]);
                let Int8Form::Dense { tiles, ahead, tall } = form else {
                    unreachable!()
                };
                assert_eq!(tall, tiles >= 16);
                let up = (weights, codes, Int8Out::Activated);
                let up = dense_form(target, up, entries(codes)[entry]);
                let Int8Form::Dense { tall, .. } = up else {
                    unreachable!()
                };
                assert_eq!(tall, codes == Int8Codes::Eight);
                let whole = tiles == entries(codes)[entry].0;
                assert_eq!(tiles, entries(codes)[entry].0.min(widest));
                assert_eq!(whole, entries(codes)[entry].0 <= widest);
                let asks = codes == Int8Codes::Eight || target == Target::Sm121a;
                assert_eq!(
                    ahead,
                    asks && whole && tokens <= most,
                    "{tokens} {codes:?} in {widest}"
                );
                // the narrowest tile that holds the block
                assert!(tokens > most || entry + 1 == entries(codes).len() || tokens > most / 2);
            }
        }
    }

    /// The second copy of the trunk has no tile of 128 tokens that reads ahead, so its blocks take two of 64 too.
    #[test]
    fn a_block_of_the_second_copy_takes_two_tiles_that_read_ahead() {
        let codes = Int8Codes::Eight;
        for tokens in 65..=128 {
            for (out, tall) in [(Int8Out::Halves, false), (Int8Out::Activated, true)] {
                let own = (Int8Weights::Spans, codes, out);
                let block = (Target::Sm121a, Int8Weights::Spans);
                let entry = wide_for(block, wide(codes, tokens), [3072, tokens as u32]);
                let form = dense_form(Target::Sm121a, own, entries(codes)[entry]);
                let halves = Int8Form::Dense {
                    tiles: 8,
                    ahead: true,
                    tall,
                };
                assert_eq!(form, halves);
            }
        }
    }

    #[test]
    fn every_block_layout_ends_inside_the_scratch() {
        let shapes = [PromptShape::EXACT, PromptShape::CODED];
        assert_eq!(shapes.map(work), [50_266_112, 374_112_256]);
        assert_eq!(
            [GATED_AT, RATES_AT, KEPT_AT, ROUTED_AT, CODES_AT],
            [12_288, 141_696, 142_080, 154_368, 159_488]
        );
        // the streams of a slice and of a block of its own lie behind the block, and what waits of the slices behind them
        let widths = [PromptShape::CODED, PromptShape::BF16];
        for (own, slices) in widths
            .iter()
            .flat_map(|own| (1..=MOST_SLICES).map(move |n| (own, n)))
        {
            let shape = own.sliced(slices);
            assert_eq!((shape.slices, shape.most()), (slices, slices * shape.rows));
            let read = match shape.codes {
                Some(codes) => Block::coded_at(shape.rows) + shape.rows * code_bytes(codes),
                None => rounded_latents_at(shape.rows) + shape.rows * ROUNDED_LATENT,
            };
            assert!(read <= shared_work(shape));
            let (places, waits) = if slices > 1 {
                (slices + 1, slices * waits(shape).iter().sum::<usize>())
            } else {
                (1, 0)
            };
            let end = shared_work(shape) + shape.rows * (places * shape.streams().bytes() + waits);
            assert_eq!((work(shape), shape.lone() + 1), (end, places));
        }
        assert_eq!(PromptShape::EXACT.sliced(MOST_SLICES).slices, 1);
        assert_eq!(PromptShape::ROWS.sliced(MOST_SLICES).slices, 1);
        for tokens in 1..=PromptShape::CODED.rows {
            assert_eq!(
                routed_places(tokens),
                [12_288, 28_672, 40_960, 44_032, 56_320].map(|at| tokens * at)
            );
            let [.., packet] = routed_places(tokens);
            assert!(packet + tokens * NANO_PACKET_BYTES <= kept_at(tokens));
            assert!(packet.is_multiple_of(16));
        }
        for tokens in 1..=PromptShape::ROWS.rows {
            let [latent, expanded, packet] = beside_places(tokens);
            assert_eq!([latent, expanded - latent], [BESIDE_AT, tokens * 3_072]);
            assert_eq!(packet - expanded, tokens * ROW_BYTES);
            assert!(packet + tokens * NANO_PACKET_BYTES <= BESIDE_CODES_AT);
            assert!(packet.is_multiple_of(16));
        }
    }

    /// The next rows of a token go to the scratch start and to the kept place while the updates of the others
    /// may be unread. An update therefore lies row for row on the start or clear of both.
    #[test]
    fn no_update_reaches_another_row() {
        for tokens in 1..=PromptShape::CODED.rows {
            let [_, shared, _, expanded, _] = routed_places(tokens);
            let dense = tokens * (ROW_BYTES + 4 * WIDEST);
            let sparse = tokens * SPARSE_AT;
            for at in [shared, expanded, dense, sparse] {
                assert!(at >= tokens * ROW_BYTES);
                assert!(at + tokens * ROW_BYTES <= kept_at(tokens));
            }
        }
    }

    /// Between a fork and its join only the two events order the two streams. So what a side road reads in the scratch the
    /// default stream does not write meanwhile, and what the road writes the default stream does not touch. Only the word of a
    /// row with no number may be raised by both, to the same value.
    #[test]
    fn a_side_road_shares_no_byte_that_changes_beside_it() {
        type Places = Vec<Range<usize>>;
        /// One road from its fork to its join: what it reads and writes, and what the default stream does meanwhile.
        struct Beside {
            road: String,
            reads: Places,
            writes: Places,
            theirs: [Places; 2],
        }
        fn apart(road: &str, some: &Places, others: &Places) {
            for a in some {
                for b in others {
                    assert!(
                        a.end <= b.start || b.end <= a.start,
                        "{road}: {a:?} meets {b:?}"
                    );
                }
            }
        }
        let place = |at: usize, bytes: usize| at..at + bytes;
        let input = place(ROW_AT, ROW_BYTES);
        let [planes, rates, gate] = [PLANES_AT..RATED_AT, RATED_AT..GATE_AT, GATE_AT..GDP_END];
        let [branch, opening] = [ROUTER_AT..OPENING_AT, OPENING_AT..BRANCH_END];
        let [gated, update] = [place(ROW_AT, RESULT), place(UPDATE_AT, ROW_BYTES)];
        // the choice of the experts writes the residual's own packet, which is another buffer
        let sparse = place(SPARSE_AT, ROW_BYTES);
        let shared = place(ROW_AT, SHARED_OUT + ROW_BYTES);
        let mut roads = vec![
            Beside {
                road: "the rates and the openings of a lone row".into(),
                reads: vec![input.clone(), gate.clone()],
                writes: vec![rates.clone(), opening.clone()],
                theirs: [vec![input.clone()], vec![planes.clone()]],
            },
            Beside {
                road: "the history of a lone row".into(),
                reads: vec![planes.clone()],
                writes: vec![],
                theirs: [
                    vec![gate.clone(), opening.clone(), gated.clone()],
                    vec![gated.clone(), update.clone()],
                ],
            },
            Beside {
                road: "the experts of a lone row".into(),
                reads: vec![place(SHORTCUT_AT, ROW_BYTES)],
                writes: vec![branch],
                theirs: [
                    vec![],
                    vec![0..GDP_END, opening, update, 0..sparse.end, shared],
                ],
            },
        ];
        for tokens in 1..=PromptShape::ROWS.rows {
            let [latents, expanded, packet] = beside_places(tokens);
            let packet_end = packet + tokens * NANO_PACKET_BYTES;
            assert!(latents < expanded && packet_end <= BESIDE_CODES_AT);
            let at = shared_work(PromptShape::ROWS);
            let streams = at..at + tokens * PromptShape::ROWS.streams().bytes();
            let of = |at: usize, bytes: usize| tokens * at..tokens * (at + bytes);
            let codes = Block::coded_at(tokens)..shared_work(PromptShape::ROWS);
            let (input, gate) = (of(ROW_AT, ROW_BYTES), of(QKV_AT + MIXED + RATES, RESULT));
            let planes = of(QKV_AT, MIXED);
            roads.push(Beside {
                road: format!("the rates of {tokens} rows"),
                reads: vec![input.clone(), codes.clone()],
                writes: vec![of(QKV_AT + MIXED, RATES), of(RATES_AT, RATES)],
                theirs: [
                    vec![input.clone(), codes.clone()],
                    vec![planes.clone(), gate.clone()],
                ],
            });
            roads.push(Beside {
                road: format!("the history of {tokens} rows"),
                reads: vec![planes],
                writes: vec![],
                theirs: [
                    vec![of(ROW_AT, RESULT), gate, of(GATED_AT, RESULT)],
                    vec![of(GATED_AT, RESULT), input, codes.clone()],
                ],
            });
            // An attention and the shared branch end in front of the kept rows.
            roads.push(Beside {
                road: format!("the experts of {tokens} rows"),
                reads: vec![place(kept_at(tokens), tokens * ROW_BYTES)],
                writes: vec![tokens * ROUTED_AT..tokens * CODES_AT, BESIDE_AT..ROWS_WORK],
                theirs: [
                    vec![streams.clone()],
                    vec![0..kept_at(tokens), streams, codes],
                ],
            });
        }
        for Beside {
            road,
            reads,
            writes,
            theirs: [read, written],
        } in &roads
        {
            apart(road, reads, written);
            apart(road, writes, written);
            apart(road, writes, read);
        }
    }
}
