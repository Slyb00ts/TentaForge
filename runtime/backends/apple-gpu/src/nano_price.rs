// =============================================================================
// File: nano_price.rs
// Description: What the Metal NemoChonk Nano engine holds beside its weights and P: its pass slots by number, its code
//              books, and the records one seat takes from P, sized here alone, so the engine allocates and the
//              placement words count one list.
// Example: let priced = nano_price::working_set(seats, page)?;
// =============================================================================

pub(crate) use tenta_execution_artifact::NEMOCHONK_EXPERTS as EXPERTS;

use tenta_device::plugin::repr::{KvBlockBytesRepr, ModelShapeRepr, WorkingSetRepr};
use tenta_pool_runtime::{Pricing, WorkingParts, price};
use tenta_quant::coarse_rows;

use crate::placement::{
    ApplePricing, METAL_BLOCK_POSITIONS, PoolMode, block_table_bytes, pick_buffers,
};
use crate::refusal::{AppleRefusal, AppleResult};

pub(crate) const BLOCKS: usize = 40;
pub(crate) const MODEL_WIDTH: usize = 3072;
pub(crate) const STREAMS: usize = 3;
pub(crate) const VOCABULARY: usize = 262_144;
/// Key heads of a recurrent block, and the channels its convolution carries: q[3072], k[9216], v[4608].
pub(crate) const RECURRENT_HEADS: usize = 24;
pub(crate) const CHANNELS: usize = 16_896;
pub(crate) const RECURRENT_BLOCKS: usize = 32;
/// Query heads of a sparse block over its one key head, and the channels of a head.
pub(crate) const SIDES: usize = 16;
pub(crate) const SIDE_WIDTH: usize = 256;
pub(crate) const INDEX: usize = 128;
/// Index heads a query asks with past [`LIMIT`] positions.
pub(crate) const INDEX_SIDES: usize = 4;
pub(crate) const SPARSE_BLOCKS: usize = 8;
/// Positions a sparse block attends to: all of them up to here, the index's best beyond.
pub(crate) const LIMIT: usize = 2048;
pub(crate) const ROUTE_PICKS: usize = 10;
pub(crate) const LATENT_CHANNELS: usize = 768;
pub(crate) const WIDE: usize = 4096;
pub(crate) const DENSE_WIDE: usize = 12_288;

/// Rows of one exact pass. A multiple of eight, so a product's last tile walks rows its slot holds.
pub(crate) const ROWS: usize = 256;
/// **Rows of a prompt pass on the matrix units.** Every expert a pass names is read whole, whatever jobs it has, so a
/// longer pass reads fewer weights a token. A divisor of [`LIMIT`]: a pass's positions lie in one extent, and its rows
/// all attend to every position or all to the index's best.
pub(crate) const PROMPT_ROWS: usize = 2048;

/// Rows of a pass of decode rows beside such prompts: one seat's, or one of every seat. No pass answers more rows, so none
/// holds more seats.
pub(crate) const STEP_ROWS: usize = 32;
/// **The seats of a prompt pass that may stop at a block's end.** Until its last block has run, each one's recurrent state is
/// written in a copy, so that a pass given up has moved no seat.
pub(crate) const CUT_SEATS: usize = 4;

/// **The output matrix whose greedy picks come out of its codes' high five bits** (`nano::on_device::short`), a GGUF type, and the most rows
/// of a pass that do: past them the whole matrix is as fast.
pub(crate) const SHORT_CODE: u32 = 8;
pub(crate) const SHORT_INPUTS: usize = 6;
/// The rows of the matrix that may stay before the whole of it is multiplied: an eighth of them.
pub(crate) const SHORT_MOST: usize = VOCABULARY / 8;
/// The grids of the launches of both roads.
const SHORT_GRID_BYTES: usize = 256;

/// **Where such a pick keeps what**, bytes of its room in the order of the kernels' `NanoShort`, for a matrix of `rows` rows of `width`
/// columns, and its end: the inputs in half precision, a block's sums, the 16-bit codes and their scales, the inputs' lengths, every
/// score's upper bound, two marks for every 64 rows, the whole products and the tokens they are of.
pub(crate) const fn short_places(rows: usize, width: usize) -> [usize; 10] {
    let each = [
        width * 2,
        width / 32 * 4,
        width * 2,
        width / 32 * 4,
        8,
        rows * 4,
        rows / 64 * 8,
        SHORT_MOST * 4,
        SHORT_MOST * 4 + 4,
    ];
    let mut places = [0; 10];
    let mut at = 0;
    while at < each.len() {
        places[at + 1] = (places[at] + SHORT_INPUTS * each[at]).next_multiple_of(256);
        at += 1;
    }
    places
}

/// **What such picks hold**: the copy of 22 bytes a block, a bound a row, a pass's room and its grids.
pub(crate) const fn short_buffers(rows: usize, width: usize) -> [usize; 4] {
    [
        rows * width / 32 * 22,
        rows * 4,
        short_places(rows, width)[9],
        SHORT_GRID_BYTES,
    ]
}

/// Whether a decode row over 16-bit codes picks out of such a copy, by the type `manifest` stores the output matrix in.
pub(crate) fn short_read(manifest: &tenta_execution_artifact::ExecutionManifest) -> bool {
    let output = manifest
        .tensors
        .iter()
        .find(|own| own.name == "output.weight");
    let code = output.and_then(|own| own.nano_row_geometry().ok());
    code.is_some_and(|own| own.ggml_type == SHORT_CODE)
}

/// **How a load's prompts are multiplied** (plan role `prompt-activation`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PromptUnits {
    /// The ordered `f32` chain of every other row.
    #[default]
    Exact,
    /// FP16 inputs on the matrix units.
    Half,
    /// The same, and the greedy picks of decode rows out of a copy of the output matrix ([`SHORT_CODE`]).
    HalfAndShort,
}

/// **What the rows of a prompt on the matrix units are, by the word that asks them** (plan role `prompt-activation`). The source
/// decides which one it is: a matrix is read as the file stores it under both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnitRows {
    /// INT8 rows beside a GGUF's `Q8_0` trunk and FP16 ones beside its other matrices (`q8`).
    Q8,
    /// FP16 rows beside the BF16 and MXFP4 matrices of the original safetensors release (`fp16`, ADR-0050 amendment of
    /// 2027-01-01).
    Half,
}

/// What NemoChonk Nano's weights are read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NanoSource {
    Gguf,
    /// The original safetensors release.
    Release,
}

/// **What a plan asks of NemoChonk Nano beside its exact passes**, each with whether it is required.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NanoAsked {
    /// The prompt on the matrix units (`prompt-activation`).
    pub(crate) units: Option<bool>,
    /// Decode rows over 16-bit codes (`decode-activation`), in the passes the units' prompt is cut with.
    pub(crate) codes: Option<bool>,
}

/// The packed GGUF types the units read: `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` and the IQ types. Beside them a block's matrices
/// may be BF16, its router and its index's gate `f32`, which hold BF16 values in every release, and its experts MXFP4.
const UNIT_CODES: [u32; 11] = [8, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23];

/// **Whether the units read every matrix a prompt pass gives them**, by the types `manifest` stores them in.
pub(crate) fn units_read(manifest: &tenta_execution_artifact::ExecutionManifest) -> bool {
    const ROWS: [&str; 13] = [
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_gate.weight",
        "attn_output.weight",
        "indexer.attn_k.weight",
        "indexer.attn_q_b.weight",
        "ffn_up.weight",
        "ffn_down.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
        "ffn_latent_down.weight",
        "ffn_latent_up.weight",
    ];
    const JOBS: [&str; 2] = ["ffn_up_exps.weight", "ffn_down_exps.weight"];
    manifest.tensors.iter().all(|tensor| {
        // `blk.<block>.<matrix>`
        let part = tensor.name.splitn(3, '.').nth(2).unwrap_or_default();
        let (packed, beside): (&[u32], &[u32]) = match part {
            part if ROWS.contains(&part) => (&UNIT_CODES, &[30]),
            part if JOBS.contains(&part) => (&UNIT_CODES, &[39]),
            "ffn_gate_inp.weight" => (&UNIT_CODES, &[0, 30]),
            // of too few rows for a tile that decodes
            "ssm_alpha.weight" | "ssm_beta.weight" => (&[8], &[30]),
            "indexer.proj.weight" => (&[], &[0, 30]),
            _ => return true,
        };
        let geometry = tensor.nano_row_geometry().map(|own| own.ggml_type);
        geometry.is_ok_and(|code| packed.contains(&code) || beside.contains(&code))
    })
}

/// Whether `manifest` stores every tensor in a type of the original release: BF16, F32 and MXFP4, none of them packed again.
pub(crate) fn stores_the_release(manifest: &tenta_execution_artifact::ExecutionManifest) -> bool {
    manifest.tensors.iter().all(|tensor| {
        let code = tensor.nano_row_geometry().map(|own| own.ggml_type);
        code.is_ok_and(|code| matches!(code, 0 | 30 | 39))
    })
}

/// **Whether a decode row takes a matrix of a GGUF type over 16-bit codes** (`crate::nano::coded`), `expert` a bank of experts:
/// where the codes are the faster product at every row count, by the clock of
/// `evidence/TF-P02-142/apple-matrix-units-20261223.md`. A K type is not: its exact product reads the weights once for eight
/// rows, and decoding them to bytes costs more than the units give back.
pub(crate) const fn coded_type(code: u32, expert: bool) -> bool {
    match code {
        8 | TILED => true,
        16 | 17 | 18 | 19 | 21 | 22 | 39 | BANDED | COLUMNS => expert,
        _ => false,
    }
}

/// Whether a decode row takes any matrix of a file over 16-bit codes: it takes those of [`coded_type`], and the others exact.
pub(crate) fn codes_read(manifest: &tenta_execution_artifact::ExecutionManifest) -> bool {
    const ROWS: [&str; 11] = [
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_gate.weight",
        "attn_output.weight",
        "ffn_up.weight",
        "ffn_down.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
        "ffn_latent_down.weight",
        "ffn_latent_up.weight",
    ];
    manifest.tensors.iter().any(|tensor| {
        let part = tensor.name.splitn(3, '.').nth(2).unwrap_or_default();
        let expert = matches!(part, "ffn_up_exps.weight" | "ffn_down_exps.weight");
        let read = expert || ROWS.contains(&part) || tensor.name == "output.weight";
        let geometry = tensor.nano_row_geometry().map(|own| own.ggml_type);
        read && geometry.is_ok_and(|code| coded_type(code, expert))
    })
}

/// Words of an expert tile: the expert, its jobs and their eight slots.
pub(crate) const TILE_WORDS: usize = 10;

/// **The buffers of an exact pass, by slot in its set.** A slot holds the pass's rows of its width, but for the last
/// two.
pub(crate) mod slot {
    pub(crate) const STREAMS: usize = 0;
    pub(crate) const INPUT: usize = 1;
    pub(crate) const SHORTCUT: usize = 2;
    pub(crate) const FEED: usize = 3;
    pub(crate) const UPDATE: usize = 4;
    pub(crate) const NORMED: usize = 5;
    pub(crate) const SHARED: usize = 6;
    pub(crate) const EXPANDED: usize = 7;
    pub(crate) const HEAD: usize = 8;
    pub(crate) const QUERY: usize = 9;
    pub(crate) const KEY: usize = 10;
    pub(crate) const VALUE: usize = 11;
    pub(crate) const BETA: usize = 12;
    pub(crate) const ALPHA: usize = 13;
    pub(crate) const GATE: usize = 14;
    pub(crate) const MIXED: usize = 15;
    pub(crate) const RATES: usize = 16;
    pub(crate) const CORRECTED: usize = 17;
    pub(crate) const GATED: usize = 18;
    pub(crate) const INDEX: usize = 19;
    pub(crate) const INDEX_QUERY: usize = 20;
    pub(crate) const INDEX_GATE: usize = 21;
    pub(crate) const ATTENDED: usize = 22;
    pub(crate) const SCORES: usize = 23;
    pub(crate) const LATENT_ROW: usize = 24;
    pub(crate) const SHARED_UP: usize = 25;
    pub(crate) const EXPERT_UP: usize = 26;
    pub(crate) const EXPERT_DOWN: usize = 27;
    pub(crate) const MERGED: usize = 28;
    pub(crate) const TILES: usize = 29;
    pub(crate) const WEIGHTS: usize = 30;
    /// One row for a whole pass.
    pub(crate) const LOGITS: usize = 31;
    /// One word for a whole pass.
    pub(crate) const STATUS: usize = 32;
    /// The slots a load allocates.
    pub(crate) const COUNT: usize = 33;
}

/// The floats, or words, of `slot`.
pub(crate) const fn slot_words(slot: usize) -> usize {
    let row = match slot {
        slot::STATUS => return 1,
        slot::LOGITS => return VOCABULARY,
        slot::STREAMS => STREAMS * MODEL_WIDTH,
        slot::QUERY | slot::ATTENDED => SIDES * SIDE_WIDTH,
        slot::SHARED_UP => WIDE,
        slot::KEY => 9216,
        slot::VALUE => 4608,
        slot::BETA => 3 * RECURRENT_HEADS,
        slot::ALPHA => RECURRENT_HEADS,
        slot::GATE | slot::CORRECTED | slot::GATED => RECURRENT_HEADS * 64,
        slot::MIXED => CHANNELS,
        slot::RATES => 4 * RECURRENT_HEADS,
        slot::INDEX => INDEX,
        slot::INDEX_QUERY => INDEX_SIDES * INDEX,
        slot::INDEX_GATE => INDEX_SIDES,
        slot::SCORES => EXPERTS,
        slot::LATENT_ROW | slot::MERGED => LATENT_CHANNELS,
        slot::TILES => ROUTE_PICKS * TILE_WORDS,
        slot::WEIGHTS => ROUTE_PICKS,
        slot::EXPERT_UP => ROUTE_PICKS * WIDE,
        slot::EXPERT_DOWN => ROUTE_PICKS * LATENT_CHANNELS,
        _ => MODEL_WIDTH,
    };
    ROWS * row
}

/// **The buffers of a pass with no turn of the host, by slot in its set**, [`PROMPT_ROWS`] rows each but for the lists and
/// the last two. A slot named `_HALF` holds a prompt's FP16 rows; a decode pass has few rows, and keeps `f32` ones there.
/// A sparse block writes no convolution, so its scores lie in `MIXED`; its index's normalized rows and picks are read
/// before the slots they lie in are written.
pub(crate) mod wide {
    pub(crate) const STREAMS: usize = 0;
    pub(crate) const INPUT_HALF: usize = 1;
    pub(crate) const SHORTCUT_HALF: usize = 2;
    pub(crate) const FEED_HALF: usize = 3;
    pub(crate) const QUERY_ROWS: usize = 4;
    pub(crate) const KEY: usize = 5;
    pub(crate) const VALUE: usize = 6;
    pub(crate) const BETA: usize = 7;
    pub(crate) const ALPHA: usize = 8;
    pub(crate) const GATE: usize = 9;
    pub(crate) const MIXED: usize = 10;
    pub(crate) const SCORED: usize = MIXED;
    /// A decode pass's attention: the heads' scores, and their turns' sums.
    pub(crate) const WEIGHED: usize = MIXED;
    pub(crate) const GATHERED: usize = CORRECTED;
    pub(crate) const RATES: usize = 11;
    pub(crate) const CORRECTED: usize = 12;
    /// The attention's answer, either kind's, as its output projection reads it.
    pub(crate) const ATTENDED_HALF: usize = 13;
    pub(crate) const UPDATE: usize = 14;
    pub(crate) const PICKED: usize = UPDATE;
    pub(crate) const INDEX: usize = 15;
    pub(crate) const INDEX_QUERY: usize = 16;
    pub(crate) const INDEX_GATE: usize = 17;
    pub(crate) const SHARED_UP_HALF: usize = 18;
    pub(crate) const SHARED: usize = 19;
    pub(crate) const NORMED: usize = SHARED;
    pub(crate) const ROUTER: usize = 20;
    pub(crate) const LATENT: usize = 21;
    pub(crate) const ORDER: usize = 22;
    pub(crate) const WEIGHTS: usize = 23;
    /// A row's ten jobs, by where they were laid.
    pub(crate) const PLACES: usize = 24;
    pub(crate) const JOBS_HALF: usize = 25;
    pub(crate) const EXPERT_UP_HALF: usize = 26;
    pub(crate) const EXPERT_DOWN: usize = 27;
    pub(crate) const MERGED_HALF: usize = 28;
    pub(crate) const EXPANDED: usize = 29;
    /// How many jobs an expert has, and where they begin.
    pub(crate) const COUNTS: usize = 30;
    pub(crate) const STARTS: usize = 31;
    /// The tiles of either expert bank, a list for each of their heights.
    pub(crate) const TILES: usize = 32;
    /// The grids of the dispatches that answer the tiles, the up bank's and then the down bank's, and of those that code
    /// the up bank's inputs.
    pub(crate) const GRIDS: usize = 33;
    /// [`super::STEP_ROWS`] rows: those a pass is asked for.
    pub(crate) const LOGITS: usize = 34;
    /// A fault word for every row.
    pub(crate) const STATUS: usize = 35;
    /// A decode pass's streams, apart from a prompt's, which wait in theirs while decode passes run between two segments of
    /// its pass.
    pub(crate) const STEP_STREAMS: usize = 36;
    pub(crate) const COUNT: usize = 37;
}

/// Extents whose index scores a row holds at once, beside the best of those before.
pub(crate) const WAVE: usize = 4;
/// **The jobs an expert's tiles hold**, the tallest first: its jobs fill tiles of the first a pass takes
/// (`nano::turns::tallest`), and what is left is one tile of the least height that holds it.
pub(crate) const TILE_JOBS: [usize; 3] = [64, 32, 16];
/// **The jobs a tile of a decode pass holds**, by the forms of [`crate::nano`]'s exact products that answer them.
pub(crate) const SHARED_JOBS: [usize; 4] = [1, 2, 3, 8];
/// The most tiles of a height a pass lists, the joined blocks of a run among them: every expert may end in one that is not full.
pub(crate) const LISTED: usize = EXPERTS + JOINED * PROMPT_ROWS * ROUTE_PICKS / TILE_JOBS[1];

/// **The rows a slot has INT8 codes and scales for**: a tile reads its whole height, past the last row of a pass.
pub(crate) const BYTE_ROWS: usize = PROMPT_ROWS + 64;

/// The bytes of those rows' scales, one a row.
pub(crate) const BYTE_SIZES: usize = BYTE_ROWS * 4;

/// **Where the INT8 codes of a slot's FP16 rows begin and their scales**, behind the rows, and the end of both: none for a slot
/// no product reads so.
pub(crate) const fn bytes_at(slot: usize) -> Option<([usize; 2], usize)> {
    let width = match slot {
        wide::INPUT_HALF | wide::SHORTCUT_HALF | wide::FEED_HALF => MODEL_WIDTH,
        wide::ATTENDED_HALF => SIDES * SIDE_WIDTH,
        wide::SHARED_UP_HALF => WIDE,
        // a dense branch's, in the slot it borrows
        wide::EXPERT_UP_HALF => DENSE_WIDE,
        wide::MERGED_HALF => LATENT_CHANNELS,
        _ => return None,
    };
    let codes = BYTE_ROWS * width * 2;
    let sizes = codes + BYTE_ROWS * width;
    Some(([codes, sizes], sizes + BYTE_SIZES))
}

/// The bytes of a prompt pass's `slot`.
pub(crate) const fn wide_bytes(slot: usize) -> usize {
    let own = row_bytes(slot);
    match bytes_at(slot) {
        Some((_, end)) if end > own => end,
        _ => own,
    }
}

/// The bytes of the rows a prompt pass keeps in `slot`, without the codes behind them.
const fn row_bytes(slot: usize) -> usize {
    let row = match slot {
        wide::LOGITS => return STEP_ROWS * VOCABULARY * 4,
        wide::STATUS => return PROMPT_ROWS * 4,
        wide::STEP_STREAMS => return STEP_ROWS * STREAMS * MODEL_WIDTH * 4,
        wide::COUNTS | wide::STARTS => return EXPERTS * 4,
        wide::TILES => return TILE_JOBS.len() * LISTED * 12,
        wide::GRIDS => return 3 * SHARED_JOBS.len() * 12,
        wide::STREAMS => STREAMS * MODEL_WIDTH * 4,
        wide::INPUT_HALF | wide::SHORTCUT_HALF | wide::FEED_HALF => MODEL_WIDTH * 2,
        wide::QUERY_ROWS => SIDES * SIDE_WIDTH * 4,
        wide::KEY => 9216 * 4,
        wide::VALUE => 4608 * 4,
        wide::BETA => 3 * RECURRENT_HEADS * 4,
        wide::ALPHA => RECURRENT_HEADS * 4,
        wide::GATE | wide::CORRECTED => RECURRENT_HEADS * 64 * 4,
        wide::MIXED => CHANNELS * 4,
        wide::RATES => 4 * RECURRENT_HEADS * 4,
        // the last block's output is asked for its last row alone, in a tile that begins there
        wide::ATTENDED_HALF => return (PROMPT_ROWS + 16) * SIDES * SIDE_WIDTH * 2,
        wide::INDEX => INDEX * 4,
        wide::INDEX_QUERY => INDEX_SIDES * INDEX * 4,
        wide::INDEX_GATE => INDEX_SIDES * 4,
        wide::SHARED_UP_HALF => WIDE * 2,
        wide::ROUTER => EXPERTS * 4,
        wide::LATENT => LATENT_CHANNELS * 4,
        wide::ORDER | wide::WEIGHTS | wide::PLACES => ROUTE_PICKS * 4,
        // a tile reads its whole height, past the last job too
        wide::JOBS_HALF => return (PROMPT_ROWS * ROUTE_PICKS + 64) * LATENT_CHANNELS * 2,
        wide::EXPERT_UP_HALF => return (PROMPT_ROWS * ROUTE_PICKS + 64) * WIDE * 2,
        wide::EXPERT_DOWN => ROUTE_PICKS * LATENT_CHANNELS * 4,
        wide::MERGED_HALF => LATENT_CHANNELS * 2,
        _ => MODEL_WIDTH * 4,
    };
    PROMPT_ROWS * row
}

/// **The most blocks of [`PROMPT_ROWS`] rows of one long prompt that are walked side by side**, so that each layer's experts are
/// read once for all of them (`nano::on_device::joined`).
pub(crate) const JOINED: usize = 4;
/// The slots that each of them has a buffer of its own for: what a launch leaves another while other blocks run between the two.
pub(crate) const CROSSING: [usize; 12] = [
    wide::STREAMS,
    wide::INPUT_HALF,
    wide::SHORTCUT_HALF,
    wide::SHARED,
    wide::ROUTER,
    wide::LATENT,
    wide::ORDER,
    wide::WEIGHTS,
    wide::PLACES,
    wide::MERGED_HALF,
    wide::EXPANDED,
    wide::STATUS,
];
/// The slots that hold the jobs of all of them behind one another.
pub(crate) const TOGETHER: [usize; 3] = [wide::JOBS_HALF, wide::EXPERT_UP_HALF, wide::EXPERT_DOWN];

/// **The buffers a run of joined blocks borrows from the pool**: a copy of its seat's state, the crossing slots of every block and
/// those of all together. Optional readouts must survive other seats writing prompts between stretches.
pub(crate) fn joined_buffers(readouts: &[usize]) -> Vec<usize> {
    let state = [MATRIX_BYTES, HISTORY_BYTES].repeat(RECURRENT_BLOCKS);
    let crossing = CROSSING.map(wide_bytes).repeat(JOINED);
    // a dense branch keeps its codes in the experts' slot
    let together = TOGETHER.map(|slot| wide_bytes(slot).max(JOINED * row_bytes(slot)));
    state
        .into_iter()
        .chain(crossing)
        .chain(together)
        .chain(readouts.iter().copied())
        .collect()
}

/// What that loan is charged.
pub(crate) fn joined_record_bytes(page: u64, readouts: &[usize]) -> u64 {
    let own = joined_buffers(readouts).into_iter();
    own.map(|bytes| paged(bytes as u64, page)).sum()
}

/// The gain and the bias of every sparse block's query norm, as a prompt pass binds them.
pub(crate) const NORM_BYTES: usize = SPARSE_BLOCKS * 2 * MODEL_WIDTH * 4;

const _: () = {
    // A pass notes the slots a dispatch touches in 64 bits. A dense branch borrows the experts' slot.
    assert!(slot::COUNT <= 64 && ROWS.is_multiple_of(8));
    assert!(ROWS * DENSE_WIDE <= slot_words(slot::EXPERT_UP));
    assert!(LIMIT.is_multiple_of(PROMPT_ROWS) && PROMPT_ROWS.is_multiple_of(64));
    assert!(DENSE_WIDE <= ROUTE_PICKS * WIDE);
    // a decode pass keeps `f32` rows in slots of half their width, and a tile a job in the list
    assert!(
        PROMPT_ROWS.is_multiple_of(STEP_ROWS) && 2 * STEP_ROWS.next_multiple_of(16) <= PROMPT_ROWS
    );
    assert!(STEP_ROWS * ROUTE_PICKS * TILE_WORDS * 4 <= wide_bytes(wide::TILES));
    assert!(
        SHARED_JOBS.len() * STEP_ROWS * ROUTE_PICKS * TILE_WORDS * 4 <= wide_bytes(wide::ORDER)
            && SHARED_JOBS.len() >= TILE_JOBS.len()
    );
    // the slots that share a buffer: a sparse block's scores, picks and normalized rows
    assert!((WAVE + 1) * LIMIT <= CHANNELS && LIMIT <= MODEL_WIDTH);
};

/// **The GGUF types a product decodes**, the bytes of 256 columns, and the alignment its loads need.
pub(crate) const DECODED: [(u32, usize, usize); 14] = [
    (0, 1024, 4),
    (30, 512, 2),
    (8, 272, 2),
    (39, 136, 1),
    (12, 144, 2),
    (13, 176, 2),
    (14, 210, 2),
    (16, 66, 2),
    (17, 74, 2),
    (18, 98, 2),
    (19, 50, 2),
    (21, 110, 2),
    (22, 82, 2),
    (23, 136, 2),
];

/// The types that a matrix unit alone reads, as [`DECODED`] states a row: `F16`, which the vision tower's files have
/// and a text model's never.
const UNIT_ALONE: [(u32, usize, usize); 1] = [(1, 512, 2)];

/// **MXFP4 expert banks in the order the load lays them in** (`crate::nano::order`), types of their own: an up bank in bands,
/// and a down bank whose bands are turned by columns. **And the `Q8_0` matrices of a block in tiles**. No file has them.
pub(crate) const BANDED: u32 = 139;
pub(crate) const COLUMNS: u32 = 239;
pub(crate) const TILED: u32 = 108;
const LAID: [(u32, usize, usize); 3] = [(BANDED, 136, 1), (COLUMNS, 136, 1), (TILED, 272, 2)];

/// The rows of [`DECODED`], [`UNIT_ALONE`] and [`LAID`]: every type a product reads.
pub(crate) fn unit_types() -> impl Iterator<Item = &'static (u32, usize, usize)> {
    DECODED.iter().chain(&UNIT_ALONE).chain(&LAID)
}

/// Lane descriptions, sign masks and literal bytes for each IQ format.
/// The loader and the placement ledger reserve identical independent buffers.
pub(crate) const BOOKED: [(u32, usize); 7] = [
    (16, 4224 + 256 * 8),
    (17, 4224 + 512 * 8),
    (18, 4224 + 256 * 4),
    (19, 4224 + 2048 * 8),
    (21, 4224 + 512 * 4),
    (22, 4224 + 1024 * 8),
    (23, 4224 + 16),
];

/// The matrix a recurrent block keeps for a seat, and the three rows its convolution looks back on.
pub(crate) const MATRIX_BYTES: usize = RECURRENT_HEADS * 64 * 128 * 4;
pub(crate) const HISTORY_BYTES: usize = 3 * CHANNELS * 4;

/// **The rows of a drafting seat that its state may not hold yet**: the row a round begins with and five drafts. A verify
/// leaves its rows waiting, and the pass after it runs the kept ones first, so a draft the target refuses is never taken
/// back out of a state.
pub(crate) const WAITING_ROWS: usize = 6;
/// Where a recurrent block's part of the waiting rows keeps their rates, behind their projected channels, and its bytes:
/// two planes of rates, of which a pass reads one and writes the other.
pub(crate) const WAITING_RATES_AT: usize = WAITING_ROWS * CHANNELS * 4;
pub(crate) const WAITING_BLOCK_BYTES: usize =
    WAITING_RATES_AT + 2 * WAITING_ROWS * 4 * RECURRENT_HEADS * 4;
pub(crate) const WAITING_BYTES: usize = RECURRENT_BLOCKS * WAITING_BLOCK_BYTES;

/// The passes of one draft: with the row a round begins with its tokens fill the room of a verify.
pub(crate) const DRAFT_PASSES: usize = WAITING_ROWS - 1;
/// The words of a readout's codes on the device: eight planes of its columns' bits, and the codes' sum.
pub(crate) const PLANE_WORDS: usize = MODEL_WIDTH / 4 + 1;
/// **What the prediction head keeps on the device beside its image**, a buffer each: the coarse copy of the target's output
/// matrix, the gains of its two input norms, and of a draft that runs its readouts' planes, their candidates, the tokens
/// chosen, the words of a draft behind a verify that has not ended, that verify's readouts, the candidates' products, how sure
/// the head was of each token, the grids of the passes behind the first, what the host tells of a prompt whose rows the head stores,
/// and the gain and the bias of its index's query norm.
pub(crate) const HEAD_BESIDE: [usize; 12] = [
    coarse_rows::bytes(VOCABULARY, MODEL_WIDTH),
    2 * MODEL_WIDTH * 4,
    STEP_ROWS * PLANE_WORDS * 4,
    STEP_ROWS * coarse_rows::count(VOCABULARY) * 4,
    DRAFT_PASSES * STEP_ROWS * 8,
    AHEAD_BYTES,
    WAITING_ROWS * MODEL_WIDTH * 4,
    STEP_ROWS * coarse_rows::count(VOCABULARY) * 4,
    (DRAFT_PASSES * STEP_ROWS + STEP_ROWS + DRAFT_PASSES + 1) * 4,
    DRAFT_PASSES * DRAFT_LAUNCHES * 12,
    PROMPT_TOLD_AT + PROMPT_ROWS * 8,
    2 * MODEL_WIDTH * 4,
];
/// The embedded head reads the BF16 matrix directly. Its first two passes write one
/// 16-byte winner per 32 and 1,024 tokens respectively, and the last leaves a share.
const EMBEDDED_BESIDE: [usize; 12] = {
    let mut bytes = HEAD_BESIDE;
    bytes[0] = 0;
    bytes[2] = STEP_ROWS * (VOCABULARY / 32) * 16;
    bytes[3] = STEP_ROWS * (VOCABULARY / 1024) * 16;
    bytes[7] = STEP_ROWS * 4;
    bytes
};

pub(crate) const fn head_buffers(embedded: bool) -> &'static [usize; 12] {
    if embedded {
        &EMBEDDED_BESIDE
    } else {
        &HEAD_BESIDE
    }
}

/// Where the words of a prompt's rows begin in that buffer, behind a readout the host kept for each seat.
pub(crate) const PROMPT_TOLD_AT: usize = STEP_ROWS * MODEL_WIDTH * 4;
/// The most extents of the seats of one draft, and the most launches of one of its passes: an index score an extent, eight others of
/// every seat, and those of the head's block.
pub(crate) const DRAFT_EXTENTS: usize = 1024;
pub(crate) const DRAFT_LAUNCHES: usize = DRAFT_EXTENTS + 8 * STEP_ROWS + 64;
/// The words a draft behind a verify is laid by (`nano/on_device/ahead.rs`).
pub(crate) const AHEAD_BYTES: usize = 8192;

/// Bytes of a stored position in one sparse block: 256 key codes, then 256 value codes. The index's 128 lie apart.
pub(crate) const RECORD: usize = 2 * SIDE_WIDTH;
/// **An extent of a seat's keys, values and index**: [`LIMIT`] positions of every sparse block, block after block, the
/// key and value plane of a block and then its index plane. **Where the model's prediction head is attached its layer is one
/// more such block** ([`HEAD_BLOCK`]), a row for every position of the seat.
pub(crate) const PLANE_BYTES: usize = LIMIT * RECORD;
pub(crate) const INDEX_PLANE_BYTES: usize = LIMIT * INDEX;
pub(crate) const HEAD_BLOCK: usize = SPARSE_BLOCKS;
pub(crate) const fn extent_bytes(head: bool) -> usize {
    plane_at(SPARSE_BLOCKS + head as usize)
}
pub(crate) const EXTENT_BYTES: usize = extent_bytes(false);

/// Where `block`'s keys and values, or its index rows, begin in an extent.
pub(crate) const fn plane_at(block: usize) -> usize {
    block * (PLANE_BYTES + INDEX_PLANE_BYTES)
}
pub(crate) const fn index_at(block: usize) -> usize {
    plane_at(block) + PLANE_BYTES
}

/// The extents a seat of `positions` positions holds.
pub(crate) const fn extents(positions: usize) -> usize {
    positions.div_ceil(LIMIT)
}

/// **What a seat's recurrent state is charged**: a matrix and a history for every recurrent block, each in whole pages.
pub(crate) const fn state_record_bytes(page: u64) -> u64 {
    RECURRENT_BLOCKS as u64 * (paged(MATRIX_BYTES as u64, page) + paged(HISTORY_BYTES as u64, page))
}

/// **What an extent is charged**, `head` where a prediction head is attached.
pub(crate) const fn extent_record_bytes(page: u64, head: bool) -> u64 {
    paged(extent_bytes(head) as u64, page)
}

/// **What a drafting seat is charged** beside its state and extents, while it drafts: the rows it keeps apart.
pub(crate) const fn drafting_record_bytes(page: u64) -> u64 {
    paged(WAITING_BYTES as u64, page)
}

/// Five layers of causal keys and values, including all tentative rows.
pub(crate) const MIXER_RING_BYTES: usize = 5 * (2047 + WAITING_ROWS) * 2 * 256 * 4;

pub(crate) const fn mixer_record_bytes(page: u64) -> u64 {
    paged(MIXER_RING_BYTES as u64, page)
}

/// **What a model that drafts is charged once**, beside the image of its prediction head.
pub(crate) const fn head_beside_bytes(page: u64, embedded: bool) -> u64 {
    let buffers = head_buffers(embedded);
    let (mut at, mut sum) = (0, 0);
    while at < buffers.len() {
        sum += paged(buffers[at] as u64, page);
        at += 1;
    }
    sum
}

const fn paged(bytes: u64, page: u64) -> u64 {
    bytes.next_multiple_of(if page == 0 { 1 } else { page })
}

/// Whether a placement word names NemoChonk Nano: every word of the shape, its recurrence and its routed block.
pub(crate) fn is_nano(shape: &ModelShapeRepr) -> bool {
    *shape == ModelShapeRepr::nemochonk_nano()
}

/// **What a pool block of Nano costs**: sixteen positions of its eight sparse blocks in the target's one cache, unscaled
/// E4M3 (ADR-0050 amendment of 2026-12-21), a position's index codes beside its keys. The recurrent blocks hold no
/// position.
///
/// # Errors
///
/// Any pair but fp8-e4m3 beside fp8-e4m3.
pub(crate) fn kv_block_bytes(
    key_encoding: u32,
    value_encoding: u32,
) -> AppleResult<KvBlockBytesRepr> {
    const FP8: u32 = KvBlockBytesRepr::ENCODING_FP8_E4M3;
    if (key_encoding, value_encoding) != (FP8, FP8) {
        return Err(AppleRefusal::PlacementUnanswered(
            "NemoChonk Nano holds fp8-e4m3 keys beside fp8-e4m3 values and no other pair",
        ));
    }
    let positions = METAL_BLOCK_POSITIONS;
    Ok(KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding,
        value_encoding,
        block_positions: positions,
        cache_layers: SPARSE_BLOCKS as u64,
        key_bytes_per_block: positions * (SIDE_WIDTH + INDEX) as u64,
        value_bytes_per_block: positions * SIDE_WIDTH as u64,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        most_pool_bytes: 0,
    })
}

/// **The buffers a load's passes hold**, the copies of a cut pass's states and the picks of its rows among them.
pub(crate) fn pass_buffers(prompt: PromptUnits) -> Vec<usize> {
    match prompt {
        PromptUnits::Exact => (0..slot::COUNT).map(|slot| slot_words(slot) * 4).collect(),
        PromptUnits::Half | PromptUnits::HalfAndShort => {
            let walked = [MATRIX_BYTES, HISTORY_BYTES].repeat(CUT_SEATS * RECURRENT_BLOCKS);
            // the list of the rows a pass picks, and their records
            let picked = pick_buffers(STEP_ROWS as u64).into_iter().flatten();
            let slots = (0..wide::COUNT).map(wide_bytes).chain(walked);
            let short = (prompt == PromptUnits::HalfAndShort)
                .then_some(short_buffers(VOCABULARY, MODEL_WIDTH));
            let slots = slots.chain(picked.map(|bytes| bytes as usize));
            slots.chain(short.into_iter().flatten()).collect()
        }
    }
}

/// The buffers a seat's recurrent state is made of, a matrix and a history for every recurrent block.
pub(crate) fn state_buffers() -> Vec<u64> {
    [MATRIX_BYTES as u64, HISTORY_BYTES as u64].repeat(RECURRENT_BLOCKS)
}

/// **Nano's working set on the Apple GPU** for `seats` seat ids, whatever the window, and the parts it is priced from:
/// the passes' slots as pass scratch, the books, the norms and the ids' table as code, each allocation at `page`'s grain. Under the
/// one budget a seat's state and its extents are records of `P`; under a pool of seats every seat's state is charged
/// beside the parts, as the hybrid engine's is. The weights are read where the arena holds them.
///
/// # Errors
///
/// A figure past sixty-four bits.
pub(crate) fn working_set(
    mode: PoolMode,
    seats: u64,
    page: u64,
    prompt: PromptUnits,
) -> AppleResult<(WorkingSetRepr, WorkingParts)> {
    let past = || AppleRefusal::PlacementUnanswered("a working set past sixty-four bits");
    let table = block_table_bytes(seats, 1).ok_or_else(past)?.max(4);
    let parts = WorkingParts {
        code: BOOKED
            .iter()
            .map(|&(_, size)| size as u64)
            .chain((prompt != PromptUnits::Exact).then_some(NORM_BYTES as u64))
            .collect(),
        tables: vec![table],
        pass_scratch: pass_buffers(prompt)
            .into_iter()
            .map(|bytes| bytes as u64)
            .collect(),
        ..WorkingParts::default()
    };
    let mut priced = price(&parts, Pricing::charge(&ApplePricing::at_page(page)))?;
    // `bytes` is what the buffers hold and `budgeted` what they take, so the host charges the second and no granule
    let own = [&parts.code, &parts.tables, &parts.pass_scratch];
    priced.bytes = own.into_iter().flatten().sum();
    if mode == PoolMode::Seats {
        let state = state_buffers();
        let add = |total: u64, a_seat: u64| {
            let states = a_seat.checked_mul(seats);
            states
                .and_then(|states| total.checked_add(states))
                .ok_or_else(past)
        };
        priced.bytes = add(priced.bytes, state.iter().sum())?;
        priced.budgeted = add(priced.budgeted, state_record_bytes(page))?;
        priced.allocations = add(priced.allocations, state.len() as u64)?;
    }
    Ok((priced, parts))
}

/// What the passes beside prompts by `units` take past the exact working set, at `page`'s grain.
///
/// # Errors
///
/// As [`working_set`].
pub(crate) fn units_extra(page: u64, units: PromptUnits) -> AppleResult<u64> {
    let price = |prompt| working_set(PoolMode::OneBudget, 1, page, prompt);
    let (own, exact) = (price(units)?.0, price(PromptUnits::Exact)?.0);
    Ok(own.budgeted.saturating_sub(exact.budgeted))
}

/// **The least of the one budget a request of `positions` positions drafts in**: its state, its extents with the head's rows, and the
/// room a verify's rows wait in.
pub(crate) const fn drafting_budget(positions: usize, page: u64) -> u64 {
    state_record_bytes(page)
        + extents(positions) as u64 * extent_record_bytes(page, true)
        + drafting_record_bytes(page)
}

/// **The blocks of a pool of seats that `room` bytes hold** beside the working set, in whole extents.
///
/// # Errors
///
/// As [`working_set`].
pub(crate) fn fitted_blocks(
    room: u64,
    seats: u64,
    page: u64,
    window_blocks: u64,
) -> AppleResult<u64> {
    let (held, _) = working_set(PoolMode::Seats, seats, page, PromptUnits::Exact)?;
    let available = room.saturating_sub(held.budgeted) / extent_record_bytes(page, false);
    let per_extent = LIMIT as u64 / METAL_BLOCK_POSITIONS;
    // A short final extent cannot back the start of another seat. Pack
    // complete windows first and count only full extents in the remainder.
    let per_window = window_blocks.div_ceil(per_extent);
    let complete = (available / per_window).min(seats);
    let tail = if complete == seats {
        0
    } else {
        (available % per_window) * per_extent
    };
    complete
        .checked_mul(window_blocks)
        .and_then(|n| n.checked_add(tail))
        .ok_or(AppleRefusal::OutOfRange)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seat_and_a_pass_take_the_bytes_the_model_names() {
        // 24 heads of 64 by 128 floats, three rows of 16896 floats, in pages of 16 KiB
        assert_eq!((MATRIX_BYTES, HISTORY_BYTES), (786_432, 202_752));
        assert_eq!(state_record_bytes(16_384), 32 * (786_432 + 212_992));
        // 640 bytes a position and sparse block
        assert_eq!(
            [false, true].map(extent_bytes),
            [8, 9].map(|own| own * 2048 * 640)
        );
        let charged = [false, true].map(|head| extent_record_bytes(16_384, head));
        assert_eq!(charged, [8, 9].map(|own| own * 1_310_720));
        assert_eq!([0, 1, 2048, 2049].map(extents), [0, 1, 1, 2]);
        assert_eq!(index_at(HEAD_BLOCK) + INDEX_PLANE_BYTES, extent_bytes(true));
        let scratch = |prompt| pass_buffers(prompt).into_iter().sum::<usize>();
        let exact = scratch(PromptUnits::Exact);
        assert!(exact < 136 << 20, "{exact}");
        let half = scratch(PromptUnits::Half);
        // the INT8 codes of the rows the trunk's products read and a scale a row, behind the rows
        let codes = (0..wide::COUNT).map(|slot| wide_bytes(slot) - row_bytes(slot));
        let codes = codes.sum::<usize>();
        assert_eq!(codes, 40_633_856);
        assert!((900 << 20..960 << 20).contains(&(half - codes)), "{half}");
        // 22 bytes for every 34 of the output matrix, a bound a row, and a room under 10 MB
        let short = scratch(PromptUnits::HalfAndShort) - half;
        let copy = VOCABULARY * (MODEL_WIDTH / 32 * 22 + 4);
        assert!((copy..copy + 10_000_000).contains(&short), "{short}");
    }

    #[test]
    fn the_placement_words_answer_nano_in_its_one_cache() {
        let shape = ModelShapeRepr::nemochonk_nano();
        let fp8 = KvBlockBytesRepr::ENCODING_FP8_E4M3;
        let block = crate::placement::kv_block_bytes(&shape, fp8, fp8).expect("the target's cache");
        let layer = block.key_bytes_per_block + block.value_bytes_per_block;
        assert_eq!((layer, block.cache_layers), (16 * 640, 8));
        let half = KvBlockBytesRepr::ENCODING_FP16;
        assert!(crate::placement::kv_block_bytes(&shape, half, half).is_err());
        // another shape of the family is not this model
        let mut other = shape;
        other.recurrence_full_attention_interval = 4;
        assert!(!is_nano(&other));
        assert!(crate::placement::kv_block_bytes(&other, fp8, fp8).is_err());
    }

    #[test]
    fn the_working_set_does_not_grow_with_the_window() {
        let price = |mode, positions| {
            crate::placement::working_set(
                mode,
                &ModelShapeRepr::nemochonk_nano(),
                4,
                positions,
                512,
                16_384,
            )
            .expect("a price")
        };
        let own = price(PoolMode::OneBudget, 4096);
        assert_eq!(own, price(PoolMode::OneBudget, 262_144));
        assert_eq!(own.pass_scratch_bytes + own.code_bytes, own.budgeted);
        assert!(own.bytes < own.budgeted);
        // a pool of seats holds the four states beside it
        let seats = price(PoolMode::Seats, 4096);
        assert_eq!(
            seats.budgeted - own.budgeted,
            4 * state_record_bytes(16_384)
        );
        assert_eq!(seats.allocations - own.allocations, 4 * 64);
    }

    #[test]
    fn a_seat_record_is_the_state_the_engine_takes_and_a_fit_is_whole_extents() {
        let shape = ModelShapeRepr::nemochonk_nano();
        let pricing = ApplePricing::at_page(16_384);
        for verifies in [false, true] {
            assert_eq!(
                pricing.seat_record_bytes(&shape, verifies),
                Some(state_record_bytes(16_384))
            );
        }
        let (held, _) =
            working_set(PoolMode::Seats, 2, 16_384, PromptUnits::Exact).expect("a price");
        let extent = extent_record_bytes(16_384, false);
        for (windows, count, expected) in [
            (64, 1, 64),
            (64, 2, 128),
            (129, 2, 129),
            (129, 3, 257),
            (129, 4, 258),
        ] {
            let room = held.budgeted + count * extent;
            assert_eq!(fitted_blocks(room, 2, 16_384, windows).unwrap(), expected);
        }
        for (extra, blocks) in [(0, 0), (extent - 1, 0), (extent, 128), (5 * extent, 640)] {
            let fitted = fitted_blocks(held.budgeted + extra, 2, 16_384, 512).expect("a fit");
            assert_eq!(fitted, blocks);
        }
    }
}
