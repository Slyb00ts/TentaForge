// =============================================================================
// File: dspine.rs
// Description: What the DSpine drafter takes on the Apple GPU (TF-P02-104, Apple port slices A0 and A2): the ring pool, the slide's stage, the image read in place, the walk's host tables and the draft pass's and append's buffers, counted before anything is loaded; the verify rows a run carries by live requests and the stated pass cost row (its verify part the DSpine round's cost). Platform-free arithmetic, so placement reads it on any host.
// Example: let bytes = tenta_backend_apple_gpu::dspine::dspine_device_bytes(&shape, seats, chunk)?;
// =============================================================================

//! **One source for the charge and the engine.** The hybrid engine's drafter
//! (`crate::hybrid::dspine`) is cut by these constants, and placement charges what they name, so
//! the plan and the card agree on every buffer they both list
//! (`evidence/TF-P02-104/apple-dspine-port-design-20261109.md`, sections A.3 and C).
//!
//! **Unified memory.** The image's codebook and the walk's two tables (`TSV`, `TG`) are host
//! memory the engine reads in place; on a Mac that memory is the card's too, so they are charged
//! with the device part and the host tier is charged nothing (as the DFlash 2 codebooks are).

use std::io;

use tenta_execution_artifact::{DFlashShape, DSpineLayout, DSpineShape};
use tenta_pool_runtime::draft_vocabulary::{DraftVocabulary, head_ranges};
use tenta_pool_runtime::selector::SELECTOR_TOP_K;

/// The ring, its slide and its pool are every backend's (`tenta_execution_artifact`): a seat past the
/// pool is served without proposals (no answer changes).
pub use tenta_execution_artifact::{
    DSPINE_KEPT_POSITIONS, DSPINE_POOL_RINGS, DSPINE_RING_POSITIONS, DSPINE_VERIFY_SEATS,
    dspine_pool_rings,
};
/// `DSPINE_SPLIT_POSITIONS` in the Metal source: the logical positions of one split of the DSpine block attention, cut
/// from position 0 (a property of a key's position alone).
pub const DSPINE_SPLIT_POSITIONS: usize = 1024;
/// **The slices a row of the DSpine candidates is cut into**, a fixed count whatever the rows: each answers its sixteen
/// best, and the host merges them in slice order.
pub const DSPINE_TOP_SLICES: usize = 32;
/// `TOP_SLICE` in the Metal source: the elements of a row one threadgroup of `top_candidates_f32` reads.
pub(crate) const TOP_SLICE: usize = 32_768;

/// The bytes `top_candidates_f32` answers for `rows` rows of `width` logits.
pub(crate) const fn top_candidate_bytes(rows: usize, width: usize) -> usize {
    rows * width.div_ceil(TOP_SLICE) * SELECTOR_TOP_K * 8
}

/// The page a Metal buffer is cut in on Apple Silicon: every buffer of the lists below is charged in whole pages.
const BUFFER_PAGE: usize = 16 << 10;
/// **The rows of the planned appends' stash, a target layer** (TF-P02-104, 2026-11-13): short passes
/// capture into it and their context appends run together (`crate::hybrid` DSpine pass); charged
/// with the drafter for its lifetime.
pub const DSPINE_STASH_ROWS: usize = 256;
/// **The verify rows a DSpine request's run carries beside `n` live requests**, entry `n - 1`: its
/// anchor and `rows - 1` proposals. Chosen on the M5 Max by the serving sweep (window w3 and w4 of
/// `evidence/TF-P02-104/apple-dspine-a5-vs-dflash-20261109.md`, Qwen 3.8 27B Q4_K_M, 8K prompts,
/// 256 tokens, five counted trials a cell): one request carries 12 rows (78.0 tok/s against 73.3
/// at 16, 4.64 against 4.72 tokens a round, repeated), two to eight requests carry 8 (best of 6, 8,
/// 10 and 12 at 2, 4 and 8 clients), so eight seats' runs are one verify call of 64 rows. A
/// function of the number of live requests alone; every row is the ordinary step's whatever the width.
#[must_use]
pub const fn dspine_verify_rows() -> [usize; DSPINE_VERIFY_SEATS] {
    [12, 8, 8, 8, 8, 8, 8, 8]
}

/// **The verify rows a plain DFlash request's run carries beside `n` live requests** (entry `n - 1`), for Gemma 4 31B's
/// drafter (TF-P02-104, 2026-12-08): eight, the width its adaptive length chose most often at one client on code
/// (`evidence/TF-P02-104/apple-gemma4-dflash-served-20261207.md`). Stating it puts the target's rounds on the width
/// table's road, whose gate holds a measured seat plain where its drafts do not pay the measured verify price
/// (ADR-0006 amendment of 2026-12-07).
#[must_use]
pub const fn dflash_block_verify_rows() -> [usize; DSPINE_VERIFY_SEATS] {
    [8, 0, 0, 0, 0, 0, 0, 0]
}

/// **The verify rows Muse Glimmer's DFlash 2 drafter gives a request's run beside `n` live requests** (entry `n - 1`,
/// zero the serving policy's own share; TF-P02-142, 2026-12-27): a lone request's run fills the native tile of its
/// per-token INT8 products and stops there (`TOKEN_INT8_NATIVE_TOKENS`). On one M5 Max a verify of 2, 4 and 8 rows takes
/// 36.8, 38.6 and 39.8 ms and one of 9 rows, the first of the wider tile, 48.1; a run of 16 pays that back only where
/// more than four drafts of five are kept. The adaptive length prices rows on one straight line, so it does not see the
/// step (`evidence/TF-P02-142/apple-glimmer-verify-width-20261227.md`). Entries from two live requests on are not
/// stated: their runs share one pass, past that tile at any width. `None` for another model's shape.
#[must_use]
pub fn muse_glimmer_dflash_verify_rows(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
) -> Option<[usize; DSPINE_VERIFY_SEATS]> {
    crate::placement::takes_token_int8(shape).then_some([
        *crate::placement::TOKEN_INT8_NATIVE_TOKENS.end() as usize,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ])
}

/// **Muse Glimmer 30B's wire shape** as its block states it (`tenta_execution_artifact::muse_glimmer_30b_block`): the
/// shape [`muse_glimmer_dflash_verify_rows`] answers for, which the host's tests compose a served Muse's rules from.
///
/// # Panics
///
/// Where the 30B block states no shape, which its own crate's tests rule out.
#[must_use]
pub fn muse_glimmer_30b_shape() -> tenta_device::plugin::repr::ModelShapeRepr {
    crate::placement::shape_repr(
        &tenta_execution_artifact::muse_glimmer_30b_block()
            .model_shape()
            .expect("the 30B block states its shape"),
    )
}

/// **What each kind of pass costs on the M5 Max** (ADR-0069 step 6, slice S6-1d, and the coordinator's ruling after it:
/// one source, no twins; `tenta_execution_artifact::pass_cost::PassCostRow`, each part stated where it was fitted and
/// absent otherwise): the prompt and step parts and the call are not fitted (the hold prices a prompt by what ran), and
/// the verify part is **what a DSpine verify round of the Qwen 3.8 27B costs, by its rows and the request's context
/// length** (TF-P02-104, the adaptive verify width, owner decision of 2026-11-12), read by a drafting request's adaptive
/// width beside a DSpine drafter only: in units of the round's fixed part at no context (about 53 ms: the weights, the
/// drafter, the host), a round of `w` rows at `k` thousand positions costs
/// `1 + base_per_k · k + w · (row + row_per_k · k)`, the serving rule's `PassCost`. Fitted to the width sweep (widths 3
/// to 12 at 32,647 / 70,817 / 134,356 positions, one client, T=0): a row 2.75 / 5.25 / 10.25 ms (0.35 ms and 0.0737 ms
/// a thousand positions), the fixed part 57 / 56 / 64 ms (0.07 ms a thousand positions); evidence
/// `evidence/TF-P02-104/apple-dspine-adaptive-verify-width-20261112.md`.
#[must_use]
pub const fn pass_cost() -> Option<tenta_execution_artifact::pass_cost::PassCostRow> {
    Some(tenta_execution_artifact::pass_cost::PassCostRow {
        verify: Some(tenta_execution_artifact::pass_cost::PassCost {
            base_per_k: 0.0013,
            row: 0.0066,
            row_per_k: 0.00139,
        }),
        ..tenta_execution_artifact::pass_cost::PassCostRow::NOTHING
    })
}

/// The candidates a proposal row hands the walk, and what one slice of the device's selection
/// answers (`dspine_top16_f32`).
const CANDIDATES: usize = tenta_execution_artifact::dspine_walk::WALK_CANDIDATES;

/// **A value's place in the greedy pick's order** (`GreedyPickRepr::of_row`, the device's
/// `pick_rows_key`): the bits' sign-magnitude key, so both zeros are one key and no comparison
/// rounds; `None` for a NaN, which is never a candidate.
#[must_use]
pub const fn pick_key(bits: u32) -> Option<i32> {
    let magnitude = bits & 0x7fff_ffff;
    if magnitude > 0x7f80_0000 {
        return None;
    }
    Some(if bits >> 31 != 0 {
        -(magnitude as i32)
    } else {
        magnitude as i32
    })
}

/// **Each row's sixteen candidates from its slices' records** (the device's `dspine_top16_f32`:
/// `slices` records of sixteen `(index, bits)` a row, the best first, `u32::MAX` past a slice's last
/// number): every record of the row merged by the greedy pick's order (the larger key, then the
/// lower index), the sixteen best answered as `(index, value)` best first; `None` for a row with
/// fewer than sixteen numbers. The order is total, so the answer is the row's own sixteen whatever
/// the slices' order.
#[must_use]
pub fn dspine_candidates(
    ids: &[u32],
    bits: &[u32],
    slices: usize,
) -> Vec<Option<[(u32, f32); CANDIDATES]>> {
    let per_row = slices * CANDIDATES;
    ids.chunks_exact(per_row)
        .zip(bits.chunks_exact(per_row))
        .map(|(ids, bits)| {
            let mut found: Vec<(i32, u32, u32)> = ids
                .iter()
                .zip(bits)
                .filter(|(id, _)| **id != u32::MAX)
                .filter_map(|(id, bits)| pick_key(*bits).map(|key| (key, *id, *bits)))
                .collect();
            found.sort_unstable_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));
            (found.len() >= CANDIDATES)
                .then(|| std::array::from_fn(|lane| (found[lane].1, f32::from_bits(found[lane].2))))
        })
        .collect()
}

/// **A row's sixteen best by the greedy pick's order**, sorted by `(value desc, index asc)` over
/// every number of the row (a NaN never, both zeros one key): the definition the device's
/// selection and the merge of its slices answer.
#[cfg(test)]
pub(crate) fn sixteen_of(row: &[f32]) -> Option<[(u32, f32); CANDIDATES]> {
    let mut order: Vec<(i32, u32)> = row
        .iter()
        .enumerate()
        .filter_map(|(index, value)| pick_key(value.to_bits()).map(|key| (key, index as u32)))
        .collect();
    order.sort_unstable_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));
    (order.len() >= CANDIDATES)
        .then(|| std::array::from_fn(|lane| (order[lane].1, row[order[lane].1 as usize])))
}

fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// **Bytes of the walk's two host tables** for `shape`: every token's packed sender (`TSV`,
/// `2 rank` wide) and its score row (`TG`, `rank` wide), each BF16.
#[must_use]
pub fn dspine_walk_table_bytes(shape: &DSpineShape) -> u64 {
    u64::from(shape.vocabulary)
        .saturating_mul(3)
        .saturating_mul(shape.rank as u64)
        .saturating_mul(2)
}

/// **Bytes of one ring** for `shape`: every layer's keys and values over
/// [`DSPINE_RING_POSITIONS`] at f16.
#[must_use]
pub fn dspine_ring_bytes(shape: &DSpineShape) -> u64 {
    (shape.layers as u64)
        .saturating_mul(2)
        .saturating_mul(DSPINE_RING_POSITIONS as u64)
        .saturating_mul(shape.kv_width() as u64)
        .saturating_mul(2)
}

/// **The device bytes a DSpine drafter takes on the Apple GPU beside a target with `seats`
/// seats**: the loaded image (its card part and its codebook, read in place from the sealed
/// arena), the walk's two tables, a pool of [`dspine_pool_rings`] rings, the one slide stage
/// ([`DSPINE_KEPT_POSITIONS`] positions of one layer's row), the planned appends' stash
/// ([`DSPINE_STASH_ROWS`] rows of every target layer, `f32`) and the draft pass's and append's buffers
/// ([`dspine_working_bytes`]).
/// Saturating.
pub fn dspine_device_bytes(shape: &DSpineShape, seats: usize, chunk: usize) -> io::Result<u64> {
    Ok(dspine_fixed_bytes(shape, seats, chunk)?
        .saturating_add(dspine_ring_bytes(shape).saturating_mul(dspine_pool_rings(seats) as u64)))
}

/// **A drafter image's card part as the device holds it**: its arena in whole pages.
#[must_use]
pub const fn image_held_bytes(card_part: u64) -> u64 {
    card_part.next_multiple_of(BUFFER_PAGE as u64)
}

/// **What a drafter's verifies grow its target's kept split-attention partials by** over the served window of `window`
/// positions, in whole pages (`crate::placement::verify_partials_growth_bytes`; the coordinator's ruling of 2026-12-04):
/// an engine keeps a verify's partials at the window only where a drafter is attached, so the growth is the drafter's
/// charge, and a start that cannot verify keeps none.
///
/// # Errors
/// A figure past sixty-four bits.
pub fn verify_partials_growth_bytes(
    target: &tenta_device::plugin::repr::ModelShapeRepr,
    window: u64,
) -> io::Result<u64> {
    crate::placement::verify_partials_growth_bytes(target, window, BUFFER_PAGE as u64)
        .ok_or_else(|| refused("the target's verify partials are past sixty-four bits".to_owned()))
}

/// **The DSpine drafter's fixed part**: [`dspine_device_bytes`] without its rings, so whatever the
/// seats. Under the one byte budget (`OneBudget(P)`, the memory plan's S4b) this is all the host
/// charges for the drafter, since the hybrid engine maps every ring, the one cut at attach included,
/// as a record of `P` (`crate::hybrid` `attach_dspine_from`, `ring_charge`). Saturating.
pub fn dspine_fixed_bytes(shape: &DSpineShape, seats: usize, chunk: usize) -> io::Result<u64> {
    let layout = DSpineLayout::of(shape).map_err(|error| refused(error.to_string()))?;
    let stage = (DSPINE_KEPT_POSITIONS as u64).saturating_mul(shape.kv_width() as u64 * 2);
    // the image arena is held in whole pages
    Ok((layout.total_bytes().next_multiple_of(BUFFER_PAGE) as u64)
        .saturating_add(dspine_walk_table_bytes(shape))
        .saturating_add(stage)
        .saturating_add(dspine_stash_bytes(shape))
        .saturating_add(dspine_working_bytes(shape, seats, chunk)))
}

/// **The draft pass's working buffers, in bytes, in the order the engine cuts them** (`crate::hybrid` DSpine
/// `work_buffers`, which allocates exactly this list): cut at attach for one block of each of `rings` rings and held for
/// the drafter's life. Among them the candidate records and the block attention's split records. The head's proposal
/// logits (`rings x (block - 1) x vocabulary`, `f32`: 119 MB of the published drafter's at eight rings) are a word: a draft
/// pass borrows the target pass's kept logits (the memory contract's C4), priced with the target's pass scratch at its
/// widest answer (`crate::placement::hybrid_pass_scratch_buffers`, `min(chunk, 128)` rows), and what its own rows need
/// past that is the drafter's ([`dspine_lent_growth_bytes`]).
#[must_use]
pub fn dspine_work_buffer_bytes(shape: &DSpineShape, rings: usize) -> Vec<usize> {
    let rows = rings * shape.block_size;
    let proposals = rings * shape.block_size.saturating_sub(1);
    let records = proposals * DSPINE_TOP_SLICES * CANDIDATES * 4;
    let (d, qw, kv) = (shape.model_dim, shape.query_width(), shape.kv_width());
    let (code, rank, hidden) = (shape.code, shape.rank, shape.hidden_dim);
    // the block attention's split records: a (row, query head, split) its maximum, total and accumulator
    let splits = (shape.window + shape.block_size - 1).div_ceil(DSPINE_SPLIT_POSITIONS) + 1;
    let partials = rings * shape.block_size * shape.heads * splits * (shape.head_dim + 2) * 4;
    let widest = d.max(qw).max(hidden).max(code).max(rank);
    vec![
        rows * 4,
        rows * shape.head_dim * 4,
        rings * code * 4,
        rings * 16,
        rows * 4,
        rows * d * 4,
        rows * d * 4,
        rows * d * 4,
        rows * d * 4,
        rows * qw * 4,
        rows * qw * 4,
        rows * kv * 4,
        rows * kv * 4,
        rows * kv * 4,
        rows * qw * 4,
        partials,
        rows * hidden * 4,
        rows * hidden * 4,
        rows * hidden * 4,
        rows * d * 4,
        rows * code * 4,
        rows * code * 4,
        rows * 3 * rank * 4,
        rows * rank * 4,
        rows * d * 4,
        rows * 4,
        rows * 4,
        rows * widest * 2,
        proposals * d * 4,
        4,
        records,
        records,
        proposals * CANDIDATES * 4,
        proposals * CANDIDATES * d * 4,
        4,
    ]
}

/// **The context append's buffers, in bytes, in the order the engine takes them**, for an append of `rows` rows
/// (`crate::hybrid` DSpine `dspine_append_device`, which takes exactly this list: the roles [`DSPINE_APPEND_LENT`] names
/// from the target's pass scratch, the others of its own, kept while they are wide enough): the rotary table and the
/// target rows, then five rows of `model_dim` and three of the key-value width, `f32`, and the half rows.
#[must_use]
pub fn dspine_append_buffer_bytes(shape: &DSpineShape, rows: usize) -> Vec<usize> {
    let (d, kv) = (shape.model_dim, shape.kv_width());
    let (d_bytes, kv_bytes) = (d * rows * 4, kv * rows * 4);
    vec![
        rows * (shape.head_dim / 2) * 2 * 4,
        rows * 4,
        d_bytes,
        d_bytes,
        d_bytes,
        d_bytes,
        d_bytes,
        kv_bytes,
        kv_bytes,
        kv_bytes,
        d * rows * 2,
    ]
}

/// **Which of the context append's buffers ([`dspine_append_buffer_bytes`], in its order) are lent from the target's pass
/// scratch** (the memory contract's C4; `crate::hybrid` DSpine `APPEND_LENDERS`): the ring rows, the five rows of the
/// model's width (the target's hidden width) and the half copy. The rotary table and the three key-value rows are the
/// drafter's own.
pub const DSPINE_APPEND_LENT: [bool; 11] = [
    false, true, true, true, true, true, true, false, false, false, true,
];

/// **The draft pass's and the context append's buffers the drafter holds for its life beside a target of `seats` seats**,
/// in whole pages: the work buffers for the pool's rings ([`dspine_pool_rings`], what the attach cuts; eight beside the
/// one byte budget's id bound) and the append's own buffers ([`DSPINE_APPEND_LENT`] false) at the widest append, a whole
/// prompt pass (`METAL_PROMPT_PASS`, wider than the stash's [`DSPINE_STASH_ROWS`]); the lent ones are the target's pass
/// scratch, priced with it, and what the drafter's needs grow them past the target's own price at a pass of `chunk` rows
/// ([`dspine_lent_growth_bytes`]). The walk tables' build scratch is made and given back inside the attach and is not
/// held.
#[must_use]
pub fn dspine_working_bytes(shape: &DSpineShape, seats: usize, chunk: usize) -> u64 {
    let widest = (crate::placement::METAL_PROMPT_PASS as usize).max(DSPINE_STASH_ROWS);
    let own_append = dspine_append_buffer_bytes(shape, widest)
        .into_iter()
        .zip(DSPINE_APPEND_LENT)
        .filter_map(|(bytes, lent)| (!lent).then_some(bytes));
    dspine_work_buffer_bytes(shape, dspine_pool_rings(seats))
        .into_iter()
        .chain(own_append)
        .map(|bytes| bytes.max(4).next_multiple_of(BUFFER_PAGE) as u64)
        .sum::<u64>()
        .saturating_add(dspine_lent_growth_bytes(
            shape,
            dspine_pool_rings(seats),
            chunk,
        ))
}

/// **What the drafter's needs grow the target's pass scratch past the target's own price**, at a prompt pass of `chunk`
/// rows (an operator choice, multiples of 16 up to 512): each lent role is held at the larger of the target's need and the
/// drafter's, so the drafter is charged the difference and a narrow pass never grows unpriced.
/// - Its head's proposal logits, `rings x (block - 1)` rows, against the target's widest answer
///   (`crate::placement::PASS_ANSWER_ROWS`).
/// - The append's lent rows at the widest append, the larger of the pass and the stash's [`DSPINE_STASH_ROWS`], against the
///   target's roles at its widest pass (`crate::placement::pass_rows`: the prompt pass, or a batched step wider than it). Each lent role is priced at its least target width, the model's own (the target's hidden
///   width): exact for the ring rows and the four hidden-width roles, an upper bound for the feed-forward gate and the half
///   copy, whose target widths are at least it.
///
/// Zero at a pass of at least 256 rows for a block of at most 17 positions (the published drafter's 16), where every lent
/// role fits the target's own; a longer block's logits past the target's 128 answers are charged at any pass.
#[must_use]
pub fn dspine_lent_growth_bytes(shape: &DSpineShape, rings: usize, chunk: usize) -> u64 {
    let page = |bytes: usize| bytes.max(4).next_multiple_of(BUFFER_PAGE);
    let grown = |need: usize, price: usize| page(need).saturating_sub(page(price)) as u64;
    let vocabulary = shape.vocabulary as usize;
    let proposals = rings * shape.block_size.saturating_sub(1);
    let answers = crate::placement::PASS_ANSWER_ROWS as usize;
    let logits = grown(proposals * vocabulary * 4, answers * vocabulary * 4);
    let widest = chunk.max(DSPINE_STASH_ROWS);
    // the target's rows at its widest pass
    let pass = crate::placement::pass_rows(chunk as u64) as usize;
    let d = shape.model_dim;
    // the target's price of each append role it lends, in the append's order, at its least width
    let target_price = [
        0,
        pass * 4,
        d * pass * 4,
        d * pass * 4,
        d * pass * 4,
        d * pass * 4,
        d * pass * 4,
        0,
        0,
        0,
        d * pass * 2,
    ];
    let rows: u64 = dspine_append_buffer_bytes(shape, widest)
        .into_iter()
        .zip(DSPINE_APPEND_LENT)
        .zip(target_price)
        .filter(|((_, lent), _)| *lent)
        .map(|((need, _), price)| grown(need, price))
        .sum();
    logits.saturating_add(rows)
}

/// The planned appends' stash: [`DSPINE_STASH_ROWS`] rows of every target layer, `f32`.
pub fn dspine_stash_bytes(shape: &DSpineShape) -> u64 {
    (shape.target_layers.len() as u64)
        .saturating_mul(DSPINE_STASH_ROWS as u64)
        .saturating_mul(shape.model_dim as u64 * 4)
}

/// **The rows of the DFlash drafter's planned follows' stash, a target layer** (TF-P02-104,
/// 2026-11-14): short passes capture into it and their context follows run together; charged with
/// the drafter for its lifetime ([`dflash_stash_bytes`]).
pub const DFLASH_STASH_ROWS: usize = 256;

/// **The rings of the DFlash drafter's pool** (owner decision of 2026-11-02, the charge `min(slots, 8)`
/// rings, as the NVIDIA pool's eight; TF-P02-104, 2026-11-14): a ring is taken by a seat's first
/// followed pass and given back with its context, so the drafter holds this many rings however many
/// seats exist. Eight is also the most seats one draft pass carries.
pub const DFLASH_POOL_RINGS: usize = 8;

/// The rings a DFlash drafter beside a target of `seats` seats holds: [`DFLASH_POOL_RINGS`], never
/// more than the seats, at least one.
#[must_use]
pub const fn dflash_pool_rings(seats: usize) -> usize {
    let rings = if seats < DFLASH_POOL_RINGS {
        seats
    } else {
        DFLASH_POOL_RINGS
    };
    if rings == 0 { 1 } else { rings }
}

/// The DFlash drafter's stash: [`DFLASH_STASH_ROWS`] rows of each of `target_layers` target layers,
/// `model_dim` floats a row.
#[must_use]
pub fn dflash_stash_bytes(target_layers: usize, model_dim: usize) -> u64 {
    (target_layers as u64)
        .saturating_mul(DFLASH_STASH_ROWS as u64)
        .saturating_mul(model_dim as u64 * 4)
}

/// The positions one seat's DFlash ring holds.
pub(crate) const DFLASH_RING: usize = 4096;
/// The positions a slide of a DFlash ring keeps: past the attention's reach and a block of slack.
pub(crate) const DFLASH_KEPT: usize = 2560;

/// **Bytes of one DFlash ring** for `shape`: every layer's keys and values over [`DFLASH_RING`] at f16.
#[must_use]
pub fn dflash_ring_bytes(shape: &DFlashShape) -> u64 {
    (shape.layers as u64)
        .saturating_mul(2)
        .saturating_mul(DFLASH_RING as u64)
        .saturating_mul(shape.kv_width() as u64 * 2)
}

/// **The context follow's buffers, in bytes, in the order the engine holds them**, for a follow of `rows` rows
/// (`crate::hybrid::dflash` `dflash_follow_device`, which takes exactly this list and keeps it for the next
/// follow): the rotary table, five rows of `model_dim` and three of the key-value width, `f32`, the half rows and the
/// target rows. The captured rows it reads are the pass's ([`dflash_capture_bytes`]) or the stash.
#[must_use]
pub fn dflash_follow_buffer_bytes(shape: &DFlashShape, rows: usize) -> Vec<usize> {
    let (d, kv) = (shape.model_dim, shape.kv_width());
    let (d_bytes, kv_bytes) = (d * rows * 4, kv * rows * 4);
    vec![
        rows * (shape.head_dim / 2) * 2 * 4,
        d_bytes,
        d_bytes,
        d_bytes,
        d_bytes,
        d_bytes,
        kv_bytes,
        kv_bytes,
        kv_bytes,
        d * rows * 2,
        rows * 4,
    ]
}

/// **The part of the vocabulary a drafter's head reads alone** while a seat's text stays in it
/// ([`tenta_pool_runtime::draft_vocabulary`]): a selector drafter's, whose candidates name their own words. One with a
/// list of words it never proposes reads the whole head, whose rows the list names.
#[must_use]
pub(crate) fn dflash_part(shape: &DFlashShape, vocabulary: usize) -> Option<DraftVocabulary> {
    (shape.selector.is_some() && shape.never_proposed.is_empty())
        .then(|| DraftVocabulary::of(vocabulary))
        .flatten()
}

/// The words of the head each of the draft pass's three rows of logits holds: the ranges of
/// [`tenta_pool_runtime::draft_vocabulary::head_ranges`] over the whole vocabulary, in their order, zero for a range the
/// vocabulary has not.
pub(crate) fn dflash_head_words(shape: &DFlashShape, vocabulary: usize) -> [u32; 3] {
    let mut words = [0; 3];
    let ranges = head_ranges(
        u32::try_from(vocabulary).unwrap_or(u32::MAX),
        dflash_part(shape, vocabulary),
        true,
    );
    for (own, ((_, count), _)) in words.iter_mut().zip(ranges) {
        *own = count;
    }
    words
}

/// **The draft pass's buffers, in bytes, in the order the engine holds them**, for `requests` seats drafting `want`
/// tokens each over a head of `vocabulary` rows (`crate::hybrid::dflash` `dflash_draft`, which takes exactly this list
/// and keeps it for the next draft pass): the ids and the rotary table of the `requests x block` rows, fifteen `f32`
/// roles and the half rows over them, then the compact proposal rows, their logits (three ranges of words), tokens, selector scores and row
/// indices.
#[must_use]
pub fn dflash_draft_buffer_bytes(
    shape: &DFlashShape,
    vocabulary: usize,
    requests: usize,
    want: usize,
) -> Vec<usize> {
    let rows = requests * shape.block_size;
    let compact = requests * want.clamp(1, shape.block_size.saturating_sub(1).max(1));
    let (d, kv, qw, hidden) = (
        shape.model_dim,
        shape.kv_width(),
        shape.query_width(),
        shape.hidden_dim,
    );
    let rank = shape.selector.map_or(0, |selector| selector.rank);
    let head = dflash_head_words(shape, vocabulary);
    let mut list = vec![rows * 4, rows * (shape.head_dim / 2) * 2 * 4];
    list.extend(
        [
            d,
            d,
            d,
            shape.conv_rows(),
            d,
            qw,
            qw,
            kv,
            kv,
            kv,
            qw,
            d,
            hidden,
            hidden,
            hidden,
        ]
        .map(|elements| elements * rows * 4),
    );
    list.extend([
        hidden.max(qw) * rows * 2,
        d * compact * 4,
        head[0] as usize * compact * 4,
        head[1] as usize * compact * 4,
        head[2] as usize * compact * 4,
        // a selector's sixteen best words of each slice of each row (their indices, then their values), else the picks' whole records
        // (token, words above negative infinity, bits, zero)
        compact
            * if shape.selector.is_some() {
                head.iter()
                    .map(|words| top_candidate_bytes(1, *words as usize))
                    .sum()
            } else {
                16
            },
        compact * rank * 4,
        compact * 4,
    ]);
    // the words a draft never proposes (profile 4), uploaded each pass for the head's mask: priced at the most a shape
    // may name whatever this shape names, since a start plans its drafter from the pinned shape before the host writes
    // the target's list into it (one page)
    list.push(tenta_execution_artifact::MAX_NEVER_PROPOSED * 4);
    list
}

/// **The rows a pass too wide for the stash captures for the drafter**, in bytes: every captured target layer's
/// residual over the pass's `rows`, `f32`. The target's pass scratch prices a placeholder for it
/// (`crate::placement::PASS_PLACEHOLDER_BYTES`), so the drafter is charged it.
#[must_use]
pub fn dflash_capture_bytes(shape: &DFlashShape, rows: usize) -> usize {
    shape.target_layers.len() * rows * shape.model_dim * 4
}

/// **What the DFlash drafter's passes hold beside a target of `seats` seats at a prompt pass of `chunk` rows**, in
/// whole pages: its context follow's buffers at their widest (the target's widest pass,
/// `crate::placement::pass_rows`, or the stash's [`DFLASH_STASH_ROWS`]) with the rows that pass captured, and its
/// draft pass's buffers at their widest (the pool's rings, [`dflash_pool_rings`], each a whole block). Both sets are
/// kept from pass to pass once their widest pass has run (a round allocates nothing; `crate::hybrid::dflash`
/// `pass_buffer`), so they stand together; the captured rows are the pass's own and go with it.
#[must_use]
pub fn dflash_working_bytes(shape: &DFlashShape, seats: usize, chunk: usize) -> u64 {
    let page = |bytes: usize| bytes.max(4).next_multiple_of(BUFFER_PAGE) as u64;
    let pass = crate::placement::pass_rows(chunk as u64) as usize;
    let follow = dflash_follow_buffer_bytes(shape, pass.max(DFLASH_STASH_ROWS))
        .into_iter()
        .map(page)
        .sum::<u64>()
        // the capture is the target's scratch role kept at its rows from the attach, where the target's own price holds
        // its one-page placeholder
        .saturating_add(
            page(dflash_capture_bytes(shape, pass))
                .saturating_sub(page(crate::placement::PASS_PLACEHOLDER_BYTES as usize)),
        );
    let draft = dflash_draft_buffer_bytes(
        shape,
        shape.vocabulary as usize,
        dflash_pool_rings(seats),
        shape.block_size.saturating_sub(1),
    )
    .into_iter()
    .map(page)
    .sum::<u64>();
    follow.saturating_add(draft)
}

/// **What a DFlash drafter takes on the Apple GPU past its image, its host tables and its rings**: the slide stage
/// ([`DFLASH_KEPT`] positions of one layer's row), the planned follows' stash ([`dflash_stash_bytes`], where
/// the target `stashes`: the hybrid engine plans its short passes' follows, the dense engine follows each pass at once
/// and cuts none) and its passes' buffers at their widest ([`dflash_working_bytes`]). The host adds the image's card part and the host
/// tables, and the rings where they are no records of `P` ([`dflash_ring_bytes`]). The 384 MiB allowance this list
/// replaced over-counted the published Bielik drafter by 0.33 GB. A target whose follows go behind its passes (`behind`,
/// the dense engine's) holds a second capture ([`dflash_behind_capture_bytes`]).
#[must_use]
pub fn dflash_fixed_past_image_bytes(
    shape: &DFlashShape,
    seats: usize,
    chunk: usize,
    stashes: bool,
    behind: bool,
) -> u64 {
    let stage = (DFLASH_KEPT * shape.kv_width() * 2)
        .max(4)
        .next_multiple_of(BUFFER_PAGE) as u64;
    let stash = if stashes {
        dflash_stash_bytes(shape.target_layers.len(), shape.model_dim)
    } else {
        0
    };
    let spare = if behind {
        dflash_behind_capture_bytes(shape, chunk)
    } else {
        0
    };
    stage
        .saturating_add(stash)
        .saturating_add(spare)
        .saturating_add(dflash_working_bytes(shape, seats, chunk))
}

/// **The second capture of a target whose follows go behind its passes** (the dense engine's, 2026-12-17), in whole
/// pages: the prompt pass's rows, as the capture the target's scratch keeps; the scratch takes it while the follow on the
/// device holds the other.
#[must_use]
pub fn dflash_behind_capture_bytes(shape: &DFlashShape, chunk: usize) -> u64 {
    let pass = crate::placement::pass_rows(chunk as u64) as usize;
    dflash_capture_bytes(shape, pass)
        .max(4)
        .next_multiple_of(BUFFER_PAGE) as u64
}

/// **What a DFlash drafter's taps take past [`dflash_fixed_past_image_bytes`] beside a target that cuts its prompt passes
/// by layers, whose widest pass is `widest` rows** (a Metal Stream program target's wide word, TF-P02-140; zero for every
/// other): the capture kept from the attach at that pass's rows in place of the prompt pass's, and a second
/// capture as wide, the one a prompt pass cut by its layers (ABI 80) writes its segments' taps into (`hybrid::stream`'s
/// `cut_capture`, `engine::cut::PromptCuts`'s `capture`). Zero for a widest pass no wider than the prompt pass but the
/// second capture.
#[must_use]
pub fn dflash_cut_capture_bytes(shape: &DFlashShape, chunk: usize, widest: usize) -> u64 {
    let page = |bytes: usize| bytes.max(4).next_multiple_of(BUFFER_PAGE) as u64;
    let pass = crate::placement::pass_rows(chunk as u64) as usize;
    let rows = pass.max(widest);
    page(dflash_capture_bytes(shape, rows))
        .saturating_sub(page(dflash_capture_bytes(shape, pass)))
        .saturating_add(page(dflash_capture_bytes(shape, rows)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_execution_artifact::DSpineEncoding;

    /// The published `tencent/Qwen3.8-27B-DSpine-b16` shape, MXFP4 MLP.
    pub(crate) fn published(mlp: DSpineEncoding) -> DSpineShape {
        DSpineShape {
            model_dim: 5120,
            hidden_dim: 17408,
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
            mlp,
        }
    }

    /// **The charge is the design note's** (section C, measured image sizes of S3b): the card part
    /// 1,171,741,696 B with the MXFP4 MLP, 1,881,988,096 B all `Q8_0`; the codebook 508,559,360 B;
    /// the walk's tables 762,839,040 B; a ring 240 MiB; the planned appends' stash 26,214,400 B (five
    /// target layers of 256 rows of 5,120 floats); the pool cut at eight rings, so the charge at 8 and
    /// at 128 seats is one figure, and a seat count below eight takes as many rings; the draft pass's and append's buffers
    /// are their own lists, not an allowance.
    #[test]
    fn the_apple_dspine_charge_is_the_image_the_tables_the_ring_pool_and_the_stage() {
        const CODEBOOK: u64 = 508_559_360;
        const TABLES: u64 = 762_839_040;
        const RING: u64 = 240 << 20;
        const STAGE: u64 = 8_704 * 2048;
        const STASH: u64 = 5 * 256 * 5_120 * 4;
        for (mlp, card) in [
            (DSpineEncoding::Mxfp4, 1_171_741_696_u64),
            (DSpineEncoding::Q8_0, 1_881_988_096),
        ] {
            let shape = published(mlp);
            let layout = DSpineLayout::of(&shape).expect("a layout");
            assert_eq!(layout.device_bytes() as u64, card, "{mlp:?}");
            assert_eq!(layout.total_bytes() as u64, card + CODEBOOK, "{mlp:?}");
            assert_eq!(dspine_walk_table_bytes(&shape), TABLES);
            assert_eq!(dspine_ring_bytes(&shape), RING);
            assert_eq!(dspine_stash_bytes(&shape), STASH);
            // the draft pass's buffers at eight rings and the append's own at a 512-row pass, in pages: 127,238,144 B
            // (304,103,424 B before the head's proposal logits, 119,193,600 B less the page their word keeps, and the
            // append's rows, 57,688,064 B, were lent from the target's pass scratch, C4; the 640 MiB allowance before them
            // over-counted 366,985,216 B)
            let working = |seats: usize| dspine_working_bytes(&shape, seats, 256);
            assert_eq!(working(128), 127_238_144, "{mlp:?}");
            assert_eq!(working(8), working(128), "the pool's rings stop at eight");
            assert!(working(4) < working(8), "fewer rings, fewer buffers");
            let work = dspine_work_buffer_bytes(&shape, DSPINE_POOL_RINGS);
            assert_eq!(work[29], 4, "the proposal logits are the target's, lent");
            let append = dspine_append_buffer_bytes(&shape, 512);
            let lent: usize = append
                .iter()
                .zip(DSPINE_APPEND_LENT)
                .filter(|(_, lent)| *lent)
                .map(|(bytes, _)| bytes.next_multiple_of(BUFFER_PAGE))
                .sum();
            assert_eq!(lent, 57_688_064, "the append's lent rows");
            // **a narrow pass is charged what the lent roles grow to** (each held at the larger of the target's need and
            // the drafter's): nothing from a pass of 256 rows; at 128 the five model-width rows and the half copy of the
            // stash's 256-row append past the target's 128 (5 x 2,621,440 + 1,310,720); at 64 the same, since the target's
            // roles hold a batched step of 128 rows whatever its prompt pass (`placement::pass_rows`) and its answers 128
            // rows (`placement::PASS_ANSWER_ROWS`), past the proposal logits' 120
            let growth = |chunk: usize| dspine_lent_growth_bytes(&shape, DSPINE_POOL_RINGS, chunk);
            assert_eq!((growth(512), growth(256)), (0, 0), "{mlp:?}");
            assert_eq!(growth(128), 14_417_920, "{mlp:?}");
            assert_eq!(growth(64), growth(128), "{mlp:?}");
            assert_eq!(
                dspine_working_bytes(&shape, 128, 128),
                working(128) + growth(128),
                "{mlp:?}"
            );
            // the image arena (card part and codebook) is held in whole pages: 9,216 B past the MXFP4 image's 1,680,301,056
            let image = (card + CODEBOOK).next_multiple_of(BUFFER_PAGE as u64);
            let fixed = |seats: usize| image + TABLES + STAGE + STASH + working(seats);
            // under the one byte budget the rings are records of `P`: the fixed part alone
            assert_eq!(
                dspine_fixed_bytes(&shape, 128, 256).expect("a charge"),
                fixed(128),
                "{mlp:?}"
            );
            for (seats, rings) in [(1, 1), (5, 5), (8, 8), (9, 8), (128, 8)] {
                assert_eq!(
                    dspine_device_bytes(&shape, seats, 256).expect("a charge"),
                    fixed(seats) + rings * RING,
                    "{mlp:?} {seats} seats"
                );
            }
        }
        assert_eq!(dspine_pool_rings(0), 1);
    }

    /// **The slices' records merge into the row's own sixteen**: a row with ties, both zeros,
    /// infinities and NaNs, cut into slices each answering its own sixteen (a slice with fewer
    /// numbers padded with `u32::MAX`), merged in either slice order, answers the definition;
    /// a row of fewer than sixteen numbers answers none.
    ///
    /// **Mutation.** Order equal keys by the higher index, let a NaN through, or compare `-0` below
    /// `+0`: this fails.
    #[test]
    fn the_slices_records_merge_into_the_rows_own_sixteen() {
        let (width, slices) = (1000_usize, 7_usize);
        let slice = width.div_ceil(slices);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut row: Vec<f32> = (0..width).map(|_| (next() % 41) as f32 - 20.0).collect();
        row[3] = f32::NAN;
        row[500] = f32::INFINITY;
        row[501] = f32::NEG_INFINITY;
        row[10] = -0.0;
        row[11] = 0.0;
        let mut ids = Vec::new();
        let mut bits = Vec::new();
        for part in row.chunks(slice) {
            let start = ids.len() / CANDIDATES * slice;
            let mut order: Vec<(i32, u32)> = part
                .iter()
                .enumerate()
                .filter_map(|(at, value)| {
                    pick_key(value.to_bits()).map(|key| (key, (start + at) as u32))
                })
                .collect();
            order.sort_unstable_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));
            for lane in 0..CANDIDATES {
                match order.get(lane) {
                    Some((_, id)) => {
                        ids.push(*id);
                        bits.push(row[*id as usize].to_bits());
                    }
                    None => {
                        ids.push(u32::MAX);
                        bits.push(0);
                    }
                }
            }
        }
        let expected = sixteen_of(&row).expect("sixteen numbers");
        assert_eq!(expected[0].0, 500, "the infinity first");
        let merged = dspine_candidates(&ids, &bits, slices);
        assert_eq!(merged.len(), 1);
        let merged = merged[0].expect("a whole row");
        assert!(
            merged
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits())
        );
        // the slices in the other order: the same sixteen
        let reversed_ids: Vec<u32> = ids.chunks(CANDIDATES).rev().flatten().copied().collect();
        let reversed_bits: Vec<u32> = bits.chunks(CANDIDATES).rev().flatten().copied().collect();
        let again = dspine_candidates(&reversed_ids, &reversed_bits, slices)[0].expect("whole");
        assert!(again.iter().zip(&merged).all(|(a, b)| a.0 == b.0));
        // both zeros are one key: the lower index first
        assert_eq!(pick_key((-0.0_f32).to_bits()), pick_key(0.0_f32.to_bits()));
        assert_eq!(pick_key(f32::NAN.to_bits()), None);
        // fewer than sixteen numbers: no candidates
        let mut short = vec![u32::MAX; slices * CANDIDATES];
        short[0] = 1;
        let short_bits = vec![1.0_f32.to_bits(); slices * CANDIDATES];
        assert_eq!(dspine_candidates(&short, &short_bits, slices), vec![None]);
    }

    /// **The verify widths stay within a block and fill one call of 64 rows at eight seats.**
    #[test]
    fn the_apple_dspine_verify_widths_are_the_swept_table() {
        let rows = dspine_verify_rows();
        assert_eq!(rows, [12, 8, 8, 8, 8, 8, 8, 8]);
        assert_eq!(rows[DSPINE_VERIFY_SEATS - 1] * DSPINE_VERIFY_SEATS, 64);
        assert!(rows.iter().all(|rows| (2..=16).contains(rows)));
    }

    /// **A lone Muse Glimmer run fills the native INT8 tile and stops there**, and no other request's width is stated.
    #[test]
    fn a_lone_muse_glimmer_run_ends_with_the_native_tile() {
        let muse = muse_glimmer_30b_shape();
        assert_eq!(
            muse_glimmer_dflash_verify_rows(&muse),
            Some([8, 0, 0, 0, 0, 0, 0, 0])
        );
        let other = tenta_device::plugin::repr::ModelShapeRepr {
            kv_layout: tenta_device::plugin::repr::KvLayoutRepr::NONE,
            ..muse
        };
        assert_eq!(muse_glimmer_dflash_verify_rows(&other), None);
    }
}
